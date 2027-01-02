"""Everything around a real model call, without making one.

The Anthropic tests drive the real SDK through a fake transport, so request shape, retries,
usage parsing and error classes are the SDK's own. One test at the end is live and paid, and is
skipped unless a key is set.
"""

from __future__ import annotations

import json
import os
import shutil
import urllib.error
from email.message import Message
from io import BytesIO

import numpy as np
import pytest
from agent_eval import report
from agent_eval.evalset import PROJECT, TASKS, EvalSetChanged, digest, load_tasks, verify
from agent_eval.evaluate import PRICES, make_provider
from agent_eval.harness import BudgetExceeded, build_prompt, run_provider
from agent_eval.providers import (
    AnthropicProvider,
    Completion,
    ConfigurationError,
    OpenAICompatibleProvider,
    Pricing,
    Provider,
    mock_providers,
)
from agent_eval.scoring import Failure, score_item
from agent_eval.stats import paired_difference
from agent_eval.store import Store

RESULTS = PROJECT / "results"
FROZEN = "776f5d9faae8e0ae6ed6154ccaf2edbe6140f58305f33f222c271fa957afa65e"


class Scripted(Provider):
    """Answers every item correctly except the ids it is told to get wrong."""

    def __init__(self, name: str, wrong: frozenset[str] = frozenset()) -> None:
        self.name = name
        self.pricing = Pricing(1.0, 10.0, "test")
        self.wrong = wrong
        self.prompts: list[str] = []
        self._answers = {
            build_prompt(i): (i["id"], i["truth"]) for i in load_tasks(split="heldout")
        }

    def complete(self, prompt: str, *, max_tokens: int = 4096) -> Completion:
        self.prompts.append(prompt)
        item_id, truth = self._answers[prompt]
        answer = {**truth, "brand": "Zzz"} if item_id in self.wrong else truth
        return Completion(json.dumps(answer), 100.0, 200, 50, model_version=f"{self.name}-v1")


@pytest.fixture(scope="module")
def heldout() -> list[dict]:
    return load_tasks(split="heldout")


# --- The evaluation set and the answer key ---------------------------------------------------


def test_the_eval_set_is_the_published_one():
    assert verify() == FROZEN


def test_a_changed_eval_set_is_rejected(tmp_path):
    for name in (TASKS.name, TASKS.name + ".sha256"):
        shutil.copy(TASKS.with_name(name), tmp_path)
    copy = tmp_path / TASKS.name
    assert verify(copy) == FROZEN
    copy.write_bytes(copy.read_bytes() + b"\n")
    with pytest.raises(EvalSetChanged):
        verify(copy)


def test_the_answer_key_never_reaches_a_real_provider(heldout):
    """The first version of this harness put the ground truth in every prompt."""
    provider = Scripted("m")
    run_provider(provider, heldout)
    assert len(provider.prompts) == len(heldout)
    for prompt, item in zip(provider.prompts, heldout, strict=True):
        assert "truth" not in prompt
        assert json.dumps(item["truth"]) not in prompt
    assert not AnthropicProvider.reads_answer_key
    assert not OpenAICompatibleProvider.reads_answer_key


def test_mocks_still_get_the_key_they_depend_on(heldout):
    assert all(p.reads_answer_key for p in mock_providers())
    assert json.dumps(heldout[0]["truth"]) in build_prompt(heldout[0], answer_key=True)


# --- Cost ------------------------------------------------------------------------------------


def test_cost_arithmetic():
    assert Pricing(2.0, 10.0).cost(1_000_000, 1_000_000) == pytest.approx(12.0)
    assert Pricing(2.0, 10.0).cost(300, 80) == pytest.approx(0.0014)
    assert Pricing(0.1, 0.5).cost(0, 0) == 0.0


def test_every_offered_model_has_a_sourced_price():
    for price in PRICES.values():
        assert price.input_per_mtok > 0 and price.output_per_mtok > 0 and price.source


def test_a_run_stops_at_its_budget_and_is_not_reported(heldout):
    store = Store(":memory:")
    with pytest.raises(BudgetExceeded):
        run_provider(
            Scripted("m"), heldout, store=store, split="heldout", eval_set=digest(),
            max_cost_usd=0.002,
        )
    (status,) = store.db.execute("SELECT status FROM runs").fetchone()
    assert status == "aborted"
    assert store.latest_complete("heldout") == []
    assert store.db.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == 3


# --- Taxonomy --------------------------------------------------------------------------------

TRUTH = {"brand": "Kestrel", "material": "merino wool", "size": None, "price_usd": "40.50"}


@pytest.mark.parametrize(
    ("change", "field", "expected"),
    [
        ({"brand": None}, "brand", Failure.MISSING_FIELD),
        ({"size": "L"}, "size", Failure.HALLUCINATED_VALUE),
        ({"brand": "Nike"}, "brand", Failure.HALLUCINATED_VALUE),
        ({"material": "wool"}, "material", Failure.FORMAT_MISMATCH),
        ({"brand": "Kestral"}, "brand", Failure.WRONG_VALUE),
    ],
)
def test_taxonomy_assignment(change, field, expected):
    score = score_item("a", json.dumps({**TRUTH, **change}), TRUTH)
    assert score.failures == [expected]
    assert {k for k, v in score.fields.items() if v is not Failure.NONE} == {field}


@pytest.mark.parametrize(
    ("got", "forgiven"),
    [
        ({"price_usd": "40.5"}, True), ({"brand": "Kestrel."}, True),
        ({"price_usd": "40.51"}, False), ({"price_usd": "4.05"}, False),
        ({"price_usd": "USD 40.50"}, False), ({"material": "wool"}, False),
        ({"brand": None}, False), ({"size": "L"}, False),
    ],
)
def test_adjusted_scoring_forgives_two_things_and_strict_forgives_neither(got, forgiven):
    output = json.dumps({**TRUTH, **got})
    assert not score_item("a", output, TRUTH).exact_match
    assert score_item("a", output, TRUTH, adjusted=True).exact_match is forgiven


def test_whole_item_failures_mark_every_field():
    for score, expected in [
        (score_item("a", "no json here", TRUTH), Failure.UNPARSEABLE),
        (score_item("a", "", TRUTH, error="refusal"), Failure.PROVIDER_ERROR),
    ]:
        assert score.failures == [expected]
        assert set(score.fields.values()) == {expected}


def test_a_price_given_as_a_json_number_keeps_its_digits():
    """json.loads turns 40.50 into 40.5, which used to be scored as a format mismatch."""
    output = '{"brand": "Kestrel", "material": "merino wool", "size": null, "price_usd": 40.50}'
    assert score_item("a", output, TRUTH).exact_match
    short = output.replace("40.50", "40.5")
    assert score_item("a", short, TRUTH).failures == [Failure.FORMAT_MISMATCH]


# --- Storage and report ----------------------------------------------------------------------


def test_sqlite_round_trip(tmp_path):
    path = tmp_path / "runs.sqlite"
    store = Store(path)
    provider = Scripted("m")
    call = Completion(
        "{}", 12.5, 300, 80, error="refusal", model_version="m-1", retries=2,
        stop_reason="refusal", refused=True, truncated=False, request_id="req_1",
    )
    run_id = store.start_run(
        provider, split="heldout", n_items=1, eval_set=FROZEN, prompt="p" * 64
    )
    store.add_call(run_id, "item-0001", call, provider.pricing.cost(300, 80))
    store.finish_run(run_id, "complete")
    store.close()

    reopened = Store(path)
    run, (row,) = reopened.run(run_id), reopened.calls(run_id)
    assert (run["status"], run["eval_set_sha256"], run["model"]) == ("complete", FROZEN, "m")
    assert row == {
        "run_id": run_id, "item_id": "item-0001", "model_version": "m-1", "prompt_tokens": 300,
        "completion_tokens": 80, "cost_usd": pytest.approx(0.0011), "latency_ms": 12.5,
        "request_ms": None,
        "retries": 2, "stop_reason": "refusal", "refused": 1, "truncated": 0,
        "error": "refusal", "request_id": "req_1", "output": "{}",
    }


@pytest.fixture
def two_runs(heldout):
    store = Store(":memory:")
    ids = [i["id"] for i in heldout]
    runs = [
        run_provider(p, heldout, store=store, split="heldout", eval_set=digest())[2]
        for p in (Scripted("weak", frozenset(ids[:30])), Scripted("strong", frozenset(ids[:6])))
    ]
    return store, runs


def test_report_is_rebuilt_from_stored_output_alone(two_runs, tmp_path):
    store, runs = two_runs
    assert store.latest_complete("heldout") == runs
    markdown = report.write_report(store, runs, tmp_path)
    results = json.loads((tmp_path / "results.json").read_text())
    weak, strong = results["models"]
    assert weak["exact_match"]["mean"] == pytest.approx(0.75)
    assert strong["accuracy_by_field"]["brand"]["mean"] == pytest.approx(0.95)
    assert strong["accuracy_by_field"]["size"]["mean"] == 1.0
    assert weak["failures_by_field"]["hallucinated_value"] == 30
    assert weak["cost_usd"] == pytest.approx(120 * (200 * 1 + 50 * 10) / 1e6)
    assert weak["model_versions"] == ["weak-v1"]
    assert results["scoring"]["llm_judge"] is None

    (comparison,) = results["comparisons"]
    assert comparison["exact_match_difference"]["mean"] == pytest.approx(0.20)
    low, high = comparison["exact_match_difference"]["ci95"]
    assert 0 < low < 0.20 < high
    assert comparison["only_candidate_correct"] == 24
    assert comparison["only_baseline_correct"] == 0
    assert FROZEN in markdown


def test_a_perfect_score_is_not_reported_as_certain(two_runs, tmp_path):
    """Resampling 120 identical values gives [100%, 100%]. That is not an interval."""
    store, runs = two_runs
    assert "could be as low as 97.5%" in report.write_report(store, runs, tmp_path)


def test_runs_from_another_eval_set_cannot_be_reported(two_runs):
    store, runs = two_runs
    store.db.execute("UPDATE runs SET eval_set_sha256 = 'x' WHERE run_id = ?", (runs[0],))
    with pytest.raises(EvalSetChanged):
        report.build(store, runs)


def test_runs_with_missing_calls_cannot_be_reported(two_runs):
    store, runs = two_runs
    store.db.execute("DELETE FROM calls WHERE run_id = ? AND item_id = 'item-0001'", (runs[0],))
    with pytest.raises(ValueError, match="cover the split"):
        report.build(store, runs)


def test_pairing_narrows_the_interval_when_models_fail_on_the_same_items():
    hard = np.random.default_rng(0).random(200) < 0.5
    a = (~hard).astype(float)
    b = a.copy()
    b[np.flatnonzero(hard)[:10]] = 1.0
    mean, (low, high) = paired_difference(a.tolist(), b.tolist())
    assert mean == pytest.approx(0.05)
    assert high - low < 0.5 * (2 * 1.96 * np.sqrt(2 * 0.25 / 200))
    with pytest.raises(ValueError, match="same items"):
        paired_difference([1.0], [1.0, 0.0])


# --- The published results --------------------------------------------------------------------


@pytest.mark.parametrize(("split", "stem"), [("heldout", "results"), ("dev", "results_dev")])
def test_published_results_rebuild_from_the_stored_calls(tmp_path, split, stem):
    """Rescores every committed answer. Needs no key, so CI checks the real results too."""
    shutil.copy(RESULTS / "runs.sqlite", tmp_path)
    store = Store(tmp_path / "runs.sqlite")
    markdown = report.write_report(store, store.latest_complete(split), tmp_path)
    assert (RESULTS / f"{stem}.md").read_text(encoding="utf-8") == markdown
    rebuilt, committed = (
        json.loads((d / f"{stem}.json").read_text(encoding="utf-8")) for d in (tmp_path, RESULTS)
    )
    assert rebuilt == committed


def test_every_run_is_published(tmp_path):
    """A run left out of the report would be a result nobody was told about."""
    shutil.copy(RESULTS / "runs.sqlite", tmp_path)
    store = Store(tmp_path / "runs.sqlite")
    n_runs = store.db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    assert n_runs == sum(len(store.latest_complete(s)) for s in ("heldout", "dev"))


def test_readme_shows_the_committed_results():
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    assert (RESULTS / "results.md").read_text(encoding="utf-8").strip() in readme


# --- Anthropic, through the real SDK and a fake network --------------------------------------


@pytest.fixture
def claude(monkeypatch):
    pytest.importorskip("anthropic", reason="needs the real extra")
    import httpx2

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    seen: list[dict] = []

    def make(*replies: tuple[int, dict]) -> AnthropicProvider:
        queue = list(replies)

        def handle(request: httpx2.Request) -> httpx2.Response:
            seen.append(json.loads(request.content))
            status, body = queue.pop(0) if len(queue) > 1 else queue[0]
            headers = {"request-id": "req_9", "retry-after-ms": "1"}
            return httpx2.Response(status, json=body, headers=headers)

        return AnthropicProvider(
            "claude-haiku-5-5", pricing=PRICES["claude-haiku-5-5"],
            transport=httpx2.MockTransport(handle),
        )

    return make, seen


def _message(text: str = "{}", stop: str = "end_turn") -> dict:
    return {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "s"},
            {"type": "text", "text": text},
        ],
        "stop_reason": stop, "stop_sequence": None,
        "usage": {"input_tokens": 211, "output_tokens": 64},
    }


ERROR = {"type": "error", "error": {"type": "x", "message": "nope"}}


def test_anthropic_call_is_recorded_in_full(claude):
    make, seen = claude
    c = make((529, ERROR), (200, _message('{"a": 1}'))).complete("hello")
    assert (c.text, c.prompt_tokens, c.completion_tokens) == ('{"a": 1}', 211, 64)
    assert (c.retries, c.stop_reason, c.request_id) == (1, "end_turn", "req_9")
    assert c.model_version == "claude-haiku-5-5"
    assert not (c.refused or c.truncated or c.error)
    assert seen[-1]["messages"] == [{"role": "user", "content": "hello"}]
    assert seen[-1]["output_config"] == {"effort": "low"}
    assert "temperature" not in seen[-1]


def test_anthropic_refusal_and_truncation_are_flagged(claude):
    make, _ = claude
    refused = make((200, _message("", "refusal"))).complete("x")
    assert refused.refused and refused.error == "refusal"
    cut = make((200, _message('{"a":', "max_tokens"))).complete("x")
    assert cut.truncated and cut.error is None


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_anthropic_setup_errors_stop_the_run(claude, heldout, status):
    """The first version scored these as the model failing, so a bad key looked like 0%."""
    make, _ = claude
    store = Store(":memory:")
    with pytest.raises(ConfigurationError):
        run_provider(make((status, ERROR)), heldout, store=store)
    assert store.db.execute("SELECT status FROM runs").fetchone()[0] == "aborted"


def test_anthropic_outage_is_an_item_level_failure(claude):
    make, _ = claude
    c = make((500, ERROR)).complete("x")
    assert (c.error, c.retries, c.completion_tokens) == ("HTTP 500", 4, 0)


def test_a_missing_key_is_a_setup_error(monkeypatch):
    pytest.importorskip("anthropic", reason="needs the real extra")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="not set"):
        make_provider("claude-haiku-5-5")


# --- OpenAI-compatible endpoints -------------------------------------------------------------


@pytest.fixture
def compatible(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "k")
    waits: list[float] = []

    def make(*replies: dict | int) -> OpenAICompatibleProvider:
        provider = OpenAICompatibleProvider(
            "m", Pricing(1.0, 2.0), api_key_env="TEST_KEY", sleep=waits.append
        )
        queue = list(replies)

        def post(payload: dict) -> tuple[dict, str | None]:
            reply = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(reply, int):
                headers = Message()
                headers["retry-after"] = "3"
                raise urllib.error.HTTPError("u", reply, "no", headers, BytesIO(b"detail"))
            return reply, "req_1"

        monkeypatch.setattr(provider, "_post", post)
        return provider

    return make, waits


def _chat(content: str | None, reason: str = "stop") -> dict:
    return {
        "model": "m-2026", "choices": [{"message": {"content": content}, "finish_reason": reason}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7},
    }


def test_compatible_provider_retries_then_records(compatible):
    make, waits = compatible
    c = make(429, _chat("{}")).complete("x")
    assert (c.text, c.retries, c.model_version) == ("{}", 1, "m-2026")
    assert waits == [3.0]
    assert c.request_ms is not None and c.request_ms <= c.latency_ms


def test_an_empty_account_is_a_setup_error_not_a_rate_limit(compatible, monkeypatch):
    """OpenAI sends both as HTTP 429. Found on the first real request."""
    make, waits = compatible
    provider = make(429)

    def post(payload: dict) -> tuple[dict, str | None]:
        body = BytesIO(b'{"error": {"type": "insufficient_quota"}}')
        raise urllib.error.HTTPError("u", 429, "no", Message(), body)

    monkeypatch.setattr(provider, "_post", post)
    with pytest.raises(ConfigurationError, match="insufficient_quota"):
        provider.complete("x")
    assert waits == []


def test_compatible_provider_flags_and_failures(compatible):
    make, _ = compatible
    assert make(_chat("{", "length")).complete("x").truncated
    filtered = make(_chat(None, "content_filter")).complete("x")
    assert filtered.refused and filtered.text == ""
    assert make(503).complete("x").error == "HTTP 503"
    with pytest.raises(ConfigurationError, match="401"):
        make(401).complete("x")


# --- Live ------------------------------------------------------------------------------------


@pytest.mark.live
@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="no OPENAI_API_KEY")
def test_one_live_call_on_a_dev_item():
    """Uses a dev item, so running the tests never touches the held-out set. Costs well under 1c."""
    item = load_tasks(split="dev")[1]
    c = make_provider("gpt-6-luna").complete(build_prompt(item))
    assert c.error is None
    assert c.prompt_tokens > 0 and c.completion_tokens > 0
    assert c.model_version and c.model_version.startswith("gpt-6-luna")
    assert score_item(item["id"], c.text, item["truth"]).parsed is not None
