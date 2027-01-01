"""Run providers over the evaluation set, and the mock-provider command that CI uses.

    uv run python -m agent_eval.harness

Design commitments:

* **The eval set is frozen and hashed.** Every record carries the SHA-256 of the task file,
  and the run stops if the file is not the committed one.
* **A development split is separated from a held-out split.** Prompts are tuned against `dev`
  only. Reusing evaluation items for prompt iteration is the same leak as project 01.
* **The answer key never reaches a real model.** Only a provider that declares
  `reads_answer_key` is sent it.
* **Confidence intervals on everything**, and failures are categorised. See `scoring.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .evalset import PROJECT, TASKS, assert_splits_disjoint, digest, load_tasks, verify
from .providers import Provider, mock_providers
from .scoring import ItemScore, failure_breakdown, score_item
from .stats import bootstrap_ci
from .store import Store

PROMPT = """Extract the following fields from this product listing as a JSON object:
{fields}

Return only the JSON object. Use null for any field not present in the listing.

Listing:
\"\"\"
{listing}
\"\"\""""

ANSWER_KEY = "\n<!--truth:{truth}-->"


class BudgetExceeded(RuntimeError):
    """Spending passed the limit set for the run."""


@dataclass
class ProviderReport:
    provider: str
    n_items: int
    exact_match: float
    exact_match_ci: tuple[float, float]
    field_accuracy: float
    field_accuracy_ci: tuple[float, float]
    latency_p50_ms: float
    latency_p95_ms: float
    cost_per_1k_items_usd: float
    failure_breakdown: dict[str, float]


def build_prompt(item: dict, *, answer_key: bool = False) -> str:
    """The prompt for one item. `answer_key` appends the ground truth, for mocks only."""
    prompt = PROMPT.format(
        fields="\n".join(f"- {f}" for f in item["fields"]), listing=item["listing"]
    )
    return prompt + ANSWER_KEY.format(truth=json.dumps(item["truth"])) if answer_key else prompt


def run_provider(
    provider: Provider,
    items: list[dict],
    *,
    store: Store | None = None,
    split: str = "unspecified",
    eval_set: str = "unspecified",
    max_cost_usd: float = float("inf"),
) -> tuple[ProviderReport, list[ItemScore], str | None]:
    """Call the provider once per item. Returns the report, the scores and the stored run id."""
    run_id = None
    if store is not None:
        prompt_hash = hashlib.sha256(PROMPT.encode()).hexdigest()
        run_id = store.start_run(
            provider, split=split, n_items=len(items), eval_set=eval_set, prompt=prompt_hash
        )
    scores: list[ItemScore] = []
    latencies: list[float] = []
    total_cost = 0.0
    try:
        for item in items:
            prompt = build_prompt(item, answer_key=provider.reads_answer_key)
            c = provider.complete(prompt)
            cost = provider.pricing.cost(c.prompt_tokens, c.completion_tokens)
            if store is not None and run_id is not None:
                store.add_call(run_id, item["id"], c, cost)
            latencies.append(c.latency_ms)
            total_cost += cost
            scores.append(score_item(item["id"], c.text, item["truth"], c.error))
            if total_cost > max_cost_usd:
                raise BudgetExceeded(f"{provider.name}: spent ${total_cost:.4f}")
    except BaseException:
        if store is not None and run_id is not None:
            store.finish_run(run_id, "aborted")
        raise
    if store is not None and run_id is not None:
        store.finish_run(run_id, "complete")

    exact = [float(s.exact_match) for s in scores]
    fields = [s.field_accuracy for s in scores]
    report = ProviderReport(
        provider=provider.name,
        n_items=len(items),
        exact_match=statistics.fmean(exact),
        exact_match_ci=bootstrap_ci(exact),
        field_accuracy=statistics.fmean(fields),
        field_accuracy_ci=bootstrap_ci(fields),
        latency_p50_ms=float(np.percentile(latencies, 50)),
        latency_p95_ms=float(np.percentile(latencies, 95)),
        cost_per_1k_items_usd=1000.0 * total_cost / max(len(items), 1),
        failure_breakdown=failure_breakdown(scores),
    )
    return report, scores, run_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", type=Path, default=TASKS)
    ap.add_argument("--split", default="heldout", choices=["dev", "heldout", "all"])
    ap.add_argument("--out", type=Path, default=PROJECT / "results" / "run.json")
    args = ap.parse_args()

    set_digest = verify(args.tasks) if args.tasks == TASKS else digest(args.tasks)
    assert_splits_disjoint(load_tasks(args.tasks))
    items = load_tasks(args.tasks, args.split)
    reports = [run_provider(p, items)[0] for p in mock_providers()]

    record = {
        "task_file": args.tasks.name,
        "task_file_sha256_16": set_digest[:16],
        "split": args.split,
        "n_items": len(items),
        "reports": [asdict(r) for r in reports],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2))

    header = f"{'provider':<16}{'exact':>8}{'95% CI':>16}{'field':>8}{'p50 ms':>9}{'p95 ms':>9}"
    print(f"\n{args.split} split · {len(items)} items · set digest {set_digest[:16]}\n")
    print(header)
    print("-" * len(header))
    for r in reports:
        ci = f"[{r.exact_match_ci[0]:.2f}, {r.exact_match_ci[1]:.2f}]"
        print(
            f"{r.provider:<16}{r.exact_match:>8.3f}{ci:>16}"
            f"{r.field_accuracy:>8.3f}{r.latency_p50_ms:>9.0f}{r.latency_p95_ms:>9.0f}"
        )

    print("\nprimary failure mode, share of items")
    for r in reports:
        modes = ", ".join(f"{k} {v:.0%}" for k, v in list(r.failure_breakdown.items())[:4])
        print(f"  {r.provider:<16}{modes}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
