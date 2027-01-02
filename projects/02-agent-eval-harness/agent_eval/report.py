"""Turn stored calls into results. Deterministic: no model is called here.

Scores are recomputed from the stored output text and the frozen answer key every time.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from .evalset import EvalSetChanged, digest, load_tasks
from .scoring import Failure, ItemScore, score_item
from .stats import bootstrap_ci, paired_difference
from .store import Store

SCORING_NOTE = (
    "Every accuracy and failure figure is computed by string comparison with the answer key. "
    "No model grades another model."
)


def rescore(store: Store, run_id: str, *, adjusted: bool = False) -> list[ItemScore]:
    """Score a stored run, after checking it belongs to the current evaluation set."""
    run = store.run(run_id)
    if run["eval_set_sha256"] != digest():
        raise EvalSetChanged(f"run {run_id} was made on a different evaluation set")
    truth = {i["id"]: i["truth"] for i in load_tasks(split=run["split"])}
    calls = store.calls(run_id)
    if {c["item_id"] for c in calls} != set(truth):
        raise ValueError(f"run {run_id} does not cover the split exactly once")
    return [
        score_item(
            c["item_id"], c["output"], truth[c["item_id"]], c["error"], adjusted=adjusted
        )
        for c in calls
    ]


def _rate(values: list[float]) -> dict[str, Any]:
    return {"mean": statistics.fmean(values), "ci95": list(bootstrap_ci(values))}


def summarise(store: Store, run_id: str, scores: list[ItemScore]) -> dict[str, Any]:
    run, calls = store.run(run_id), store.calls(run_id)
    latency = [c["latency_ms"] for c in calls]
    request = [c["request_ms"] for c in calls if c["request_ms"] is not None]
    adjusted = rescore(store, run_id, adjusted=True)
    outcomes = Counter(f for s in scores for f in s.fields.values())
    primary = Counter(s.primary_failure for s in scores)
    return {
        "run_id": run_id,
        "started_at": run["started_at"],
        "model": run["model"],
        "model_versions": sorted({c["model_version"] for c in calls if c["model_version"]}),
        "settings": json.loads(run["settings"]),
        "price_source": run["price_source"],
        "n_items": len(calls),
        "exact_match": _rate([float(s.exact_match) for s in scores]),
        "field_accuracy": _rate([s.field_accuracy for s in scores]),
        "exact_match_adjusted": _rate([float(s.exact_match) for s in adjusted]),
        "accuracy_by_field": {
            name: _rate([float(s.fields[name] is Failure.NONE) for s in scores])
            for name in scores[0].fields
        },
        "wrong_by_product": wrong_by_product(scores, run["split"]),
        "failures_by_field": {
            f.value: outcomes[f] for f in Failure if f is not Failure.NONE
        },
        "primary_failures_by_item": {
            f.value: primary[f] for f in Failure if f is not Failure.NONE
        },
        "refusals": sum(c["refused"] for c in calls),
        "truncations": sum(c["truncated"] for c in calls),
        "retries": sum(c["retries"] for c in calls),
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "cost_usd": sum(c["cost_usd"] for c in calls),
        "latency_ms": {
            "p50": float(np.percentile(latency, 50)), "p95": float(np.percentile(latency, 95))
        },
        "request_ms": {
            "p50": float(np.percentile(request, 50)), "p95": float(np.percentile(request, 95))
        } if request else None,
    }


def compare(
    a_name: str, a: list[ItemScore], b_name: str, b: list[ItemScore]
) -> dict[str, Any]:
    """Paired comparison of two models on the same items. Positive favours `b`."""
    if [s.item_id for s in a] != [s.item_id for s in b]:
        raise ValueError("the two runs cover different items")
    exact, exact_ci = paired_difference(
        [float(s.exact_match) for s in a], [float(s.exact_match) for s in b]
    )
    fields, fields_ci = paired_difference(
        [s.field_accuracy for s in a], [s.field_accuracy for s in b]
    )
    return {
        "baseline": a_name,
        "candidate": b_name,
        "exact_match_difference": {"mean": exact, "ci95": list(exact_ci)},
        "field_accuracy_difference": {"mean": fields, "ci95": list(fields_ci)},
        "only_baseline_correct": sum(
            x.exact_match and not y.exact_match for x, y in zip(a, b, strict=True)
        ),
        "only_candidate_correct": sum(
            y.exact_match and not x.exact_match for x, y in zip(a, b, strict=True)
        ),
    }


def _pct(rate: dict[str, Any], n: int) -> str:
    text = f"{rate['mean']:.1%} [{rate['ci95'][0]:.1%}, {rate['ci95'][1]:.1%}]"
    # Resampling identical values gives a zero-width interval, which is not certainty.
    # With no failures seen in n items, the 95% upper bound on the failure rate is about 3/n.
    if rate["mean"] == 1.0:
        text = f"100.0% (0 failures; true rate could be as low as {1 - 3 / n:.1%})"
    elif rate["mean"] == 0.0:
        text = f"0.0% (true rate could be as high as {3 / n:.1%})"
    return text


def wrong_by_product(scores: list[ItemScore], split: str) -> dict[str, dict[str, int]]:
    """Items and strict failures for each true product type, most common failure first."""
    product = {i["id"]: i["truth"]["product_type"] for i in load_tasks(split=split)}
    items = Counter(product[s.item_id] for s in scores)
    wrong = Counter(product[s.item_id] for s in scores if not s.exact_match)
    order = sorted(items, key=lambda p: (-wrong[p] / items[p], p))
    return {p: {"items": items[p], "wrong": wrong[p]} for p in order}


def to_markdown(results: dict[str, Any]) -> str:
    models = results["models"]
    names = [m["model"] for m in models]

    def row(label: str, cells: list[str]) -> str:
        return f"| {label} | " + " | ".join(cells) + " |"

    def table(first: str, rows: list[str]) -> list[str]:
        return [row(first, names), "|---" * (len(names) + 1) + "|", *rows, ""]

    lines = [
        f"{results['n_items']} items, `{results['split']}` split. Evaluation set SHA-256 "
        f"`{results['eval_set_sha256']}`.",
        "", SCORING_NOTE, "",
        *table("", [
            row("Model version reported by API", [", ".join(m["model_versions"]) for m in models]),
            row("All fields correct, strict", [
                _pct(m["exact_match"], m["n_items"]) for m in models
            ]),
            row("All fields correct, adjusted", [
                _pct(m["exact_match_adjusted"], m["n_items"]) for m in models
            ]),
            row("Field accuracy, strict", [
                _pct(m["field_accuracy"], m["n_items"]) for m in models
            ]),
            row("Cost", [f"${m['cost_usd']:.4f}" for m in models]),
            row("Request time p50 / p95", [
                f"{m['request_ms']['p50']:,.0f} / {m['request_ms']['p95']:,.0f} ms"
                if m["request_ms"] else "not separated" for m in models
            ]),
            row("With retries and waits p50 / p95", [
                f"{m['latency_ms']['p50']:,.0f} / {m['latency_ms']['p95']:,.0f} ms" for m in models
            ]),
            row("Tokens in / out", [
                f"{m['prompt_tokens']:,} / {m['completion_tokens']:,}" for m in models
            ]),
            row("Refusals / truncations / retries", [
                f"{m['refusals']} / {m['truncations']} / {m['retries']}" for m in models
            ]),
        ]),
        "Adjusted also accepts the same number written differently (227.5 for 227.50) and a "
        "full stop at the end. Everything below is strict.", "",
        "**Accuracy by field**", "",
        *table("Field", [
            row(f"`{f}`", [_pct(m["accuracy_by_field"][f], m["n_items"]) for m in models])
            for f in models[0]["accuracy_by_field"]
        ]),
        "**Items with any error, by product**", "",
        *table("Product", [
            row(p, [
                f"{m['wrong_by_product'][p]['wrong']} of {m['wrong_by_product'][p]['items']}"
                for m in models
            ])
            for p in models[0]["wrong_by_product"]
        ]),
        "**Failures, counted per field**", "",
        *table("Category", [
            row(f"`{c}`", [str(m["failures_by_field"][c]) for m in models])
            for c in models[0]["failures_by_field"]
        ]),
    ]
    for c, scoring in [
        *((c, "strict") for c in results["comparisons"]),
        *((c, "adjusted") for c in results["comparisons_adjusted"]),
    ]:
        d = c["exact_match_difference"]
        low, high = d["ci95"]
        verdict = (
            "The interval includes zero, so this set does not separate them."
            if low <= 0 <= high else "The interval excludes zero."
        )
        lines += [
            f"**{c['candidate']} minus {c['baseline']}**, all fields correct, {scoring}: "
            f"{100 * d['mean']:+.1f} points, 95% CI [{100 * low:+.1f}, {100 * high:+.1f}] "
            f"(paired bootstrap). {verdict} Only {c['baseline']} was right on "
            f"{c['only_baseline_correct']} items; only {c['candidate']} on "
            f"{c['only_candidate_correct']}.", "",
        ]
    lines.append(f"Total cost: ${results['total_cost_usd']:.4f}, at {models[0]['price_source']}.")
    return "\n".join(lines) + "\n"


def build(store: Store, run_ids: list[str]) -> dict[str, Any]:
    scored = {r: rescore(store, r) for r in run_ids}
    runs = {r: store.run(r) for r in run_ids}
    if len({r["split"] for r in runs.values()}) != 1:
        raise ValueError("runs cover different splits")
    if len({r["prompt_sha256"] for r in runs.values()}) != 1:
        raise ValueError("runs used different prompts")
    models = [summarise(store, r, s) for r, s in scored.items()]
    return {
        "eval_set_sha256": digest(),
        "split": runs[run_ids[0]]["split"],
        "n_items": models[0]["n_items"],
        "scoring": {"deterministic": True, "llm_judge": None, "note": SCORING_NOTE},
        "models": models,
        "comparisons": [
            compare(runs[a]["model"], scored[a], runs[b]["model"], scored[b])
            for a, b in combinations(run_ids, 2)
        ],
        "comparisons_adjusted": [
            compare(
                runs[a]["model"], rescore(store, a, adjusted=True),
                runs[b]["model"], rescore(store, b, adjusted=True),
            )
            for a, b in combinations(run_ids, 2)
        ],
        "total_cost_usd": sum(m["cost_usd"] for m in models),
    }


def write_report(store: Store, run_ids: list[str], out: Path) -> str:
    results = build(store, run_ids)
    markdown = to_markdown(results)
    # Development results are kept apart so they cannot overwrite the published ones.
    stem = "results" if results["split"] == "heldout" else f"results_{results['split']}"
    (out / f"{stem}.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out / f"{stem}.md").write_text(markdown, encoding="utf-8")
    return markdown
