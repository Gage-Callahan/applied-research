"""Evaluate real models on the frozen held-out set. This spends money.

    ANTHROPIC_API_KEY=... uv run --extra real python -m agent_eval.evaluate

Every call is written to results/runs.sqlite as it returns. The report is then built from that
file; `--report-only` rebuilds it without calling anything.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .evalset import PROJECT, TASKS, assert_splits_disjoint, load_tasks, verify
from .harness import run_provider
from .providers import AnthropicProvider, Pricing, Provider
from .report import write_report
from .store import Store

PRICE_SOURCE = "Anthropic list price, checked 2026-12-10"
PRICES = {
    "claude-haiku-5-5": Pricing(0.10, 0.50, PRICE_SOURCE),
    "claude-sonnet-5-6": Pricing(2.00, 10.00, PRICE_SOURCE),
    "claude-opus-5-6": Pricing(4.00, 20.00, PRICE_SOURCE),
}


def make_provider(model: str) -> Provider:
    """To add another API, return an `OpenAICompatibleProvider` with its current prices."""
    return AnthropicProvider(model, pricing=PRICES[model])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--models", nargs="+", choices=sorted(PRICES),
        default=["claude-haiku-5-5", "claude-sonnet-5-6"],
    )
    ap.add_argument("--split", default="heldout", choices=["dev", "heldout"])
    ap.add_argument("--max-cost-usd", type=float, default=2.0, help="per model; stops the run")
    ap.add_argument("--db", type=Path, default=PROJECT / "results" / "runs.sqlite")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    eval_set = verify(TASKS)
    assert_splits_disjoint(load_tasks())
    # Build every provider first, so a missing key stops the run before anything is written.
    providers = [] if args.report_only else [make_provider(m) for m in args.models]
    store = Store(args.db)
    if providers:
        items = load_tasks(split=args.split)
        for provider in providers:
            print(f"{provider.name}: {len(items)} calls", flush=True)
            run_provider(
                provider, items, store=store, split=args.split, eval_set=eval_set,
                max_cost_usd=args.max_cost_usd,
            )
    runs = store.latest_complete(args.split)
    if not runs:
        raise SystemExit(f"no complete runs on the {args.split} split in {args.db}")
    print(write_report(store, runs, args.db.parent))
    store.close()


if __name__ == "__main__":
    main()
