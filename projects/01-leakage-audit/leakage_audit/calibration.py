"""Repeat the correct protocol on many independent series.

    uv run python -m leakage_audit.calibration

One series gives one draw. If the protocol is right, the average Sharpe over many series is
zero, and a 95% interval covers zero 95% of the time. This measures both, for three
bootstrap block lengths.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from .data import assemble
from .experiment import PROJECT, out_of_fold_pnl
from .stats import BLOCK_HORIZONS, annualised_sharpe, bootstrap_sharpe_ci
from .validation import LabelSpans, PurgedKFold


def one_series(seed: int, n: int, horizon: int) -> dict[str, float]:
    with threadpool_limits(1):
        s = assemble(n=n, horizon=horizon, seed=seed)
        spans = LabelSpans.from_horizon(pd.DatetimeIndex(s.X.index), horizon)
        pnl, _ = out_of_fold_pnl(PurgedKFold(5, spans, 0.01), s.X, s.y, s.fwd)
    row = {"seed": seed, "sharpe": annualised_sharpe(pnl, horizon)}
    for block in (1, horizon, BLOCK_HORIZONS * horizon):
        low, high = bootstrap_sharpe_ci(pnl, horizon, block, n_boot=1_000)
        row[f"covers_zero_block_{block}"] = float(low <= 0.0 <= high)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--series", type=int, default=200)
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--out", type=Path, default=PROJECT / "results" / "calibration.csv")
    args = ap.parse_args()

    seeds = range(1_000, 1_000 + args.series)
    df = pd.DataFrame(
        Parallel(n_jobs=args.jobs)(delayed(one_series)(s, args.n, args.horizon) for s in seeds)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, float_format="%.6f")

    se = df["sharpe"].std(ddof=1) / np.sqrt(len(df))
    print(f"\nPurged k-fold + embargo on {len(df)} independent zero-edge series")
    print(f"mean Sharpe {df['sharpe'].mean():+.3f} (standard error {se:.3f})")
    for col in df.columns[2:]:
        print(f"95% interval covers zero, block {col.rsplit('_', 1)[1]:>4}: {df[col].mean():.1%}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
