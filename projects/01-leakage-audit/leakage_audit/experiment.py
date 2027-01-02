"""Score one model under several validation protocols, on data with no edge.

    uv run python -m leakage_audit.experiment

Same series, same model, same base features. Between the first three rows only the splitter
changes. The fourth uses the correct splitter and adds one contaminated column. The true
Sharpe is zero throughout, so whatever is reported is contamination plus sampling noise.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import BaseCrossValidator

from .causality import noncausal_columns
from .data import Sample, assemble, build_features, forward_log_return
from .leaks import add_lookahead_feature
from .stats import BLOCK_HORIZONS, annualised_sharpe, bootstrap_sharpe_ci
from .validation import LabelSpans, NaiveKFold, PurgedKFold, WalkForward, leakage_report

PROJECT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Result:
    protocol: str
    auc: float
    sharpe: float
    ci_low: float
    ci_high: float
    contaminated_train_pct: float
    noncausal_features: str


def out_of_fold_pnl(
    cv: BaseCrossValidator, X: pd.DataFrame, y: pd.Series, fwd: pd.Series
) -> tuple[np.ndarray, float]:
    """Fit on each training fold, go long or short on the test fold. Returns P&L and AUC."""
    pnl, aucs = [], []
    for train, test in cv.split(X):
        model = HistGradientBoostingClassifier(
            max_depth=3, max_iter=150, learning_rate=0.06, random_state=0
        )
        model.fit(X.iloc[train], y.iloc[train])
        p_up = model.predict_proba(X.iloc[test])[:, 1]
        pnl.append(pd.Series(np.where(p_up > 0.5, 1.0, -1.0), X.index[test]) * fwd.iloc[test])
        aucs.append(roc_auc_score(y.iloc[test], p_up))
    # Time order matters: the block bootstrap resamples neighbouring rows together, and a
    # shuffled splitter returns rows out of order.
    return pd.concat(pnl).sort_index().to_numpy(), float(np.mean(aucs))


def lookahead_noncausal(raw: pd.DataFrame, horizon: int) -> list[str]:
    """Run the causality check on the contaminated feature set."""

    def build(frame: pd.DataFrame) -> pd.DataFrame:
        fwd = forward_log_return(frame, horizon).fillna(0.0)
        return add_lookahead_feature(build_features(frame), fwd)

    return noncausal_columns(build, raw, cut=len(raw) // 2)


def run(
    sample: Sample, horizon: int, splits: int, embargo: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the protocol table and the table of three ways to get it wrong."""
    X, y, fwd = sample.X, sample.y, sample.fwd
    spans = LabelSpans.from_horizon(pd.DatetimeIndex(X.index), horizon)
    purged = PurgedKFold(splits, spans, embargo)
    X_leaky = add_lookahead_feature(X, fwd)
    block = BLOCK_HORIZONS * horizon

    causal = ", ".join(noncausal_columns(build_features, sample.raw, len(sample.raw) // 2))
    leaky = ", ".join(lookahead_noncausal(sample.raw, horizon))

    protocols: list[tuple[str, BaseCrossValidator, pd.DataFrame, str]] = [
        ("Shuffled k-fold", NaiveKFold(splits), X, causal),
        ("Walk-forward, no purge", WalkForward(splits), X, causal),
        ("Purged k-fold + embargo", purged, X, causal),
        ("Purged k-fold + embargo, one lookahead feature", purged, X_leaky, leaky),
    ]
    rows, pnls = [], {}
    for name, cv, features, flagged in protocols:
        pnl, auc = out_of_fold_pnl(cv, features, y, fwd)
        pnls[name] = pnl
        low, high = bootstrap_sharpe_ci(pnl, horizon, block)
        contaminated = leakage_report(cv, spans, X)["contamination_pct"].mean()
        rows.append(
            Result(name, auc, annualised_sharpe(pnl, horizon), low, high, contaminated,
                   flagged or "none")
        )

    shuffled, clean = pnls["Shuffled k-fold"], pnls["Purged k-fold + embargo"]
    unscaled, _ = out_of_fold_pnl(
        purged, add_lookahead_feature(X, fwd, standardise=False), y, fwd
    )
    iid = bootstrap_sharpe_ci(clean, horizon, block=1)
    right = rows[2]

    def corr(features: pd.DataFrame) -> float:
        return float(np.corrcoef(features["sentiment_score"], fwd)[0, 1])

    mistakes = pd.DataFrame(
        [
            ("shuffled Sharpe, annualised as if returns did not overlap",
             annualised_sharpe(shuffled, 1), rows[0].sharpe),
            ("purged CI width, iid bootstrap", iid[1] - iid[0], right.ci_high - right.ci_low),
            ("lookahead feature correlation, signal not standardised",
             corr(add_lookahead_feature(X, fwd, standardise=False)), corr(X_leaky)),
            ("lookahead Sharpe, signal not standardised",
             annualised_sharpe(unscaled, horizon), rows[3].sharpe),
        ],
        columns=["quantity", "wrong", "right"],
    )
    return pd.DataFrame([asdict(r) for r in rows]), mistakes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--embargo", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=PROJECT / "results")
    args = ap.parse_args()

    sample = assemble(n=args.n, horizon=args.horizon, seed=args.seed)
    results, mistakes = run(sample, args.horizon, args.splits, args.embargo)
    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "protocols.csv", index=False)
    mistakes.to_csv(args.out / "mistakes.csv", index=False)

    print(f"\n{len(sample.X):,} observations. True annualised Sharpe: 0 by construction.\n")
    print(results.to_string(index=False, float_format="%.2f"))
    print("\nThree ways to get it wrong:\n")
    print(mistakes.to_string(index=False, float_format="%.3f"))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
