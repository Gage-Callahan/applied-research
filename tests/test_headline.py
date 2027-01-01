"""The README table reproduces, and says what the README claims it says."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from leakage_audit.data import assemble, generate_series
from leakage_audit.experiment import run
from leakage_audit.leaks import add_lookahead_feature

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "projects" / "01-leakage-audit" / "results"

SHUFFLED = "Shuffled k-fold"
PURGED = "Purged k-fold + embargo"
LEAKY = "Purged k-fold + embargo, one lookahead feature"


def test_the_process_has_zero_conditional_mean():
    """Each log return is past-determined volatility times a fresh zero-mean shock.

    The shocks are redrawn here from the seed, so this checks the generator against its
    definition and does not rely on a sample mean happening to be small.
    """
    raw = generate_series(n=5_000, seed=7)
    shocks = np.random.default_rng(7).standard_normal(5_000)
    np.testing.assert_allclose(raw["ret"], raw["vol"] * shocks, rtol=1e-12)
    log_steps = np.log(raw["price"]).diff().iloc[1:]
    np.testing.assert_allclose(log_steps, raw["ret"].iloc[1:], atol=1e-12)

    ret, vol = raw["ret"].to_numpy(), raw["vol"].to_numpy()
    from_the_past = np.sqrt(1e-6 + 0.08 * ret[:-1] ** 2 + 0.90 * vol[:-1] ** 2)
    np.testing.assert_allclose(vol[1:], from_the_past, rtol=1e-12)


def test_shuffled_kfold_reports_an_edge_that_does_not_exist(headline):
    row = headline.protocols.loc[SHUFFLED]
    assert row["sharpe"] > 3.0
    assert row["ci_low"] > 2.0
    assert row["contaminated_train_pct"] > 99.0


def test_purged_kfold_does_not(headline):
    row = headline.protocols.loc[PURGED]
    assert abs(row["sharpe"]) < 0.5
    assert row["ci_low"] < 0.0 < row["ci_high"]
    assert row["contaminated_train_pct"] == 0.0


def test_a_clean_splitter_does_not_stop_a_leaking_feature(headline):
    row = headline.protocols.loc[LEAKY]
    assert row["contaminated_train_pct"] == 0.0
    assert row["ci_low"] > 0.0


def test_the_lookahead_case_differs_by_exactly_one_column(headline):
    X = headline.sample.X
    leaky = add_lookahead_feature(X, headline.sample.fwd)
    assert list(leaky.columns) == [*X.columns, "sentiment_score"]
    pd.testing.assert_frame_equal(leaky[X.columns], X)


def test_committed_results_match_a_fresh_run(headline):
    """Tolerance allows for floating-point differences between CPUs, not for drift."""
    committed = pd.read_csv(RESULTS / "protocols.csv", keep_default_na=False)
    committed = committed.set_index("protocol")
    assert list(committed.index) == list(headline.protocols.index)
    numeric = ["auc", "sharpe", "ci_low", "ci_high", "contaminated_train_pct"]
    pd.testing.assert_frame_equal(
        committed[numeric], headline.protocols[numeric], check_exact=False, atol=0.005, rtol=0
    )
    assert (committed["noncausal_features"] == headline.protocols["noncausal_features"]).all()

    mistakes = pd.read_csv(RESULTS / "mistakes.csv").set_index("quantity")
    pd.testing.assert_frame_equal(
        mistakes, headline.mistakes, check_exact=False, atol=0.005, rtol=0.001
    )


def test_readme_table_matches_the_committed_results():
    committed = pd.read_csv(RESULTS / "protocols.csv").set_index("protocol")
    readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("−", "-")
    rows = re.findall(
        r"^\| ([^|]+?) \| (-?\d+\.\d\d) \| \[(-?\d+\.\d\d), (-?\d+\.\d\d)\] \| 0 \|$", readme, re.M
    )
    assert [name for name, *_ in rows] == [SHUFFLED, PURGED, LEAKY]
    for name, *values in rows:
        expected = committed.loc[name, ["sharpe", "ci_low", "ci_high"]]
        assert values == [f"{v:.2f}" for v in expected], name


def test_every_other_readme_figure_comes_from_a_result_file():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    mistakes = pd.read_csv(RESULTS / "mistakes.csv")
    for wrong, right in zip(mistakes["wrong"], mistakes["right"], strict=True):
        assert f"{wrong:.2f} instead of {right:.2f}" in readme or (
            f"{right:.2f} into {wrong:.2f}" in readme
        ) or f"{wrong:.2f} wide instead of {right:.2f}" in readme

    runs = pd.read_csv(RESULTS / "calibration.csv")
    assert f"Over {len(runs)} series" in readme
    assert f"Sharpe of {runs['sharpe'].mean():.2f} with" in readme
    assert f"standard error of {runs['sharpe'].sem():.2f}" in readme
    assert f"excluded zero {1 - runs['covers_zero_block_1'].mean():.0%} of the time" in readme
    assert f"cover zero in {runs['covers_zero_block_168'].mean():.0%} of" in readme


def test_runs_are_deterministic():
    sample = assemble(n=3_000, seed=3)
    first = run(sample, horizon=24, splits=3, embargo=0.01)
    second = run(assemble(n=3_000, seed=3), horizon=24, splits=3, embargo=0.01)
    for a, b in zip(first, second, strict=True):
        pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_forward_returns_are_never_filled(headline):
    """An earlier version scored the last `horizon` rows against a return of zero."""
    s = headline.sample
    log_price = np.log(s.raw["price"])
    last = s.X.index[-1]
    position = s.raw.index.get_loc(last)
    assert position == len(s.raw) - 1 - 24
    assert s.fwd.iloc[-1] == pytest.approx(log_price.iloc[position + 24] - log_price.iloc[position])
    assert (s.fwd != 0).all()
