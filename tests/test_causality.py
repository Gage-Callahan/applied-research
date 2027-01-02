"""Causal features do not move when the future does, and the detector can tell.

The second half matters more than the first. A detector that has never caught anything is
indistinguishable from one that cannot.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from leakage_audit.causality import corrupt_future, noncausal_columns
from leakage_audit.data import build_features, forward_log_return, generate_series
from leakage_audit.leaks import add_lookahead_feature

CUTS = [100, 1_000, 1_998]


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return generate_series(n=2_000, seed=5)


@pytest.mark.parametrize("cut", CUTS)
def test_causal_features_are_byte_identical_after_corruption(raw, cut):
    before, after = build_features(raw), build_features(corrupt_future(raw, cut))
    for col in before.columns:
        kept = before[col].to_numpy()[: cut + 1].tobytes()
        assert kept == after[col].to_numpy()[: cut + 1].tobytes(), col


@pytest.mark.parametrize("cut", CUTS)
def test_corruption_changes_every_future_value_and_no_past_one(raw, cut):
    """Otherwise the test above passes because nothing happened."""
    bad = corrupt_future(raw, cut)
    assert (bad.iloc[cut + 1 :] != raw.iloc[cut + 1 :]).all(axis=None)
    pd.testing.assert_frame_equal(bad.iloc[: cut + 1], raw.iloc[: cut + 1], check_exact=True)
    changed = build_features(bad).iloc[cut + 1 :] != build_features(raw).iloc[cut + 1 :]
    assert changed.drop(columns=["hour", "dow"]).any().all()


PLANTED = {
    "next_return": lambda df: df["ret"].shift(-1),
    "centred_mean": lambda df: df["ret"].rolling(5, center=True).mean(),
    "global_zscore": lambda df: (df["ret"] - df["ret"].mean()) / df["ret"].std(),
    "backfilled": lambda df: df["ret"].where(df.index.hour == 0).bfill(),
}


@pytest.mark.parametrize("name", PLANTED)
def test_each_planted_leak_is_caught_and_nothing_else_is(raw, name):
    def build(df: pd.DataFrame) -> pd.DataFrame:
        return build_features(df).assign(**{name: PLANTED[name](df)})

    assert noncausal_columns(build, raw, cut=1_000) == [name]


@pytest.mark.parametrize("strength", [0.15, 1e-6])
def test_the_experiments_own_leak_is_caught_at_any_strength(raw, strength):
    def build(df: pd.DataFrame) -> pd.DataFrame:
        fwd = forward_log_return(df).fillna(0.0)
        return add_lookahead_feature(build_features(df), fwd, strength=strength)

    assert noncausal_columns(build, raw, cut=1_000) == ["sentiment_score"]


def test_the_experiment_reports_the_leak(headline):
    flagged = headline.protocols["noncausal_features"]
    assert flagged.tolist() == ["none", "none", "none", "sentiment_score"]


def test_builders_that_drop_rows_are_rejected(raw):
    with pytest.raises(ValueError, match="one row per input row"):
        noncausal_columns(lambda df: build_features(df).dropna(), raw, cut=1_000)


@pytest.mark.parametrize("cut", [-1, 1_999, 5_000])
def test_cut_must_leave_both_sides(raw, cut):
    with pytest.raises(ValueError, match="cut"):
        corrupt_future(raw, cut)


def test_standardising_is_what_makes_the_injected_leak_leak(raw):
    fwd = forward_log_return(raw).dropna()
    X = build_features(raw).loc[fwd.index]

    def corr(standardise: bool) -> float:
        leaky = add_lookahead_feature(X, fwd, standardise=standardise)
        return float(np.corrcoef(leaky["sentiment_score"], fwd)[0, 1])

    assert corr(True) > 0.1
    assert abs(corr(False)) < 0.05
