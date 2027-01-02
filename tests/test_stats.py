"""The two statistical corrections, each checked against the mistake it replaces."""

from __future__ import annotations

import numpy as np
import pytest
from leakage_audit.stats import annualised_sharpe, bootstrap_sharpe_ci

HORIZON = 24


@pytest.fixture(scope="module")
def overlapping_pnl() -> np.ndarray:
    steps = np.random.default_rng(1).standard_normal(6_000)
    return np.convolve(steps, np.ones(HORIZON), mode="valid")


def test_ignoring_overlap_inflates_sharpe_by_sqrt_horizon(overlapping_pnl):
    wrong, right = (annualised_sharpe(overlapping_pnl, h) for h in (1, HORIZON))
    assert wrong / right == pytest.approx(np.sqrt(HORIZON))


def test_iid_bootstrap_is_several_times_too_narrow_on_overlapping_returns(overlapping_pnl):
    iid = bootstrap_sharpe_ci(overlapping_pnl, HORIZON, block=1)
    block = bootstrap_sharpe_ci(overlapping_pnl, HORIZON, block=7 * HORIZON)
    assert (block[1] - block[0]) > 3.0 * (iid[1] - iid[0])


def test_bootstrap_matches_theory_when_returns_are_independent():
    """With no dependence, the standard error of a per-period Sharpe is 1/sqrt(n)."""
    n = 5_000
    pnl = np.random.default_rng(2).standard_normal(n)
    low, high = bootstrap_sharpe_ci(pnl, horizon=1, block=1, n_boot=20_000)
    expected = 2 * 1.96 * np.sqrt(24 * 365 / n)
    assert high - low == pytest.approx(expected, rel=0.05)


def test_bootstrap_matches_a_direct_implementation():
    """The fast version sums precomputed blocks. This one builds every resample in full."""
    pnl = np.random.default_rng(3).standard_normal(1_000)
    rng = np.random.default_rng(0)
    sharpes = []
    for _ in range(300):
        starts = rng.integers(0, 1_000, size=100)
        resample = pnl[(starts[:, None] + np.arange(10)).ravel() % 1_000]
        sharpes.append(annualised_sharpe(resample, HORIZON))
    expected = np.percentile(sharpes, [2.5, 97.5])
    got = bootstrap_sharpe_ci(pnl, HORIZON, block=10, n_boot=300)
    np.testing.assert_allclose(got, expected, rtol=1e-9)


def test_bootstrap_is_seeded(overlapping_pnl):
    a, b = (bootstrap_sharpe_ci(overlapping_pnl, HORIZON, 24, n_boot=200) for _ in range(2))
    assert a == b


def test_degenerate_inputs():
    assert annualised_sharpe(np.zeros(10), HORIZON) == 0.0
    assert annualised_sharpe(np.array([1.0]), HORIZON) == 0.0
    with pytest.raises(ValueError, match="observations"):
        bootstrap_sharpe_ci(np.ones(30), HORIZON, block=24)
