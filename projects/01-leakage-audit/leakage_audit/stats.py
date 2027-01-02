"""Sharpe ratio and its uncertainty when returns overlap."""

from __future__ import annotations

import numpy as np

PERIODS_PER_YEAR = 24 * 365

# Blocks this many label horizons long. One horizon covers the overlap between labels but
# cuts through the slower persistence in the position itself, and gives intervals that are
# too narrow. `calibration.py` measures the difference.
BLOCK_HORIZONS = 7


def annualised_sharpe(pnl: np.ndarray, horizon: int) -> float:
    """Annualised Sharpe of overlapping `horizon`-period returns.

    There are PERIODS_PER_YEAR / horizon non-overlapping holding periods in a year, so that
    is the annualisation factor. Passing horizon=1 treats every overlapping observation as
    an independent bet and inflates the result by sqrt(horizon).
    """
    sd = pnl.std(ddof=1) if len(pnl) > 1 else 0.0
    if sd == 0:
        return 0.0
    return float(pnl.mean() / sd * np.sqrt(PERIODS_PER_YEAR / horizon))


def bootstrap_sharpe_ci(
    pnl: np.ndarray, horizon: int, block: int, n_boot: int = 2_000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile interval from a circular block bootstrap.

    `block=1` is the ordinary iid bootstrap, which is wrong here: it ignores the serial
    dependence that overlapping labels create. Kept reachable so the error can be measured.
    """
    n = len(pnl)
    if n < 2 * block:
        raise ValueError(f"need at least {2 * block} observations for blocks of {block}")
    rng = np.random.default_rng(seed)
    n_blocks = n // block  # any remainder shorter than a block is dropped

    # Circular block sums from cumulative sums, so cost does not grow with block length.
    wrapped = np.concatenate([pnl, pnl[: block - 1]])
    first = np.concatenate([[0.0], np.cumsum(wrapped)])
    second = np.concatenate([[0.0], np.cumsum(wrapped**2)])
    block_sum = first[block:] - first[:-block]
    block_sq = second[block:] - second[:-block]

    sharpes = np.empty(n_boot)
    size = n_blocks * block
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        mean = block_sum[starts].sum() / size
        var = (block_sq[starts].sum() - size * mean**2) / (size - 1)
        sharpes[b] = mean / np.sqrt(var)
    low, high = np.percentile(sharpes * np.sqrt(PERIODS_PER_YEAR / horizon), [2.5, 97.5])
    return float(low), float(high)
