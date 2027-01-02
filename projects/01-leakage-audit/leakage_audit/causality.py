"""Detect features that use information from the future.

A splitter can only see rows and label windows. It cannot see that a column was built with
hindsight. This check can: rebuild the features after corrupting everything later than a
cutoff, and compare. A causal feature at or before the cutoff cannot move by a single bit.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def corrupt_future(raw: pd.DataFrame, cut: int, seed: int = 0) -> pd.DataFrame:
    """Copy `raw` with every value after row `cut` replaced by unrelated numbers."""
    if not 0 <= cut < len(raw) - 1:
        raise ValueError("cut must leave at least one row before and after it")
    rng = np.random.default_rng(seed)
    out = raw.copy()
    n_future = len(raw) - cut - 1
    for col in out.columns:
        values = out[col].to_numpy(copy=True)
        values[cut + 1 :] = values[cut + 1 :] * rng.uniform(2.0, 5.0, n_future) + 1.0
        out[col] = values
    return out


def noncausal_columns(
    build: Callable[[pd.DataFrame], pd.DataFrame], raw: pd.DataFrame, cut: int
) -> list[str]:
    """Columns whose value at or before row `cut` changes when later rows are corrupted.

    Comparison is on raw bytes, not within a tolerance, so a leak of any size is reported.
    `build` must return one row per row of `raw`.
    """
    before = build(raw)
    after = build(corrupt_future(raw, cut))
    if len(before) != len(raw) or len(after) != len(raw):
        raise ValueError("build must return one row per input row")
    return [
        str(col)
        for col in before.columns
        if before[col].to_numpy()[: cut + 1].tobytes()
        != after[col].to_numpy()[: cut + 1].tobytes()
    ]
