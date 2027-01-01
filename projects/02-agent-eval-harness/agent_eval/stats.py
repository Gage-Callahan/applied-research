"""Bootstrap intervals over items."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 5_000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile interval on a mean. NaN below two values."""
    if len(values) < 2:
        return (float("nan"), float("nan"))
    arr = np.asarray(values, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(arr), size=(n_boot, len(arr)))
    low, high = np.percentile(arr[draws].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def paired_difference(
    a: Sequence[float], b: Sequence[float]
) -> tuple[float, tuple[float, float]]:
    """Mean of b - a over the same items, with its interval.

    Both models answered the same items, so the items are resampled once and the pairs kept
    together. Comparing two separate intervals instead would count item difficulty as noise.
    """
    if len(a) != len(b):
        raise ValueError("paired comparison needs the same items for both models")
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    return float(diff.mean()), bootstrap_ci(diff.tolist())
