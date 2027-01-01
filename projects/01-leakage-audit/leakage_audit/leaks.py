"""A feature leak of known size.

This stands in for the accidental `shift(-1)`, the join against a table that was itself
built with hindsight, or the "as-of" column that was later restated. It is rarely
introduced deliberately; it arrives through a merge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_lookahead_feature(
    X: pd.DataFrame,
    fwd: pd.Series,
    strength: float = 0.15,
    *,
    standardise: bool = True,
    seed: int = 0,
) -> pd.DataFrame:
    """Return X plus one column, `sentiment_score`, contaminated with the forward return.

    `strength` is the target correlation between the column and the forward return, so the
    resulting edge traces back to a known quantity.

    `standardise=False` reproduces a bug from the first draft of this project. The forward
    return has a scale of a few percent and the noise has a scale of one, so mixing them
    raw leaves a correlation near zero: the injector runs, and nothing leaks.
    """
    future = fwd.reindex(X.index)
    if future.isna().any():
        raise ValueError("forward return is missing for some rows; the leak would be diluted")
    signal = (future - future.mean()) / future.std() if standardise else future
    noise = np.random.default_rng(seed).standard_normal(len(X))

    out = X.copy()
    out["sentiment_score"] = strength * signal + np.sqrt(1.0 - strength**2) * noise
    return out
