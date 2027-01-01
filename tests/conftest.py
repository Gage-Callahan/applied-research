"""One full run of the headline experiment, shared by every test that reads its results."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest
from leakage_audit.data import Sample, assemble
from leakage_audit.experiment import run

HORIZON = 24


@dataclass(frozen=True)
class Headline:
    sample: Sample
    protocols: pd.DataFrame
    mistakes: pd.DataFrame


@pytest.fixture(scope="session")
def headline() -> Headline:
    """The exact configuration behind the README table."""
    sample = assemble(n=20_000, horizon=HORIZON, seed=7)
    protocols, mistakes = run(sample, horizon=HORIZON, splits=5, embargo=0.01)
    return Headline(sample, protocols.set_index("protocol"), mistakes.set_index("quantity"))
