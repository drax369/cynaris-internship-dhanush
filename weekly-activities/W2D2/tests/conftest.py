"""Shared fixtures for W2D2 unit and integration tests."""

from pathlib import Path
import sys
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Load a fresh deep copy of W2D2 raw sample_dataset.csv."""
    return pd.read_csv(PROJECT_ROOT / "data" / "raw" / "sample_dataset.csv")
