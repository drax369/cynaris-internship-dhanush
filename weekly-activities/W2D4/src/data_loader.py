"""W2D4 — Data loader reading the W2D3 engineered student dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import pandas as pd

TARGET_COLUMN = "final_score"
LEAKAGE_EXCLUDED_COLUMNS = {"final_score", "grade"}

NUMERIC_SCALING_FEATURES = [
    "age",
    "study_hrs",
    "assignments",
    "midterm",
    "study_hrs_per_assignment",
    "workload_efficiency_index",
    "prep_intensity_score",
    "midterm_per_study_hr",
]
BINARY_FEATURES = ["has_zero_assignments", "is_collaborative_study"]
CATEGORICAL_FEATURES = ["study_mode"]
ALL_PREDICTOR_FEATURES = NUMERIC_SCALING_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def load_engineered_dataset(
    base_dir: Optional[Path] = None,
    source_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Load W2D3 engineered dataset and cache a local raw snapshot under W2D4/data/raw/."""
    root = Path(base_dir).resolve() if base_dir is not None else Path(__file__).resolve().parent.parent
    local_raw = root / "data" / "raw" / "engineered_dataset.csv"

    if source_path is not None:
        src = Path(source_path).resolve()
    else:
        w2d3_candidate = root.parent / "W2D3" / "data" / "engineered_dataset.csv"
        src = w2d3_candidate if w2d3_candidate.is_file() else local_raw

    if not src.is_file():
        raise FileNotFoundError(f"W2D3 engineered dataset not found at {src}")

    df = pd.read_csv(src)
    required = ALL_PREDICTOR_FEATURES + [TARGET_COLUMN, "grade"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected W2D3 columns: {missing}")
    if int(df.isna().sum().sum()) != 0:
        raise ValueError("Input engineered dataset unexpectedly contains missing values.")

    if not local_raw.is_file() and src != local_raw:
        local_raw.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(local_raw, index=False)

    return df.copy(deep=True)
