"""W2D3 — Data loader reading the W2D2 cleaned student dataset safely."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import pandas as pd

EXPECTED_CLEANED_COLUMNS = [
    "age",
    "study_hrs",
    "assignments",
    "midterm",
    "final_score",
    "grade",
    "study_mode",
]


def load_cleaned_student_dataset(
    base_dir: Optional[Path] = None,
    source_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Load the W2D2 cleaned dataset and snapshot a local copy in data/raw/."""
    root = Path(base_dir).resolve() if base_dir is not None else Path(__file__).resolve().parent.parent
    local_raw = root / "data" / "raw" / "cleaned_dataset.csv"

    if source_path is not None:
        src = Path(source_path).resolve()
    else:
        w2d2_candidate = root.parent / "W2D2" / "data" / "cleaned_dataset.csv"
        src = w2d2_candidate if w2d2_candidate.is_file() else local_raw

    if not src.is_file():
        raise FileNotFoundError(f"W2D2 cleaned dataset not found at {src}")

    df = pd.read_csv(src)
    missing_cols = [c for c in EXPECTED_CLEANED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected W2D2 columns: {missing_cols}")
    if int(df.isna().sum().sum()) != 0:
        raise ValueError("Input cleaned dataset unexpectedly contains missing values.")

    if not local_raw.is_file() and src != local_raw:
        local_raw.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(local_raw, index=False)

    return df.copy(deep=True)
