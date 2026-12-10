"""W2D1 — Reproducible Student Performance Dataset Generator & Loader.

Generates the synthetic student performance dataset using the exact internship
formula (seed=7, n=80), persists it to data/raw/student_performance.csv, and
provides metadata profiling while preserving the eight missing study_hrs values.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

RANDOM_SEED: int = 7
DATASET_ROWS: int = 80
EXPECTED_STUDY_HRS_MISSING: int = 8

RAW_COLUMNS: List[str] = [
    "age",
    "study_hrs",
    "assignments",
    "midterm",
    "final_score",
    "grade",
]

NUMERIC_PREDICTOR_COLUMNS: List[str] = [
    "age",
    "study_hrs",
    "assignments",
    "midterm",
]

TARGET_COLUMN: str = "final_score"
GRADE_LABEL_COLUMN: str = "grade"
VALID_GRADES: List[str] = ["F", "C", "B", "A"]


def get_default_raw_path() -> Path:
    """Resolve the default path to data/raw/student_performance.csv."""
    return Path(__file__).resolve().parent.parent / "data" / "raw" / "student_performance.csv"


def generate_student_dataset(seed: int = RANDOM_SEED, n: int = DATASET_ROWS) -> pd.DataFrame:
    """Generate the synthetic student performance dataset reproducibly.

    Follows the exact internship specification formula:
    - age ~ Uniform integer [19, 27]
    - study_hrs ~ Uniform float [1.0, 8.0] rounded to 1 decimal
    - assignments ~ Uniform integer [0, 9]
    - midterm ~ Uniform integer [30, 99]
    - final_score = (study_hrs * 8 + midterm * 0.5 + Normal(0, 5)).clip(0, 100).round(1)
    - 8 indices sampled via np.random.choice(n, 8) set study_hrs to NaN
    - grade binned from final_score on [0, 59, 74, 89, 100] -> ['F', 'C', 'B', 'A']

    Parameters
    ----------
    seed : int, default=7
        NumPy random seed for reproducibility.
    n : int, default=80
        Number of synthetic student records to generate.

    Returns
    -------
    pd.DataFrame
        Generated raw student dataset with preserved missing values.
    """
    # Legacy np.random.seed() is intentionally retained here (instead of default_rng)
    # to reproduce the exact task-sheet student dataset for seed=7 and n=80.
    np.random.seed(seed)

    df = pd.DataFrame(
        {
            "age": np.random.randint(19, 28, n),
            "study_hrs": np.random.uniform(1, 8, n).round(1),
            "assignments": np.random.randint(0, 10, n),
            "midterm": np.random.randint(30, 100, n),
            "final_score": None,
            "grade": None,
        }
    )

    df["final_score"] = (
        df["study_hrs"] * 8
        + df["midterm"] * 0.5
        + np.random.randn(n) * 5
    ).clip(0, 100).round(1)

    df.loc[np.random.choice(n, 8), "study_hrs"] = np.nan

    df["grade"] = pd.cut(
        df["final_score"],
        bins=[0, 59, 74, 89, 100],
        labels=VALID_GRADES,
        include_lowest=True,
    )

    return df


def load_or_generate_raw_dataset(
    csv_path: Optional[Path] = None,
    force_regenerate: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load the raw dataset from CSV or generate and persist it if missing.

    Parameters
    ----------
    csv_path : Path, optional
        Target CSV path. Defaults to 'data/raw/student_performance.csv'.
    force_regenerate : bool, default=False
        If True, regenerates the synthetic dataset and overwrites the CSV.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Deep-copied raw DataFrame and structural metadata profile dictionary.
    """
    target_path = Path(csv_path).resolve() if csv_path is not None else get_default_raw_path()

    if force_regenerate or not target_path.is_file():
        df = generate_student_dataset(seed=RANDOM_SEED, n=DATASET_ROWS)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target_path, index=False)
    else:
        df = pd.read_csv(target_path)

    # Normalize grade column as clean string labels while checking no NaN introduction
    if GRADE_LABEL_COLUMN in df.columns and isinstance(
        df[GRADE_LABEL_COLUMN].dtype, pd.CategoricalDtype
    ):
        df[GRADE_LABEL_COLUMN] = df[GRADE_LABEL_COLUMN].astype(str)

    profile = get_raw_dataset_profile(df, csv_path=target_path)
    return df.copy(deep=True), profile


def get_raw_dataset_profile(
    df: pd.DataFrame,
    csv_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build a structural profile and missing-value summary for the raw dataset."""
    total_rows = int(len(df))
    null_counts = {col: int(cnt) for col, cnt in df.isnull().sum().items()}
    null_pcts = {
        col: round((cnt / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
        for col, cnt in null_counts.items()
    }

    grade_counts: Dict[str, int] = {}
    if GRADE_LABEL_COLUMN in df.columns:
        raw_vc = df[GRADE_LABEL_COLUMN].astype(str).value_counts().to_dict()
        grade_counts = {str(k): int(v) for k, v in raw_vc.items()}

    return {
        "dataset_name": "Synthetic Student Performance Dataset (W2D1)",
        "generator_seed": RANDOM_SEED,
        "csv_path": str(csv_path) if csv_path else "data/raw/student_performance.csv",
        "total_rows": total_rows,
        "total_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "data_types": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_value_counts": null_counts,
        "missing_value_percentages": null_pcts,
        "total_missing_values": int(sum(null_counts.values())),
        "duplicate_rows": int(df.duplicated().sum()),
        "grade_distribution": grade_counts,
        "synthetic_limitations": (
            "Synthetic dataset generated with NumPy (seed=7, n=80) for controlled "
            "demonstration of encoding, scaling, imputation, and SelectKBest. "
            "Linear relationship final_score = 8*study_hrs + 0.5*midterm + N(0,5) "
            "is known by construction and does not reflect real institutional records."
        ),
    }
