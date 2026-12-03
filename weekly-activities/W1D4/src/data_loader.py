"""W1D4 — Data Loader Module for Titanic Exploratory Data Analysis.

Handles loading and structural schema validation of the raw Titanic CSV dataset,
guaranteeing raw immutability and recording metadata profile information.
"""

from pathlib import Path
from typing import Dict, Any, Optional, Union
import pandas as pd

EXPECTED_TITANIC_COLUMNS = [
    "survived",
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked",
    "class",
    "who",
    "adult_male",
    "deck",
    "embark_town",
    "alive",
    "alone",
]

EXPECTED_ROW_COUNT = 891
EXPECTED_COL_COUNT = 15
DATASET_SOURCE_URL = (
    "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
)


def resolve_data_path(custom_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the path to the raw Titanic CSV file.

    Parameters
    ----------
    custom_path : str or Path, optional
        Custom path provided by caller.

    Returns
    -------
    Path
        Resolved absolute Path object to titanic.csv.
    """
    if custom_path is not None:
        path = Path(custom_path).resolve()
        if path.is_file():
            return path
        raise FileNotFoundError(f"Specified Titanic CSV file not found: {path}")

    # Check relative to this module's file location
    module_dir = Path(__file__).resolve().parent
    candidates = [
        module_dir.parent / "data" / "raw" / "titanic.csv",
        Path.cwd() / "data" / "raw" / "titanic.csv",
        Path.cwd() / "weekly-activities" / "W1D4" / "data" / "raw" / "titanic.csv",
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        "Could not automatically locate 'data/raw/titanic.csv'. "
        "Please specify the path explicitly or ensure the working directory is correct."
    )


def load_titanic_dataset(
    filepath: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Load and validate the raw Titanic passenger dataset.

    Parameters
    ----------
    filepath : str or Path, optional
        Path to the raw CSV file. If None, resolves default project path.

    Returns
    -------
    pd.DataFrame
        Validated, immutable deep-copied DataFrame.

    Raises
    ------
    FileNotFoundError
        If the file does not exist on disk.
    ValueError
        If the dataset fails structural schema, dimension, or column validation.
    """
    target_path = resolve_data_path(filepath)

    if target_path.stat().st_size == 0:
        raise ValueError(f"Titanic dataset file is empty (0 bytes): {target_path}")

    try:
        df = pd.read_csv(target_path)
    except Exception as e:
        raise ValueError(f"Failed to read CSV from {target_path}: {e}") from e

    # Structural schema validation
    if df.shape[0] != EXPECTED_ROW_COUNT:
        raise ValueError(
            f"Row count mismatch: expected {EXPECTED_ROW_COUNT}, got {df.shape[0]}"
        )

    if df.shape[1] != EXPECTED_COL_COUNT:
        raise ValueError(
            f"Column count mismatch: expected {EXPECTED_COL_COUNT}, got {df.shape[1]}"
        )

    missing_cols = [c for c in EXPECTED_TITANIC_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in Titanic dataset: {missing_cols}")

    # Return deep copy to preserve raw data immutability
    return df.copy(deep=True)


def get_raw_dataset_profile(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate a structural metadata profile of the raw Titanic dataset.

    Parameters
    ----------
    df : pd.DataFrame
        The loaded raw Titanic DataFrame.

    Returns
    -------
    dict
        Metadata profile containing shape, columns, missing value profile,
        data types, and duplicate row count.
    """
    total_rows = len(df)
    null_counts = df.isnull().sum().to_dict()
    null_percentages = {
        col: round((count / total_rows) * 100, 2)
        for col, count in null_counts.items()
    }

    numeric_cols = df.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    return {
        "source": DATASET_SOURCE_URL,
        "total_rows": total_rows,
        "total_columns": df.shape[1],
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "missing_value_counts": null_counts,
        "missing_value_percentages": null_percentages,
        "total_duplicate_rows": int(df.duplicated().sum()),
    }
