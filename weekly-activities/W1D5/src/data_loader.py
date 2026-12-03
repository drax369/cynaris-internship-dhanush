"""W1D5 — Data Loader Module for Wine Recognition Dataset.

Loads the Wine Recognition dataset from scikit-learn, converts it to a Pandas DataFrame,
adds a human-readable target class label, exports the dataset to data/raw/wine.csv,
and provides metadata profiling for data integrity.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import pandas as pd
from sklearn.datasets import load_wine

WINE_FEATURE_NAMES: List[str] = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280/od315_of_diluted_wines",
    "proline",
]

TARGET_COLUMN: str = "target"
CLASS_LABEL_COLUMN: str = "target_name"

EXPECTED_WINE_COLUMNS: List[str] = WINE_FEATURE_NAMES + [TARGET_COLUMN, CLASS_LABEL_COLUMN]


def load_or_export_wine_dataset(
    csv_path: Optional[Path] = None,
    force_reload_sklearn: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load or generate the Wine dataset with complete metadata.

    Parameters
    ----------
    csv_path : Path, optional
        Path to save or read the raw CSV. Defaults to 'data/raw/wine.csv'.
    force_reload_sklearn : bool, default=False
        If True, re-fetches from sklearn and overwrites existing CSV.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        The loaded Wine DataFrame and its metadata profile.
    """
    if csv_path is None:
        module_dir = Path(__file__).resolve().parent
        csv_path = module_dir.parent / "data" / "raw" / "wine.csv"
    csv_path = Path(csv_path).resolve()

    if csv_path.is_file() and not force_reload_sklearn:
        df = pd.read_csv(csv_path)
    else:
        # Load directly from scikit-learn bundled benchmark
        wine_bunch = load_wine(as_frame=True)
        df = wine_bunch.frame.copy(deep=True)
        # Add readable target class label
        target_name_map = {idx: str(name) for idx, name in enumerate(wine_bunch.target_names)}
        df[CLASS_LABEL_COLUMN] = df[TARGET_COLUMN].map(target_name_map)

        # Export to data/raw/wine.csv
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)

    metadata = get_dataset_metadata(df, csv_path=csv_path)
    return df, metadata


def get_dataset_metadata(df: pd.DataFrame, csv_path: Optional[Path] = None) -> Dict[str, Any]:
    """Extract structural profiling and descriptive metadata from the Wine DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Wine DataFrame.
    csv_path : Path, optional
        Path where CSV is stored.

    Returns
    -------
    Dict[str, Any]
        Dictionary detailing dimensions, features, targets, dtypes, and null counts.
    """
    feature_cols = [c for c in df.columns if c not in [TARGET_COLUMN, CLASS_LABEL_COLUMN]]
    target_counts = df[TARGET_COLUMN].value_counts().sort_index().to_dict()
    target_percentages = (
        (df[TARGET_COLUMN].value_counts(normalize=True).sort_index() * 100).round(2).to_dict()
    )

    class_counts = {}
    if CLASS_LABEL_COLUMN in df.columns:
        class_counts = df[CLASS_LABEL_COLUMN].value_counts().to_dict()

    return {
        "dataset_name": "Wine Recognition Dataset (UCI / scikit-learn benchmark)",
        "source": "sklearn.datasets.load_wine(as_frame=True)",
        "csv_path": str(csv_path) if csv_path else "data/raw/wine.csv",
        "total_rows": int(len(df)),
        "total_columns": int(df.shape[1]),
        "feature_count": len(feature_cols),
        "feature_names": feature_cols,
        "target_column": TARGET_COLUMN,
        "class_label_column": CLASS_LABEL_COLUMN,
        "target_classes": [int(c) for c in target_counts.keys()],
        "target_distribution_counts": {f"class_{k}": int(v) for k, v in target_counts.items()},
        "target_distribution_percentages": {f"class_{k}": float(v) for k, v in target_percentages.items()},
        "class_name_counts": class_counts,
        "total_null_values": int(df.isnull().sum().sum()),
        "missing_value_profile": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "data_types": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }
