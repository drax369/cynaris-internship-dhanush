"""Missing-value analysis and cleaning utilities for W2D2."""

from __future__ import annotations

from typing import Any, Dict, Tuple
import pandas as pd


def clean_missing_data(
    df: pd.DataFrame,
    drop_threshold: float = 0.40,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean missing values using threshold-based column dropping and deterministic imputation.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to clean (preserved unmodified).
    drop_threshold : float, default=0.40
        Drop columns strictly exceeding this missingness ratio (`missing_ratio > drop_threshold`).

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        Cleaned DataFrame with zero remaining nulls and a structured audit report.
    """
    if isinstance(drop_threshold, bool) or not isinstance(drop_threshold, (int, float)):
        raise ValueError("drop_threshold must be a numeric value between 0 and 1.")
    if not 0.0 <= float(drop_threshold) <= 1.0:
        raise ValueError("drop_threshold must be between 0 and 1.")

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if df.empty or len(df.columns) == 0:
        raise ValueError("Input DataFrame must not be empty.")

    cleaned = df.copy(deep=True)
    missing_before = cleaned.isna().sum().to_dict()
    missing_ratio = cleaned.isna().mean()

    # Drop only columns where missingness is STRICTLY greater than drop_threshold
    dropped_columns = missing_ratio[missing_ratio > float(drop_threshold)].index.tolist()
    cleaned = cleaned.drop(columns=dropped_columns)

    numeric_columns = cleaned.select_dtypes(include="number").columns
    categorical_columns = cleaned.select_dtypes(
        include=["object", "category", "string"]
    ).columns

    numeric_fill_values: Dict[str, float] = {}
    categorical_fill_values: Dict[str, str] = {}

    for column in numeric_columns:
        if cleaned[column].isna().any():
            median = cleaned[column].median()
            if pd.isna(median):
                raise ValueError(
                    f"Cannot calculate a median for entirely missing numeric column '{column}'."
                )
            cleaned[column] = cleaned[column].fillna(median)
            numeric_fill_values[column] = float(median)

    for column in categorical_columns:
        if cleaned[column].isna().any():
            mode = cleaned[column].mode(dropna=True)
            fill_value = str(mode.iloc[0]) if not mode.empty else "Unknown"
            cleaned[column] = cleaned[column].fillna(fill_value)
            categorical_fill_values[column] = fill_value

    # Handle nullable boolean columns safely if encountered
    bool_columns = cleaned.select_dtypes(include=["boolean"]).columns
    for column in bool_columns:
        if cleaned[column].isna().any():
            mode = cleaned[column].mode(dropna=True)
            fill_bool = bool(mode.iloc[0]) if not mode.empty else False
            cleaned[column] = cleaned[column].fillna(fill_bool)
            categorical_fill_values[column] = str(fill_bool)

    remaining_missing = int(cleaned.isna().sum().sum())
    if remaining_missing != 0:
        raise RuntimeError(
            f"Cleaning incomplete: {remaining_missing} missing values remain."
        )

    missing_after = cleaned.isna().sum().to_dict()

    report: Dict[str, Any] = {
        "rows_before": int(len(df)),
        "columns_before": int(len(df.columns)),
        "rows_after": int(len(cleaned)),
        "columns_after": int(len(cleaned.columns)),
        "missing_before": {str(key): int(value) for key, value in missing_before.items()},
        "missing_ratio_before": {
            str(key): round(float(val), 4) for key, val in missing_ratio.items()
        },
        "missing_after": {str(key): int(value) for key, value in missing_after.items()},
        "dropped_columns": [str(c) for c in dropped_columns],
        "numeric_fill_values": numeric_fill_values,
        "categorical_fill_values": categorical_fill_values,
        "remaining_missing_values": remaining_missing,
        "drop_threshold": float(drop_threshold),
        "target_leakage_note": (
            "Column 'grade' is derived directly from 'final_score' via pd.cut bins "
            "[0, 59, 74, 89, 100]; never treat 'grade' as an independent predictor for 'final_score'."
        ),
    }

    return cleaned, report
