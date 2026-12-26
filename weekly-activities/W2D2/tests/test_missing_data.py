"""Comprehensive unit tests for W2D2 clean_missing_data()."""

import numpy as np
import pandas as pd
import pytest

from src.missing_data import clean_missing_data


def test_preserves_original_dataframe_and_cleans_sample(sample_raw_df):
    raw_copy = sample_raw_df.copy(deep=True)
    cleaned, report = clean_missing_data(sample_raw_df, drop_threshold=0.40)

    # Original DataFrame must remain untouched
    pd.testing.assert_frame_equal(sample_raw_df, raw_copy)

    assert cleaned.shape == (80, 7)
    assert int(cleaned.isna().sum().sum()) == 0
    assert report["dropped_columns"] == ["optional_notes"]
    assert np.isclose(report["numeric_fill_values"]["study_hrs"], 4.55)
    assert report["categorical_fill_values"]["study_mode"] == "Group_Study"
    assert report["remaining_missing_values"] == 0


def test_strict_greater_than_drop_threshold_boundary():
    # Exactly 40% missing (2 of 5) must NOT be dropped; 60% missing (3 of 5) MUST be dropped
    df = pd.DataFrame(
        {
            "num_40": [1.0, 2.0, np.nan, np.nan, 5.0],
            "num_60": [1.0, np.nan, np.nan, np.nan, 5.0],
            "cat_40": ["A", "B", None, None, "A"],
        }
    )
    cleaned, report = clean_missing_data(df, drop_threshold=0.40)
    assert "num_40" in cleaned.columns
    assert "cat_40" in cleaned.columns
    assert "num_60" not in cleaned.columns
    assert report["dropped_columns"] == ["num_60"]
    assert np.isclose(report["numeric_fill_values"]["num_40"], 2.0)
    assert report["categorical_fill_values"]["cat_40"] == "A"


def test_all_missing_categorical_falls_back_to_unknown():
    df = pd.DataFrame(
        {
            "num": [10.0, 20.0, 30.0],
            "empty_cat": pd.Series([None, None, None], dtype="object"),
        }
    )
    cleaned, report = clean_missing_data(df, drop_threshold=1.0)
    assert list(cleaned["empty_cat"]) == ["Unknown", "Unknown", "Unknown"]
    assert report["categorical_fill_values"]["empty_cat"] == "Unknown"


def test_all_missing_numeric_column_raises_when_not_dropped():
    df = pd.DataFrame({"all_null_num": [np.nan, np.nan, np.nan], "ok": [1, 2, 3]})
    with pytest.raises(ValueError, match="entirely missing numeric"):
        clean_missing_data(df, drop_threshold=1.0)


@pytest.mark.parametrize("bad_thresh", [-0.01, 1.01, True, False, "0.4"])
def test_invalid_threshold_raises(sample_raw_df, bad_thresh):
    with pytest.raises(ValueError, match="drop_threshold"):
        clean_missing_data(sample_raw_df, drop_threshold=bad_thresh)


def test_empty_dataframe_raises():
    with pytest.raises(ValueError, match="empty"):
        clean_missing_data(pd.DataFrame())
