"""Unit tests for W2D3 feature engineering, zero-denominator safety, and leakage prevention."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_cleaned_student_dataset
from src.feature_engineering import ENGINEERED_FEATURES, engineer_student_features


def test_engineered_features_created_without_target_leakage():
    df = load_cleaned_student_dataset(base_dir=PROJECT_ROOT)
    out = engineer_student_features(df)

    assert out.shape == (80, 13)
    for feat in ENGINEERED_FEATURES:
        assert feat in out.columns
    assert int(out.isna().sum().sum()) == 0

    # Verify target-invariance: perturbing final_score & grade must NOT alter any engineered feature
    df_perturbed = df.copy()
    df_perturbed["final_score"] = 0.0
    df_perturbed["grade"] = "F"
    out_perturbed = engineer_student_features(df_perturbed)
    for feat in ENGINEERED_FEATURES:
        pd.testing.assert_series_equal(out[feat], out_perturbed[feat])


def test_zero_assignments_handled_safely_without_inf_or_nan():
    sample = pd.DataFrame(
        {
            "age": [20, 22],
            "study_hrs": [4.0, 5.0],
            "assignments": [0, 5],
            "midterm": [60, 80],
            "study_mode": ["Group_Study", "Online"],
        }
    )
    out = engineer_student_features(sample)
    assert list(out["has_zero_assignments"]) == [1, 0]
    assert np.isclose(out.loc[0, "study_hrs_per_assignment"], 4.0)
    assert np.isclose(out.loc[1, "study_hrs_per_assignment"], 1.0)
    assert np.isclose(out.loc[0, "workload_efficiency_index"], 4.0)
    assert list(out["is_collaborative_study"]) == [1, 0]
    assert np.isfinite(out.select_dtypes(include="number").values).all()


@pytest.mark.parametrize(
    "bad_row, match_msg",
    [
        ({"study_hrs": 0.0}, "study_hrs"),
        ({"study_hrs": np.nan}, "missing"),
        ({"assignments": -1}, "assignments"),
        ({"midterm": -5}, "midterm"),
    ],
)
def test_invalid_inputs_raise_explicit_errors(bad_row, match_msg):
    df = pd.DataFrame(
        {
            "age": [21],
            "study_hrs": [4.0],
            "assignments": [3],
            "midterm": [70],
            "study_mode": ["Online"],
        }
    )
    for col, val in bad_row.items():
        df.loc[0, col] = val
    with pytest.raises(ValueError, match=match_msg):
        engineer_student_features(df)
