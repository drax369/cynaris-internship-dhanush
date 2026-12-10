"""Pytest suite for dataset validation, category boundaries, split safety, and imputation."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    DATASET_ROWS,
    EXPECTED_STUDY_HRS_MISSING,
    RAW_COLUMNS,
    VALID_GRADES,
    generate_student_dataset,
)
from src.data_validation import validate_raw_dataset
from src.main import run_full_pipeline
from src.preprocessing import (
    assign_student_profile,
    engineer_deterministic_features,
    fit_apply_imputation_and_profiles,
    split_train_test,
)


def test_raw_dataset_dimensions_and_reproducibility(raw_student_df):
    df2 = generate_student_dataset(seed=7, n=80)
    assert raw_student_df.shape == (DATASET_ROWS, len(RAW_COLUMNS))
    assert list(raw_student_df.columns) == RAW_COLUMNS
    pd.testing.assert_frame_equal(raw_student_df, df2)


def test_missing_value_and_grade_invariants(raw_student_df):
    audit = validate_raw_dataset(raw_student_df)
    assert audit["valid"] is True
    assert audit["study_hrs_missing"] == EXPECTED_STUDY_HRS_MISSING
    assert audit["unexpected_missing"] == 0
    assert audit["grade_score_consistency_verified"] is True
    assert set(raw_student_df["grade"].astype(str).unique()).issubset(set(VALID_GRADES))
    assert raw_student_df["grade"].isna().sum() == 0
    assert raw_student_df["final_score"].between(0, 100).all()


@pytest.mark.parametrize(
    "mutator, error_match",
    [
        (lambda d: d.assign(study_hrs=d["study_hrs"].fillna(5.0)), "study_hrs"),
        (lambda d: d.assign(study_hrs=np.where(d.index == 1, 0.0, d["study_hrs"])), "study_hrs"),
        (lambda d: d.assign(assignments=np.where(d.index == 0, 10, d["assignments"])), "assignments"),
        (lambda d: d.assign(midterm=np.where(d.index == 0, 105, d["midterm"])), "midterm"),
        (lambda d: d.assign(age=np.where(d.index == 0, 18, d["age"])), "age"),
        (lambda d: d.assign(final_score=np.where(d.index == 0, 105.0, d["final_score"])), "final_score"),
        (lambda d: d.assign(grade=np.where(d.index == 0, "Z", d["grade"].astype(str))), "Invalid grade"),
        (
            lambda d: d.assign(
                final_score=np.where(d.index == 0, 0.0, d["final_score"]),
                grade=np.where(d.index == 0, "A", d["grade"].astype(str)),
            ),
            "Inconsistent grade",
        ),
    ],
)
def test_validate_raw_dataset_rejects_corruptions(raw_student_df, mutator, error_match):
    corrupted = mutator(raw_student_df.copy())
    with pytest.raises(ValueError, match=error_match):
        validate_raw_dataset(corrupted)


def test_validate_raw_dataset_accepts_zero_lowest_score_with_f_grade(raw_student_df):
    boundary_df = raw_student_df.copy()
    boundary_df["grade"] = boundary_df["grade"].astype(str)
    boundary_df.loc[1, "final_score"] = 0.0
    boundary_df.loc[1, "grade"] = "F"
    audit = validate_raw_dataset(boundary_df)
    assert audit["grade_score_consistency_verified"] is True


def test_category_engineering_boundaries_and_out_of_range():
    probe = pd.DataFrame(
        {
            "age": [19, 21, 22, 24, 25, 27, 29],
            "study_hrs": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "assignments": [0, 2, 3, 6, 7, 9, 11],
            "midterm": [50, 60, 70, 80, 90, 95, 85],
        }
    )
    out = engineer_deterministic_features(probe)
    assert list(out["assignment_band"]) == ["low", "low", "medium", "medium", "high", "high", "high"]
    assert list(out["age_group"]) == ["19-21", "19-21", "22-24", "22-24", "25-27", "25-27", "25-27"]
    assert "nan" not in set(out["assignment_band"])
    assert "nan" not in set(out["age_group"])

    # Invalid missing or negative inputs must raise ValueError, never silent 'nan'
    bad_nan = probe.copy()
    bad_nan.loc[0, "assignments"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        engineer_deterministic_features(bad_nan)

    bad_neg_age = probe.copy()
    bad_neg_age.loc[0, "age"] = -1
    with pytest.raises(ValueError, match="positive"):
        engineer_deterministic_features(bad_neg_age)


def test_split_validation_and_stratification(raw_student_df):
    eng = engineer_deterministic_features(raw_student_df)
    for invalid_ts in [0.0, 1.0, -0.1, 1.5, True]:
        with pytest.raises(ValueError, match="test_size"):
            split_train_test(eng, test_size=invalid_ts)

    X_tr, X_te, _, _, g_tr, g_te = split_train_test(
        eng, test_size=0.2, random_state=42, stratify_by_grade=True
    )
    assert "grade" not in X_tr.columns and "final_score" not in X_tr.columns
    assert set(g_tr.unique()) == set(VALID_GRADES)
    assert set(g_te.unique()) == set(VALID_GRADES)


def test_assign_student_profile_rejects_unimputed_study_hrs(raw_student_df):
    with pytest.raises(ValueError, match="after study_hrs imputation"):
        assign_student_profile(raw_student_df)


def test_train_only_imputation_and_zero_record_loss(raw_student_df):
    eng_df = engineer_deterministic_features(raw_student_df)
    X_train, X_test, _, _, _, _ = split_train_test(eng_df, test_size=0.2, random_state=42)

    expected_train_median = float(X_train["study_hrs"].median())
    full_median = float(raw_student_df["study_hrs"].median())
    assert not np.isclose(expected_train_median, full_median)

    test_missing_idx = X_test.index[X_test["study_hrs"].isna()]
    X_train_clean, X_test_clean, _, report = fit_apply_imputation_and_profiles(X_train, X_test)

    assert len(X_train_clean) + len(X_test_clean) == DATASET_ROWS
    assert report["records_dropped"] == 0
    assert X_train_clean["study_hrs"].isna().sum() == 0
    assert X_test_clean["study_hrs"].isna().sum() == 0
    assert np.isclose(report["train_fitted_median"], expected_train_median, atol=1e-4)

    for idx in test_missing_idx:
        assert np.isclose(X_test_clean.loc[idx, "study_hrs"], round(expected_train_median, 2))
        assert X_test_clean.loc[idx, "study_hrs_was_missing"] == 1


def test_processed_csv_round_trip_fidelity(tmp_path):
    assert run_full_pipeline(base_dir=tmp_path) == 0
    proc_csv = tmp_path / "data" / "processed" / "student_performance_processed.csv"
    df_reloaded = pd.read_csv(proc_csv)

    assert df_reloaded.shape == (80, 19)
    assert set(df_reloaded["split"].unique()) == {"train", "test"}
    assert (df_reloaded["split"] == "train").sum() == 64
    assert (df_reloaded["split"] == "test").sum() == 16
    assert df_reloaded["study_hrs"].isna().sum() == 0
    assert df_reloaded["study_hrs_raw"].isna().sum() == 8
    assert df_reloaded["final_score"].between(0, 100).all()
