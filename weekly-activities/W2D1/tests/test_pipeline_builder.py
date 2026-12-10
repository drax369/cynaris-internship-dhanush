"""Pytest suite verifying unified sklearn Pipeline + ColumnTransformer composition."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_selection import run_feature_selection
from src.pipeline_builder import build_sklearn_preprocessing_pipeline


def _canonical_feature_name(col_name: str) -> str:
    """Normalize minor naming difference between imperative (_ord) and ColumnTransformer names."""
    return col_name.replace("_ord", "")


def test_unified_pipeline_fit_transform_and_parity(split_and_clean_data, encoding_bundle):
    X_tr_raw = split_and_clean_data["X_train_raw"]
    X_te_raw = split_and_clean_data["X_test_raw"]
    y_tr = split_and_clean_data["y_train"]

    pipe = build_sklearn_preprocessing_pipeline(k=5)
    X_tr_out = pipe.fit_transform(X_tr_raw, y_tr)
    X_te_out = pipe.transform(X_te_raw)

    assert X_tr_out.shape == (64, 5)
    assert X_te_out.shape == (16, 5)
    assert list(X_tr_out.columns) == [str(c) for c in pipe.get_feature_names_out()]

    # Verify parity with imperative SelectKBest F-scores and selected features
    fs_res = run_feature_selection(
        X_train_clean=split_and_clean_data["X_train_clean"],
        X_test_clean=split_and_clean_data["X_test_clean"],
        y_train=y_tr,
        train_ohe_df=encoding_bundle["train_ohe_df"],
        test_ohe_df=encoding_bundle["test_ohe_df"],
        train_ord_df=encoding_bundle["train_ord_df"],
        test_ord_df=encoding_bundle["test_ord_df"],
        k=5,
    )
    assert set(X_tr_out.columns) == set(fs_res["summary"]["selected_features"])

    pipe_candidate_names = [
        _canonical_feature_name(str(c))
        for c in pipe[:-1].get_feature_names_out()
    ]
    pipe_scores = dict(
        zip(pipe_candidate_names, pipe.named_steps["feature_selection"].scores_)
    )
    for rec in fs_res["summary"]["candidate_feature_scores"]:
        canon = _canonical_feature_name(rec["feature"])
        assert np.isclose(pipe_scores[canon], rec["f_score"], atol=1e-3)


def test_unified_pipeline_reproducibility_and_scaler_config(split_and_clean_data):
    X_tr_raw = split_and_clean_data["X_train_raw"]
    X_te_raw = split_and_clean_data["X_test_raw"]
    y_tr = split_and_clean_data["y_train"]

    pipe_a = build_sklearn_preprocessing_pipeline(scaler=MinMaxScaler(), k=5)
    pipe_b = build_sklearn_preprocessing_pipeline(scaler=MinMaxScaler(), k=5)

    out_a = pipe_a.fit_transform(X_tr_raw, y_tr)
    out_b = pipe_b.fit_transform(X_tr_raw, y_tr)
    pd.testing.assert_frame_equal(out_a, out_b)
    pd.testing.assert_frame_equal(pipe_a.transform(X_te_raw), pipe_b.transform(X_te_raw))


def test_unified_pipeline_blocks_target_leakage_and_isolates_test(split_and_clean_data):
    X_tr_raw = split_and_clean_data["X_train_raw"]
    X_te_raw = split_and_clean_data["X_test_raw"]
    y_tr = split_and_clean_data["y_train"]

    pipe_base = build_sklearn_preprocessing_pipeline(k=5)
    tr_base = pipe_base.fit_transform(X_tr_raw, y_tr)

    # Modifying test set must never alter fitted scaler parameters or training transformation
    X_te_extreme = X_te_raw.copy(deep=True)
    X_te_extreme.iloc[0, X_te_extreme.columns.get_loc("midterm")] = 9999.0
    te_extreme_out = pipe_base.transform(X_te_extreme)
    assert te_extreme_out["midterm"].iloc[0] > 100.0
    tr_after_te = pipe_base.transform(X_tr_raw)
    pd.testing.assert_frame_equal(tr_base, tr_after_te)

    # Target leakage columns blocked at fit & transform
    for leak_col, val in [("final_score", 80.0), ("grade", "A"), ("grade_encoded", 0)]:
        leaky_X = X_tr_raw.copy()
        leaky_X[leak_col] = val
        with pytest.raises(ValueError, match="Target leakage"):
            build_sklearn_preprocessing_pipeline(k=5).fit(leaky_X, y_tr)


def test_unified_pipeline_handles_unseen_categories_and_open_bounds(split_and_clean_data):
    X_tr_raw = split_and_clean_data["X_train_raw"]
    y_tr = split_and_clean_data["y_train"]

    # 1) Open upper category boundaries during transform (assignments=11, age=29)
    pipe = build_sklearn_preprocessing_pipeline(k=5)
    pipe.fit(X_tr_raw, y_tr)
    unseen_bounds = pd.DataFrame(
        {"age": [29], "study_hrs": [np.nan], "assignments": [11], "midterm": [88]}
    )
    transformed_bounds = pipe.transform(unseen_bounds)
    assert transformed_bounds.shape == (1, 5)
    assert np.isfinite(transformed_bounds.values).all()

    # 2) Unseen student_profile string passed through OneHotEncoder(handle_unknown='ignore')
    X_tr_prof = X_tr_raw.copy()
    X_tr_prof["student_profile"] = split_and_clean_data["X_train_clean"]["student_profile"].values
    pipe_ohe = build_sklearn_preprocessing_pipeline(k=5, preserve_existing_profile=True)
    pipe_ohe.fit(X_tr_prof, y_tr)

    unseen_prof = pd.DataFrame(
        {
            "age": [22],
            "study_hrs": [5.0],
            "assignments": [4],
            "midterm": [75],
            "student_profile": ["Unseen_Transfer_Student"],
        }
    )
    out_prof = pipe_ohe.transform(unseen_prof)
    assert out_prof.shape == (1, 5)
    # All student_profile_* one-hot columns among selected features must be 0.0
    for col in out_prof.columns:
        if col.startswith("student_profile_"):
            assert out_prof[col].iloc[0] == 0.0
