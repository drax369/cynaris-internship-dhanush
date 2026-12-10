"""Pytest suite verifying SelectKBest(k=5), correlation diagnostics, zero leakage, and tmp_path isolation."""

import json
from pathlib import Path
import sys
import numpy as np
import pytest
from sklearn.feature_selection import f_regression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_validation import validate_pipeline_artifacts
from src.feature_selection import build_candidate_feature_matrix, run_feature_selection
from src.main import run_full_pipeline


def test_select_k_best_selects_five_and_prevents_leakage(split_and_clean_data, encoding_bundle):
    fs_res = run_feature_selection(
        X_train_clean=split_and_clean_data["X_train_clean"],
        X_test_clean=split_and_clean_data["X_test_clean"],
        y_train=split_and_clean_data["y_train"],
        train_ohe_df=encoding_bundle["train_ohe_df"],
        test_ohe_df=encoding_bundle["test_ohe_df"],
        train_ord_df=encoding_bundle["train_ord_df"],
        test_ord_df=encoding_bundle["test_ord_df"],
        k=5,
    )

    summary = fs_res["summary"]
    assert len(summary["selected_features"]) == 5
    assert fs_res["X_train_selected"].shape[1] == 5
    assert fs_res["X_test_selected"].shape[1] == 5
    assert summary["total_candidate_features"] >= 5
    assert summary["leakage_audit"]["target_leakage_detected"] is False
    assert "final_score" not in fs_res["X_train_candidates"].columns
    assert "grade" not in fs_res["X_train_candidates"].columns

    expected_f, _ = f_regression(fs_res["X_train_candidates"], split_and_clean_data["y_train"])
    reported_map = {r["feature"]: r["f_score"] for r in summary["candidate_feature_scores"]}
    for col, f_val in zip(fs_res["X_train_candidates"].columns, expected_f):
        assert np.isclose(reported_map[col], f_val, atol=1e-3)

    # Verify pairwise correlation diagnostics across top 5 selected features
    corr_mat = summary["selected_feature_correlation_matrix"]
    assert set(corr_mat.keys()) == set(summary["selected_features"])
    for feat in summary["selected_features"]:
        assert np.isclose(corr_mat[feat][feat], 1.0, atol=1e-4)
    assert 0.0 <= summary["max_abs_off_diagonal_correlation"] <= 1.0


def test_select_k_best_rejects_k_greater_than_candidates(split_and_clean_data, encoding_bundle):
    with pytest.raises(ValueError, match="candidate features"):
        run_feature_selection(
            X_train_clean=split_and_clean_data["X_train_clean"],
            X_test_clean=split_and_clean_data["X_test_clean"],
            y_train=split_and_clean_data["y_train"],
            train_ohe_df=encoding_bundle["train_ohe_df"],
            test_ohe_df=encoding_bundle["test_ohe_df"],
            train_ord_df=encoding_bundle["train_ord_df"],
            test_ord_df=encoding_bundle["test_ord_df"],
            k=99,
        )


def test_candidate_matrix_blocks_injected_target_leakage(split_and_clean_data, encoding_bundle):
    leaky_df = split_and_clean_data["X_train_clean"].copy()
    leaky_ord = encoding_bundle["train_ord_df"].copy()
    leaky_ord["final_score"] = 99.0
    with pytest.raises(ValueError, match="Target leakage"):
        build_candidate_feature_matrix(leaky_df, encoding_bundle["train_ohe_df"], leaky_ord)


def test_end_to_end_pipeline_and_artifacts_isolated(tmp_path):
    # Snapshot mtimes of live repository deliverables to prove pytest leaves them untouched
    live_targets = [
        PROJECT_ROOT / "data" / "raw" / "student_performance.csv",
        PROJECT_ROOT / "data" / "processed" / "student_performance_processed.csv",
        PROJECT_ROOT / "data" / "processed" / "feature_selection_summary.json",
        PROJECT_ROOT / "evidence" / "plots" / "selected_features.png",
    ]
    before_mtimes = {
        p: (p.stat().st_mtime_ns if p.is_file() else None) for p in live_targets
    }

    exit_code = run_full_pipeline(base_dir=tmp_path)
    assert exit_code == 0

    passed, failed, _ = validate_pipeline_artifacts(base_dir=tmp_path)
    assert failed == 0
    assert passed == 14

    fs_json = tmp_path / "data" / "processed" / "feature_selection_summary.json"
    with open(fs_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert len(data["selected_features"]) == 5
    assert "selected_feature_correlation_matrix" in data
    assert "max_abs_off_diagonal_correlation" in data
    assert all(
        len(exp["rationale"].strip()) > 20
        for exp in data["selected_feature_explanations"]
    )

    after_mtimes = {
        p: (p.stat().st_mtime_ns if p.is_file() else None) for p in live_targets
    }
    assert before_mtimes == after_mtimes
