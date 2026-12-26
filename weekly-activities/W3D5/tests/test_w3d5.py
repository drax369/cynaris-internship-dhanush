"""Unit and integration tests for W3D5."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_validation import validate_enhancement_plan, validate_results_csv
from src.main import run_w3d5


def test_w3d5_end_to_end_isolated_tmp_path(tmp_path: Path):
    """Run W3D5 tuning & enhancement plan into tmp_path without mutating live artifacts."""
    prior = pd.DataFrame(
        [
            {"model_name": "LogisticRegression_Baseline", "metric_name": "roc_auc", "score": 0.8465, "date": "2026-12-25"},
            {"model_name": "LogisticRegression_Baseline", "metric_name": "accuracy", "score": 0.8156, "date": "2026-12-25"},
            {"model_name": "LogisticRegression_Baseline", "metric_name": "f1", "score": 0.7442, "date": "2026-12-25"},
        ]
    )
    prior_path = tmp_path / "prior_results.csv"
    prior.to_csv(prior_path, index=False)

    summary = run_w3d5(base_dir=tmp_path, w3d4_results_path=prior_path)
    assert "SVM_GridSearch_CV_AUC" in summary["hyperparameter_tuning"]["breast_cancer_tuning"]
    assert "SVC_GridSearchCV_Tuned" in summary["hyperparameter_tuning"]["titanic_tuning"]
    validate_results_csv(tmp_path)
    validate_enhancement_plan(tmp_path)
    assert (tmp_path / "evidence" / "plots" / "w3d5_tuned_vs_untuned.png").exists()
