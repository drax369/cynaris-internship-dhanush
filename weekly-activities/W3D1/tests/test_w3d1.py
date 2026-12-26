"""Unit and integration tests for W3D1."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.main import run_w3d1
from src.data_validation import validate_linear_predictions, validate_regression_comparison, validate_results_csv


def test_w3d1_end_to_end_isolated_tmp_path(tmp_path: Path):
    """Run both W3D1 workflows into tmp_path and validate schemas, metrics, and plots."""
    summary = run_w3d1(base_dir=tmp_path)

    reg = summary["learning_exercise_regression"]
    assert len(reg["comparison"]) == 3
    assert reg["train_rows"] == 353 and reg["test_rows"] == 89

    clf = summary["project_task_baseline"]
    assert clf["target_column"] == "survived"
    assert clf["train_shape"] == [712, 22]
    assert clf["test_shape"] == [179, 22]
    assert len(clf["sample_predictions_5"]) == 5

    validate_regression_comparison(tmp_path)
    validate_linear_predictions(tmp_path)
    validate_results_csv(tmp_path)

    res_df = pd.read_csv(tmp_path / "models" / "results.csv")
    assert set(res_df["metric_name"]) == {"roc_auc", "accuracy", "f1"}
    assert (tmp_path / "evidence" / "plots" / "w3d1_predicted_vs_actual.png").exists()
    assert (tmp_path / "evidence" / "plots" / "w3d1_residuals_comparison.png").exists()
