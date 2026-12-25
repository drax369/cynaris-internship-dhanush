"""Unit and integration tests for W3D3."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_validation import validate_results_csv, validate_rules_txt
from src.main import run_w3d3
from src.trees_exercise import gini_impurity, information_gain, shannon_entropy


def test_impurity_and_information_gain_math():
    """Verify Gini, Entropy, and Information Gain on balanced vs pure nodes."""
    assert gini_impurity([10, 10]) == pytest.approx(0.5)
    assert gini_impurity([10, 0]) == pytest.approx(0.0)
    assert shannon_entropy([10, 10]) == pytest.approx(1.0)
    assert information_gain([10, 10], [[10, 0], [0, 10]]) == pytest.approx(1.0)


def test_w3d3_end_to_end_isolated_tmp_path(tmp_path: Path):
    """Run W3D3 into tmp_path and validate rules export, plot, and cumulative results.csv."""
    prior = pd.DataFrame(
        [
            {"model_name": "LogisticRegression_Baseline", "metric_name": "roc_auc", "score": 0.8465, "date": "2026-12-25"},
            {"model_name": "LogisticRegression_Baseline", "metric_name": "accuracy", "score": 0.8156, "date": "2026-12-25"},
            {"model_name": "RandomForestClassifier", "metric_name": "roc_auc", "score": 0.8248, "date": "2026-12-25"},
            {"model_name": "RandomForestClassifier", "metric_name": "accuracy", "score": 0.7821, "date": "2026-12-25"},
        ]
    )
    prior_path = tmp_path / "prior_results.csv"
    prior.to_csv(prior_path, index=False)

    summary = run_w3d3(base_dir=tmp_path, w3d2_results_path=prior_path)
    assert summary["project_task"]["tree_depth"] <= 5
    validate_rules_txt(tmp_path)
    validate_results_csv(tmp_path)
    assert (tmp_path / "models" / "feature_importances.png").exists()
