"""Unit and integration tests for W3D2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.classification_exercise import sigmoid
from src.data_validation import validate_results_csv, validate_scored_records
from src.main import run_w3d2


def test_sigmoid_bounds_and_midpoint():
    """Verify sigmoid numerical stability and midpoint value."""
    vals = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert vals[1] == 0.5
    assert vals[0] >= 0.0 and vals[2] <= 1.0


def test_w3d2_end_to_end_isolated_tmp_path(tmp_path: Path):
    """Run W3D2 into tmp_path preserving baseline results and verifying top-5 importances."""
    prior = pd.DataFrame(
        [
            {"model_name": "LogisticRegression_Baseline", "metric_name": "roc_auc", "score": 0.8465, "date": "2026-12-25"},
            {"model_name": "LogisticRegression_Baseline", "metric_name": "accuracy", "score": 0.8156, "date": "2026-12-25"},
            {"model_name": "LogisticRegression_Baseline", "metric_name": "f1", "score": 0.7442, "date": "2026-12-25"},
        ]
    )
    prior_path = tmp_path / "prior_results.csv"
    prior.to_csv(prior_path, index=False)

    summary = run_w3d2(base_dir=tmp_path, w3d1_results_path=prior_path)
    proj = summary["project_task"]
    assert len(proj["top5_feature_importances"]) == 5
    validate_scored_records(tmp_path)
    validate_results_csv(tmp_path)
