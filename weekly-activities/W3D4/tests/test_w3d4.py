"""Unit and integration tests for W3D4."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.data_validation import validate_model_card, validate_results_csv
from src.main import run_w3d4


def test_w3d4_end_to_end_isolated_tmp_path(tmp_path: Path):
    """Run W3D4 into tmp_path, select best model, and verify raw-df prediction from best_model.pkl."""
    prior = pd.DataFrame(
        [
            {"model_name": "LogisticRegression_Baseline", "metric_name": "roc_auc", "score": 0.8465, "date": "2026-12-25"},
            {"model_name": "LogisticRegression_Baseline", "metric_name": "accuracy", "score": 0.8156, "date": "2026-12-25"},
            {"model_name": "LogisticRegression_Baseline", "metric_name": "f1", "score": 0.7442, "date": "2026-12-25"},
            {"model_name": "RandomForestClassifier", "metric_name": "roc_auc", "score": 0.8248, "date": "2026-12-25"},
            {"model_name": "RandomForestClassifier", "metric_name": "accuracy", "score": 0.7821, "date": "2026-12-25"},
            {"model_name": "RandomForestClassifier", "metric_name": "f1", "score": 0.7068, "date": "2026-12-25"},
            {"model_name": "DecisionTreeClassifier_max_depth_5", "metric_name": "roc_auc", "score": 0.7926, "date": "2026-12-25"},
            {"model_name": "DecisionTreeClassifier_max_depth_5", "metric_name": "accuracy", "score": 0.7709, "date": "2026-12-25"},
            {"model_name": "DecisionTreeClassifier_max_depth_5", "metric_name": "f1", "score": 0.6612, "date": "2026-12-25"},
        ]
    )
    prior_path = tmp_path / "prior_results.csv"
    prior.to_csv(prior_path, index=False)

    summary = run_w3d4(base_dir=tmp_path, w3d3_results_path=prior_path)
    assert summary["learning_exercise"]["scaling_impact"]["SVC_RBF_scaled_acc"] > summary["learning_exercise"]["scaling_impact"]["SVC_RBF_unscaled_acc"]

    validate_results_csv(tmp_path)
    validate_model_card(tmp_path)

    loaded = joblib.load(tmp_path / "models" / "best_model.pkl")
    raw_titanic = pd.read_csv(Path(__file__).resolve().parents[2] / "W2D5" / "data" / "raw" / "titanic.csv").head(4)
    preds = loaded.predict(raw_titanic)
    assert len(preds) == 4
