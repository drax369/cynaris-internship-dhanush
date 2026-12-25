"""Unit and integration tests for W4D1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.cv_evaluation import load_project_dataset, load_w3d4_best_model, run_cv_and_learning_curve
from src.data_validation import validate_cv_summary_json, validate_results_csv
from src.main import run_w4d1


def test_w3d4_best_model_expects_raw_dataframe():
    """Confirm best_model.pkl requires raw Titanic columns and rejects missing required columns."""
    pipe = load_w3d4_best_model()
    raw_df = load_project_dataset().head(5).drop(columns=["survived"])
    preds = pipe.predict(raw_df)
    assert preds.shape == (5,)

    with pytest.raises(ValueError):
        pipe.predict(raw_df.drop(columns=["pclass"]))


def test_cv_and_learning_curve_strictly_ignores_holdout_test_set():
    """Mutating holdout test rows must produce bitwise-identical CV and learning-curve scores."""
    raw_df = load_project_dataset()
    pipe = load_w3d4_best_model()

    baseline = run_cv_and_learning_curve(raw_df=raw_df, base_pipeline=pipe)

    _, test_df = train_test_split(raw_df, test_size=0.2, random_state=42, stratify=raw_df["survived"])
    corrupted = raw_df.copy()
    corrupted.loc[test_df.index, "fare"] = 999999.0
    corrupted.loc[test_df.index, "age"] = 99.0
    corrupted_res = run_cv_and_learning_curve(raw_df=corrupted, base_pipeline=pipe)

    assert baseline["fold_scores"] == corrupted_res["fold_scores"]
    assert baseline["learning_curve"] == corrupted_res["learning_curve"]


def test_w4d1_end_to_end_isolated_tmp_path_and_idempotent_results_csv(tmp_path: Path):
    """Run W4D1 twice into tmp_path verifying artifacts, 8 LC sizes, and zero duplicate rows."""
    prior = pd.DataFrame(
        [
            {"model_name": "LogisticRegression_Baseline", "metric_name": "roc_auc", "score": 0.8465, "date": "2026-12-24"},
            {"model_name": "LogisticRegression_Baseline", "metric_name": "accuracy", "score": 0.8156, "date": "2026-12-24"},
        ]
    )
    prior_path = tmp_path / "prior_results.csv"
    prior.to_csv(prior_path, index=False)

    run_w4d1(base_dir=tmp_path, w3d5_results_path=prior_path)
    # Re-run to ensure idempotency with zero duplicate entries
    summary = run_w4d1(base_dir=tmp_path, w3d5_results_path=tmp_path / "models" / "results.csv")

    assert len(summary["learning_curve"]["train_sizes"]) == 8
    assert len(summary["fold_scores"]["accuracy"]) == 5
    validate_cv_summary_json(tmp_path)
    validate_results_csv(tmp_path)
    assert (tmp_path / "models" / "learning_curve.png").exists()
    assert (tmp_path / "evidence" / "plots" / "learning_curve.png").exists()
    assert (tmp_path / "evidence" / "plots" / "w4d1_cv_metrics_and_curves.png").exists()
