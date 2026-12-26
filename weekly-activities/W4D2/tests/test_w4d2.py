"""Unit and integration tests for W4D2 RandomizedSearchCV tuning pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.data_validation import (
    validate_model_card,
    validate_results_csv,
    validate_search_spaces,
    validate_tuned_model_pickle,
    validate_tuning_results_csv,
)
from src.main import run_w4d2
from src.tuning import _import_w2d5_preprocessing, resolve_sibling_paths, run_hyperparameter_tuning_workflow


def test_search_space_bounds():
    """Search space has 3-5 parameters per estimator and 2-3 candidate values each."""
    msg = validate_search_spaces()
    assert "LogisticRegression" in msg and "RandomForestClassifier" in msg


def test_tuning_reproducibility_and_no_holdout_leakage():
    """Identical random_state gives identical CV search scores even when holdout features are corrupted."""
    target_col, _, _, load_titanic_dataset = _import_w2d5_preprocessing()
    raw_df = load_titanic_dataset(resolve_sibling_paths()["w2d5"] / "data" / "raw" / "titanic.csv")
    baseline_df = pd.read_csv(resolve_sibling_paths()["w4d1"] / "models" / "results.csv")

    res_a = run_hyperparameter_tuning_workflow(raw_df=raw_df, baseline_results_df=baseline_df, random_state=42)
    res_b = run_hyperparameter_tuning_workflow(raw_df=raw_df, baseline_results_df=baseline_df, random_state=42)
    assert res_a["search_summaries"] == res_b["search_summaries"]
    assert res_a["selected_winner"] == res_b["selected_winner"]

    # Corrupt untouched holdout test rows: CV scores and best_params must remain bitwise identical
    _, test_df = train_test_split(raw_df, test_size=0.2, random_state=42, stratify=raw_df[target_col])
    corrupted = raw_df.copy()
    corrupted.loc[test_df.index, "fare"] = 999999.0
    corrupted.loc[test_df.index, "age"] = 99.0
    res_corrupt = run_hyperparameter_tuning_workflow(raw_df=corrupted, baseline_results_df=baseline_df, random_state=42)
    assert res_corrupt["search_summaries"] == res_a["search_summaries"]
    assert res_corrupt["selected_winner"] == res_a["selected_winner"]


def test_best_estimator_selection_and_invalid_split():
    """Verify invalid test_size rejection and deterministic winner selection."""
    target_col, _, _, load_titanic_dataset = _import_w2d5_preprocessing()
    raw_df = load_titanic_dataset(resolve_sibling_paths()["w2d5"] / "data" / "raw" / "titanic.csv")
    baseline_df = pd.read_csv(resolve_sibling_paths()["w4d1"] / "models" / "results.csv")

    with pytest.raises(ValueError):
        run_hyperparameter_tuning_workflow(raw_df=raw_df, baseline_results_df=baseline_df, test_size=1.2)

    res = run_hyperparameter_tuning_workflow(raw_df=raw_df, baseline_results_df=baseline_df, random_state=42)
    expected_winner = max(res["search_summaries"], key=lambda k: res["search_summaries"][k]["best_cv_roc_auc"])
    assert res["selected_winner"] == expected_winner


def test_w4d2_end_to_end_isolated_tmp_path_and_model_card(tmp_path: Path):
    """Run full W4D2 into tmp_path verifying serialization, raw-input contract, and model card consistency."""
    prior_src = resolve_sibling_paths()["w4d1"] / "models" / "results.csv"
    prior_copy = tmp_path / "prior_results.csv"
    prior_copy.write_text(prior_src.read_text(encoding="utf-8"), encoding="utf-8")

    summary = run_w4d2(base_dir=tmp_path, w4d1_results_path=prior_copy)
    # Re-run to check idempotency
    summary_2 = run_w4d2(base_dir=tmp_path, w4d1_results_path=tmp_path / "models" / "results.csv")
    assert summary["selected_winner"] == summary_2["selected_winner"]

    validate_tuning_results_csv(tmp_path)
    validate_tuned_model_pickle(tmp_path)
    validate_results_csv(tmp_path)
    validate_model_card(tmp_path)
    assert (tmp_path / "evidence" / "plots" / "w4d2_tuning_comparison.png").exists()
