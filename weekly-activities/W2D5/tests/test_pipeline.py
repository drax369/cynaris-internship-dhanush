"""Unit and integration tests for W2D5 Titanic preprocessing pipeline."""

from __future__ import annotations

import inspect
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from preprocessing.pipeline import (
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    engineer_titanic_features,
    preprocess,
    run_w2d5_workflow,
    split_and_fit_titanic,
)


@pytest.fixture
def sample_titanic_df() -> pd.DataFrame:
    """Create a realistic self-contained Titanic slice for isolated testing."""
    return pd.DataFrame(
        {
            "survived": [0, 1, 1, 1, 0, 0, 1, 0, 1, 0],
            "pclass": [3, 1, 3, 1, 3, 3, 1, 2, 2, 3],
            "sex": ["male", "female", "female", "female", "male", "male", "male", "male", "female", "female"],
            "age": [22.0, 38.0, 26.0, 35.0, 35.0, np.nan, 54.0, 28.0, 19.0, np.nan],
            "sibsp": [1, 1, 0, 1, 0, 0, 0, 0, 1, 2],
            "parch": [0, 0, 0, 0, 0, 0, 0, 0, 2, 1],
            "fare": [7.25, 71.2833, 7.925, 53.1, 8.05, 8.4583, 51.8625, 13.0, 26.0, np.nan],
            "embarked": ["S", "C", "S", "S", "S", "Q", "S", np.nan, "C", "S"],
            "class": ["Third", "First", "Third", "First", "Third", "Third", "First", "Second", "Second", "Third"],
            "who": ["man", "woman", "woman", "woman", "man", "man", "man", "man", "woman", "woman"],
            "adult_male": [True, False, False, False, True, True, True, True, False, False],
            "deck": [np.nan, "C", np.nan, "C", np.nan, np.nan, "E", np.nan, "D", np.nan],
            "embark_town": ["Southampton", "Cherbourg", "Southampton", "Southampton", "Southampton", "Queenstown", "Southampton", np.nan, "Cherbourg", "Southampton"],
            "alive": ["no", "yes", "yes", "yes", "no", "no", "yes", "no", "yes", "no"],
            "alone": [False, False, True, False, True, True, True, True, False, False],
        }
    )


def test_preprocess_docstring_is_three_lines():
    """Verify preprocess(df) exposes a concise three-line docstring."""
    doc = inspect.getdoc(preprocess)
    assert doc is not None
    assert len(doc.splitlines()) == 3


def test_preprocess_handles_non_last_target_position(sample_titanic_df: pd.DataFrame):
    """Ensure target extraction succeeds regardless of where survived appears in column order."""
    reordered_cols = ["pclass", "sex", "survived", "age", "sibsp", "parch", "fare", "embarked", "deck", "alive"]
    reordered = sample_titanic_df[reordered_cols].copy()

    X_proc, y = preprocess(reordered, fit=True)
    assert y.name == TARGET_COLUMN
    assert list(y) == list(sample_titanic_df["survived"])
    assert not any("survived" in col.lower() for col in X_proc.columns)
    assert not any("alive" in col.lower() for col in X_proc.columns)


def test_engineered_features_logic_and_zero_denominator_guard(sample_titanic_df: pd.DataFrame):
    """Verify family_size, is_alone, has_deck, and safe fare_per_person computations."""
    eng = engineer_titanic_features(sample_titanic_df)
    assert eng.loc[0, "family_size"] == 2.0
    assert eng.loc[0, "is_alone"] == 0
    assert eng.loc[2, "family_size"] == 1.0
    assert eng.loc[2, "is_alone"] == 1
    assert eng.loc[1, "has_deck"] == 1
    assert eng.loc[0, "has_deck"] == 0
    assert eng.loc[1, "fare_per_person"] == pytest.approx(71.2833 / 2.0)
    for col in (*LEAKAGE_COLUMNS, TARGET_COLUMN):
        assert col not in eng.columns


def test_unseen_categories_and_missing_values_handled(sample_titanic_df: pd.DataFrame):
    """Ensure OneHotEncoder handles unseen categories and imputers eliminate all NaNs."""
    X_train_proc, _ = preprocess(sample_titanic_df, fit=True)
    pipe = X_train_proc.attrs["fitted_pipeline"]

    unseen_df = pd.DataFrame(
        {
            "survived": [1, 0],
            "pclass": [2, 3],
            "sex": ["non_binary_test", np.nan],
            "age": [np.nan, 40.0],
            "sibsp": [0, 2],
            "parch": [0, 1],
            "fare": [np.nan, 30.0],
            "embarked": ["UNKNOWN_PORT", np.nan],
            "deck": ["Z_NEW_DECK", np.nan],
            "alive": ["yes", "no"],
        }
    )

    X_test_proc, y_test = preprocess(unseen_df, fitted_pipeline=pipe, fit=False)
    assert list(X_test_proc.columns) == list(X_train_proc.columns)
    assert X_test_proc.isna().sum().sum() == 0
    assert list(y_test) == [1, 0]


def test_train_only_fitting_prevents_test_contamination(sample_titanic_df: pd.DataFrame):
    """Verify fitted scaler statistics depend strictly on training rows, not held-out test rows."""
    result = split_and_fit_titanic(sample_titanic_df, test_size=0.2, random_state=42)
    pipe_a = result["fitted_pipeline"]

    perturbed = sample_titanic_df.copy()
    test_idx = result["test_df"].index
    perturbed.loc[test_idx, "fare"] = 999999.0
    result_perturbed = split_and_fit_titanic(perturbed, test_size=0.2, random_state=42)
    pipe_b = result_perturbed["fitted_pipeline"]

    mean_a = pipe_a.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"].mean_
    mean_b = pipe_b.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"].mean_
    np.testing.assert_allclose(mean_a, mean_b)


def test_preprocess_error_handling_contracts(sample_titanic_df: pd.DataFrame):
    """Verify clear ValueErrors/TypeErrors for invalid inputs."""
    with pytest.raises(ValueError):
        preprocess(sample_titanic_df.drop(columns=["survived"]))

    bad_target = sample_titanic_df.copy()
    bad_target.loc[0, "survived"] = np.nan
    with pytest.raises(ValueError):
        preprocess(bad_target)

    with pytest.raises(ValueError):
        preprocess(sample_titanic_df, fitted_pipeline=None, fit=False)

    with pytest.raises(ValueError):
        preprocess(pd.DataFrame())


def test_end_to_end_workflow_and_pickle_roundtrip_in_tmp_path(tmp_path: Path, sample_titanic_df: pd.DataFrame):
    """Verify full workflow runs cleanly inside tmp_path without altering live deliverables."""
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    big_df = pd.concat([sample_titanic_df] * 5, ignore_index=True)
    big_df.to_csv(raw_dir / "titanic.csv", index=False)

    summary = run_w2d5_workflow(base_dir=tmp_path)
    assert summary["processed_train_nulls"] == 0
    assert summary["processed_test_nulls"] == 0

    pkl_path = tmp_path / "models" / "titanic_preprocessing_pipeline.pkl"
    assert pkl_path.exists()
    with pkl_path.open("rb") as handle:
        bundle = pickle.load(handle)

    X_reloaded, _ = preprocess(big_df.iloc[:4], fitted_pipeline=bundle["pipeline"], fit=False)
    assert X_reloaded.shape[1] == summary["train_shape_processed"][1]
    assert json.loads((tmp_path / "data" / "processed" / "titanic_pipeline_summary.json").read_text())["target_column"] == "survived"
