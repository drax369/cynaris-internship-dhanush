"""Shared pytest fixtures for W2D1 Feature Engineering & Encoding test suite."""

from pathlib import Path
import sys
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import NUMERIC_PREDICTOR_COLUMNS, generate_student_dataset
from src.encoding import run_encoding_pipeline
from src.preprocessing import (
    engineer_deterministic_features,
    fit_apply_imputation_and_profiles,
    split_train_test,
)


@pytest.fixture
def raw_student_df():
    """Return a fresh copy of the reproducible seed=7, n=80 synthetic dataset."""
    return generate_student_dataset(seed=7, n=80)


@pytest.fixture
def split_and_clean_data(raw_student_df):
    """Return leakage-safe raw/engineered/imputed train & test splits."""
    eng_df = engineer_deterministic_features(raw_student_df)
    X_tr, X_te, y_tr, y_te, g_tr, g_te = split_train_test(
        eng_df, test_size=0.2, random_state=42
    )
    X_tr_clean, X_te_clean, imputer, imp_report = fit_apply_imputation_and_profiles(
        X_tr, X_te
    )
    return {
        "raw_df": raw_student_df,
        "X_train_raw": X_tr[NUMERIC_PREDICTOR_COLUMNS].copy(),
        "X_test_raw": X_te[NUMERIC_PREDICTOR_COLUMNS].copy(),
        "X_train_clean": X_tr_clean,
        "X_test_clean": X_te_clean,
        "y_train": y_tr,
        "y_test": y_te,
        "grade_train": g_tr,
        "grade_test": g_te,
        "imputer": imputer,
        "imputation_report": imp_report,
    }


@pytest.fixture
def encoding_bundle(split_and_clean_data):
    """Return encoding outputs for the default clean train/test splits."""
    return run_encoding_pipeline(
        split_and_clean_data["X_train_clean"],
        split_and_clean_data["X_test_clean"],
        split_and_clean_data["grade_train"],
        split_and_clean_data["grade_test"],
    )
