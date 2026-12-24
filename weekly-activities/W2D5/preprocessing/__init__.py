"""Reusable preprocessing pipeline package for W2D5."""

from preprocessing.pipeline import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET_COLUMN,
    LEAKAGE_COLUMNS,
    REDUNDANT_COLUMNS,
    engineer_titanic_features,
    build_titanic_preprocessor,
    preprocess,
    split_and_fit_titanic,
    run_w2d5_workflow,
)

__all__ = [
    "NUMERIC_FEATURES",
    "CATEGORICAL_FEATURES",
    "TARGET_COLUMN",
    "LEAKAGE_COLUMNS",
    "REDUNDANT_COLUMNS",
    "engineer_titanic_features",
    "build_titanic_preprocessor",
    "preprocess",
    "split_and_fit_titanic",
    "run_w2d5_workflow",
]
