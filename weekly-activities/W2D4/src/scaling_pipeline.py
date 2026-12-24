"""W2D4 — Leakage-Safe Scaling, Cross-Validation & Pipeline Persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

from src.data_loader import (
    ALL_PREDICTOR_FEATURES,
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    LEAKAGE_EXCLUDED_COLUMNS,
    NUMERIC_SCALING_FEATURES,
    TARGET_COLUMN,
)


def split_predictors_and_target(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Separate predictor columns (excluding final_score & grade) and split train/test."""
    if isinstance(test_size, bool) or not 0.0 < float(test_size) < 1.0:
        raise ValueError(f"test_size must satisfy 0 < test_size < 1, got {test_size!r}.")

    for col in ALL_PREDICTOR_FEATURES:
        if col in LEAKAGE_EXCLUDED_COLUMNS:
            raise ValueError(f"Forbidden leakage column in predictors: {col}")

    X = df[ALL_PREDICTOR_FEATURES].copy(deep=True)
    y = df[TARGET_COLUMN].astype(float).copy(deep=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_size), random_state=random_state
    )
    return (
        X_train.copy(deep=True),
        X_test.copy(deep=True),
        y_train.copy(deep=True),
        y_test.copy(deep=True),
    )


def _summarize_numeric_df(df: pd.DataFrame, cols: List[str]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for c in cols:
        s = df[c].astype(float)
        q25, q75 = float(np.percentile(s, 25)), float(np.percentile(s, 75))
        out[c] = {
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std(ddof=0)), 4),
            "median": round(float(s.median()), 4),
            "iqr": round(q75 - q25, 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
        }
    return out


def build_modeling_pipeline(scaler: Optional[Any] = None) -> Pipeline:
    """Build a leakage-safe ColumnTransformer + Ridge Pipeline."""
    chosen_scaler = clone(scaler) if scaler is not None else StandardScaler()
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric_scaler", chosen_scaler, NUMERIC_SCALING_FEATURES),
            ("binary_passthrough", "passthrough", BINARY_FEATURES),
            (
                "categorical_ohe",
                OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )


def run_scaling_and_cv_workflow(
    df: pd.DataFrame,
    models_dir: Optional[Path] = None,
    report_path: Optional[Path] = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compare Standard, MinMax, Robust scalers, demonstrate leakage, run 5-fold CV, and persist models."""
    X_train, X_test, y_train, y_test = split_predictors_and_target(
        df, test_size=test_size, random_state=random_state
    )

    X_train_num = X_train[NUMERIC_SCALING_FEATURES].copy(deep=True)
    X_test_num = X_test[NUMERIC_SCALING_FEATURES].copy(deep=True)

    scalers = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
    }

    scaled_train: Dict[str, pd.DataFrame] = {}
    scaled_test: Dict[str, pd.DataFrame] = {}
    scaler_stats: Dict[str, Any] = {}

    for key, scaler in scalers.items():
        tr_arr = scaler.fit_transform(X_train_num)
        te_arr = scaler.transform(X_test_num)
        tr_df = pd.DataFrame(tr_arr, columns=NUMERIC_SCALING_FEATURES, index=X_train_num.index)
        te_df = pd.DataFrame(te_arr, columns=NUMERIC_SCALING_FEATURES, index=X_test_num.index)
        scaled_train[key] = tr_df
        scaled_test[key] = te_df
        scaler_stats[key] = {
            "scaler_class": scaler.__class__.__name__,
            "fitted_on": "X_train only",
            "train_after": _summarize_numeric_df(tr_df, NUMERIC_SCALING_FEATURES),
            "test_after": _summarize_numeric_df(te_df, NUMERIC_SCALING_FEATURES),
        }

    # Explicit full-dataset leakage demonstration vs train-only fitting
    leaky_std = StandardScaler().fit(df[NUMERIC_SCALING_FEATURES])
    safe_std = scalers["standard"]
    mean_drift = {
        col: round(float(abs(leaky_m - safe_m)), 4)
        for col, leaky_m, safe_m in zip(NUMERIC_SCALING_FEATURES, leaky_std.mean_, safe_std.mean_)
    }
    leaky_mm = MinMaxScaler().fit(df[NUMERIC_SCALING_FEATURES])
    leaky_test_scaled = pd.DataFrame(
        leaky_mm.transform(X_test_num), columns=NUMERIC_SCALING_FEATURES
    )
    leakage_comparison = {
        "explanation": (
            "Fitting on the full dataset leaks test-set mean, std, min, and max into "
            "training parameters. Under train-only MinMaxScaler, unseen test extremes fall "
            "outside [0, 1]; full-dataset scaling artificially clips test bounds into [0, 1]."
        ),
        "standard_scaler_mean_drift_abs": mean_drift,
        "train_only_minmax_test_bounds": {
            c: [
                round(float(scaled_test["minmax"][c].min()), 4),
                round(float(scaled_test["minmax"][c].max()), 4),
            ]
            for c in NUMERIC_SCALING_FEATURES
        },
        "leaky_full_minmax_test_bounds": {
            c: [
                round(float(leaky_test_scaled[c].min()), 4),
                round(float(leaky_test_scaled[c].max()), 4),
            ]
            for c in NUMERIC_SCALING_FEATURES
        },
    }

    # Leakage-safe 5-fold Cross-Validation inside Pipeline
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_results: Dict[str, Any] = {}
    for key, scaler_proto in [
        ("standard", StandardScaler()),
        ("minmax", MinMaxScaler()),
        ("robust", RobustScaler()),
    ]:
        pipe = build_modeling_pipeline(scaler=scaler_proto)
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=("neg_root_mean_squared_error", "r2"),
            return_train_score=False,
        )
        cv_rmse = -scores["test_neg_root_mean_squared_error"]
        cv_r2 = scores["test_r2"]

        # Fit once on full X_train to evaluate held-out X_test honestly
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        test_rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        test_r2 = float(r2_score(y_test, preds))

        cv_results[key] = {
            "scaler": scaler_proto.__class__.__name__,
            "estimator": "Ridge(alpha=1.0)",
            "cv_folds": 5,
            "cv_rmse_mean": round(float(cv_rmse.mean()), 4),
            "cv_rmse_std": round(float(cv_rmse.std()), 4),
            "cv_r2_mean": round(float(cv_r2.mean()), 4),
            "holdout_test_rmse": round(test_rmse, 4),
            "holdout_test_r2": round(test_r2, 4),
        }

    # Persist primary fitted StandardScaler and full Pipeline
    primary_pipeline = build_modeling_pipeline(scaler=StandardScaler())
    primary_pipeline.fit(X_train, y_train)
    persisted_scaler = scalers["standard"]

    if models_dir is not None:
        models_dir = Path(models_dir)
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(persisted_scaler, models_dir / "scaler.pkl")
        joblib.dump(primary_pipeline, models_dir / "preprocessing_pipeline.pkl")

    summary: Dict[str, Any] = {
        "task_mismatch_note": (
            "Lesson title covers Train/Test Splitting & Cross-Validation while starter deliverables "
            "specify Normalisation & Scaling (models/scaler.pkl, docs/scaling_comparison.png). "
            "Both are implemented via leakage-safe splitting, Pipeline-wrapped 5-fold CV, and scaler persistence."
        ),
        "target_column": TARGET_COLUMN,
        "target_scaled": False,
        "excluded_leakage_columns": sorted(LEAKAGE_EXCLUDED_COLUMNS),
        "expected_scaler_input_features": NUMERIC_SCALING_FEATURES,
        "expected_pipeline_input_features": ALL_PREDICTOR_FEATURES,
        "split": {
            "test_size": test_size,
            "random_state": random_state,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "train_before_stats": _summarize_numeric_df(X_train_num, NUMERIC_SCALING_FEATURES),
        "scaler_comparison": scaler_stats,
        "leakage_demonstration": leakage_comparison,
        "cross_validation_and_holdout": cv_results,
    }

    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "summary": summary,
        "X_train_num": X_train_num,
        "X_test_num": X_test_num,
        "scaled_train": scaled_train,
        "scaled_test": scaled_test,
        "fitted_scaler": persisted_scaler,
        "fitted_pipeline": primary_pipeline,
    }
