"""UCI Adult Income acquisition normalization, preprocessing, and LogisticRegression pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ADULT_COLUMNS: List[str] = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

NUMERIC_FEATURES: List[str] = [
    "age",
    "fnlwgt",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]

CATEGORICAL_FEATURES: List[str] = [
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
]

ALL_FEATURE_COLUMNS: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_raw_adult_csv(raw_dir: Path) -> Path:
    """Combine official UCI adult.data and adult.test into canonical raw adult_income.csv."""
    raw_path = Path(raw_dir)
    csv_out = raw_path / "adult_income.csv"
    data_file = raw_path / "adult.data"
    test_file = raw_path / "adult.test"

    if csv_out.exists() and not (data_file.exists() and test_file.exists()):
        return csv_out
    if not data_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            f"Official UCI Adult source files missing under {raw_path}; expected adult.data and adult.test."
        )

    df_train_raw = pd.read_csv(
        data_file,
        header=None,
        names=ADULT_COLUMNS,
        skipinitialspace=True,
        dtype=str,
    )
    df_test_raw = pd.read_csv(
        test_file,
        header=None,
        names=ADULT_COLUMNS,
        skipinitialspace=True,
        skiprows=1,
        dtype=str,
    )
    combined = pd.concat([df_train_raw, df_test_raw], ignore_index=True)
    for col in combined.columns:
        combined[col] = combined[col].astype(str).str.strip()
    combined["income"] = combined["income"].str.rstrip(".")
    combined = combined.dropna(subset=["income"])
    combined = combined[combined["income"].isin([">50K", "<=50K"])].reset_index(drop=True)

    for num_col in NUMERIC_FEATURES:
        combined[num_col] = pd.to_numeric(combined[num_col], errors="raise").astype(int)

    combined.to_csv(csv_out, index=False, encoding="utf-8")
    return csv_out


def load_and_profile_adult_data(raw_dir: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load raw adult_income.csv, convert '?' placeholders, profile missingness/duplicates, and clean cleanly."""
    raw_path = Path(raw_dir)
    csv_file = raw_path / "adult_income.csv"
    if not csv_file.exists():
        csv_file = build_raw_adult_csv(raw_path)

    raw_df = pd.read_csv(csv_file, na_values=["?"], keep_default_na=True, encoding="utf-8")
    raw_shape = [int(raw_df.shape[0]), int(raw_df.shape[1])]
    missing_counts = {str(col): int(cnt) for col, cnt in raw_df.isna().sum().items() if int(cnt) > 0}
    raw_duplicates = int(raw_df.duplicated().sum())

    # Deduplicate exact rows BEFORE splitting so no duplicate respondent records leak across train/test.
    clean_df = raw_df.drop_duplicates(keep="first").reset_index(drop=True)
    clean_df["income_binary"] = (clean_df["income"].str.strip() == ">50K").astype(int)
    clean_df["sex_binary"] = (clean_df["sex"].str.strip() == "Male").astype(int)

    class_dist = {str(k): int(v) for k, v in clean_df["income"].value_counts().sort_index().items()}
    sex_dist = {str(k): int(v) for k, v in clean_df["sex"].value_counts().sort_index().items()}
    race_dist = {str(k): int(v) for k, v in clean_df["race"].value_counts().sort_index().items()}

    source_meta: Dict[str, Any] = {}
    meta_file = raw_path / "dataset_source_metadata.json"
    if meta_file.exists():
        source_meta = json.loads(meta_file.read_text(encoding="utf-8"))

    profile: Dict[str, Any] = {
        "dataset_name": "UCI Adult Income (Census Income)",
        "source_metadata": source_meta,
        "raw_shape": raw_shape,
        "raw_missing_question_mark_counts": missing_counts,
        "exact_duplicates_removed": raw_duplicates,
        "cleaned_shape": [int(clean_df.shape[0]), int(clean_df.shape[1])],
        "income_distribution": class_dist,
        "sex_distribution": sex_dist,
        "race_distribution": race_dist,
        "favorable_outcome": ">50K (income_binary=1)",
        "unfavorable_outcome": "<=50K (income_binary=0)",
        "protected_attribute": "sex (sex_binary: Male=1 privileged, Female=0 unprivileged)",
    }
    return clean_df, profile


def split_adult_data(
    clean_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Perform stratified train/test split on joint (income, sex) label before any preprocessor fitting."""
    strata = clean_df["income_binary"].astype(str) + "_" + clean_df["sex_binary"].astype(str)
    train_df, test_df = train_test_split(
        clean_df,
        test_size=test_size,
        random_state=random_state,
        stratify=strata,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    X_train = train_df[ALL_FEATURE_COLUMNS].copy()
    X_test = test_df[ALL_FEATURE_COLUMNS].copy()
    y_train = train_df["income_binary"].copy()
    y_test = test_df["income_binary"].copy()
    sex_train = train_df["sex_binary"].copy()
    sex_test = test_df["sex_binary"].copy()
    return X_train, X_test, y_train, y_test, sex_train, sex_test


def build_adult_logistic_pipeline(random_state: int = 42, max_iter: int = 1000) -> Pipeline:
    """Construct leak-free ColumnTransformer + LogisticRegression pipeline with dense matrix output."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    clf = LogisticRegression(
        max_iter=max_iter,
        solver="lbfgs",
        C=1.0,
        random_state=random_state,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])


def evaluate_binary_predictions(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, Any]:
    """Compute standard binary classification metrics and confusion matrix counts."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def train_adult_income_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sample_weight: Optional[np.ndarray] = None,
    random_state: int = 42,
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train Adult Income LogisticRegression pipeline (optionally sample-weighted) and evaluate on test."""
    pipeline = build_adult_logistic_pipeline(random_state=random_state)
    fit_kwargs: Dict[str, Any] = {}
    if sample_weight is not None:
        fit_kwargs["classifier__sample_weight"] = np.asarray(sample_weight, dtype=float)
    pipeline.fit(X_train, y_train, **fit_kwargs)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    metrics = evaluate_binary_predictions(y_test, y_pred, y_prob)

    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, target, compress=3)

    return {
        "pipeline": pipeline,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "metrics": metrics,
    }
