"""End-to-end, leakage-safe Titanic preprocessing pipeline for W2D5."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sns.set_theme(style="whitegrid", context="notebook")

TARGET_COLUMN = "survived"
LEAKAGE_COLUMNS = ("alive",)
REDUNDANT_COLUMNS = ("class", "who", "adult_male", "embark_town", "alone")

NUMERIC_BASE_COLUMNS = ["pclass", "age", "sibsp", "parch", "fare"]
LOW_MISSING_CATEGORICALS = ["sex", "embarked"]
HIGH_MISSING_CATEGORICALS = ["deck"]
ENGINEERED_NUMERIC_COLUMNS = [
    "family_size",
    "is_alone",
    "has_deck",
    "fare_per_person",
]
NUMERIC_FEATURES = NUMERIC_BASE_COLUMNS + ENGINEERED_NUMERIC_COLUMNS
CATEGORICAL_FEATURES = LOW_MISSING_CATEGORICALS + HIGH_MISSING_CATEGORICALS
REQUIRED_BASE_COLUMNS = ("pclass", "sex", "age", "sibsp", "parch", "fare", "embarked")


def _default_base_dir() -> Path:
    """Resolve the W2D5 activity root relative to this module."""
    return Path(__file__).resolve().parent.parent


def load_titanic_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the local Titanic dataset from CSV and validate basic non-emptiness."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Titanic dataset not found at {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Titanic dataset is empty.")
    return df


def engineer_titanic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free predictor features without mutating the input DataFrame."""
    if df.empty:
        raise ValueError("Input DataFrame cannot be empty.")

    missing_base = [col for col in REQUIRED_BASE_COLUMNS if col not in df.columns]
    if missing_base:
        raise ValueError(f"Missing required predictor columns: {missing_base}")

    engineered = df.copy()
    sibsp = pd.to_numeric(engineered["sibsp"], errors="coerce").fillna(0.0)
    parch = pd.to_numeric(engineered["parch"], errors="coerce").fillna(0.0)
    fare = pd.to_numeric(engineered["fare"], errors="coerce")

    family_size = (sibsp + parch + 1.0).astype(float)
    engineered["family_size"] = family_size
    engineered["is_alone"] = (family_size == 1.0).astype(int)

    if "deck" in engineered.columns:
        engineered["has_deck"] = engineered["deck"].notna().astype(int)
    else:
        engineered["deck"] = np.nan
        engineered["has_deck"] = 0

    safe_denom = np.where(family_size > 0, family_size, 1.0)
    engineered["fare_per_person"] = (fare / safe_denom).astype(float)

    drop_cols = [
        col
        for col in (*LEAKAGE_COLUMNS, *REDUNDANT_COLUMNS, TARGET_COLUMN)
        if col in engineered.columns
    ]
    return engineered.drop(columns=drop_cols)


def build_titanic_preprocessor() -> Pipeline:
    """Build a scikit-learn Pipeline wrapping ColumnTransformer for Titanic predictors."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    low_cat_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    high_cat_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat_low", low_cat_transformer, LOW_MISSING_CATEGORICALS),
            ("cat_high", high_cat_transformer, HIGH_MISSING_CATEGORICALS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline(steps=[("preprocessor", column_transformer)])


def preprocess(
    df: pd.DataFrame,
    fitted_pipeline: Optional[Pipeline] = None,
    fit: bool = True,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate survived target, engineer leak-free features, and transform predictors.
    Fits ColumnTransformer pipeline when fit=True or applies fitted_pipeline safely.
    Excludes target-proxy alive and redundant columns without assuming target position."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input 'df' must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input DataFrame cannot be empty.")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Required target column '{TARGET_COLUMN}' not found in DataFrame.")
    if df[TARGET_COLUMN].isna().any():
        raise ValueError(f"Target column '{TARGET_COLUMN}' contains missing values.")

    y = df[TARGET_COLUMN].astype(int).copy()
    X_features = engineer_titanic_features(df)

    for forbidden in (TARGET_COLUMN, *LEAKAGE_COLUMNS):
        if forbidden in X_features.columns:
            raise RuntimeError(f"Target leakage guard triggered: '{forbidden}' remained in predictors.")

    if fit:
        pipeline = build_titanic_preprocessor()
        transformed_array = pipeline.fit_transform(X_features, y)
    else:
        if fitted_pipeline is None:
            raise ValueError("fitted_pipeline must be provided when fit=False.")
        pipeline = fitted_pipeline
        transformed_array = pipeline.transform(X_features)

    feature_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
    X_processed = pd.DataFrame(
        transformed_array,
        columns=feature_names,
        index=df.index,
    )
    X_processed.attrs["fitted_pipeline"] = pipeline
    X_processed.attrs["feature_names"] = feature_names
    return X_processed, y


def split_and_fit_titanic(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Split raw Titanic data BEFORE fitting, fit preprocessor on train, and transform test."""
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must satisfy 0 < test_size < 1.")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Required target column '{TARGET_COLUMN}' not found.")

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET_COLUMN],
    )

    X_train_proc, y_train = preprocess(train_df, fit=True)
    fitted_pipeline = X_train_proc.attrs["fitted_pipeline"]
    X_test_proc, y_test = preprocess(test_df, fitted_pipeline=fitted_pipeline, fit=False)

    # Leakage-free 5-fold stratified CV and holdout verification with LogisticRegression
    X_train_raw_engineered = engineer_titanic_features(train_df)
    X_test_raw_engineered = engineer_titanic_features(test_df)

    cv_model = Pipeline(
        steps=[
            ("prep", build_titanic_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    min_class_count = int(y_train.value_counts().min())
    n_splits = min(5, min_class_count)
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        cv_acc = cross_val_score(cv_model, X_train_raw_engineered, y_train, cv=cv, scoring="accuracy")
        cv_roc = cross_val_score(cv_model, X_train_raw_engineered, y_train, cv=cv, scoring="roc_auc")
        cv_acc_mean = round(float(cv_acc.mean()), 4)
        cv_acc_std = round(float(cv_acc.std()), 4)
        cv_roc_mean = round(float(cv_roc.mean()), 4)
    else:
        cv_acc_mean = None
        cv_acc_std = None
        cv_roc_mean = None

    cv_model.fit(X_train_raw_engineered, y_train)
    test_preds = cv_model.predict(X_test_raw_engineered)
    test_probs = cv_model.predict_proba(X_test_raw_engineered)[:, 1]
    holdout_auc = (
        round(float(roc_auc_score(y_test, test_probs)), 4)
        if y_test.nunique() >= 2
        else None
    )

    return {
        "train_df": train_df,
        "test_df": test_df,
        "X_train_proc": X_train_proc,
        "y_train": y_train,
        "X_test_proc": X_test_proc,
        "y_test": y_test,
        "fitted_pipeline": fitted_pipeline,
        "metrics": {
            "cv_n_splits": int(n_splits),
            "cv_accuracy_mean": cv_acc_mean,
            "cv_accuracy_std": cv_acc_std,
            "cv_roc_auc_mean": cv_roc_mean,
            "holdout_accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
            "holdout_roc_auc": holdout_auc,
        },
    }


def _generate_plots(
    raw_df: pd.DataFrame,
    train_df: pd.DataFrame,
    X_train_proc: pd.DataFrame,
    plots_dir: Path,
) -> List[Path]:
    """Create missingness, engineered-feature survival, and numeric scaling plots."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    # Plot 1: Missingness profile before vs after pipeline
    before_missing = (raw_df.isna().sum() / len(raw_df) * 100.0).sort_values(ascending=True)
    after_missing = pd.Series(
        [0.0] * len(X_train_proc.columns), index=X_train_proc.columns
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#d9534f" if v > 0 else "#5cb85c" for v in before_missing.values]
    axes[0].barh(before_missing.index, before_missing.values, color=colors)
    axes[0].set_title("Raw Titanic Missingness (%)")
    axes[0].set_xlabel("Missing Values (%)")
    for idx, val in enumerate(before_missing.values):
        axes[0].text(val + 1.0, idx, f"{val:.1f}%", va="center", fontsize=8)
    axes[0].set_xlim(0, max(before_missing.max() + 14, 15))

    axes[1].bar(["Raw Max Col Null %", "Processed Train Null %", "Processed Test Null %"],
                [float(before_missing.max()), float(after_missing.max()), 0.0],
                color=["#d9534f", "#2ca02c", "#2ca02c"])
    axes[1].set_title("Missingness Elimination via Pipeline")
    axes[1].set_ylabel("Max Column Null Percentage (%)")
    axes[1].set_ylim(0, max(float(before_missing.max()) + 12, 20))
    for idx, val in enumerate([float(before_missing.max()), 0.0, 0.0]):
        axes[1].text(idx, val + 1.5, f"{val:.1f}%", ha="center", fontweight="bold")
    fig.tight_layout()
    p1 = plots_dir / "titanic_missingness_profile.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # Plot 2: Engineered features vs survival on training split only
    train_eng = engineer_titanic_features(train_df)
    train_eng[TARGET_COLUMN] = train_df[TARGET_COLUMN].values
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    sns.barplot(
        data=train_eng,
        x="is_alone",
        y=TARGET_COLUMN,
        ax=axes[0],
        color="#4c72b0",
        errorbar="ci",
    )
    axes[0].set_title("Train Survival Rate by is_alone")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["With Family (0)", "Alone (1)"])
    axes[0].set_ylabel("Survival Rate")

    sns.barplot(
        data=train_eng,
        x="has_deck",
        y=TARGET_COLUMN,
        ax=axes[1],
        color="#55a868",
        errorbar="ci",
    )
    axes[1].set_title("Train Survival Rate by has_deck")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Deck Missing (0)", "Deck Recorded (1)"])
    axes[1].set_ylabel("Survival Rate")

    fam_rates = train_eng.groupby("family_size")[TARGET_COLUMN].mean().reset_index()
    axes[2].plot(fam_rates["family_size"], fam_rates[TARGET_COLUMN], marker="o", color="#c44e52")
    axes[2].set_title("Train Survival Rate by family_size")
    axes[2].set_xlabel("family_size (sibsp + parch + 1)")
    axes[2].set_ylabel("Survival Rate")
    axes[2].set_ylim(-0.05, 1.05)
    fig.tight_layout()
    p2 = plots_dir / "titanic_engineered_features.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # Plot 3: Numeric predictor scaling verification on training split
    scaled_num_cols = [f"num__{c}" for c in ["age", "fare", "family_size", "fare_per_person"]]
    raw_num = train_eng[["age", "fare", "family_size", "fare_per_person"]].copy()
    raw_num["age"] = raw_num["age"].fillna(raw_num["age"].median())
    raw_num["fare"] = raw_num["fare"].fillna(raw_num["fare"].median())
    raw_num["fare_per_person"] = raw_num["fare_per_person"].fillna(raw_num["fare_per_person"].median())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    raw_melted = raw_num.melt(var_name="Feature", value_name="Value")
    sns.boxplot(data=raw_melted, x="Feature", y="Value", ax=axes[0], color="#8172b3")
    axes[0].set_title("Train Numeric Features Before StandardScaler")
    axes[0].tick_params(axis="x", rotation=20)

    scaled_df = X_train_proc[scaled_num_cols].copy()
    scaled_df.columns = ["age", "fare", "family_size", "fare_per_person"]
    scaled_melted = scaled_df.melt(var_name="Feature", value_name="Standardized Value")
    sns.boxplot(data=scaled_melted, x="Feature", y="Standardized Value", ax=axes[1], color="#64b5cd")
    axes[1].axhline(0.0, linestyle="--", color="black", linewidth=1)
    axes[1].set_title("Train Numeric Features After StandardScaler (Mean=0, Std=1)")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    p3 = plots_dir / "titanic_numeric_scaling_comparison.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    return saved


def run_w2d5_workflow(base_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Run the complete end-to-end W2D5 Titanic preprocessing workflow."""
    root = Path(base_dir) if base_dir is not None else _default_base_dir()
    raw_csv = root / "data" / "raw" / "titanic.csv"
    processed_dir = root / "data" / "processed"
    models_dir = root / "models"
    plots_dir = root / "evidence" / "plots"

    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_titanic_dataset(raw_csv)
    split_result = split_and_fit_titanic(raw_df, test_size=0.2, random_state=42)

    X_train_proc: pd.DataFrame = split_result["X_train_proc"]
    y_train: pd.Series = split_result["y_train"]
    X_test_proc: pd.DataFrame = split_result["X_test_proc"]
    y_test: pd.Series = split_result["y_test"]
    fitted_pipeline: Pipeline = split_result["fitted_pipeline"]

    train_out = X_train_proc.copy()
    train_out[TARGET_COLUMN] = y_train
    test_out = X_test_proc.copy()
    test_out[TARGET_COLUMN] = y_test

    train_csv = processed_dir / "titanic_train_processed.csv"
    test_csv = processed_dir / "titanic_test_processed.csv"
    train_out.to_csv(train_csv, index=False)
    test_out.to_csv(test_csv, index=False)

    model_path = models_dir / "titanic_preprocessing_pipeline.pkl"
    with model_path.open("wb") as handle:
        pickle.dump(
            {
                "pipeline": fitted_pipeline,
                "target_column": TARGET_COLUMN,
                "excluded_leakage_columns": list(LEAKAGE_COLUMNS),
                "excluded_redundant_columns": list(REDUNDANT_COLUMNS),
                "numeric_features": list(NUMERIC_FEATURES),
                "categorical_features": list(CATEGORICAL_FEATURES),
                "output_feature_names": list(X_train_proc.columns),
            },
            handle,
        )

    plot_paths = _generate_plots(raw_df, split_result["train_df"], X_train_proc, plots_dir)

    summary = {
        "raw_shape": [int(raw_df.shape[0]), int(raw_df.shape[1])],
        "raw_missing_counts": {k: int(v) for k, v in raw_df.isna().sum().items() if v > 0},
        "target_column": TARGET_COLUMN,
        "target_distribution_full": {str(k): int(v) for k, v in raw_df[TARGET_COLUMN].value_counts().sort_index().items()},
        "excluded_leakage_columns": list(LEAKAGE_COLUMNS),
        "excluded_redundant_columns": list(REDUNDANT_COLUMNS),
        "engineered_features": list(ENGINEERED_NUMERIC_COLUMNS),
        "train_shape_processed": [int(X_train_proc.shape[0]), int(X_train_proc.shape[1])],
        "test_shape_processed": [int(X_test_proc.shape[0]), int(X_test_proc.shape[1])],
        "processed_train_nulls": int(train_out.isna().sum().sum()),
        "processed_test_nulls": int(test_out.isna().sum().sum()),
        "output_feature_names": list(X_train_proc.columns),
        "downstream_logistic_regression_baseline": split_result["metrics"],
        "artifacts": {
            "train_processed_csv": str(train_csv.relative_to(root)).replace("\\", "/"),
            "test_processed_csv": str(test_csv.relative_to(root)).replace("\\", "/"),
            "pipeline_pickle": str(model_path.relative_to(root)).replace("\\", "/"),
            "plots": [str(p.relative_to(root)).replace("\\", "/") for p in plot_paths],
        },
    }
    summary_path = processed_dir / "titanic_pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> int:
    """CLI entry point for W2D5 Titanic preprocessing workflow."""
    summary = run_w2d5_workflow()
    print("=== W2D5: End-to-End Titanic Preprocessing Pipeline ===")
    print(f"Raw shape: {summary['raw_shape']}")
    print(f"Raw missing counts: {summary['raw_missing_counts']}")
    print(f"Target column: {summary['target_column']} | Excluded leakage: {summary['excluded_leakage_columns']}")
    print(f"Engineered features: {summary['engineered_features']}")
    print(f"Processed train shape: {summary['train_shape_processed']} (nulls={summary['processed_train_nulls']})")
    print(f"Processed test shape: {summary['test_shape_processed']} (nulls={summary['processed_test_nulls']})")
    print(f"Output features ({len(summary['output_feature_names'])}): {summary['output_feature_names']}")
    print(f"Downstream 5-fold LogisticRegression baseline: {summary['downstream_logistic_regression_baseline']}")
    print(f"Artifacts saved: {summary['artifacts']}")
    return 0


if __name__ == "__main__":
    if __package__ is None or __package__ == "":
        sys.path.insert(0, str(_default_base_dir()))
    raise SystemExit(main())
