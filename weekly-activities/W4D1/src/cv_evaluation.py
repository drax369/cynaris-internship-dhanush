"""W4D1 Core Evaluation: Leakage-safe Stratified 5-Fold CV, Learning Curves & PR/ROC-AUC."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    auc,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import Pipeline


def resolve_sibling_paths() -> Dict[str, Path]:
    """Locate sibling read-only Week 2 / Week 3 artifacts cleanly without hardcoding."""
    wa_root = Path(__file__).resolve().parents[2]
    return {
        "w2d5": wa_root / "W2D5",
        "w3d4": wa_root / "W3D4",
        "w3d5": wa_root / "W3D5",
    }


def _ensure_w3d4_unpickle_symbol(w3d4_root: Path) -> None:
    """Register W3D4 src.model_selection_final cleanly without shadowing W4D1's src package."""
    mod_name = "src.model_selection_final"
    if mod_name in sys.modules:
        return
    src_file = w3d4_root / "src" / "model_selection_final.py"
    if not src_file.exists():
        raise FileNotFoundError(f"Expected W3D4 helper module at {src_file}")
    spec = importlib.util.spec_from_file_location(mod_name, str(src_file))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec for {src_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    if "src" in sys.modules:
        setattr(sys.modules["src"], "model_selection_final", module)
    spec.loader.exec_module(module)


def load_w3d4_best_model(w3d4_dir: Path | None = None) -> Pipeline:
    """Load W3D4/models/best_model.pkl and verify its end-to-end Pipeline input contract."""
    paths = resolve_sibling_paths()
    w3d4_root = Path(w3d4_dir) if w3d4_dir is not None else paths["w3d4"]
    w2d5_root = paths["w2d5"]

    if str(w2d5_root) not in sys.path:
        sys.path.insert(0, str(w2d5_root))
    _ensure_w3d4_unpickle_symbol(w3d4_root)

    model_path = w3d4_root / "models" / "best_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Expected W3D4 best_model.pkl at {model_path}")

    model = joblib.load(model_path)
    if not isinstance(model, Pipeline):
        raise TypeError(f"Expected sklearn Pipeline in best_model.pkl, got {type(model)}")

    expected_steps = {"feature_engineering", "preprocessor", "classifier"}
    if not expected_steps.issubset(set(model.named_steps.keys())):
        raise ValueError(f"Unexpected pipeline steps: {list(model.named_steps.keys())}")
    return model


def load_project_dataset(w2d5_dir: Path | None = None) -> pd.DataFrame:
    """Load raw Titanic dataset via W2D5 without modifying source artifacts."""
    paths = resolve_sibling_paths()
    w2d5_root = Path(w2d5_dir) if w2d5_dir is not None else paths["w2d5"]
    if str(w2d5_root) not in sys.path:
        sys.path.insert(0, str(w2d5_root))
    from preprocessing.pipeline import load_titanic_dataset

    return load_titanic_dataset(w2d5_root / "data" / "raw" / "titanic.csv")


def run_cv_and_learning_curve(
    raw_df: pd.DataFrame,
    base_pipeline: Pipeline,
    target_col: str = "survived",
    test_size: float = 0.2,
    n_splits: int = 5,
    n_learning_curve_sizes: int = 8,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run stratified 5-fold CV and 8-size learning curve strictly on the training partition."""
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be strictly between 0 and 1.")
    if target_col not in raw_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")
    if raw_df[target_col].isna().any():
        raise ValueError(f"Target column '{target_col}' contains missing values.")

    # Partition training vs untouched holdout set identically to Week 3 (80/20 stratified)
    train_df, test_df = train_test_split(
        raw_df,
        test_size=test_size,
        random_state=random_state,
        stratify=raw_df[target_col],
    )

    # Pass raw predictor columns (target & proxy excluded inside pipeline feature_engineering too;
    # dropping target explicitly ensures zero chance y leaks into estimator inputs)
    X_train_raw = train_df.drop(columns=[target_col]).copy()
    y_train = train_df[target_col].astype(int).copy()

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    scoring_metrics = {
        "accuracy": "accuracy",
        "roc_auc": "roc_auc",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }

    cv_out = cross_validate(
        clone(base_pipeline),
        X_train_raw,
        y_train,
        cv=cv,
        scoring=scoring_metrics,
        return_train_score=True,
        n_jobs=1,
    )

    oof_probs = cross_val_predict(
        clone(base_pipeline),
        X_train_raw,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    fold_accuracy = [round(float(x), 4) for x in cv_out["test_accuracy"]]
    fold_roc_auc = [round(float(x), 4) for x in cv_out["test_roc_auc"]]
    fold_precision = [round(float(x), 4) for x in cv_out["test_precision"]]
    fold_recall = [round(float(x), 4) for x in cv_out["test_recall"]]
    fold_f1 = [round(float(x), 4) for x in cv_out["test_f1"]]

    # 8-point stratified learning curve on accuracy and ROC-AUC strictly on X_train_raw
    size_grid = np.linspace(0.1, 1.0, n_learning_curve_sizes)
    train_sizes_abs, lc_train_acc, lc_val_acc = learning_curve(
        clone(base_pipeline),
        X_train_raw,
        y_train,
        cv=cv,
        train_sizes=size_grid,
        scoring="accuracy",
        n_jobs=1,
    )
    _, lc_train_auc, lc_val_auc = learning_curve(
        clone(base_pipeline),
        X_train_raw,
        y_train,
        cv=cv,
        train_sizes=size_grid,
        scoring="roc_auc",
        n_jobs=1,
    )

    fpr, tpr, _ = roc_curve(y_train, oof_probs)
    prec_curve, rec_curve, _ = precision_recall_curve(y_train, oof_probs)
    oof_pr_auc = float(auc(rec_curve, prec_curve))

    return {
        "train_rows": int(len(train_df)),
        "untouched_holdout_rows": int(len(test_df)),
        "n_splits": int(n_splits),
        "pipeline_input_contract": "Raw Titanic DataFrame (with feature_engineering + preprocessor fitted inside every CV fold)",
        "pipeline_steps": list(base_pipeline.named_steps.keys()),
        "classifier": str(base_pipeline.named_steps["classifier"]),
        "fold_scores": {
            "accuracy": fold_accuracy,
            "roc_auc": fold_roc_auc,
            "precision": fold_precision,
            "recall": fold_recall,
            "f1": fold_f1,
        },
        "cv_summary": {
            "cv_accuracy_mean": round(float(np.mean(cv_out["test_accuracy"])), 4),
            "cv_accuracy_std": round(float(np.std(cv_out["test_accuracy"])), 4),
            "cv_roc_auc_mean": round(float(np.mean(cv_out["test_roc_auc"])), 4),
            "cv_roc_auc_std": round(float(np.std(cv_out["test_roc_auc"])), 4),
            "cv_precision_mean": round(float(np.mean(cv_out["test_precision"])), 4),
            "cv_precision_std": round(float(np.std(cv_out["test_precision"])), 4),
            "cv_recall_mean": round(float(np.mean(cv_out["test_recall"])), 4),
            "cv_recall_std": round(float(np.std(cv_out["test_recall"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_out["test_f1"])), 4),
            "cv_f1_std": round(float(np.std(cv_out["test_f1"])), 4),
            "oof_pr_auc": round(oof_pr_auc, 4),
        },
        "learning_curve": {
            "train_sizes": [int(s) for s in train_sizes_abs],
            "train_acc_mean": [round(float(x), 4) for x in lc_train_acc.mean(axis=1)],
            "train_acc_std": [round(float(x), 4) for x in lc_train_acc.std(axis=1)],
            "val_acc_mean": [round(float(x), 4) for x in lc_val_acc.mean(axis=1)],
            "val_acc_std": [round(float(x), 4) for x in lc_val_acc.std(axis=1)],
            "train_auc_mean": [round(float(x), 4) for x in lc_train_auc.mean(axis=1)],
            "val_auc_mean": [round(float(x), 4) for x in lc_val_auc.mean(axis=1)],
        },
        "_arrays_for_plotting": {
            "fpr": fpr,
            "tpr": tpr,
            "prec_curve": prec_curve,
            "rec_curve": rec_curve,
            "lc_train_auc_std": lc_train_auc.std(axis=1),
            "lc_val_auc_std": lc_val_auc.std(axis=1),
        },
    }


def save_learning_curve_plots(result: Dict[str, Any], dest_paths: List[Path]) -> None:
    """Plot 8-size Stratified 5-Fold Learning Curves (Accuracy + ROC-AUC) and save to target paths."""
    lc = result["learning_curve"]
    arr = result["_arrays_for_plotting"]
    sizes = np.array(lc["train_sizes"])

    tr_acc = np.array(lc["train_acc_mean"])
    tr_acc_sd = np.array(lc["train_acc_std"])
    va_acc = np.array(lc["val_acc_mean"])
    va_acc_sd = np.array(lc["val_acc_std"])

    tr_auc = np.array(lc["train_auc_mean"])
    tr_auc_sd = np.array(arr["lc_train_auc_std"])
    va_auc = np.array(lc["val_auc_mean"])
    va_auc_sd = np.array(arr["lc_val_auc_std"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(sizes, tr_acc, "o-", color="#4c72b0", label="Training Accuracy")
    axes[0].fill_between(sizes, tr_acc - tr_acc_sd, tr_acc + tr_acc_sd, alpha=0.15, color="#4c72b0")
    axes[0].plot(sizes, va_acc, "s-", color="#55a868", label="5-Fold CV Validation Accuracy")
    axes[0].fill_between(sizes, va_acc - va_acc_sd, va_acc + va_acc_sd, alpha=0.15, color="#55a868")
    axes[0].set_title("Learning Curve (Accuracy) — LogisticRegression Pipeline")
    axes[0].set_xlabel("Training Examples")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.65, 0.95)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="lower right")

    axes[1].plot(sizes, tr_auc, "o-", color="#8172b3", label="Training ROC-AUC")
    axes[1].fill_between(sizes, tr_auc - tr_auc_sd, tr_auc + tr_auc_sd, alpha=0.15, color="#8172b3")
    axes[1].plot(sizes, va_auc, "s-", color="#c44e52", label="5-Fold CV Validation ROC-AUC")
    axes[1].fill_between(sizes, va_auc - va_auc_sd, va_auc + va_auc_sd, alpha=0.15, color="#c44e52")
    axes[1].set_title("Learning Curve (ROC-AUC) — LogisticRegression Pipeline")
    axes[1].set_xlabel("Training Examples")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_ylim(0.70, 0.95)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    for p in dest_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_cv_metrics_and_curves_plot(result: Dict[str, Any], dest_path: Path) -> None:
    """Plot fold-by-fold CV Precision/Recall/ROC-AUC/Accuracy plus OOF ROC and PR curves."""
    folds = result["fold_scores"]
    arr = result["_arrays_for_plotting"]
    summary = result["cv_summary"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    x = np.arange(1, len(folds["accuracy"]) + 1)
    width = 0.20
    axes[0].bar(x - 1.5 * width, folds["accuracy"], width, label="Accuracy", color="#4c72b0")
    axes[0].bar(x - 0.5 * width, folds["precision"], width, label="Precision", color="#55a868")
    axes[0].bar(x + 0.5 * width, folds["recall"], width, label="Recall", color="#dd8452")
    axes[0].bar(x + 1.5 * width, folds["roc_auc"], width, label="ROC-AUC", color="#8172b3")
    axes[0].set_title("Stratified 5-Fold CV Scores by Fold")
    axes[0].set_xlabel("CV Fold")
    axes[0].set_ylabel("Score")
    axes[0].set_xticks(x)
    axes[0].set_ylim(0.5, 1.0)
    axes[0].legend(fontsize=8, loc="lower right")

    axes[1].plot(arr["fpr"], arr["tpr"], color="#8172b3", linewidth=2.2, label=f"Mean CV ROC-AUC = {summary['cv_roc_auc_mean']:.4f}")
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Chance")
    axes[1].set_title("Out-of-Fold ROC Curve (Train 5-Fold CV)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].legend(loc="lower right", fontsize=8.5)

    axes[2].plot(arr["rec_curve"], arr["prec_curve"], color="#55a868", linewidth=2.2, label=f"OOF PR-AUC = {summary['oof_pr_auc']:.4f}")
    axes[2].set_title("Out-of-Fold Precision-Recall Curve")
    axes[2].set_xlabel("Recall")
    axes[2].set_ylabel("Precision")
    axes[2].set_xlim(0.0, 1.02)
    axes[2].set_ylim(0.0, 1.05)
    axes[2].legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
