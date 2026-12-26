"""W3D5 Learning & Tuning: GridSearchCV, RandomizedSearchCV, and Tuned vs Untuned comparisons."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def _resolve_sibling_roots() -> tuple[Path, Path]:
    base = Path(__file__).resolve().parents[2]
    return base / "W2D5", base / "W3D4"


def _load_w2d5_helpers():
    w2d5_root, _ = _resolve_sibling_roots()
    if str(w2d5_root) not in sys.path:
        sys.path.insert(0, str(w2d5_root))
    from preprocessing.pipeline import TARGET_COLUMN, load_titanic_dataset, preprocess

    return w2d5_root, TARGET_COLUMN, load_titanic_dataset, preprocess


def run_hyperparameter_tuning(
    base_dir: Path,
    w3d4_results_path: Path | None = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run GridSearchCV & RandomizedSearchCV on Breast Cancer and Titanic train split, compare vs untuned."""
    plots_dir = base_dir / "evidence" / "plots"
    models_dir = base_dir / "models"
    plots_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Part A: Learning Exercise on Breast Cancer (569 x 30)
    bc = load_breast_cancer(as_frame=True)
    X_bc_tr, X_bc_te, y_bc_tr, y_bc_te = train_test_split(
        bc.data, bc.target, test_size=0.2, random_state=random_state, stratify=bc.target
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    untuned_svm = Pipeline([("scaler", StandardScaler()), ("svm", SVC(random_state=random_state))]).fit(X_bc_tr, y_bc_tr)
    untuned_knn = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())]).fit(X_bc_tr, y_bc_tr)

    svm_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("svm", SVC(random_state=random_state))]),
        param_grid={"svm__C": [0.1, 1.0, 10.0], "svm__gamma": ["scale", 0.01, 0.001], "svm__kernel": ["rbf", "linear"]},
        cv=cv,
        scoring="roc_auc",
        n_jobs=1,
    ).fit(X_bc_tr, y_bc_tr)

    svm_rand = RandomizedSearchCV(
        Pipeline([("scaler", StandardScaler()), ("svm", SVC(random_state=random_state))]),
        param_distributions={"svm__C": loguniform(0.05, 50.0), "svm__gamma": ["scale", 0.05, 0.01, 0.001], "svm__kernel": ["rbf", "linear"]},
        n_iter=10,
        cv=cv,
        scoring="roc_auc",
        random_state=random_state,
        n_jobs=1,
    ).fit(X_bc_tr, y_bc_tr)

    knn_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())]),
        param_grid={"knn__n_neighbors": [3, 5, 7, 9, 13], "knn__weights": ["uniform", "distance"], "knn__metric": ["euclidean", "manhattan"]},
        cv=cv,
        scoring="roc_auc",
        n_jobs=1,
    ).fit(X_bc_tr, y_bc_tr)

    knn_rand = RandomizedSearchCV(
        Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())]),
        param_distributions={"knn__n_neighbors": randint(2, 20), "knn__weights": ["uniform", "distance"], "knn__p": [1, 2]},
        n_iter=10,
        cv=cv,
        scoring="roc_auc",
        random_state=random_state,
        n_jobs=1,
    ).fit(X_bc_tr, y_bc_tr)

    bc_comparison = {
        "SVM_Untuned_Test_Acc": round(float(accuracy_score(y_bc_te, untuned_svm.predict(X_bc_te))), 4),
        "SVM_GridSearch_CV_AUC": round(float(svm_grid.best_score_), 4),
        "SVM_GridSearch_Test_Acc": round(float(accuracy_score(y_bc_te, svm_grid.predict(X_bc_te))), 4),
        "SVM_RandomSearch_Test_Acc": round(float(accuracy_score(y_bc_te, svm_rand.predict(X_bc_te))), 4),
        "KNN_Untuned_Test_Acc": round(float(accuracy_score(y_bc_te, untuned_knn.predict(X_bc_te))), 4),
        "KNN_GridSearch_CV_AUC": round(float(knn_grid.best_score_), 4),
        "KNN_GridSearch_Test_Acc": round(float(accuracy_score(y_bc_te, knn_grid.predict(X_bc_te))), 4),
        "KNN_RandomSearch_Test_Acc": round(float(accuracy_score(y_bc_te, knn_rand.predict(X_bc_te))), 4),
        "SVM_best_params": svm_grid.best_params_,
        "KNN_best_params": knn_grid.best_params_,
    }

    # Part B: Train-only CV tuning on Titanic split (zero test contamination)
    w2d5_root, target_col, load_titanic_dataset, preprocess = _load_w2d5_helpers()
    _, w3d4_root = _resolve_sibling_roots()
    prior_file = w3d4_results_path if w3d4_results_path is not None else (w3d4_root / "models" / "results.csv")
    if not prior_file.exists():
        raise FileNotFoundError(f"Expected W3D4 results CSV at {prior_file}")

    raw_df = load_titanic_dataset(w2d5_root / "data" / "raw" / "titanic.csv")
    train_df, test_df = train_test_split(raw_df, test_size=0.2, random_state=random_state, stratify=raw_df[target_col])
    X_tr, y_tr = preprocess(train_df, fit=True)
    fitted_prep = X_tr.attrs["fitted_pipeline"]
    X_te, y_te = preprocess(test_df, fitted_pipeline=fitted_prep, fit=False)

    titanic_svm_gs = GridSearchCV(
        SVC(random_state=random_state),
        param_grid={"C": [0.1, 0.5, 1.0, 2.0, 5.0], "gamma": ["scale", 0.05, 0.01], "kernel": ["rbf", "linear"]},
        cv=cv,
        scoring="roc_auc",
        n_jobs=1,
    ).fit(X_tr, y_tr)
    titanic_knn_gs = GridSearchCV(
        KNeighborsClassifier(),
        param_grid={"n_neighbors": [5, 7, 9, 11, 15], "weights": ["uniform", "distance"]},
        cv=cv,
        scoring="roc_auc",
        n_jobs=1,
    ).fit(X_tr, y_tr)

    svm_scores = titanic_svm_gs.decision_function(X_te)
    svm_preds = titanic_svm_gs.predict(X_te)
    knn_probs = titanic_knn_gs.predict_proba(X_te)[:, 1]
    knn_preds = titanic_knn_gs.predict(X_te)

    tuned_rows = []
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    titanic_tuned = {
        "SVC_GridSearchCV_Tuned": {
            "best_params": titanic_svm_gs.best_params_,
            "cv_roc_auc": round(float(titanic_svm_gs.best_score_), 4),
            "roc_auc": round(float(roc_auc_score(y_te, svm_scores)), 4),
            "accuracy": round(float(accuracy_score(y_te, svm_preds)), 4),
            "f1": round(float(f1_score(y_te, svm_preds)), 4),
        },
        "KNN_GridSearchCV_Tuned": {
            "best_params": titanic_knn_gs.best_params_,
            "cv_roc_auc": round(float(titanic_knn_gs.best_score_), 4),
            "roc_auc": round(float(roc_auc_score(y_te, knn_probs)), 4),
            "accuracy": round(float(accuracy_score(y_te, knn_preds)), 4),
            "f1": round(float(f1_score(y_te, knn_preds)), 4),
        },
    }
    for m_name, vals in titanic_tuned.items():
        for k in ("roc_auc", "accuracy", "f1"):
            tuned_rows.append({"model_name": m_name, "metric_name": k, "score": vals[k], "date": run_date})

    prior_df = pd.read_csv(prior_file)
    prior_df = prior_df[~prior_df["model_name"].isin(titanic_tuned.keys())]
    merged_df = pd.concat([prior_df, pd.DataFrame(tuned_rows)], ignore_index=True)
    results_path = models_dir / "results.csv"
    merged_df.to_csv(results_path, index=False)

    # Plot tuned vs untuned comparison (Breast Cancer + Titanic)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    bc_labels = ["SVM Untuned", "SVM Grid", "SVM Rand", "KNN Untuned", "KNN Grid", "KNN Rand"]
    bc_vals = [
        bc_comparison["SVM_Untuned_Test_Acc"],
        bc_comparison["SVM_GridSearch_Test_Acc"],
        bc_comparison["SVM_RandomSearch_Test_Acc"],
        bc_comparison["KNN_Untuned_Test_Acc"],
        bc_comparison["KNN_GridSearch_Test_Acc"],
        bc_comparison["KNN_RandomSearch_Test_Acc"],
    ]
    axes[0].bar(bc_labels, bc_vals, color=["#8c8c8c", "#2ca02c", "#55a868", "#8c8c8c", "#4c72b0", "#64b5cd"])
    axes[0].set_ylim(0.90, 1.01)
    axes[0].set_title("Breast Cancer: Tuned vs Untuned Test Accuracy")
    axes[0].set_ylabel("Accuracy")
    axes[0].tick_params(axis="x", rotation=20)
    for idx, val in enumerate(bc_vals):
        axes[0].text(idx, val + 0.002, f"{val:.4f}", ha="center", fontsize=8.5, fontweight="bold")

    ti_pivot = merged_df[merged_df["metric_name"] == "roc_auc"].sort_values("score", ascending=True)
    axes[1].barh(ti_pivot["model_name"], ti_pivot["score"], color="#4c72b0")
    axes[1].set_xlim(0.70, 0.90)
    axes[1].set_title("Titanic Holdout ROC-AUC Across All Tuned & Untuned Models")
    axes[1].set_xlabel("Holdout ROC-AUC")
    for idx, val in enumerate(ti_pivot["score"].values):
        axes[1].text(val + 0.002, idx, f"{val:.4f}", va="center", fontsize=8.5)
    fig.tight_layout()
    plot_path = plots_dir / "w3d5_tuned_vs_untuned.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "breast_cancer_tuning": bc_comparison,
        "titanic_tuning": titanic_tuned,
        "results_csv": str(results_path),
        "plot": str(plot_path),
    }
