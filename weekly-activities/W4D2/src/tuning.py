"""W4D2 Hyperparameter Tuning: Leakage-safe RandomizedSearchCV comparing LogisticRegression & RandomForest."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer


def resolve_sibling_paths() -> Dict[str, Path]:
    """Locate sibling read-only W2D5, W3D4, and W4D1 directories."""
    wa_root = Path(__file__).resolve().parents[2]
    return {
        "w2d5": wa_root / "W2D5",
        "w3d4": wa_root / "W3D4",
        "w4d1": wa_root / "W4D1",
    }


def _import_w2d5_preprocessing():
    w2d5_root = resolve_sibling_paths()["w2d5"]
    if str(w2d5_root) not in sys.path:
        sys.path.insert(0, str(w2d5_root))
    from preprocessing.pipeline import (
        TARGET_COLUMN,
        build_titanic_preprocessor,
        engineer_titanic_features,
        load_titanic_dataset,
    )

    return TARGET_COLUMN, build_titanic_preprocessor, engineer_titanic_features, load_titanic_dataset


def get_search_spaces() -> Dict[str, Dict[str, List[Any]]]:
    """Return validated 4-parameter search spaces (2-3 candidates each) for LogisticRegression and RandomForest."""
    return {
        "LogisticRegression": {
            "classifier__C": [0.1, 1.0, 10.0],
            "classifier__l1_ratio": [0.0, 0.5, 1.0],
            "classifier__class_weight": [None, "balanced"],
            "classifier__fit_intercept": [True, False],
        },
        "RandomForestClassifier": {
            "classifier__n_estimators": [100, 200, 400],
            "classifier__max_depth": [4, 6, 10],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
        },
    }


def build_tunable_pipeline(estimator: Any) -> Pipeline:
    """Build an end-to-end Pipeline accepting raw Titanic DataFrames and fitting preprocessing inside every fold."""
    _, build_titanic_preprocessor, engineer_titanic_features, _ = _import_w2d5_preprocessing()
    prep = build_titanic_preprocessor()
    return Pipeline(
        steps=[
            ("feature_engineering", FunctionTransformer(engineer_titanic_features, validate=False)),
            ("preprocessor", prep.named_steps["preprocessor"]),
            ("classifier", estimator),
        ]
    )


def load_tuned_model(model_path: Path) -> Pipeline:
    """Load saved tuned_model.pkl ensuring W2D5 preprocessing module is importable."""
    _import_w2d5_preprocessing()
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing serialized tuned model at {path}")
    loaded = joblib.load(path)
    if not isinstance(loaded, Pipeline):
        raise TypeError(f"Expected Pipeline in {path}, got {type(loaded)}")
    return loaded


def run_hyperparameter_tuning_workflow(
    raw_df: pd.DataFrame,
    baseline_results_df: pd.DataFrame,
    target_col: str = "survived",
    test_size: float = 0.2,
    n_iter: int = 20,
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Tune LogisticRegression & RandomForest with RandomizedSearchCV strictly on train split, select by CV ROC-AUC."""
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be strictly between 0 and 1.")
    if target_col not in raw_df.columns:
        raise ValueError(f"Target column '{target_col}' missing from dataset.")
    if raw_df[target_col].isna().any():
        raise ValueError(f"Target column '{target_col}' contains missing values.")

    # Split strictly BEFORE any CV fitting or preprocessing
    train_df, test_df = train_test_split(
        raw_df,
        test_size=test_size,
        random_state=random_state,
        stratify=raw_df[target_col],
    )

    X_train_raw = train_df.drop(columns=[target_col]).copy()
    y_train = train_df[target_col].astype(int).copy()
    X_test_raw = test_df.drop(columns=[target_col]).copy()
    y_test = test_df[target_col].astype(int).copy()

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    spaces = get_search_spaces()

    estimators = {
        "LogisticRegression": LogisticRegression(solver="saga", max_iter=5000, random_state=random_state),
        "RandomForestClassifier": RandomForestClassifier(random_state=random_state),
    }

    search_summaries: Dict[str, Dict[str, Any]] = {}
    search_objects: Dict[str, RandomizedSearchCV] = {}
    all_trial_rows: List[pd.DataFrame] = []

    for name, est in estimators.items():
        pipe = build_tunable_pipeline(est)
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=spaces[name],
            n_iter=n_iter,
            cv=cv,
            scoring="roc_auc",
            random_state=random_state,
            refit=True,
            return_train_score=True,
            n_jobs=1,
        )
        search.fit(X_train_raw, y_train)
        search_objects[name] = search

        cv_res = pd.DataFrame(search.cv_results_)
        trial_df = pd.DataFrame(
            {
                "estimator": name,
                "rank_test_score": cv_res["rank_test_score"].astype(int),
                "mean_cv_roc_auc": cv_res["mean_test_score"].round(4),
                "std_cv_roc_auc": cv_res["std_test_score"].round(4),
                "mean_train_roc_auc": cv_res["mean_train_score"].round(4),
                "params": cv_res["params"].astype(str),
            }
        ).sort_values("rank_test_score")
        all_trial_rows.append(trial_df)

        search_summaries[name] = {
            "best_cv_roc_auc": round(float(search.best_score_), 4),
            "best_params": {str(k): (v if isinstance(v, (bool, int, float, str)) or v is None else str(v)) for k, v in search.best_params_.items()},
            "n_candidates_evaluated": int(len(cv_res)),
        }

    # Select winning estimator strictly by highest training 5-fold CV ROC-AUC (zero holdout peeking)
    winner_name = max(search_summaries.keys(), key=lambda k: search_summaries[k]["best_cv_roc_auc"])
    winner_search = search_objects[winner_name]
    winner_pipeline: Pipeline = winner_search.best_estimator_

    # Evaluate holdout set STRICTLY AFTER tuning & model selection are finalized
    holdout_evaluations: Dict[str, Dict[str, float]] = {}
    for name, search in search_objects.items():
        est_pipe = search.best_estimator_
        preds = est_pipe.predict(X_test_raw)
        probs = est_pipe.predict_proba(X_test_raw)[:, 1]
        holdout_evaluations[name] = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "precision": round(float(precision_score(y_test, preds)), 4),
            "recall": round(float(recall_score(y_test, preds)), 4),
            "f1": round(float(f1_score(y_test, preds)), 4),
        }

    # Extract official W3D4 holdout & W4D1 CV baselines from baseline_results_df
    w3d4_roc = float(
        baseline_results_df.loc[
            (baseline_results_df["model_name"] == "LogisticRegression_Baseline") & (baseline_results_df["metric_name"] == "roc_auc"),
            "score",
        ].iloc[0]
    )
    w3d4_acc = float(
        baseline_results_df.loc[
            (baseline_results_df["model_name"] == "LogisticRegression_Baseline") & (baseline_results_df["metric_name"] == "accuracy"),
            "score",
        ].iloc[0]
    )
    w3d4_f1 = float(
        baseline_results_df.loc[
            (baseline_results_df["model_name"] == "LogisticRegression_Baseline") & (baseline_results_df["metric_name"] == "f1"),
            "score",
        ].iloc[0]
    )
    w4d1_cv_roc = float(
        baseline_results_df.loc[
            (baseline_results_df["model_name"] == "LogisticRegression_BestModel_5Fold_CV") & (baseline_results_df["metric_name"] == "cv_roc_auc"),
            "score",
        ].iloc[0]
    )
    w4d1_cv_acc = float(
        baseline_results_df.loc[
            (baseline_results_df["model_name"] == "LogisticRegression_BestModel_5Fold_CV") & (baseline_results_df["metric_name"] == "cv_accuracy"),
            "score",
        ].iloc[0]
    )

    winner_holdout = holdout_evaluations[winner_name]
    winner_cv_roc = search_summaries[winner_name]["best_cv_roc_auc"]
    lr_holdout = holdout_evaluations["LogisticRegression"]
    lr_cv_roc = search_summaries["LogisticRegression"]["best_cv_roc_auc"]

    baseline_comparison = {
        "w3d4_holdout_baseline": {"model": "LogisticRegression_Baseline", "roc_auc": w3d4_roc, "accuracy": w3d4_acc, "f1": w3d4_f1},
        "w4d1_cv_baseline": {"model": "LogisticRegression_BestModel_5Fold_CV", "cv_roc_auc": w4d1_cv_roc, "cv_accuracy": w4d1_cv_acc},
        "selected_tuned_winner": {
            "estimator": winner_name,
            "cv_roc_auc": winner_cv_roc,
            "cv_delta_vs_w4d1": round(winner_cv_roc - w4d1_cv_roc, 4),
            "holdout_roc_auc": winner_holdout["roc_auc"],
            "holdout_roc_auc_delta_vs_w3d4": round(winner_holdout["roc_auc"] - w3d4_roc, 4),
            "holdout_accuracy_delta_vs_w3d4": round(winner_holdout["accuracy"] - w3d4_acc, 4),
        },
        "tuned_logistic_regression": {
            "cv_roc_auc": lr_cv_roc,
            "cv_delta_vs_w4d1": round(lr_cv_roc - w4d1_cv_roc, 4),
            "holdout_roc_auc": lr_holdout["roc_auc"],
            "holdout_roc_auc_delta_vs_w3d4": round(lr_holdout["roc_auc"] - w3d4_roc, 4),
        },
    }

    tuning_trials_df = pd.concat(all_trial_rows, ignore_index=True)

    return {
        "train_rows": int(len(train_df)),
        "holdout_rows": int(len(test_df)),
        "n_splits": int(n_splits),
        "n_iter": int(n_iter),
        "scoring_metric": "roc_auc",
        "search_spaces": spaces,
        "search_summaries": search_summaries,
        "selected_winner": winner_name,
        "holdout_evaluations": holdout_evaluations,
        "baseline_comparison": baseline_comparison,
        "_tuning_trials_df": tuning_trials_df,
        "_winner_pipeline": winner_pipeline,
    }


def save_w4d2_plots(result: Dict[str, Any], plots_dir: Path) -> List[Path]:
    """Generate baseline-vs-tuned comparison bar chart and RandomizedSearchCV trial distribution plot."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    comp = result["baseline_comparison"]
    holdout = result["holdout_evaluations"]
    summaries = result["search_summaries"]
    trials_df: pd.DataFrame = result["_tuning_trials_df"]

    # Plot 1: Baseline vs Tuned CV & Holdout ROC-AUC
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    labels = ["W4D1 LR\nBaseline", "Tuned LR\n(C=0.1)", "Tuned RF\n(depth=6, 400)"]
    cv_scores = [
        comp["w4d1_cv_baseline"]["cv_roc_auc"],
        summaries["LogisticRegression"]["best_cv_roc_auc"],
        summaries["RandomForestClassifier"]["best_cv_roc_auc"],
    ]
    ho_scores = [
        comp["w3d4_holdout_baseline"]["roc_auc"],
        holdout["LogisticRegression"]["roc_auc"],
        holdout["RandomForestClassifier"]["roc_auc"],
    ]

    x = np.arange(len(labels))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, cv_scores, w, label="5-Fold Train CV ROC-AUC", color="#4c72b0")
    b2 = axes[0].bar(x + w / 2, ho_scores, w, label="Untouched Holdout ROC-AUC", color="#55a868")
    axes[0].set_ylim(0.75, 0.93)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("Baseline vs RandomizedSearchCV Tuned Estimators")
    axes[0].legend(loc="lower right", fontsize=8.5)
    for bar in (*b1, *b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.4f}", ha="center", fontsize=8, fontweight="bold")

    # Plot 2: Ranked CV Trial ROC-AUC across 20 iterations per estimator
    for est_name, color in [("LogisticRegression", "#4c72b0"), ("RandomForestClassifier", "#c44e52")]:
        sub = trials_df[trials_df["estimator"] == est_name].sort_values("rank_test_score")
        axes[1].plot(range(1, len(sub) + 1), sub["mean_cv_roc_auc"].values, "o-", label=est_name, color=color, linewidth=1.8)
    axes[1].set_title("RandomizedSearchCV (n_iter=20) Ranked 5-Fold CV Scores")
    axes[1].set_xlabel("Candidate Rank (1 = Best CV Score)")
    axes[1].set_ylabel("Mean 5-Fold CV ROC-AUC")
    axes[1].set_xticks(range(1, 21, 2))
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    p1 = plots_dir / "w4d2_tuning_comparison.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return [p1]
