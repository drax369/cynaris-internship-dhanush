"""W3D2 Project Task: Train RandomForestClassifier on identical Titanic split & compare with W3D1."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split


def _resolve_sibling_roots() -> tuple[Path, Path]:
    base = Path(__file__).resolve().parents[2]
    return base / "W2D5", base / "W3D1"


def _load_w2d5_helpers():
    w2d5_root, _ = _resolve_sibling_roots()
    if str(w2d5_root) not in sys.path:
        sys.path.insert(0, str(w2d5_root))
    from preprocessing.pipeline import TARGET_COLUMN, load_titanic_dataset, preprocess

    return w2d5_root, TARGET_COLUMN, load_titanic_dataset, preprocess


def run_random_forest_project(
    base_dir: Path,
    w3d1_results_path: Path | None = None,
    random_state: int = 42,
    test_size: float = 0.2,
) -> Dict[str, Any]:
    """Train RandomForestClassifier on exact W3D1 split, export scored records, append results.csv."""
    w2d5_root, target_col, load_titanic_dataset, preprocess = _load_w2d5_helpers()
    _, w3d1_root = _resolve_sibling_roots()
    baseline_results_file = (
        w3d1_results_path if w3d1_results_path is not None else (w3d1_root / "models" / "results.csv")
    )
    if not baseline_results_file.exists():
        raise FileNotFoundError(f"Expected W3D1 baseline results at {baseline_results_file}")

    raw_df = load_titanic_dataset(w2d5_root / "data" / "raw" / "titanic.csv")
    train_df, test_df = train_test_split(
        raw_df,
        test_size=test_size,
        random_state=random_state,
        stratify=raw_df[target_col],
    )

    X_train_proc, y_train = preprocess(train_df, fit=True)
    fitted_pipe = X_train_proc.attrs["fitted_pipeline"]
    X_test_proc, y_test = preprocess(test_df, fitted_pipeline=fitted_pipe, fit=False)

    rf = RandomForestClassifier(n_estimators=200, random_state=random_state)
    rf.fit(X_train_proc, y_train)
    test_preds = rf.predict(X_test_proc)
    test_probs = rf.predict_proba(X_test_proc)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "f1": round(float(f1_score(y_test, test_preds)), 4),
        "precision": round(float(precision_score(y_test, test_preds)), 4),
        "recall": round(float(recall_score(y_test, test_preds)), 4),
    }

    importances = pd.Series(rf.feature_importances_, index=X_train_proc.columns).sort_values(ascending=False)
    top5: List[Dict[str, Any]] = [
        {"feature": str(feat), "importance": round(float(val), 4)}
        for feat, val in importances.head(5).items()
    ]

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    scored_df = pd.DataFrame(
        {
            "row_index": test_df.index.astype(int),
            "pclass": test_df["pclass"].values,
            "sex": test_df["sex"].values,
            "age": test_df["age"].values,
            "fare": test_df["fare"].values,
            "actual_survived": y_test.values,
            "predicted_survived": test_preds,
            "predicted_prob_survived": test_probs.round(4),
        }
    )
    scored_path = data_dir / "scored_records.csv"
    scored_df.to_csv(scored_path, index=False)

    # Carry forward W3D1 rows untouched and append W3D2 rows cleanly
    prior_results = pd.read_csv(baseline_results_file)
    prior_results = prior_results[prior_results["model_name"] != "RandomForestClassifier"]
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    new_rows = pd.DataFrame(
        [
            {"model_name": "RandomForestClassifier", "metric_name": "roc_auc", "score": metrics["roc_auc"], "date": run_date},
            {"model_name": "RandomForestClassifier", "metric_name": "accuracy", "score": metrics["accuracy"], "date": run_date},
            {"model_name": "RandomForestClassifier", "metric_name": "f1", "score": metrics["f1"], "date": run_date},
        ]
    )
    combined_results = pd.concat([prior_results, new_rows], ignore_index=True)
    results_path = models_dir / "results.csv"
    combined_results.to_csv(results_path, index=False)

    w3d1_roc = float(
        prior_results.loc[
            (prior_results["model_name"] == "LogisticRegression_Baseline") & (prior_results["metric_name"] == "roc_auc"),
            "score",
        ].iloc[0]
    )
    w3d1_acc = float(
        prior_results.loc[
            (prior_results["model_name"] == "LogisticRegression_Baseline") & (prior_results["metric_name"] == "accuracy"),
            "score",
        ].iloc[0]
    )

    return {
        "metrics": metrics,
        "baseline_comparison": {
            "w3d1_roc_auc": w3d1_roc,
            "w3d2_rf_roc_auc": metrics["roc_auc"],
            "roc_auc_delta": round(metrics["roc_auc"] - w3d1_roc, 4),
            "w3d1_accuracy": w3d1_acc,
            "w3d2_rf_accuracy": metrics["accuracy"],
            "accuracy_delta": round(metrics["accuracy"] - w3d1_acc, 4),
        },
        "top5_feature_importances": top5,
        "scored_records_csv": str(scored_path),
        "results_csv": str(results_path),
    }
