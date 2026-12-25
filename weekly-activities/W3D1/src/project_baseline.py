"""W3D1 Project Task: Run W2D5 Titanic preprocessing and train classification baseline."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split


def _resolve_w2d5_root() -> Path:
    """Locate sibling weekly-activities/W2D5 read-only preprocessing package."""
    return Path(__file__).resolve().parents[2] / "W2D5"


def _import_w2d5_pipeline():
    w2d5_root = _resolve_w2d5_root()
    if not (w2d5_root / "preprocessing" / "pipeline.py").exists():
        raise FileNotFoundError(f"Expected W2D5 preprocessing pipeline at {w2d5_root}")
    if str(w2d5_root) not in sys.path:
        sys.path.insert(0, str(w2d5_root))
    from preprocessing.pipeline import TARGET_COLUMN, load_titanic_dataset, preprocess

    return w2d5_root, TARGET_COLUMN, load_titanic_dataset, preprocess


def run_titanic_baseline(
    base_dir: Path,
    random_state: int = 42,
    test_size: float = 0.2,
) -> Dict[str, Any]:
    """Split Titanic before preprocessing, fit LogisticRegression baseline, export predictions & results."""
    w2d5_root, target_col, load_titanic_dataset, preprocess = _import_w2d5_pipeline()
    raw_csv = w2d5_root / "data" / "raw" / "titanic.csv"
    raw_df = load_titanic_dataset(raw_csv)

    train_df, test_df = train_test_split(
        raw_df,
        test_size=test_size,
        random_state=random_state,
        stratify=raw_df[target_col],
    )

    X_train_proc, y_train = preprocess(train_df, fit=True)
    fitted_pipe = X_train_proc.attrs["fitted_pipeline"]
    X_test_proc, y_test = preprocess(test_df, fitted_pipeline=fitted_pipe, fit=False)

    clf = LogisticRegression(max_iter=1000, random_state=random_state)
    clf.fit(X_train_proc, y_train)
    test_preds = clf.predict(X_test_proc)
    test_probs = clf.predict_proba(X_test_proc)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "f1": round(float(f1_score(y_test, test_preds)), 4),
        "precision": round(float(precision_score(y_test, test_preds)), 4),
        "recall": round(float(recall_score(y_test, test_preds)), 4),
    }

    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    pred_df = pd.DataFrame(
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
    preds_path = models_dir / "linear_predictions.csv"
    pred_df.to_csv(preds_path, index=False)

    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    results_rows = [
        {"model_name": "LogisticRegression_Baseline", "metric_name": "roc_auc", "score": metrics["roc_auc"], "date": run_date},
        {"model_name": "LogisticRegression_Baseline", "metric_name": "accuracy", "score": metrics["accuracy"], "date": run_date},
        {"model_name": "LogisticRegression_Baseline", "metric_name": "f1", "score": metrics["f1"], "date": run_date},
    ]
    results_df = pd.DataFrame(results_rows, columns=["model_name", "metric_name", "score", "date"])
    results_path = models_dir / "results.csv"
    results_df.to_csv(results_path, index=False)

    sample_five = pred_df[["row_index", "actual_survived", "predicted_survived", "predicted_prob_survived"]].head(5).to_dict(orient="records")

    return {
        "raw_shape": [int(raw_df.shape[0]), int(raw_df.shape[1])],
        "target_column": target_col,
        "task_type": "binary_classification (LogisticRegression chosen over LinearRegression to avoid forcing OLS onto binary labels)",
        "train_shape": [int(X_train_proc.shape[0]), int(X_train_proc.shape[1])],
        "test_shape": [int(X_test_proc.shape[0]), int(X_test_proc.shape[1])],
        "metrics": metrics,
        "sample_predictions_5": sample_five,
        "linear_predictions_csv": str(preds_path),
        "results_csv": str(results_path),
    }
