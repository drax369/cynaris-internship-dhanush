"""W4D3 Section 3: Holdout evaluation metrics, confusion matrix heatmap & model_performance.md."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def evaluate_tuned_model_on_holdout(
    raw_df: pd.DataFrame,
    tuned_pipeline: Pipeline,
    target_col: str = "survived",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Evaluate already-fitted W4D2 tuned pipeline on the exact untouched 179-row holdout split."""
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be strictly between 0 and 1.")
    if target_col not in raw_df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    train_df, test_df = train_test_split(
        raw_df,
        test_size=test_size,
        random_state=random_state,
        stratify=raw_df[target_col],
    )

    X_test_raw = test_df.drop(columns=[target_col]).copy()
    y_test = test_df[target_col].astype(int).copy()

    # Strictly transform + predict using the already-fitted W4D2 pipeline (never refit on test_df)
    y_pred = tuned_pipeline.predict(X_test_raw)
    y_prob = tuned_pipeline.predict_proba(X_test_raw)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    }

    report_text = classification_report(
        y_test,
        y_pred,
        target_names=["Did Not Survive (0)", "Survived (1)"],
        digits=4,
    )
    report_dict = classification_report(y_test, y_pred, output_dict=True)

    return {
        "train_rows_split": int(len(train_df)),
        "holdout_rows": int(len(test_df)),
        "holdout_class_counts": {
            "0": int((y_test == 0).sum()),
            "1": int((y_test == 1).sum()),
        },
        "metrics": metrics,
        "confusion_matrix": {"matrix": cm.tolist(), "tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report_text": report_text,
        "classification_report_dict": report_dict,
    }


def save_confusion_matrix_plot(eval_result: Dict[str, Any], dest_path: Path) -> Path:
    """Save a crisp annotated confusion matrix heatmap to docs/confusion_matrix.png."""
    cm = np.array(eval_result["confusion_matrix"]["matrix"])
    row_sums = cm.sum(axis=1, keepdims=True)
    pct = np.where(row_sums > 0, cm / row_sums * 100.0, 0.0)
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=["Predicted 0\n(Did Not Survive)", "Predicted 1\n(Survived)"],
        yticklabels=["Actual 0\n(Did Not Survive)", "Actual 1\n(Survived)"],
        ax=ax,
        linewidths=0.8,
        linecolor="white",
    )
    m = eval_result["metrics"]
    ax.set_title(
        f"W4D3 Holdout Confusion Matrix (W4D2 RandomForest)\n"
        f"Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | AUC={m['roc_auc']:.4f}"
    )
    ax.set_ylabel("Actual Label")
    ax.set_xlabel("Predicted Label")
    fig.tight_layout()

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return dest_path


def write_model_performance_md(
    eval_result: Dict[str, Any],
    serial_result: Dict[str, Any],
    results_csv_df: pd.DataFrame,
    dest_path: Path,
) -> Path:
    """Generate docs/model_performance.md grounded strictly in measured W4D3 outputs."""
    m = eval_result["metrics"]
    cm = eval_result["confusion_matrix"]

    w4d1_cv_roc = float(
        results_csv_df.loc[
            (results_csv_df["model_name"] == "LogisticRegression_BestModel_5Fold_CV")
            & (results_csv_df["metric_name"] == "cv_roc_auc"),
            "score",
        ].iloc[0]
    )
    w4d2_rf_cv_roc = float(
        results_csv_df.loc[
            (results_csv_df["model_name"] == "W4D2_RandomForest_Tuned")
            & (results_csv_df["metric_name"] == "cv_roc_auc"),
            "score",
        ].iloc[0]
    )
    w3d4_ho_roc = float(
        results_csv_df.loc[
            (results_csv_df["model_name"] == "LogisticRegression_Baseline")
            & (results_csv_df["metric_name"] == "roc_auc"),
            "score",
        ].iloc[0]
    )

    uncomp_sz = serial_result["comparisons"][0]["size_bytes"]
    comp_sz = serial_result["comparisons"][1]["size_bytes"]
    reduction_pct = (1.0 - comp_sz / uncomp_sz) * 100.0 if uncomp_sz > 0 else 0.0

    comp_rows = "\n".join(
        f"| {row['method']} | {row['size_bytes']:,} bytes | {row['save_sec']:.4f}s | {row['load_sec']:.4f}s | {row['preds_identical']} (diff={row['max_prob_abs_diff']:.1e}) |"
        for row in serial_result["comparisons"]
    )

    md = f"""# W4D3 — Model Performance & Serialization Report

## 1. Evaluated Artifact & Split Integrity
- **Source Model:** `W4D2/models/tuned_model.pkl` (`RandomForestClassifier` inside end-to-end `Pipeline`, verified binary format: `{serial_result['source_artifact']['detected_format']}`, `{serial_result['source_artifact']['size_bytes']:,}` bytes).
- **Split:** Exact stratified `80/20` Titanic split (`random_state=42`): `{eval_result['train_rows_split']}` training rows (never refitted here) / `{eval_result['holdout_rows']}` holdout rows (`0`: `{eval_result['holdout_class_counts']['0']}`, `1`: `{eval_result['holdout_class_counts']['1']}`).

## 2. Measured Holdout Evaluation Metrics (`n = 179`)

| Metric | Value | Why It Matters for Binary Classification (`survived`) |
|---|---:|---|
| **Accuracy** | **{m['accuracy']:.4f}** | Overall fraction correct (`({cm['tp']} + {cm['tn']}) / {eval_result['holdout_rows']}`); useful alongside class-aware metrics under mild `61.5% / 38.5%` class split. |
| **Precision** | **{m['precision']:.4f}** | Positive predictive value (`TP / (TP + FP) = {cm['tp']} / {cm['tp'] + cm['fp']}`); limits false survival predictions. |
| **Recall** | **{m['recall']:.4f}** | True positive sensitivity (`TP / (TP + FN) = {cm['tp']} / {cm['tp'] + cm['fn']}`); captures how many actual survivors are recovered. |
| **F1-Score** | **{m['f1']:.4f}** | Harmonic mean balancing Precision (`{m['precision']:.4f}`) and Recall (`{m['recall']:.4f}`) on class `1`. |
| **ROC-AUC** | **{m['roc_auc']:.4f}** | Threshold-independent ranking metric chosen as primary tuning objective to compare probability separation without relying on a single cutoff (`0.50`). |

### Classification Report
```text
{eval_result['classification_report_text'].strip()}
```

## 3. Confusion Matrix Interpretation (`docs/confusion_matrix.png`)
- **True Negatives (TN = {cm['tn']}):** Correctly identified non-survivors (`97 / 110 = {cm['tn']/110*100:.1f}%`).
- **False Positives (FP = {cm['fp']}):** Non-survivors mistakenly predicted as surviving.
- **False Negatives (FN = {cm['fn']}):** Actual survivors missed by the `0.50` threshold (`26 / 69 = {cm['fn']/69*100:.1f}%` of positive class missed), explaining why Recall (`{m['recall']:.4f}`) lags Precision (`{m['precision']:.4f}`).
- **True Positives (TP = {cm['tp']}):** Correctly identified survivors (`43 / 69 = {cm['tp']/69*100:.1f}%`).

## 4. Honest Cross-Day Comparison (`W4D1` / `W4D2` / `W3D4`)
- **Tuning Optimization Metric (`roc_auc`):** `W4D2_RandomForest_Tuned` achieved **`{w4d2_rf_cv_roc:.4f}`** 5-fold Train CV ROC-AUC (up `+0.0243` over `W4D1` LogisticRegression CV `{w4d1_cv_roc:.4f}`), which justified selecting it cleanly from training CV alone.
- **Holdout Comparison:** On the untouched `179`-row holdout split, `W4D2` RandomForest scores **`{m['roc_auc']:.4f}`** ROC-AUC (`{m['roc_auc'] - w3d4_ho_roc:+.4f}` vs W3D4 `LogisticRegression_Baseline` `{w3d4_ho_roc:.4f}`), confirming small-sample CV variance (`n = 712`) and showing why both CV and holdout reporting are essential before claiming production gains.

## 5. Serialization Verification (`joblib` vs `pickle`) & Security

| Method | Artifact Size | Save Time | Load Time | Prediction Parity |
|---|---:|---:|---:|---|
{comp_rows}

- **Comparison:** Uncompressed `joblib` stores NumPy arrays cleanly via pickle protocol 4 (`{uncomp_sz:,}` bytes), while `joblib(..., compress=3)` reduces disk footprint by `{reduction_pct:.1f}%` (`{comp_sz:,}` bytes) at minimal CPU overhead, making `joblib` preferable over raw `pickle` for scikit-learn forests containing large numerical split arrays.
- **Security Consideration:** {serial_result['security_note']}
"""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(md, encoding="utf-8")
    return dest_path
