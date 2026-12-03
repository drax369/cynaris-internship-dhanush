"""Binary classification metrics and F2 threshold tuning utilities."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def compute_binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, object]:
    """Compute binary metrics and confusion matrix at a given probability threshold."""
    labels = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    if labels.shape != probs.shape:
        raise ValueError(f"Shape mismatch: y_true {labels.shape} vs y_prob {probs.shape}")

    preds = (probs >= threshold).astype(np.int64)

    tp = int(np.sum((labels == 1) & (preds == 1)))
    tn = int(np.sum((labels == 0) & (preds == 0)))
    fp = int(np.sum((labels == 0) & (preds == 1)))
    fn = int(np.sum((labels == 1) & (preds == 0)))

    total = len(labels)
    accuracy = float((tp + tn) / total) if total > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float((2.0 * precision * recall) / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    f2_denom = 5 * tp + 4 * fn + fp
    f2 = float((5 * tp) / f2_denom) if f2_denom > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "fnr": fnr,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "support_neg": tn + fp,
        "support_pos": tp + fn,
    }


def tune_threshold_f2(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    min_threshold: float = 0.01,
    max_threshold: float = 0.99,
    step: float = 0.01,
) -> dict[str, object]:
    """Sweep thresholds in [min_threshold, max_threshold] and maximize F2-score.

    Ties in F2-score are broken by preferring higher recall, then higher F1,
    then proximity to 0.50.
    """
    if not (0.0 < min_threshold <= max_threshold < 1.0) or step <= 0.0:
        raise ValueError("Invalid threshold sweep bounds or step.")

    n_steps = int(round((max_threshold - min_threshold) / step)) + 1
    thresholds = [round(min_threshold + i * step, 4) for i in range(n_steps)]
    thresholds = [t for t in thresholds if min_threshold - 1e-9 <= t <= max_threshold + 1e-9]

    best_threshold = thresholds[0]
    best_metrics: dict[str, object] | None = None
    best_key: tuple[float, float, float, float] | None = None
    sweep: list[dict[str, object]] = []

    for threshold in thresholds:
        metrics = compute_binary_metrics(y_true, y_prob, threshold=threshold)
        sweep.append(metrics)
        rank_key = (
            round(float(metrics["f2"]), 12),
            round(float(metrics["recall"]), 12),
            round(float(metrics["f1"]), 12),
            -abs(float(threshold) - 0.5),
        )
        if best_key is None or rank_key > best_key:
            best_key = rank_key
            best_threshold = float(threshold)
            best_metrics = metrics

    assert best_metrics is not None
    return {
        "best_threshold": best_threshold,
        "best_metrics": best_metrics,
        "sweep": sweep,
    }


def format_metrics_report(metrics: dict[str, object], title: str = "Evaluation") -> str:
    """Render a clear, unvarnished text report including precision and confusion matrix."""
    cm = metrics["confusion_matrix"]
    return "\n".join(
        [
            f"=== {title} (threshold={metrics['threshold']:.2f}) ===",
            f"Accuracy : {metrics['accuracy']:.4f}",
            f"Precision: {metrics['precision']:.4f}",
            f"Recall   : {metrics['recall']:.4f}",
            f"F1-score : {metrics['f1']:.4f}",
            f"F2-score : {metrics['f2']:.4f}",
            f"FNR      : {metrics['fnr']:.4f}",
            f"Confusion Matrix [[TN, FP], [FN, TP]]: {cm} "
            f"(TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}, TP={metrics['tp']})",
        ]
    )


def compute_per_class_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    dagm_classes: Sequence[str],
    threshold: float = 0.5,
) -> dict[str, dict[str, object]]:
    """Compute binary metrics per ``dagm_class`` slice."""
    labels = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    classes = np.asarray(list(dagm_classes), dtype=object)
    if len(classes) != len(labels):
        raise ValueError(
            f"Length mismatch: dagm_classes ({len(classes)}) vs y_true ({len(labels)})"
        )

    unique_classes = sorted({str(c) for c in classes if str(c)})
    per_class: dict[str, dict[str, object]] = {}
    for cls_name in unique_classes:
        mask = classes == cls_name
        per_class[cls_name] = compute_binary_metrics(
            labels[mask], probs[mask], threshold=threshold
        )
    return per_class


def format_per_class_report(
    per_class_metrics: dict[str, dict[str, object]],
    title: str = "Per-Class Breakdown",
) -> str:
    """Render per-class metrics table without masking weak texture classes."""
    if not per_class_metrics:
        return ""
    lines = [f"--- {title} ---"]
    for cls_name in sorted(per_class_metrics):
        m = per_class_metrics[cls_name]
        n = int(m["support_neg"]) + int(m["support_pos"])
        lines.append(
            f"{cls_name:<7} | n={n:<4d} Acc={m['accuracy']:.4f} "
            f"P={m['precision']:.4f} R={m['recall']:.4f} "
            f"F1={m['f1']:.4f} F2={m['f2']:.4f} FNR={m['fnr']:.4f} "
            f"CM={m['confusion_matrix']}"
        )
    return "\n".join(lines)
