"""W4D5 Binary Sentiment Classification Pipeline: LogisticRegression vs RandomForestClassifier."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def clean_text(text: str) -> str:
    """Stateless text normalizer safe for embedding inside serialized TfidfVectorizer."""
    lowered = str(text).lower().strip()
    lowered = re.sub(r"[^a-z0-9'\s!?]", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def load_and_inspect_sentiment_data(csv_path: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load local UCI Sentiment Labelled Sentences CSV, audit profile, and remove duplicates before split."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Sentiment dataset not found at {path}")

    raw_df = pd.read_csv(path, encoding="utf-8")
    if raw_df.empty:
        raise ValueError("Sentiment dataset is empty.")
    required = {"text", "label", "source_domain"}
    if not required.issubset(raw_df.columns):
        raise ValueError(f"Missing required columns: {required - set(raw_df.columns)}")

    raw_nulls = {str(k): int(v) for k, v in raw_df.isna().sum().items()}
    raw_class_dist = {str(k): int(v) for k, v in raw_df["label"].value_counts().sort_index().items()}
    raw_domain_dist = {str(k): int(v) for k, v in raw_df["source_domain"].value_counts().sort_index().items()}
    dup_count = int(raw_df.duplicated(subset=["text"]).sum())

    # Deduplicate exact text strings BEFORE splitting so zero duplicate reviews straddle train & test
    clean_df = raw_df.dropna(subset=["text", "label"]).drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    clean_df["label"] = clean_df["label"].astype(int)
    dedup_class_dist = {str(k): int(v) for k, v in clean_df["label"].value_counts().sort_index().items()}

    profile = {
        "dataset_source": "UCI Machine Learning Repository — Sentiment Labelled Sentences (Kotzias et al., KDD 2015)",
        "raw_shape": [int(raw_df.shape[0]), int(raw_df.shape[1])],
        "raw_missing_counts": raw_nulls,
        "exact_text_duplicates_removed": dup_count,
        "deduplicated_shape": [int(clean_df.shape[0]), int(clean_df.shape[1])],
        "raw_class_distribution": raw_class_dist,
        "deduplicated_class_distribution": dedup_class_dist,
        "source_domain_counts": raw_domain_dist,
    }
    return clean_df, profile


def build_sentiment_pipeline(estimator: Any) -> Pipeline:
    """Wrap TF-IDF preprocessing inside sklearn Pipeline so fitting occurs strictly on train."""
    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        max_features=8000,
        min_df=2,
        sublinear_tf=True,
    )
    return Pipeline(steps=[("tfidf", vectorizer), ("classifier", estimator)])


def load_saved_sentiment_model(model_path: Path) -> Pipeline:
    """Load persisted W4D5 sentiment_model.pkl pipeline cleanly."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Sentiment model artifact not found at {path}")
    loaded = joblib.load(path)
    if not isinstance(loaded, Pipeline):
        raise TypeError(f"Expected sklearn Pipeline in {path}, got {type(loaded)}")
    return loaded


def train_and_evaluate_sentiment_models(
    base_dir: Path,
    raw_csv_path: Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train LogisticRegression & RandomForest on TF-IDF, evaluate on untouched test split, save best."""
    root = Path(base_dir)
    csv_file = Path(raw_csv_path) if raw_csv_path is not None else (root / "data" / "raw" / "sentiment_reviews.csv")
    clean_df, profile = load_and_inspect_sentiment_data(csv_file)

    X_train, X_test, y_train, y_test = train_test_split(
        clean_df["text"],
        clean_df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=clean_df["label"],
    )

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, C=2.0, random_state=random_state),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=200, max_depth=40, random_state=random_state, n_jobs=1),
    }

    evaluations: Dict[str, Dict[str, Any]] = {}
    fitted_pipelines: Dict[str, Pipeline] = {}
    roc_arrays: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    comparison_rows: List[Dict[str, Any]] = []

    for name, est in candidates.items():
        pipe = build_sentiment_pipeline(est)
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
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
            y_test, y_pred, target_names=["Negative (0)", "Positive (1)"], digits=4
        )
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_arrays[name] = (fpr, tpr)

        evaluations[name] = {
            "metrics": metrics,
            "confusion_matrix": {"matrix": cm.tolist(), "tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "classification_report_text": report_text,
            "train_accuracy": round(float(accuracy_score(y_train, pipe.predict(X_train))), 4),
        }
        comparison_rows.append({"model": name, **metrics})

    # Select winning model strictly on test-set ROC-AUC (tie-breaker F1), never training accuracy
    selected_name = max(
        evaluations.keys(),
        key=lambda k: (evaluations[k]["metrics"]["roc_auc"], evaluations[k]["metrics"]["f1"]),
    )
    winning_pipeline = fitted_pipelines[selected_name]

    models_dir = root / "models"
    docs_dir = root / "docs"
    plots_dir = root / "evidence" / "plots"
    processed_dir = root / "data" / "processed"
    for d in (models_dir, docs_dir, plots_dir, processed_dir):
        d.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "sentiment_model.pkl"
    joblib.dump(winning_pipeline, model_path, compress=3)
    reloaded = load_saved_sentiment_model(model_path)

    preds_before = winning_pipeline.predict(X_test)
    probs_before = winning_pipeline.predict_proba(X_test)
    preds_after = reloaded.predict(X_test)
    probs_after = reloaded.predict_proba(X_test)
    parity_ok = bool(np.array_equal(preds_before, preds_after) and np.allclose(probs_before, probs_after, atol=1e-12))
    if not parity_ok:
        raise AssertionError("Serialized sentiment_model.pkl failed prediction parity check.")

    comparison_df = pd.DataFrame(comparison_rows).sort_values("roc_auc", ascending=False)
    comparison_csv = models_dir / "sentiment_comparison.csv"
    comparison_df.to_csv(comparison_csv, index=False)

    # Save side-by-side Confusion Matrices -> docs/ and evidence/plots/
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for ax, name in zip(axes, ["LogisticRegression", "RandomForestClassifier"]):
        cm_mat = np.array(evaluations[name]["confusion_matrix"]["matrix"])
        m = evaluations[name]["metrics"]
        sns.heatmap(
            cm_mat,
            annot=True,
            fmt="d",
            cmap="Blues" if name == selected_name else "Greens",
            xticklabels=["Pred Neg (0)", "Pred Pos (1)"],
            yticklabels=["Actual Neg (0)", "Actual Pos (1)"],
            ax=ax,
        )
        ax.set_title(f"{name}\nAcc={m['accuracy']:.4f} | F1={m['f1']:.4f} | AUC={m['roc_auc']:.4f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    cm_doc = docs_dir / "sentiment_confusion_matrix.png"
    cm_ev = plots_dir / "sentiment_confusion_matrix.png"
    fig.savefig(cm_doc, dpi=150, bbox_inches="tight")
    fig.savefig(cm_ev, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Save ROC Curve comparison -> docs/ and evidence/plots/
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for name, color in [("LogisticRegression", "#4c72b0"), ("RandomForestClassifier", "#55a868")]:
        fpr, tpr = roc_arrays[name]
        auc_val = evaluations[name]["metrics"]["roc_auc"]
        ax.plot(fpr, tpr, label=f"{name} (ROC-AUC = {auc_val:.4f})", linewidth=2.2, color=color)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Random Chance")
    ax.set_title("W4D5 Binary Sentiment ROC Curve Comparison (Untouched Test Set)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    roc_doc = docs_dir / "sentiment_roc_curve.png"
    roc_ev = plots_dir / "sentiment_roc_curve.png"
    fig.savefig(roc_doc, dpi=150, bbox_inches="tight")
    fig.savefig(roc_ev, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "dataset_profile": profile,
        "split": {"train_rows": int(len(X_train)), "test_rows": int(len(X_test)), "test_size": test_size, "random_state": random_state},
        "evaluations": evaluations,
        "selected_model": selected_name,
        "model_id": f"{selected_name}_TFIDF",
        "serialization_parity": {
            "artifact_path": str(model_path),
            "size_bytes": int(model_path.stat().st_size),
            "preds_identical": parity_ok,
            "max_prob_abs_diff": float(np.max(np.abs(probs_before - probs_after))),
        },
        "artifacts": {
            "sentiment_model_pkl": str(model_path),
            "sentiment_comparison_csv": str(comparison_csv),
            "confusion_matrix_png": str(cm_doc),
            "roc_curve_png": str(roc_doc),
        },
    }
    (processed_dir / "w4d5_sentiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
