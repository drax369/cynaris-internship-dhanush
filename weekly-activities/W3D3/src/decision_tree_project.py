"""W3D3 Project Task: Train DecisionTreeClassifier(max_depth=5), export rules & feature importances."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

sns.set_theme(style="whitegrid", context="notebook")


def _resolve_sibling_roots() -> tuple[Path, Path]:
    base = Path(__file__).resolve().parents[2]
    return base / "W2D5", base / "W3D2"


def _load_w2d5_helpers():
    w2d5_root, _ = _resolve_sibling_roots()
    if str(w2d5_root) not in sys.path:
        sys.path.insert(0, str(w2d5_root))
    from preprocessing.pipeline import TARGET_COLUMN, load_titanic_dataset, preprocess

    return w2d5_root, TARGET_COLUMN, load_titanic_dataset, preprocess


def run_decision_tree_project(
    base_dir: Path,
    w3d2_results_path: Path | None = None,
    random_state: int = 42,
    test_size: float = 0.2,
) -> Dict[str, Any]:
    """Train DecisionTreeClassifier(max_depth=5) on shared Titanic split, save rules, plot, results."""
    w2d5_root, target_col, load_titanic_dataset, preprocess = _load_w2d5_helpers()
    _, w3d2_root = _resolve_sibling_roots()
    prior_file = w3d2_results_path if w3d2_results_path is not None else (w3d2_root / "models" / "results.csv")
    if not prior_file.exists():
        raise FileNotFoundError(f"Expected W3D2 results CSV at {prior_file}")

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

    dt = DecisionTreeClassifier(max_depth=5, random_state=random_state)
    dt.fit(X_train_proc, y_train)
    test_preds = dt.predict(X_test_proc)
    test_probs = dt.predict_proba(X_test_proc)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "f1": round(float(f1_score(y_test, test_preds)), 4),
        "precision": round(float(precision_score(y_test, test_preds)), 4),
        "recall": round(float(recall_score(y_test, test_preds)), 4),
    }

    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    rules_text = export_text(dt, feature_names=list(X_train_proc.columns))
    rules_path = models_dir / "decision_tree_rules.txt"
    rules_path.write_text(rules_text, encoding="utf-8")

    importances = (
        pd.Series(dt.feature_importances_, index=X_train_proc.columns)
        .sort_values(ascending=True)
    )
    nonzero_imp = importances[importances > 0]
    plot_series = nonzero_imp if not nonzero_imp.empty else importances.tail(10)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(plot_series.index, plot_series.values, color="#4c72b0")
    ax.set_title("DecisionTreeClassifier (max_depth=5) Feature Importances — Titanic")
    ax.set_xlabel("Gini Importance")
    for idx, val in enumerate(plot_series.values):
        ax.text(val + 0.005, idx, f"{val:.4f}", va="center", fontsize=8.5)
    ax.set_xlim(0, float(plot_series.max()) + 0.08)
    fig.tight_layout()
    imp_plot_path = models_dir / "feature_importances.png"
    fig.savefig(imp_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    prior_results = pd.read_csv(prior_file)
    model_label = "DecisionTreeClassifier_max_depth_5"
    prior_results = prior_results[prior_results["model_name"] != model_label]
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    new_rows = pd.DataFrame(
        [
            {"model_name": model_label, "metric_name": "roc_auc", "score": metrics["roc_auc"], "date": run_date},
            {"model_name": model_label, "metric_name": "accuracy", "score": metrics["accuracy"], "date": run_date},
            {"model_name": model_label, "metric_name": "f1", "score": metrics["f1"], "date": run_date},
        ]
    )
    combined_results = pd.concat([prior_results, new_rows], ignore_index=True)
    results_path = models_dir / "results.csv"
    combined_results.to_csv(results_path, index=False)

    top_features = [
        {"feature": str(k), "importance": round(float(v), 4)}
        for k, v in importances.sort_values(ascending=False).head(5).items()
    ]

    return {
        "model_name": model_label,
        "tree_depth": int(dt.get_depth()),
        "n_leaves": int(dt.get_n_leaves()),
        "metrics": metrics,
        "top5_feature_importances": top_features,
        "rules_txt": str(rules_path),
        "feature_importances_png": str(imp_plot_path),
        "results_csv": str(results_path),
    }
