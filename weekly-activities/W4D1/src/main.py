"""W4D1 orchestrator: Load W3D4 best_model.pkl, run stratified 5-fold CV & 8-size learning curve."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.cv_evaluation import (
    load_project_dataset,
    load_w3d4_best_model,
    resolve_sibling_paths,
    run_cv_and_learning_curve,
    save_cv_metrics_and_curves_plot,
    save_learning_curve_plots,
)


def default_base_dir() -> Path:
    """Resolve W4D1 activity root cleanly."""
    return Path(__file__).resolve().parent.parent


def run_w4d1(
    base_dir: Optional[Path] = None,
    w3d5_results_path: Optional[Path] = None,
    w3d4_dir: Optional[Path] = None,
    w2d5_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run W4D1 CV & learning-curve evaluation and export plots, JSON summary, and results.csv."""
    root = Path(base_dir) if base_dir is not None else default_base_dir()
    siblings = resolve_sibling_paths()
    prior_results_file = (
        Path(w3d5_results_path)
        if w3d5_results_path is not None
        else (siblings["w3d5"] / "models" / "results.csv")
    )
    if not prior_results_file.exists():
        raise FileNotFoundError(f"Expected W3D5 results CSV at {prior_results_file}")

    raw_df = load_project_dataset(w2d5_dir=w2d5_dir)
    best_pipeline = load_w3d4_best_model(w3d4_dir=w3d4_dir)

    cv_result = run_cv_and_learning_curve(
        raw_df=raw_df,
        base_pipeline=best_pipeline,
        target_col="survived",
        test_size=0.2,
        n_splits=5,
        n_learning_curve_sizes=8,
        random_state=42,
    )

    models_lc_path = root / "models" / "learning_curve.png"
    evidence_lc_path = root / "evidence" / "plots" / "learning_curve.png"
    save_learning_curve_plots(cv_result, [models_lc_path, evidence_lc_path])

    cv_curves_path = root / "evidence" / "plots" / "w4d1_cv_metrics_and_curves.png"
    save_cv_metrics_and_curves_plot(cv_result, cv_curves_path)

    # Carry forward W3D5 results cleanly and append W4D1 CV results without duplicates
    prior_df = pd.read_csv(prior_results_file)
    model_label = "LogisticRegression_BestModel_5Fold_CV"
    prior_df = prior_df[prior_df["model_name"] != model_label]

    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    summary_metrics = cv_result["cv_summary"]
    cv_rows = pd.DataFrame(
        [
            {"model_name": model_label, "metric_name": "cv_accuracy", "score": summary_metrics["cv_accuracy_mean"], "date": run_date},
            {"model_name": model_label, "metric_name": "cv_roc_auc", "score": summary_metrics["cv_roc_auc_mean"], "date": run_date},
            {"model_name": model_label, "metric_name": "cv_precision", "score": summary_metrics["cv_precision_mean"], "date": run_date},
            {"model_name": model_label, "metric_name": "cv_recall", "score": summary_metrics["cv_recall_mean"], "date": run_date},
            {"model_name": model_label, "metric_name": "cv_f1", "score": summary_metrics["cv_f1_mean"], "date": run_date},
        ]
    )
    merged_results = pd.concat([prior_df, cv_rows], ignore_index=True)
    results_csv_path = root / "models" / "results.csv"
    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    merged_results.to_csv(results_csv_path, index=False)

    serializable = {k: v for k, v in cv_result.items() if k != "_arrays_for_plotting"}
    serializable["artifacts"] = {
        "results_csv": str(results_csv_path),
        "models_learning_curve_png": str(models_lc_path),
        "evidence_learning_curve_png": str(evidence_lc_path),
        "cv_metrics_and_curves_png": str(cv_curves_path),
    }

    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    (processed_dir / "w4d1_cv_summary.json").write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return serializable


def main() -> int:
    """CLI entry point for W4D1."""
    summary = run_w4d1()
    cv_s = summary["cv_summary"]
    folds = summary["fold_scores"]
    lc = summary["learning_curve"]

    print("=== W4D1: Stratified 5-Fold CV & Learning Curves (W3D4 Best Pipeline) ===")
    print(f"Input contract: {summary['pipeline_input_contract']}")
    print(f"CV partition: {summary['train_rows']} training rows | Untouched holdout: {summary['untouched_holdout_rows']} rows")
    print(f"Fold Accuracies: {folds['accuracy']}")
    print(f"Mean Accuracy: {cv_s['cv_accuracy_mean']:.4f} ± {cv_s['cv_accuracy_std']:.4f}")
    print(f"Fold ROC-AUC:    {folds['roc_auc']}")
    print(f"Mean ROC-AUC:  {cv_s['cv_roc_auc_mean']:.4f} ± {cv_s['cv_roc_auc_std']:.4f}")
    print(f"Precision:     {cv_s['cv_precision_mean']:.4f} ± {cv_s['cv_precision_std']:.4f}")
    print(f"Recall:        {cv_s['cv_recall_mean']:.4f} ± {cv_s['cv_recall_std']:.4f}")
    print(f"F1 Score:      {cv_s['cv_f1_mean']:.4f} ± {cv_s['cv_f1_std']:.4f}")
    print(f"OOF PR-AUC:    {cv_s['oof_pr_auc']:.4f}")
    print(f"Learning curve train sizes ({len(lc['train_sizes'])} points): {lc['train_sizes']}")
    print(f"Saved: {summary['artifacts']}")
    return 0


if __name__ == "__main__":
    if __package__ is None or __package__ == "":
        sys.path.insert(0, str(default_base_dir()))
    raise SystemExit(main())
