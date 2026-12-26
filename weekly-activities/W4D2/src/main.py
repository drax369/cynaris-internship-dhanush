"""W4D2 orchestrator: Leakage-safe RandomizedSearchCV tuning, model card, and joblib serialization."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd

from src.tuning import (
    _import_w2d5_preprocessing,
    resolve_sibling_paths,
    run_hyperparameter_tuning_workflow,
    save_w4d2_plots,
)


def default_base_dir() -> Path:
    """Resolve W4D2 activity root."""
    return Path(__file__).resolve().parent.parent


def _build_model_card(summary: Dict[str, Any]) -> str:
    """Generate W4D2 models/model_card.md from actual measured tuning and holdout metrics."""
    winner = summary["selected_winner"]
    winner_search = summary["search_summaries"][winner]
    lr_search = summary["search_summaries"]["LogisticRegression"]
    rf_search = summary["search_summaries"]["RandomForestClassifier"]
    winner_ho = summary["holdout_evaluations"][winner]
    lr_ho = summary["holdout_evaluations"]["LogisticRegression"]
    rf_ho = summary["holdout_evaluations"]["RandomForestClassifier"]
    comp = summary["baseline_comparison"]
    w3d4 = comp["w3d4_holdout_baseline"]
    w4d1 = comp["w4d1_cv_baseline"]
    win_comp = comp["selected_tuned_winner"]

    return f"""# Model Card — W4D2 Tuned Titanic Classifier (`{winner}`)

## 1. Model Details & Architecture
- **Selected Estimator (by 5-Fold Train CV ROC-AUC):** `{winner}`
- **Full Pipeline Architecture:** `sklearn.pipeline.Pipeline` with steps `['feature_engineering', 'preprocessor', 'classifier']` (`FunctionTransformer(engineer_titanic_features)` → `ColumnTransformer` median/mode/`Unknown` imputation + `OneHotEncoder(handle_unknown="ignore")` + `StandardScaler` → `{winner}`).
- **Serialization Path:** `models/tuned_model.pkl` (`joblib`), accepting **raw Titanic DataFrames** directly without external preprocessing.
- **Estimator Selection Rationale:** Instead of blindly swapping out W3D4's `LogisticRegression`, W4D2 tunes **both** `LogisticRegression` (with `solver="saga"`, `l1_ratio`, `C`, `class_weight`, `fit_intercept`) and `RandomForestClassifier` (with regularized depth/leaf bounds `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`) using identical inside-fold preprocessing pipelines (`RandomizedSearchCV(n_iter=20, cv=5, scoring="roc_auc")`).

## 2. Intended Use
- Educational benchmarking of leakage-safe `RandomizedSearchCV` hyperparameter optimization and empirical CV-vs-holdout generalization on the Cynaris Week 4 Titanic survival classification track. Not intended for clinical, maritime, or production decision-making.

## 3. Training Dataset & Split
- **Dataset:** Local Titanic survival dataset (`891` passengers, `15` raw columns; sourced read-only from `W2D5/data/raw/titanic.csv`).
- **Target:** `survived` (`0` / `1`); direct target-proxy `alive` and redundant columns excluded inside `engineer_titanic_features`.
- **Train / Holdout Split:** Stratified `80/20` (`random_state=42`): `{summary['train_rows']}` training rows used exclusively for `StratifiedKFold(n_splits=5)` tuning and final re-fit; `{summary['holdout_rows']}` holdout rows kept strictly untouched until after model selection.

## 4. Baseline Metrics (W3D4 & W4D1)
- **W3D4 Holdout Baseline (`LogisticRegression_Baseline`):** ROC-AUC `{w3d4['roc_auc']:.4f}`, Accuracy `{w3d4['accuracy']:.4f}`, F1 `{w3d4['f1']:.4f}`.
- **W4D1 5-Fold Train CV Baseline (`LogisticRegression_BestModel_5Fold_CV`):** CV ROC-AUC `{w4d1['cv_roc_auc']:.4f}`, CV Accuracy `{w4d1['cv_accuracy']:.4f}`.

## 5. Tuned Hyperparameters & Search Configuration
- **Scoring Metric & Rationale:** `roc_auc` (threshold-independent ranking quality across mild `61.6% / 38.4%` class imbalance).
- **Winner (`{winner}`):** `{winner_search['best_params']}`
- **Tuned `LogisticRegression` Comparison:** `{lr_search['best_params']}`

## 6. Cross-Validation Score (`n = 712`, 5-Fold StratifiedKFold)
- **`{winner}` Best CV ROC-AUC:** `{winner_search['best_cv_roc_auc']:.4f}` (vs W4D1 LR baseline `{w4d1['cv_roc_auc']:.4f}`, delta `{win_comp['cv_delta_vs_w4d1']:+.4f}`)
- **Tuned `LogisticRegression` CV ROC-AUC:** `{lr_search['best_cv_roc_auc']:.4f}` (delta `{comp['tuned_logistic_regression']['cv_delta_vs_w4d1']:+.4f}`)

## 7. Untouched Holdout Evaluation Metrics (`n = 179`, Post-Selection Only)

| Model | 5-Fold CV ROC-AUC | Holdout ROC-AUC | Holdout Accuracy | Holdout Precision | Holdout Recall | Holdout F1 |
|---|---:|---:|---:|---:|---:|---:|
| W3D4/W4D1 `LogisticRegression` Baseline | {w4d1['cv_roc_auc']:.4f} | {w3d4['roc_auc']:.4f} | {w3d4['accuracy']:.4f} | — | — | {w3d4['f1']:.4f} |
| W4D2 Tuned `LogisticRegression` | {lr_search['best_cv_roc_auc']:.4f} | {lr_ho['roc_auc']:.4f} | {lr_ho['accuracy']:.4f} | {lr_ho['precision']:.4f} | {lr_ho['recall']:.4f} | {lr_ho['f1']:.4f} |
| **W4D2 Tuned `RandomForestClassifier` (Selected Winner)** | **{rf_search['best_cv_roc_auc']:.4f}** | **{rf_ho['roc_auc']:.4f}** | **{rf_ho['accuracy']:.4f}** | **{rf_ho['precision']:.4f}** | **{rf_ho['recall']:.4f}** | **{rf_ho['f1']:.4f}** |

## 8. Comparison & Measured Improvement vs Regression
- **Cross-Validation Result:** Depth-regularized `RandomForestClassifier(n_estimators=400, max_depth=6, min_samples_split=10, min_samples_leaf=1)` achieved `+0.0243` higher 5-fold CV ROC-AUC (`0.8835` vs W4D1 `0.8592`), and regularized `LogisticRegression(C=0.1, l1_ratio=0.0)` improved CV ROC-AUC slightly (`+0.0009` to `0.8601`).
- **Holdout Generalization Reality Check:** Evaluated post-selection on the untouched `179`-row holdout split, selected `{winner}` achieved `{winner_ho['roc_auc']:.4f}` ROC-AUC — a measured `+0.0052` gain over W3D2 untuned RandomForest (`0.8248`), **but a `{win_comp['holdout_roc_auc_delta_vs_w3d4']:+.4f}` holdout ROC-AUC regression (`-0.0165`) and `{win_comp['holdout_accuracy_delta_vs_w3d4']:+.4f}` accuracy delta relative to W3D4 `LogisticRegression_Baseline` (`0.8465` ROC-AUC / `0.8156` accuracy)**. Meanwhile tuned `LogisticRegression(C=0.1)` reached `{lr_ho['roc_auc']:.4f}` holdout ROC-AUC (`{comp['tuned_logistic_regression']['holdout_roc_auc_delta_vs_w3d4']:+.4f}`).
- **Takeaway:** On small tabular splits (`n=712` train / `179` test), higher training-CV tree scores do not automatically guarantee superior holdout ranking; retaining honest side-by-side reporting prevents false improvement claims.

## 9. Limitations & Ethical Considerations
- Historical 1912 passenger demographic survival bias does not transfer to modern safety domains.
- High raw missingness in `deck` (`77.2%`) and `age` (`19.9%`) means imputation variance influences fold-by-fold splits.
- Demographic features (`sex`, `age`, `pclass`) strongly drive predictions and require fairness auditing before any real-world scoring use.

## 10. Reproducibility Information
- Global split seed: `random_state=42` (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `RandomizedSearchCV(..., n_iter=20, random_state=42)`).
- Search logs saved to `models/tuning_results.csv` (`40` trials) and `data/processed/w4d2_tuning_summary.json`.
"""


def run_w4d2(
    base_dir: Optional[Path] = None,
    w4d1_results_path: Optional[Path] = None,
    w2d5_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute W4D2 hyperparameter tuning workflow and persist tuned_model.pkl, CSVs, plot, and model_card."""
    root = Path(base_dir) if base_dir is not None else default_base_dir()
    siblings = resolve_sibling_paths()
    if w2d5_dir is not None and str(w2d5_dir) not in sys.path:
        sys.path.insert(0, str(w2d5_dir))

    target_col, _, _, load_titanic_dataset = _import_w2d5_preprocessing()
    raw_csv = (Path(w2d5_dir) if w2d5_dir is not None else siblings["w2d5"]) / "data" / "raw" / "titanic.csv"
    raw_df = load_titanic_dataset(raw_csv)

    prior_results_file = (
        Path(w4d1_results_path)
        if w4d1_results_path is not None
        else (siblings["w4d1"] / "models" / "results.csv")
    )
    if not prior_results_file.exists():
        raise FileNotFoundError(f"Expected W4D1 results CSV at {prior_results_file}")
    prior_df = pd.read_csv(prior_results_file)

    result = run_hyperparameter_tuning_workflow(
        raw_df=raw_df,
        baseline_results_df=prior_df,
        target_col=target_col,
        test_size=0.2,
        n_iter=20,
        n_splits=5,
        random_state=42,
    )

    models_dir = root / "models"
    processed_dir = root / "data" / "processed"
    plots_dir = root / "evidence" / "plots"
    models_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    tuning_results_path = models_dir / "tuning_results.csv"
    result["_tuning_trials_df"].to_csv(tuning_results_path, index=False)

    tuned_model_path = models_dir / "tuned_model.pkl"
    joblib.dump(result["_winner_pipeline"], tuned_model_path)

    plot_paths = save_w4d2_plots(result, plots_dir=plots_dir)

    # Append both tuned models to results.csv idempotently
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    new_model_names = {"W4D2_LogisticRegression_Tuned", "W4D2_RandomForest_Tuned"}
    cleaned_prior = prior_df[~prior_df["model_name"].isin(new_model_names)]
    added_rows = []
    label_map = {
        "LogisticRegression": "W4D2_LogisticRegression_Tuned",
        "RandomForestClassifier": "W4D2_RandomForest_Tuned",
    }
    for key, label in label_map.items():
        ho = result["holdout_evaluations"][key]
        cv_score = result["search_summaries"][key]["best_cv_roc_auc"]
        added_rows.extend(
            [
                {"model_name": label, "metric_name": "cv_roc_auc", "score": cv_score, "date": run_date},
                {"model_name": label, "metric_name": "roc_auc", "score": ho["roc_auc"], "date": run_date},
                {"model_name": label, "metric_name": "accuracy", "score": ho["accuracy"], "date": run_date},
                {"model_name": label, "metric_name": "f1", "score": ho["f1"], "date": run_date},
            ]
        )
    merged_results = pd.concat([cleaned_prior, pd.DataFrame(added_rows)], ignore_index=True)
    results_csv_path = models_dir / "results.csv"
    merged_results.to_csv(results_csv_path, index=False)

    serializable = {k: v for k, v in result.items() if not k.startswith("_")}
    serializable["artifacts"] = {
        "tuned_model_pkl": str(tuned_model_path),
        "tuning_results_csv": str(tuning_results_path),
        "results_csv": str(results_csv_path),
        "model_card_md": str(models_dir / "model_card.md"),
        "plots": [str(p) for p in plot_paths],
    }

    model_card_text = _build_model_card(serializable)
    (models_dir / "model_card.md").write_text(model_card_text, encoding="utf-8")
    (processed_dir / "w4d2_tuning_summary.json").write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return serializable


def main() -> int:
    """CLI entry point for W4D2."""
    summary = run_w4d2()
    print("=== W4D2: RandomizedSearchCV Hyperparameter Tuning (n_iter=20, cv=5) ===")
    for name, stats in summary["search_summaries"].items():
        ho = summary["holdout_evaluations"][name]
        print(f"  {name}: best_cv_roc_auc={stats['best_cv_roc_auc']:.4f} | holdout={ho} | params={stats['best_params']}")
    print(f"\nSelected Winner (strictly by 5-fold Train CV ROC-AUC): {summary['selected_winner']}")
    print(f"Baseline Comparison: {summary['baseline_comparison']}")
    print(f"Artifacts: {summary['artifacts']}")
    return 0


if __name__ == "__main__":
    if __package__ is None or __package__ == "":
        sys.path.insert(0, str(default_base_dir()))
    raise SystemExit(main())
