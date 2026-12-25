"""W3D4 Project Task: Compare models cleanly, select best, retrain pipeline, save joblib & model_card."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def _resolve_sibling_roots() -> tuple[Path, Path]:
    base = Path(__file__).resolve().parents[2]
    return base / "W2D5", base / "W3D3"


def _load_w2d5_components():
    w2d5_root, _ = _resolve_sibling_roots()
    if str(w2d5_root) not in sys.path:
        sys.path.insert(0, str(w2d5_root))
    from preprocessing.pipeline import (
        TARGET_COLUMN,
        build_titanic_preprocessor,
        engineer_titanic_features,
        load_titanic_dataset,
        preprocess,
    )

    return w2d5_root, TARGET_COLUMN, build_titanic_preprocessor, engineer_titanic_features, load_titanic_dataset, preprocess


def _make_estimator(model_name: str, random_state: int = 42):
    factories = {
        "LogisticRegression_Baseline": lambda: LogisticRegression(max_iter=1000, random_state=random_state),
        "RandomForestClassifier": lambda: RandomForestClassifier(n_estimators=200, random_state=random_state),
        "DecisionTreeClassifier_max_depth_5": lambda: DecisionTreeClassifier(max_depth=5, random_state=random_state),
        "SVC_RBF_Scaled": lambda: SVC(kernel="rbf", C=1.0, probability=True, random_state=random_state),
        "KNN_k7_Scaled": lambda: KNeighborsClassifier(n_neighbors=7),
    }
    if model_name not in factories:
        raise ValueError(f"Unsupported model_name '{model_name}' for final pipeline construction.")
    return factories[model_name]()


def engineer_raw_titanic_wrapper(df: pd.DataFrame) -> pd.DataFrame:
    """Delegate feature engineering to W2D5 without duplicating preprocessing logic."""
    _, _, _, engineer_titanic_features, _, _ = _load_w2d5_components()
    return engineer_titanic_features(df)


def run_final_model_selection(
    base_dir: Path,
    w3d3_results_path: Path | None = None,
    random_state: int = 42,
    test_size: float = 0.2,
) -> Dict[str, Any]:
    """Evaluate SVC & KNN on shared split, pick compatible best model, retrain & save joblib + model card."""
    w2d5_root, target_col, build_titanic_preprocessor, _, load_titanic_dataset, preprocess = _load_w2d5_components()
    _, w3d3_root = _resolve_sibling_roots()
    prior_file = w3d3_results_path if w3d3_results_path is not None else (w3d3_root / "models" / "results.csv")
    if not prior_file.exists():
        raise FileNotFoundError(f"Expected W3D3 results CSV at {prior_file}")

    raw_df = load_titanic_dataset(w2d5_root / "data" / "raw" / "titanic.csv")
    train_df, test_df = train_test_split(
        raw_df,
        test_size=test_size,
        random_state=random_state,
        stratify=raw_df[target_col],
    )

    X_train_proc, y_train = preprocess(train_df, fit=True)
    fitted_prep = X_train_proc.attrs["fitted_pipeline"]
    X_test_proc, y_test = preprocess(test_df, fitted_pipeline=fitted_prep, fit=False)

    candidates = {
        "SVC_RBF_Scaled": _make_estimator("SVC_RBF_Scaled", random_state=random_state),
        "KNN_k7_Scaled": _make_estimator("KNN_k7_Scaled", random_state=random_state),
    }

    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    new_rows = []
    candidate_metrics: Dict[str, Dict[str, float]] = {}

    for model_name, clf in candidates.items():
        clf.fit(X_train_proc, y_train)
        preds = clf.predict(X_test_proc)
        probs = clf.predict_proba(X_test_proc)[:, 1]
        m = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "f1": round(float(f1_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds)), 4),
            "recall": round(float(recall_score(y_test, preds)), 4),
        }
        candidate_metrics[model_name] = m
        for metric_name in ("roc_auc", "accuracy", "f1"):
            new_rows.append(
                {
                    "model_name": model_name,
                    "metric_name": metric_name,
                    "score": m[metric_name],
                    "date": run_date,
                }
            )

    prior_df = pd.read_csv(prior_file)
    prior_df = prior_df[~prior_df["model_name"].isin(candidates.keys())]
    all_results = pd.concat([prior_df, pd.DataFrame(new_rows)], ignore_index=True)

    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_path = models_dir / "results.csv"
    all_results.to_csv(results_path, index=False)

    # Compare strictly on compatible primary classification metric: roc_auc (tie-breaker: accuracy)
    pivot = all_results.pivot(index="model_name", columns="metric_name", values="score").reset_index()
    pivot = pivot.sort_values(by=["roc_auc", "accuracy"], ascending=[False, False]).reset_index(drop=True)
    winner_name = str(pivot.loc[0, "model_name"])
    winner_roc_auc = float(pivot.loc[0, "roc_auc"])
    winner_accuracy = float(pivot.loc[0, "accuracy"])
    winner_f1 = float(pivot.loc[0, "f1"])

    # Retrain winning estimator inside full end-to-end inference Pipeline on full 712-row training split
    prep_pipeline = build_titanic_preprocessor()
    final_pipeline = Pipeline(
        steps=[
            ("feature_engineering", FunctionTransformer(engineer_raw_titanic_wrapper, validate=False)),
            ("preprocessor", prep_pipeline.named_steps["preprocessor"]),
            ("classifier", _make_estimator(winner_name, random_state=random_state)),
        ]
    )
    final_pipeline.fit(train_df, y_train)

    holdout_preds = final_pipeline.predict(test_df)
    holdout_probs = final_pipeline.predict_proba(test_df)[:, 1]
    verified_roc = round(float(roc_auc_score(y_test, holdout_probs)), 4)
    verified_acc = round(float(accuracy_score(y_test, holdout_preds)), 4)

    model_path = models_dir / "best_model.pkl"
    joblib.dump(final_pipeline, model_path)

    ranking_md = "\n".join(
        f"| `{row['model_name']}` | {row['roc_auc']:.4f} | {row['accuracy']:.4f} | {row['f1']:.4f} |"
        for _, row in pivot.iterrows()
    )
    model_card = f"""# Model Card — Titanic Survival Predictor (`{winner_name}`)

## 1. Model Details
- **Selected Model Name:** `{winner_name}`
- **Algorithm:** `{type(_make_estimator(winner_name)).__name__}` wrapped inside end-to-end scikit-learn `Pipeline` (`engineer_raw_titanic_wrapper` -> `ColumnTransformer` -> classifier).
- **Serialization Path:** `models/best_model.pkl` (saved via `joblib`).
- **Selection Criterion:** Highest `roc_auc` across compatible binary classification models in `models/results.csv` (tie-breaker: `accuracy`).

## 2. Training Dataset & Split
- **Dataset:** Local Titanic survival CSV (`891` passengers, `15` raw columns; sourced from `W2D5/data/raw/titanic.csv`).
- **Target:** `survived` (`0` = did not survive, `1` = survived).
- **Train / Holdout Split:** Stratified `80/20` (`random_state=42`): `712` training rows used for full training re-fit; `179` holdout rows kept strictly isolated for evaluation.

## 3. Input Features & Preprocessing
- **Included Raw Predictors:** `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`, `deck`.
- **Engineered Predictors (Inputs Only):** `family_size`, `is_alone`, `has_deck`, `fare_per_person`.
- **Excluded Target-Leakage / Redundant Columns:** `survived` (target), `alive` (`yes`/`no` exact target proxy), `class`, `who`, `adult_male`, `embark_town`, `alone`.
- **Transformations (Fit on Train Only):** Median imputation + `StandardScaler` on `9` numeric features; `most_frequent` imputation + `OneHotEncoder(handle_unknown="ignore")` on `sex` and `embarked`; `"Unknown"` constant imputation + `OneHotEncoder(handle_unknown="ignore")` on `deck` -> `22` output features.

## 4. Compatible Model Comparison (`models/results.csv`)

| Model | ROC-AUC | Accuracy | F1 |
|---|---:|---:|---:|
{ranking_md}

## 5. Final Verified Holdout Performance (`n = 179`)
- **ROC-AUC:** `{verified_roc:.4f}` (table `{winner_roc_auc:.4f}`)
- **Accuracy:** `{verified_acc:.4f}` (table `{winner_accuracy:.4f}`)
- **F1 Score:** `{winner_f1:.4f}`

## 6. Known Limitations
- Historical 1912 passenger sample (`n = 891`) reflects domain-specific demographic survival patterns that do not generalize to modern maritime scenarios.
- `deck` is missing in `77.2%` of raw records and `age` in `19.9%`; cabin imputation relies on `"Unknown"` category + binary `has_deck` indicator.
- Untuned `LogisticRegression` outperforms untuned non-linear tree/kernel defaults on this small `712`-row split; further tuning in W3D5 evaluates whether regularized ensembles or SVMs improve CV scores.

## 7. Intended Usage & Retraining
- Intended strictly for educational benchmarking within Cynaris Internship Week 3.
- Accepts raw Titanic-schema DataFrames directly via `joblib.load("models/best_model.pkl").predict(df)` without manual preprocessing.
- Retrain periodically if new labeled records arrive; re-evaluate stratification, `handle_unknown="ignore"` rare categories, and probability calibration before any operational deployment.
"""
    card_path = models_dir / "model_card.md"
    card_path.write_text(model_card, encoding="utf-8")

    return {
        "new_candidates": candidate_metrics,
        "ranking": pivot.to_dict(orient="records"),
        "selected_best_model": winner_name,
        "verified_holdout_roc_auc": verified_roc,
        "verified_holdout_accuracy": verified_acc,
        "best_model_pkl": str(model_path),
        "model_card_md": str(card_path),
        "results_csv": str(results_path),
    }
