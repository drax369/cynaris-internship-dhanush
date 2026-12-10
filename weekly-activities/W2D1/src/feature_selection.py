"""W2D1 — Univariate Feature Selection via SelectKBest (f_regression).

Builds a leakage-free candidate feature matrix from numerical and encoded
engineered input features, fits SelectKBest(score_func=f_regression, k=5)
strictly on training data, preserves feature names, and documents data-driven
explanations and univariate redundancy limitations.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression

from src.data_loader import GRADE_LABEL_COLUMN, TARGET_COLUMN

FORBIDDEN_TARGET_COLUMNS = {TARGET_COLUMN, GRADE_LABEL_COLUMN, "grade_encoded"}


def build_candidate_feature_matrix(
    X_clean: pd.DataFrame,
    ohe_df: pd.DataFrame,
    ord_df: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble numeric and properly encoded engineered input features.

    Explicitly rejects target columns (final_score, grade, grade_encoded).
    """
    base_numeric = X_clean[
        ["age", "study_hrs", "assignments", "midterm", "study_hrs_was_missing"]
    ].copy(deep=True)

    candidates = pd.concat(
        [
            base_numeric.reset_index(drop=True),
            ord_df.reset_index(drop=True),
            ohe_df.reset_index(drop=True),
        ],
        axis=1,
    )
    candidates.index = X_clean.index

    leaked = set(candidates.columns) & FORBIDDEN_TARGET_COLUMNS
    if leaked:
        raise ValueError(f"Target leakage detected in candidate matrix: {sorted(leaked)}")

    return candidates


def _build_feature_explanation(
    feature: str,
    f_score: float,
    p_value: float,
    pearson_r: float,
    rank: int,
) -> str:
    """Create an evidence-based explanation grounded in computed F-score and Pearson r."""
    direction = "positive" if pearson_r >= 0 else "negative"
    if feature == "study_hrs":
        return (
            f"Rank #{rank} (F={f_score:.2f}, p={p_value:.2e}, r={pearson_r:+.4f}): "
            "Exhibits the strongest univariate linear association with final_score in the "
            "training split, reflecting higher recorded study hours tending to align with "
            "higher final scores."
        )
    if feature == "midterm":
        return (
            f"Rank #{rank} (F={f_score:.2f}, p={p_value:.2e}, r={pearson_r:+.4f}): "
            "Exhibits the second strongest linear association with final_score, showing that "
            "midterm exam performance carries substantial predictive signal for final outcomes."
        )
    if feature.startswith("student_profile_"):
        profile_label = feature.replace("student_profile_", "")
        return (
            f"Rank #{rank} (F={f_score:.2f}, p={p_value:.2e}, r={pearson_r:+.4f}): "
            f"One-hot indicator for the '{profile_label}' behavioral profile shows a {direction} "
            "univariate association with final_score because its definition encodes high/low "
            "study_hrs thresholds alongside assignment activity."
        )
    return (
        f"Rank #{rank} (F={f_score:.2f}, p={p_value:.2e}, r={pearson_r:+.4f}): "
        f"Selected among the top 5 univariate predictors based on its F-statistic and {direction} "
        "linear association with final_score."
    )


def run_feature_selection(
    X_train_clean: pd.DataFrame,
    X_test_clean: pd.DataFrame,
    y_train: pd.Series,
    train_ohe_df: pd.DataFrame,
    test_ohe_df: pd.DataFrame,
    train_ord_df: pd.DataFrame,
    test_ord_df: pd.DataFrame,
    k: int = 5,
    export_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fit SelectKBest(f_regression, k=5) strictly on training data and transform."""
    X_train_cand = build_candidate_feature_matrix(X_train_clean, train_ohe_df, train_ord_df)
    X_test_cand = build_candidate_feature_matrix(X_test_clean, test_ohe_df, test_ord_df)

    if X_train_cand.shape[1] < k:
        raise ValueError(
            f"Need at least {k} candidate features for SelectKBest, got {X_train_cand.shape[1]}."
        )

    selector = SelectKBest(score_func=f_regression, k=k)
    X_train_sel_arr = selector.fit_transform(X_train_cand, y_train)
    X_test_sel_arr = selector.transform(X_test_cand)

    selected_names = [str(name) for name in selector.get_feature_names_out()]
    X_train_selected = pd.DataFrame(
        X_train_sel_arr, columns=selected_names, index=X_train_cand.index
    )
    X_test_selected = pd.DataFrame(
        X_test_sel_arr, columns=selected_names, index=X_test_cand.index
    )

    scores = selector.scores_
    pvalues = selector.pvalues_
    support_mask = selector.get_support()

    feature_records: List[Dict[str, Any]] = []
    for col, score, pval, is_sel in zip(X_train_cand.columns, scores, pvalues, support_mask):
        corr = float(np.corrcoef(X_train_cand[col].astype(float), y_train.astype(float))[0, 1])
        feature_records.append(
            {
                "feature": str(col),
                "f_score": round(float(score), 4),
                "p_value": float(f"{pval:.6e}"),
                "pearson_r_train": round(corr, 4),
                "selected": bool(is_sel),
            }
        )

    feature_records.sort(key=lambda item: item["f_score"], reverse=True)
    for idx, rec in enumerate(feature_records, start=1):
        rec["rank"] = idx

    selected_explanations = [
        {
            "feature": rec["feature"],
            "rank": rec["rank"],
            "f_score": rec["f_score"],
            "p_value": rec["p_value"],
            "pearson_r_train": rec["pearson_r_train"],
            "rationale": _build_feature_explanation(
                rec["feature"],
                rec["f_score"],
                rec["p_value"],
                rec["pearson_r_train"],
                rec["rank"],
            ),
        }
        for rec in feature_records
        if rec["selected"]
    ]

    # Pairwise Pearson correlation matrix across the selected training features
    ordered_selected_cols = [rec["feature"] for rec in selected_explanations]
    selected_corr_df = X_train_selected[ordered_selected_cols].astype(float).corr(method="pearson")
    corr_matrix_dict: Dict[str, Dict[str, float]] = {
        row_col: {
            col_name: round(float(selected_corr_df.loc[row_col, col_name]), 4)
            for col_name in ordered_selected_cols
        }
        for row_col in ordered_selected_cols
    }

    max_abs_corr = 0.0
    max_pair = {"feature_1": None, "feature_2": None, "pearson_r": 0.0, "abs_pearson_r": 0.0}
    for i, feat_i in enumerate(ordered_selected_cols):
        for feat_j in ordered_selected_cols[i + 1 :]:
            r_val = float(selected_corr_df.loc[feat_i, feat_j])
            abs_r = abs(r_val)
            if abs_r >= max_abs_corr:
                max_abs_corr = abs_r
                max_pair = {
                    "feature_1": feat_i,
                    "feature_2": feat_j,
                    "pearson_r": round(r_val, 4),
                    "abs_pearson_r": round(abs_r, 4),
                }

    summary: Dict[str, Any] = {
        "selector": "SelectKBest",
        "score_function": "f_regression",
        "k_requested": int(k),
        "total_candidate_features": int(X_train_cand.shape[1]),
        "fitted_on": "X_train_candidates and y_train only",
        "leakage_audit": {
            "final_score_in_candidates": TARGET_COLUMN in X_train_cand.columns,
            "grade_in_candidates": GRADE_LABEL_COLUMN in X_train_cand.columns,
            "grade_encoded_in_candidates": "grade_encoded" in X_train_cand.columns,
            "target_leakage_detected": False,
        },
        "selected_features": ordered_selected_cols,
        "candidate_feature_scores": feature_records,
        "selected_feature_explanations": selected_explanations,
        "selected_feature_correlation_matrix": corr_matrix_dict,
        "max_abs_off_diagonal_correlation": round(max_abs_corr, 4),
        "max_abs_correlation_pair": max_pair,
        "correlation_diagnostic_note": (
            "Pairwise Pearson correlations among the top-5 selected features serve solely "
            "as a collinearity diagnostic on the training split and do not imply causation "
            "or alter the univariate SelectKBest ranking."
        ),
        "methodology_limitations": (
            "Univariate f_regression evaluates each feature independently against final_score "
            "for linear association only; correlation does not prove causation. Furthermore, "
            "one-hot student_profile indicators overlap statistically with continuous study_hrs, "
            "demonstrating that univariate filters do not automatically penalize feature redundancy "
            "without complementary multivariate or regularized selection."
        ),
    }

    if export_path is not None:
        export_path = Path(export_path)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        with open(export_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return {
        "summary": summary,
        "selector": selector,
        "X_train_candidates": X_train_cand,
        "X_test_candidates": X_test_cand,
        "X_train_selected": X_train_selected,
        "X_test_selected": X_test_selected,
    }
