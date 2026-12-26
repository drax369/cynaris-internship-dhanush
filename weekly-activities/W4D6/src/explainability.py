"""SHAP LinearExplainer explainability for Adult Income LogisticRegression."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def explain_adult_logistic_model(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    plots_dir: Path,
    sample_size: int = 1000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compute SHAP LinearExplainer values aligned to exact preprocessed feature names and save plots."""
    plots_path = Path(plots_dir)
    plots_path.mkdir(parents=True, exist_ok=True)

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    feature_names: List[str] = [str(name) for name in preprocessor.get_feature_names_out()]
    X_train_proc = np.asarray(preprocessor.transform(X_train), dtype=float)
    X_test_proc = np.asarray(preprocessor.transform(X_test), dtype=float)

    if len(feature_names) != X_train_proc.shape[1]:
        raise ValueError(
            f"Feature name count mismatch: {len(feature_names)} names vs {X_train_proc.shape[1]} columns."
        )

    rng = np.random.default_rng(random_state)
    eval_n = min(sample_size, X_test_proc.shape[0])
    eval_indices = rng.choice(X_test_proc.shape[0], size=eval_n, replace=False)
    eval_indices.sort()

    X_eval_proc = X_test_proc[eval_indices]
    y_eval_true = np.asarray(y_test)[eval_indices]
    y_eval_prob = pipeline.predict_proba(X_test.iloc[eval_indices])[:, 1]

    # Exact closed-form SHAP values for LogisticRegression using training distribution background.
    explainer = shap.LinearExplainer(classifier, X_train_proc)
    shap_values = np.asarray(explainer.shap_values(X_eval_proc), dtype=float)
    base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    ranking_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs_shap,
            "mean_signed_shap": np.mean(shap_values, axis=0),
            "model_coefficient": classifier.coef_.reshape(-1),
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # 1. Global SHAP summary beeswarm plot
    plt.close("all")
    shap.summary_plot(
        shap_values,
        X_eval_proc,
        feature_names=feature_names,
        max_display=15,
        show=False,
    )
    plt.title("SHAP Summary (Beeswarm) — Top 15 Income (>50K) Log-Odds Drivers", fontsize=11, fontweight="bold")
    beeswarm_path = plots_path / "shap_summary_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=150, bbox_inches="tight")
    plt.close("all")

    # 2. Global mean |SHAP| feature importance bar plot
    top15 = ranking_df.head(15).iloc[::-1]
    fig_bar, ax_bar = plt.subplots(figsize=(9.5, 5.8))
    colors = ["#2471a3" if v >= 0 else "#c0392b" for v in top15["model_coefficient"]]
    ax_bar.barh(top15["feature"], top15["mean_abs_shap"], color=colors, edgecolor="#1f2937", linewidth=0.4)
    ax_bar.set_xlabel("Mean |SHAP value| (Average Impact on >50K Log-Odds)")
    ax_bar.set_title("Global Feature Importance via SHAP LinearExplainer (Blue = +, Red = - Coefficient)")
    ax_bar.grid(axis="x", alpha=0.25)
    for idx, (_, row) in enumerate(top15.iterrows()):
        ax_bar.text(row["mean_abs_shap"] + 0.01, idx, f"{row['mean_abs_shap']:.3f}", va="center", fontsize=8)
    fig_bar.tight_layout()
    bar_path = plots_path / "shap_feature_importance_bar.png"
    fig_bar.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close(fig_bar)

    # 3. Local explanation (waterfall) for a high-confidence positive or borderline female/male test instance
    # Prefer a high-probability >50K instance so positive & negative pushes are clear and intuitive.
    pos_candidates = np.where((y_eval_true == 1) & (y_eval_prob >= 0.70))[0]
    local_pos = int(pos_candidates[0]) if len(pos_candidates) > 0 else int(np.argmax(y_eval_prob))
    orig_test_idx = int(eval_indices[local_pos])
    local_shap = shap_values[local_pos]
    local_pred_log_odds = float(base_value + np.sum(local_shap))
    local_pred_prob = float(y_eval_prob[local_pos])

    explanation_obj = shap.Explanation(
        values=local_shap,
        base_values=base_value,
        data=np.round(X_eval_proc[local_pos], 3),
        feature_names=feature_names,
    )
    plt.close("all")
    shap.plots.waterfall(explanation_obj, max_display=12, show=False)
    plt.title(
        f"Local SHAP Waterfall — Test Row #{orig_test_idx} (P(>50K)={local_pred_prob:.3f}, True={int(y_eval_true[local_pos])})",
        fontsize=10.5,
        fontweight="bold",
        pad=14,
    )
    waterfall_path = plots_path / "shap_local_waterfall.png"
    plt.savefig(waterfall_path, dpi=150, bbox_inches="tight")
    plt.close("all")

    local_df = pd.DataFrame(
        {
            "feature": feature_names,
            "shap_value": local_shap,
            "abs_shap": np.abs(local_shap),
        }
    ).sort_values("abs_shap", ascending=False)

    top_positive_local = [
        {"feature": str(r["feature"]), "shap_value": round(float(r["shap_value"]), 4)}
        for _, r in local_df[local_df["shap_value"] > 0].head(5).iterrows()
    ]
    top_negative_local = [
        {"feature": str(r["feature"]), "shap_value": round(float(r["shap_value"]), 4)}
        for _, r in local_df[local_df["shap_value"] < 0].head(5).iterrows()
    ]

    return {
        "explainer_type": "shap.LinearExplainer",
        "evaluated_test_samples": int(eval_n),
        "feature_count": len(feature_names),
        "expected_base_value_log_odds": round(base_value, 4),
        "shap_matrix_shape": [int(shap_values.shape[0]), int(shap_values.shape[1])],
        "top_global_features": [
            {
                "feature": str(r["feature"]),
                "mean_abs_shap": round(float(r["mean_abs_shap"]), 4),
                "model_coefficient": round(float(r["model_coefficient"]), 4),
            }
            for _, r in ranking_df.head(12).iterrows()
        ],
        "local_instance_summary": {
            "test_row_index": orig_test_idx,
            "raw_profile": {
                k: (None if pd.isna(v) else (int(v) if isinstance(v, (np.integer, int)) else str(v)))
                for k, v in X_test.iloc[orig_test_idx].to_dict().items()
            },
            "true_label": int(y_eval_true[local_pos]),
            "predicted_prob_gt50k": round(local_pred_prob, 4),
            "predicted_log_odds": round(local_pred_log_odds, 4),
            "top_positive_drivers": top_positive_local,
            "top_negative_drivers": top_negative_local,
        },
        "plot_paths": {
            "shap_summary_beeswarm": str(beeswarm_path),
            "shap_feature_importance_bar": str(bar_path),
            "shap_local_waterfall": str(waterfall_path),
        },
        "interpretation_guide": (
            "In LogisticRegression log-odds space, positive SHAP values push f(x) upward toward income >50K, "
            "whereas negative SHAP values push f(x) downward toward <=50K relative to E[f(x)]."
        ),
    }
