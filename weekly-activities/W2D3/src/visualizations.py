"""W2D3 — Publication-Quality Feature Engineering Visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _style() -> None:
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelweight": "bold",
            "figure.titlesize": 14,
            "figure.titleweight": "bold",
        }
    )


def generate_all_visualizations(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    eda_summary: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, str]:
    """Generate all three W2D3 feature engineering diagnostic figures."""
    _style()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Distributions of 4 continuous engineered features
    cont_eng = [
        ("study_hrs_per_assignment", "Study Hours / Assignment (Zero-Safe)", "#1f77b4"),
        ("workload_efficiency_index", "Workload Efficiency Index", "#2ca02c"),
        ("prep_intensity_score", "Preparation Intensity Score [0-1]", "#9467bd"),
        ("midterm_per_study_hr", "Midterm Points / Study Hour", "#ff7f0e"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (col, label, color) in zip(axes.ravel(), cont_eng):
        ser = after_df[col].astype(float)
        sns.histplot(ser, kde=True, bins=12, color=color, edgecolor="black", alpha=0.65, ax=ax)
        ax.axvline(ser.mean(), color="#d62728", linestyle="--", linewidth=1.8, label=f"Mean: {ser.mean():.2f}")
        ax.axvline(ser.median(), color="#111111", linestyle=":", linewidth=1.8, label=f"Median: {ser.median():.2f}")
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 1.24)
        ax.set_title(label)
        ax.set_xlabel(col)
        ax.set_ylabel("Student Count")
        ax.legend(loc="upper right", frameon=True)
    fig.suptitle("Engineered Continuous Feature Distributions (n=80)", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    p1 = output_dir / "engineered_distributions.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Target correlation comparison before vs after engineering
    corr_after = eda_summary["correlations_after"]
    orig_set = set(eda_summary["correlations_before"].keys())
    items = sorted(corr_after.items(), key=lambda kv: abs(kv[1]), reverse=False)
    feats = [k for k, _ in items]
    vals = [v for _, v in items]
    bar_colors = ["#4c78a8" if k in orig_set else "#2ca02c" for k in feats]

    fig, ax = plt.subplots(figsize=(12, 6.5))
    bars = ax.barh(feats, vals, color=bar_colors, edgecolor="black", alpha=0.88)
    ax.axvline(0.0, color="#333333", linewidth=1.2)
    for bar, v in zip(bars, vals):
        offset = 0.02 if v >= 0 else -0.02
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, bar.get_y() + bar.get_height() / 2.0, f"r = {v:+.4f}", va="center", ha=ha, fontsize=9)
    ax.set_xlim(-0.85, 1.05)
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor="#4c78a8", edgecolor="black", label="Original Numeric Predictors"),
            Patch(facecolor="#2ca02c", edgecolor="black", label="Newly Engineered Features"),
        ],
        loc="lower right",
        frameon=True,
    )
    ax.set_title("Pearson Correlation with final_score: Original vs. Engineered Predictors", pad=10)
    ax.set_xlabel("Pearson Correlation Coefficient (r)")
    ax.set_ylabel("Predictor Column")
    plt.tight_layout()
    p2 = output_dir / "correlation_before_after.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Relationships between key engineered features and final_score
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    reg_cols = [
        ("prep_intensity_score", "Preparation Intensity Score"),
        ("workload_efficiency_index", "Workload Efficiency Index"),
        ("study_hrs_per_assignment", "Study Hours per Assignment"),
    ]
    for ax, (col, label) in zip(axes.ravel()[:3], reg_cols):
        r_val = corr_after[col]
        sns.regplot(
            data=after_df,
            x=col,
            y="final_score",
            scatter_kws={"alpha": 0.75, "color": "#1f77b4", "edgecolor": "black", "s": 42},
            line_kws={"color": "#d62728", "linewidth": 2},
            ax=ax,
        )
        ax.set_title(f"{label} vs. final_score (r = {r_val:+.4f})")
        ax.set_xlabel(label)
        ax.set_ylabel("Final Score")

    ax4 = axes.ravel()[3]
    sns.boxplot(
        data=after_df,
        x="is_collaborative_study",
        y="final_score",
        hue="is_collaborative_study",
        palette=["#b0c4de", "#2ca02c"],
        legend=False,
        ax=ax4,
        width=0.5,
    )
    ax4.set_xticks([0, 1])
    ax4.set_xticklabels(["0 (Self/Online)", "1 (Group_Study)"])
    ax4.set_title(f"is_collaborative_study vs. final_score (r = {corr_after['is_collaborative_study']:+.4f})")
    ax4.set_xlabel("Collaborative Study Mode Indicator")
    ax4.set_ylabel("Final Score")

    fig.suptitle("Engineered Predictors vs. Final Score (Observational Association Only)", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = output_dir / "feature_target_relationships.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "engineered_distributions": p1.name,
        "correlation_before_after": p2.name,
        "feature_target_relationships": p3.name,
    }
