"""W2D4 — Publication-Quality Scaling & Cross-Validation Visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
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
    X_train_num: pd.DataFrame,
    scaled_train: Dict[str, pd.DataFrame],
    cv_results: Dict[str, Any],
    features: List[str],
    docs_dir: Path,
    plots_dir: Path,
) -> Dict[str, str]:
    """Generate scaling comparison boxplots (in docs/ & evidence/plots/), distributions, and CV plot."""
    _style()
    docs_dir = Path(docs_dir)
    plots_dir = Path(plots_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    short_names = {
        "age": "age",
        "study_hrs": "study_hrs",
        "assignments": "assign",
        "midterm": "midterm",
        "study_hrs_per_assignment": "hrs/assign",
        "workload_efficiency_index": "workload",
        "prep_intensity_score": "prep_idx",
        "midterm_per_study_hr": "mid/hr",
    }

    # 1. docs/scaling_comparison.png (and copy to evidence/plots/scaling_comparison.png)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    panels = [
        ("Original Unscaled Training Predictors", X_train_num, "Raw Scale"),
        ("StandardScaler (Mean = 0, Std = 1)", scaled_train["standard"], "Z-Score"),
        ("MinMaxScaler ([0, 1] Training Bounds)", scaled_train["minmax"], "Min-Max [0, 1]"),
        ("RobustScaler (Median = 0, IQR = 1)", scaled_train["robust"], "IQR Units"),
    ]
    for ax, (title, df_panel, ylab) in zip(axes.ravel(), panels):
        renamed = df_panel[features].rename(columns=short_names)
        melted = renamed.melt(var_name="Feature", value_name="Value")
        sns.boxplot(
            data=melted,
            x="Feature",
            y="Value",
            hue="Feature",
            palette="Set2",
            legend=False,
            ax=ax,
        )
        if "StandardScaler" in title or "RobustScaler" in title:
            ax.axhline(0.0, color="#d62728", linestyle="--", linewidth=1.2)
        elif "MinMaxScaler" in title:
            ax.axhline(0.0, color="#d62728", linestyle=":", linewidth=1.2)
            ax.axhline(1.0, color="#2ca02c", linestyle=":", linewidth=1.2)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("W2D4 Comparative Boxplots: Original vs. Standard, MinMax & Robust Scaling (Train n=64)", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    docs_comp_path = docs_dir / "scaling_comparison.png"
    ev_comp_path = plots_dir / "scaling_comparison.png"
    fig.savefig(docs_comp_path, dpi=300, bbox_inches="tight")
    fig.savefig(ev_comp_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Before vs after KDE distributions for 4 focal predictors
    focal = ["study_hrs", "midterm", "workload_efficiency_index", "prep_intensity_score"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for ax, col in zip(axes.ravel(), focal):
        sns.kdeplot(X_train_num[col], color="#1f77b4", linewidth=2, label="Original (Unscaled)", ax=ax)
        ax2 = ax.twinx()
        sns.kdeplot(scaled_train["standard"][col], color="#2ca02c", linestyle="--", linewidth=2, label="StandardScaler", ax=ax2)
        sns.kdeplot(scaled_train["robust"][col], color="#d62728", linestyle=":", linewidth=2, label="RobustScaler", ax=ax2)
        ax.set_title(f"Distribution Shape Preserved Under Scaling: {col}")
        ax.set_xlabel("Feature Value (Bottom: Raw | Overlay: Scaled)")
        ax.set_ylabel("Raw Density", color="#1f77b4")
        ax2.set_ylabel("Scaled Density", color="#2ca02c")
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle("Shape Invariance Under Affine Scaling (StandardScaler & RobustScaler)", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    dist_path = plots_dir / "distributions_before_after.png"
    fig.savefig(dist_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Leakage-safe 5-fold CV RMSE & Holdout RMSE comparison
    keys = ["standard", "minmax", "robust"]
    labels = [cv_results[k]["scaler"] for k in keys]
    cv_means = [cv_results[k]["cv_rmse_mean"] for k in keys]
    cv_stds = [cv_results[k]["cv_rmse_std"] for k in keys]
    hold_rmses = [cv_results[k]["holdout_test_rmse"] for k in keys]

    x_idx = range(len(keys))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5.5))
    b1 = ax.bar([x - width / 2 for x in x_idx], cv_means, width, yerr=cv_stds, capsize=5, color="#4c78a8", edgecolor="black", label="5-Fold CV RMSE (Train Split)")
    b2 = ax.bar([x + width / 2 for x in x_idx], hold_rmses, width, color="#2ca02c", edgecolor="black", label="Holdout Test RMSE (n=16)")
    ax.bar_label(b1, fmt="%.2f", padding=4, fontsize=9)
    ax.bar_label(b2, fmt="%.2f", padding=4, fontsize=9)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax * 1.2)
    ax.set_xticks(list(x_idx))
    ax.set_xticklabels(labels)
    ax.set_title("Leakage-Safe Pipeline Evaluation: Ridge(alpha=1.0) Across Scalers")
    ax.set_ylabel("Root Mean Squared Error (final_score points)")
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    cv_path = plots_dir / "cv_comparison.png"
    fig.savefig(cv_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "docs_scaling_comparison": str(docs_comp_path),
        "evidence_scaling_comparison": ev_comp_path.name,
        "distributions_before_after": dist_path.name,
        "cv_comparison": cv_path.name,
    }
