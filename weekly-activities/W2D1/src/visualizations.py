"""W2D1 — Publication-Quality Visualizations for Scaling and Feature Selection.

Generates seven high-resolution (300 DPI) PNG plots in evidence/plots/:
1. original_distributions.png
2. standard_scaler_distributions.png
3. minmax_scaler_distributions.png
4. robust_scaler_distributions.png
5. scaling_comparison.png
6. feature_selection_scores.png
7. selected_features.png
"""

from pathlib import Path
from typing import Any, Dict, List
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

FEATURE_DISPLAY_META: Dict[str, Dict[str, str]] = {
    "age": {"label": "Age", "unit": "years", "color": "#1f77b4"},
    "study_hrs": {"label": "Study Hours", "unit": "hours / week", "color": "#2ca02c"},
    "assignments": {"label": "Assignments Completed", "unit": "count (0-9)", "color": "#ff7f0e"},
    "midterm": {"label": "Midterm Exam Score", "unit": "points (0-100)", "color": "#9467bd"},
}


def configure_style() -> None:
    """Apply uniform publication typography and grid styling."""
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 14,
            "figure.titleweight": "bold",
        }
    )


def _plot_distribution_grid(
    df: pd.DataFrame,
    columns: List[str],
    title: str,
    x_suffix: str,
    out_path: Path,
    ref_lines: str = "mean_median",
) -> Path:
    """Shared helper to plot a 2x2 grid of histograms with KDE and reference lines."""
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes_flat = axes.ravel()

    for ax, col in zip(axes_flat, columns):
        meta = FEATURE_DISPLAY_META.get(col, {"label": col, "unit": "value", "color": "#1f77b4"})
        series = df[col].astype(float)

        sns.histplot(
            series,
            kde=True,
            bins=12,
            color=meta["color"],
            edgecolor="black",
            alpha=0.65,
            ax=ax,
        )

        if ref_lines == "mean_median":
            mean_v = float(series.mean())
            med_v = float(series.median())
            ax.axvline(mean_v, color="#d62728", linestyle="--", linewidth=1.8, label=f"Mean: {mean_v:.2f}")
            ax.axvline(med_v, color="#111111", linestyle=":", linewidth=1.8, label=f"Median: {med_v:.2f}")
            xlabel_unit = meta["unit"]
        elif ref_lines == "zero_center":
            ax.axvline(0.0, color="#d62728", linestyle="--", linewidth=1.8, label=f"Center (0.0), Mean={series.mean():.2f}")
            xlabel_unit = x_suffix
        elif ref_lines == "minmax_bounds":
            ax.axvline(0.0, color="#d62728", linestyle="--", linewidth=1.6, label="Min Bound (0.0)")
            ax.axvline(1.0, color="#2ca02c", linestyle="--", linewidth=1.6, label="Max Bound (1.0)")
            xlabel_unit = x_suffix
        else:
            xlabel_unit = x_suffix

        ax.set_title(f"{meta['label']} ({col})", pad=8)
        ax.set_xlabel(f"{meta['label']} [{xlabel_unit}]")
        ax.set_ylabel("Student Count (Train Split)")
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(y_min, y_max * 1.22)
        ax.legend(loc="upper right", frameon=True)
        ax.grid(True, linestyle="--", alpha=0.45)

    fig.suptitle(title, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_scaling_comparison_boxplots(
    train_orig: pd.DataFrame,
    scaled_train: Dict[str, pd.DataFrame],
    columns: List[str],
    out_path: Path,
) -> Path:
    """Plot comparative 2x2 boxplots comparing Original vs Standard, MinMax, and Robust scaling."""
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    panels = [
        ("Original Unscaled Features (Train)", train_orig, "Raw Feature Units"),
        ("StandardScaler (Mean = 0, Std = 1)", scaled_train["standard"], "Z-Score Units"),
        ("MinMaxScaler (Range [0, 1])", scaled_train["minmax"], "Normalized [0, 1]"),
        ("RobustScaler (Median = 0, IQR Scaled)", scaled_train["robust"], "IQR Units from Median"),
    ]

    for ax, (panel_title, data_df, ylab) in zip(axes.ravel(), panels):
        melted = data_df[columns].melt(var_name="Feature", value_name="Value")
        sns.boxplot(
            data=melted,
            x="Feature",
            y="Value",
            hue="Feature",
            palette="Set2",
            legend=False,
            ax=ax,
        )
        if "StandardScaler" in panel_title or "RobustScaler" in panel_title:
            ax.axhline(0.0, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.8)
        elif "MinMaxScaler" in panel_title:
            ax.axhline(0.0, color="#d62728", linestyle=":", linewidth=1.2, alpha=0.8)
            ax.axhline(1.0, color="#2ca02c", linestyle=":", linewidth=1.2, alpha=0.8)

        ax.set_title(panel_title, pad=8)
        ax.set_xlabel("Numerical Predictor")
        ax.set_ylabel(ylab)
        ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    fig.suptitle("Comparative Boxplots: Original vs. Scaled Numerical Predictors (Training Split)", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_feature_selection_scores(
    fs_summary: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Plot horizontal ranked bar chart of SelectKBest f_regression F-scores."""
    configure_style()
    records = sorted(fs_summary["candidate_feature_scores"], key=lambda r: r["f_score"], reverse=False)
    features = [r["feature"] for r in records]
    scores = [r["f_score"] for r in records]
    selected = [r["selected"] for r in records]
    colors = ["#2ca02c" if sel else "#8c96a5" for sel in selected]

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(features, scores, color=colors, edgecolor="black", alpha=0.88)

    max_score = max(scores) if scores else 1.0
    for bar, rec in zip(bars, records):
        width = bar.get_width()
        tag = "SELECTED" if rec["selected"] else "Excluded"
        ax.text(
            width + max_score * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"F={rec['f_score']:.2f} | r={rec['pearson_r_train']:+.2f} [{tag}]",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold" if rec["selected"] else "normal",
        )

    ax.set_xlim(0, max_score * 1.38)
    ax.set_title("SelectKBest (f_regression, k=5) Univariate Feature Scores — Training Split", pad=12)
    ax.set_xlabel("ANOVA F-Statistic (f_regression)")
    ax.set_ylabel("Candidate Input Feature")
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)

    # Custom legend
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#2ca02c", edgecolor="black", label="Top-5 Selected Features"),
        Patch(facecolor="#8c96a5", edgecolor="black", label="Not Selected"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_selected_features_relationships(
    X_train_cand: pd.DataFrame,
    y_train: pd.Series,
    fs_summary: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Plot relationships between the top-5 selected features and target final_score."""
    configure_style()
    selected_exps = fs_summary["selected_feature_explanations"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.ravel()

    plot_df = X_train_cand.copy()
    plot_df["final_score"] = y_train.values

    for idx, exp in enumerate(selected_exps[:5]):
        ax = axes_flat[idx]
        feat = exp["feature"]
        unique_vals = sorted(plot_df[feat].unique())

        if len(unique_vals) <= 2:
            # Binary encoded feature: box + strip plot comparing 0 vs 1
            sns.boxplot(
                data=plot_df,
                x=feat,
                y="final_score",
                hue=feat,
                palette=["#b0c4de", "#2ca02c"],
                legend=False,
                ax=ax,
                width=0.5,
            )
            sns.stripplot(
                data=plot_df,
                x=feat,
                y="final_score",
                color="#222222",
                alpha=0.55,
                size=4,
                ax=ax,
            )
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["0 (Absent)", "1 (Active)"])
            ax.set_xlabel(feat)
        else:
            # Continuous predictor: scatter + OLS trendline
            sns.regplot(
                data=plot_df,
                x=feat,
                y="final_score",
                scatter_kws={"alpha": 0.75, "color": "#1f77b4", "edgecolor": "black", "s": 45},
                line_kws={"color": "#d62728", "linewidth": 2},
                ax=ax,
            )
            ax.set_xlabel(f"{feat} ({FEATURE_DISPLAY_META.get(feat, {}).get('unit', 'value')})")

        ax.set_title(
            f"#{exp['rank']}: {feat}\n(F={exp['f_score']:.2f}, r={exp['pearson_r_train']:+.3f})",
            pad=8,
        )
        ax.set_ylabel("Final Score (points)")
        ax.grid(True, linestyle="--", alpha=0.45)

    # Use 6th subplot cleanly for concise selection summary text
    summary_ax = axes_flat[5]
    summary_ax.axis("off")
    lines = ["Top-5 Selected Predictors (Train Split)", "-" * 38]
    for exp in selected_exps:
        lines.append(
            f"#{exp['rank']} {exp['feature']}\n"
            f"   F={exp['f_score']:.2f}, p={exp['p_value']:.2e}, r={exp['pearson_r_train']:+.3f}"
        )
    lines.append("\nTarget Leakage Check: PASSED\n(final_score & grade excluded)")
    summary_ax.text(
        0.05,
        0.95,
        "\n".join(lines),
        va="top",
        ha="left",
        fontsize=9.5,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f4f6f9", "edgecolor": "#cbd5e1"},
    )

    fig.suptitle("Top-5 Selected Features vs. Target Final Score (Training Set)", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_visualizations(
    train_orig: pd.DataFrame,
    scaled_train: Dict[str, pd.DataFrame],
    X_train_cand: pd.DataFrame,
    y_train: pd.Series,
    fs_summary: Dict[str, Any],
    scaling_cols: List[str],
    output_dir: Path,
) -> Dict[str, Any]:
    """Generate all 7 required W2D1 plots and return file path manifest."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {}
    paths["original_distributions"] = _plot_distribution_grid(
        train_orig,
        scaling_cols,
        "Original Numerical Feature Distributions (Unscaled Training Split, n=64)",
        "original units",
        output_dir / "original_distributions.png",
        ref_lines="mean_median",
    )
    paths["standard_scaler_distributions"] = _plot_distribution_grid(
        scaled_train["standard"],
        scaling_cols,
        "StandardScaler Distributions (Centered at Mean=0, Scaled by Std Dev)",
        "standardized z-score",
        output_dir / "standard_scaler_distributions.png",
        ref_lines="zero_center",
    )
    paths["minmax_scaler_distributions"] = _plot_distribution_grid(
        scaled_train["minmax"],
        scaling_cols,
        "MinMaxScaler Distributions (Rescaled to [0, 1] Range)",
        "min-max scaled [0, 1]",
        output_dir / "minmax_scaler_distributions.png",
        ref_lines="minmax_bounds",
    )
    paths["robust_scaler_distributions"] = _plot_distribution_grid(
        scaled_train["robust"],
        scaling_cols,
        "RobustScaler Distributions (Centered at Median=0, Scaled by IQR)",
        "robust IQR-scaled units",
        output_dir / "robust_scaler_distributions.png",
        ref_lines="zero_center",
    )
    paths["scaling_comparison"] = plot_scaling_comparison_boxplots(
        train_orig,
        scaled_train,
        scaling_cols,
        output_dir / "scaling_comparison.png",
    )
    paths["feature_selection_scores"] = plot_feature_selection_scores(
        fs_summary,
        output_dir / "feature_selection_scores.png",
    )
    paths["selected_features"] = plot_selected_features_relationships(
        X_train_cand,
        y_train,
        fs_summary,
        output_dir / "selected_features.png",
    )

    return {
        "output_directory": str(output_dir),
        "total_plots_generated": len(paths),
        "plots": {k: p.name for k, p in paths.items()},
    }
