"""W1D5 — Visualizations Module for Wine Recognition Dataset.

Implements reusable, publication-quality plotting functions using Matplotlib and Seaborn.
Generates feature distribution histograms, multi-panel numerical subplots, class-separated
scatter plots with annotations, class count plots, correlation heatmaps, box plots,
violin plots, selected subset pair plots, and standardized class comparison profiles.
All plots are saved to evidence/plots/ at 300 DPI.
"""

from pathlib import Path
from typing import Dict, List, Optional, Any
import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


CLASS_COLORS = {
    "class_0": "#1f77b4",  # Steel Blue
    "class_1": "#2ca02c",  # Forest Green
    "class_2": "#d62728",  # Crimson Red
}

CLASS_MARKERS = {
    "class_0": "o",
    "class_1": "s",
    "class_2": "^",
}


def configure_visualization_style():
    """Apply consistent, publication-ready typography and aesthetic defaults."""
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelweight": "bold",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "legend.title_fontsize": 11,
        "figure.titlesize": 14,
        "figure.titleweight": "bold",
        "figure.autolayout": False,
    })


# =============================================================================
# A. MATPLOTLIB VISUALIZATIONS
# =============================================================================

def plot_matplotlib_feature_distribution(
    df: pd.DataFrame,
    output_dir: Path,
    feature: str = "alcohol",
) -> Path:
    """Generate a single continuous feature distribution histogram with KDE and statistics.

    Parameters
    ----------
    df : pd.DataFrame
        Wine DataFrame.
    output_dir : Path
        Destination directory.
    feature : str
        Column to plot. Defaults to 'alcohol'.

    Returns
    -------
    Path
        Saved figure path.
    """
    configure_visualization_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    series = df[feature]
    mean_val = series.mean()
    median_val = series.median()
    std_val = series.std()

    # Histogram and KDE
    sns.histplot(series, kde=True, color="#2b5c8f", bins=20, ax=ax, edgecolor="black", alpha=0.6)

    # Statistical markers
    ax.axvline(mean_val, color="#d62728", linestyle="--", linewidth=2, label=f"Mean: {mean_val:.2f}")
    ax.axvline(median_val, color="#2ca02c", linestyle="-", linewidth=2, label=f"Median: {median_val:.2f}")
    ax.axvspan(mean_val - std_val, mean_val + std_val, color="#d62728", alpha=0.1, label=f"±1 Std Dev ({std_val:.2f})")

    ax.set_title(f"Matplotlib Feature Distribution: {feature.capitalize()}", pad=12)
    ax.set_xlabel("Alcohol")
    ax.set_ylabel("Wine Sample Frequency")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = output_dir / "matplotlib_feature_distribution.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_matplotlib_multipanel_distributions(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Generate a 2x3 multi-panel figure displaying distributions of six numerical features.

    Parameters
    ----------
    df : pd.DataFrame
        Wine DataFrame.
    output_dir : Path
        Destination directory.

    Returns
    -------
    Path
        Saved figure path.
    """
    configure_visualization_style()
    features = ["alcohol", "malic_acid", "flavanoids", "color_intensity", "hue", "proline"]
    feature_labels = [
        "Alcohol",
        "Malic Acid",
        "Flavanoids",
        "Color Intensity",
        "Hue",
        "Proline",
    ]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for idx, (feat, label, col) in enumerate(zip(features, feature_labels, colors)):
        ax = axes[idx]
        data = df[feat]
        ax.hist(data, bins=18, color=col, edgecolor="black", alpha=0.65, density=True)

        # Plot Gaussian KDE line manually via seaborn kdeplot
        sns.kdeplot(data, color="black", linewidth=1.5, ax=ax)

        ax.axvline(data.mean(), color="red", linestyle="--", linewidth=1.5, label=f"Mean: {data.mean():.2f}")
        ax.set_title(f"Distribution: {feat}", fontsize=11, fontweight="bold")
        ax.set_xlabel(label, fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(True, linestyle=":", alpha=0.5)

    fig.suptitle("Matplotlib Multi-Panel Distributions: Six Chemical Features of Wine", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    out_path = output_dir / "matplotlib_multipanel_distributions.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_matplotlib_scatter_class_separation(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Generate a scatter plot comparing flavanoids vs proline with class distinction.

    Parameters
    ----------
    df : pd.DataFrame
        Wine DataFrame.
    output_dir : Path
        Destination directory.

    Returns
    -------
    Path
        Saved figure path.
    """
    configure_visualization_style()
    fig, ax = plt.subplots(figsize=(9, 6))

    classes = sorted(df["target_name"].unique())
    for cls_name in classes:
        sub = df[df["target_name"] == cls_name]
        ax.scatter(
            sub["flavanoids"],
            sub["proline"],
            c=CLASS_COLORS.get(cls_name, "#333"),
            marker=CLASS_MARKERS.get(cls_name, "o"),
            s=65,
            alpha=0.8,
            edgecolors="black",
            linewidths=0.7,
            label=f"{cls_name} (n={len(sub)})",
        )

    ax.set_title("Matplotlib Scatter Plot: Flavanoids vs. Proline Across Wine Classes", pad=12)
    ax.set_xlabel("Flavanoids")
    ax.set_ylabel("Proline")
    ax.legend(title="Wine Class", frameon=True, loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = output_dir / "matplotlib_scatter_class_separation.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_matplotlib_annotated_scatter(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Generate an annotated scatter plot highlighting chemical boundaries and class clusters.

    Parameters
    ----------
    df : pd.DataFrame
        Wine DataFrame.
    output_dir : Path
        Destination directory.

    Returns
    -------
    Path
        Saved figure path.
    """
    configure_visualization_style()
    fig, ax = plt.subplots(figsize=(10, 6.5))

    classes = sorted(df["target_name"].unique())
    for cls_name in classes:
        sub = df[df["target_name"] == cls_name]
        ax.scatter(
            sub["alcohol"],
            sub["color_intensity"],
            c=CLASS_COLORS.get(cls_name, "#333"),
            marker=CLASS_MARKERS.get(cls_name, "o"),
            s=70,
            alpha=0.8,
            edgecolors="black",
            linewidths=0.7,
            label=f"{cls_name} (n={len(sub)})",
        )

    # Annotation 1: Class 0 Cluster (Higher Alcohol, Moderate Color)
    ax.annotate(
        "Class 0:\nHigher Alcohol (Mean: 13.74)\nModerate Color (Mean: 5.53)",
        xy=(13.8, 5.5),
        xytext=(14.0, 9.0),
        arrowprops=dict(facecolor="#1f77b4", shrink=0.08, width=1.5, headwidth=8),
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#e8f0fe", edgecolor="#1f77b4", alpha=0.9),
        fontsize=9,
        fontweight="bold",
    )

    # Annotation 2: Class 1 Cluster (Lower Alcohol, Low Color Intensity)
    ax.annotate(
        "Class 1:\nLower Alcohol (Mean: 12.28)\nLower Color Intensity (Mean: 3.09)",
        xy=(12.3, 3.0),
        xytext=(11.5, 6.5),
        arrowprops=dict(facecolor="#2ca02c", shrink=0.08, width=1.5, headwidth=8),
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#e6f4ea", edgecolor="#2ca02c", alpha=0.9),
        fontsize=9,
        fontweight="bold",
    )

    # Annotation 3: Class 2 Cluster (Extreme Color Intensity)
    ax.annotate(
        "Class 2:\nElevated Color Intensity\n(Mean: 7.40, Max: 13.00)",
        xy=(13.2, 8.5),
        xytext=(12.0, 11.5),
        arrowprops=dict(facecolor="#d62728", shrink=0.08, width=1.5, headwidth=8),
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fce8e6", edgecolor="#d62728", alpha=0.9),
        fontsize=9,
        fontweight="bold",
    )

    ax.set_title("Matplotlib Annotated Scatter: Alcohol vs. Color Intensity Across Wine Classes", pad=14)
    ax.set_xlabel("Alcohol")
    ax.set_ylabel("Color Intensity")
    ax.legend(title="Wine Class", loc="lower right", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = output_dir / "matplotlib_annotated_scatter.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# =============================================================================
# B. SEABORN VISUALIZATIONS
# =============================================================================

def plot_seaborn_class_countplot(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Generate a Seaborn target class count plot with percentage and count annotations.

    Parameters
    ----------
    df : pd.DataFrame
        Wine DataFrame.
    output_dir : Path
        Destination directory.

    Returns
    -------
    Path
        Saved figure path.
    """
    configure_visualization_style()
    fig, ax = plt.subplots(figsize=(7, 5))

    palette = [CLASS_COLORS["class_0"], CLASS_COLORS["class_1"], CLASS_COLORS["class_2"]]
    counts = df["target_name"].value_counts().sort_index()

    sns.countplot(
        data=df,
        x="target_name",
        order=sorted(df["target_name"].unique()),
        palette=palette,
        hue="target_name",
        legend=False,
        ax=ax,
        edgecolor="black",
        alpha=0.85,
    )

    total = len(df)
    for p in ax.patches:
        height = p.get_height()
        pct = (height / total) * 100
        ax.annotate(
            f"{int(height)} ({pct:.1f}%)",
            xy=(p.get_x() + p.get_width() / 2, height / 2),
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=11,
        )

    ax.set_title("Seaborn Count Plot: Wine Class Distribution", pad=12)
    ax.set_xlabel("Wine Class")
    ax.set_ylabel("Sample Count")
    ax.set_ylim(0, max(counts) * 1.15)
    ax.grid(True, axis="y", linestyle="--", alpha=0.6)

    plt.tight_layout()
    out_path = output_dir / "seaborn_class_countplot.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_seaborn_correlation_heatmap(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Generate an annotated 13x13 Pearson correlation matrix heatmap using Seaborn.

    Parameters
    ----------
    df : pd.DataFrame
        Wine DataFrame.
    output_dir : Path
        Destination directory.

    Returns
    -------
    Path
        Saved figure path.
    """
    configure_visualization_style()
    feature_cols = [c for c in df.columns if c not in ["target", "target_name"]]
    corr = df[feature_cols].corr()

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-0.7,
        vmax=0.9,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation (r)"},
        ax=ax,
    )

    ax.set_title("Seaborn Correlation Heatmap: 13 Chemical Attributes of Wine", pad=14)
    plt.xticks(rotation=45, ha="right", fontsize=9.5)
    plt.yticks(rotation=0, fontsize=9.5)

    plt.tight_layout()
    out_path = output_dir / "seaborn_correlation_heatmap.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_seaborn_feature_boxplots(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Generate multi-panel box plots comparing key chemical features across classes.

    Parameters
    ----------
    df : pd.DataFrame
        Wine DataFrame.
    output_dir : Path
        Destination directory.

    Returns
    -------
    Path
        Saved figure path.
    """
    configure_visualization_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    features = ["flavanoids", "proline", "color_intensity", "alcohol"]
    titles = [
        "Flavanoids",
        "Proline",
        "Color Intensity",
        "Alcohol",
    ]
    palette = [CLASS_COLORS["class_0"], CLASS_COLORS["class_1"], CLASS_COLORS["class_2"]]

    for ax, feat, title in zip(axes.flatten(), features, titles):
        sns.boxplot(
            data=df,
            x="target_name",
            y=feat,
            palette=palette,
            hue="target_name",
            legend=False,
            ax=ax,
            width=0.45,
            fliersize=4,
        )
        sns.stripplot(
            data=df,
            x="target_name",
            y=feat,
            color="black",
            alpha=0.35,
            jitter=0.2,
            size=4,
            ax=ax,
        )
        ax.set_title(f"Box Plot: {title}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Wine Class")
        ax.set_ylabel(title)
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Seaborn Box Plots: Key Discriminating Features Across Wine Classes", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    out_path = output_dir / "seaborn_feature_boxplots.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_seaborn_feature_violinplots(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Generate multi-panel violin plots demonstrating distribution shape and modality across classes.

    Parameters
    ----------
    df : pd.DataFrame
        Wine DataFrame.
    output_dir : Path
        Destination directory.

    Returns
    -------
    Path
        Saved figure path.
    """
    configure_visualization_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    features = ["flavanoids", "od280/od315_of_diluted_wines", "total_phenols"]
    titles = [
        "Flavanoids",
        "OD280/OD315 of Diluted Wines",
        "Total Phenols",
    ]
    palette = [CLASS_COLORS["class_0"], CLASS_COLORS["class_1"], CLASS_COLORS["class_2"]]

    for ax, feat, title in zip(axes, features, titles):
        sns.violinplot(
            data=df,
            x="target_name",
            y=feat,
            palette=palette,
            hue="target_name",
            legend=False,
            inner="quartile",
            ax=ax,
            cut=0,
        )
        ax.set_title(f"Violin Plot: {title}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Wine Class")
        ax.set_ylabel(title)
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Seaborn Violin Plots: Phenolic Distributions by Wine Class", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path = output_dir / "seaborn_feature_violinplots.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_seaborn_pairplot_subset(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Generate a readable, informative 4-feature pair plot colored by wine class.

    Subset selection rationale:
    - alcohol: distinguishes Class 0 (high) from Class 1 (low)
    - flavanoids: separates Class 2 (severely depleted) from Classes 0 and 1
    - color_intensity: strongly separates Class 2 (high) from Class 1 (low)
    - proline: isolates Class 0 (very high proline) from Classes 1 and 2

    Parameters
    ----------
    df : pd.DataFrame
        Wine DataFrame.
    output_dir : Path
        Destination directory.

    Returns
    -------
    Path
        Saved figure path.
    """
    configure_visualization_style()
    selected_features = ["alcohol", "flavanoids", "color_intensity", "proline"]
    plot_df = df[selected_features + ["target_name"]].copy()

    palette = {
        "class_0": CLASS_COLORS["class_0"],
        "class_1": CLASS_COLORS["class_1"],
        "class_2": CLASS_COLORS["class_2"],
    }

    g = sns.pairplot(
        plot_df,
        hue="target_name",
        palette=palette,
        diag_kind="kde",
        corner=False,
        plot_kws={"alpha": 0.75, "s": 45, "edgecolor": "k", "linewidth": 0.5},
        diag_kws={"fill": True, "alpha": 0.4},
        height=2.3,
        aspect=1.1,
    )

    g.fig.suptitle(
        "Seaborn Pair Plot: Informative 4-Feature Subset (Alcohol, Flavanoids, Color, Proline)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    g._legend.set_title("Wine Class")

    out_path = output_dir / "seaborn_pairplot_subset.png"
    g.savefig(out_path, dpi=300)
    plt.close(g.fig)
    return out_path


def plot_seaborn_class_mean_profiles(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Generate a categorical comparison visualization of standardized feature means across classes.

    Parameters
    ----------
    df : pd.DataFrame
        Wine DataFrame.
    output_dir : Path
        Destination directory.

    Returns
    -------
    Path
        Saved figure path.
    """
    configure_visualization_style()
    features = [
        "alcohol",
        "malic_acid",
        "total_phenols",
        "flavanoids",
        "color_intensity",
        "hue",
        "od280/od315_of_diluted_wines",
        "proline",
    ]

    # Compute standardized z-scores for comparable profile scale
    z_df = df[features].apply(lambda x: (x - x.mean()) / x.std())
    z_df["target_name"] = df["target_name"]

    melted = z_df.melt(id_vars="target_name", var_name="feature", value_name="z_score")
    grouped = melted.groupby(["target_name", "feature"])["z_score"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(12, 6))
    palette = [CLASS_COLORS["class_0"], CLASS_COLORS["class_1"], CLASS_COLORS["class_2"]]

    sns.barplot(
        data=grouped,
        x="feature",
        y="z_score",
        hue="target_name",
        palette=palette,
        ax=ax,
        edgecolor="black",
        alpha=0.85,
    )

    ax.axhline(0, color="black", linestyle="-", linewidth=1.0)
    ax.set_title("Seaborn Class Comparison: Standardized Chemical Profiles (Z-Scores Across Classes)", pad=14)
    ax.set_xlabel("Chemical Attribute")
    ax.set_ylabel("Standardized Mean Deviation (Z-Score)")
    plt.xticks(rotation=30, ha="right")
    ax.legend(title="Wine Class", frameon=True, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = output_dir / "seaborn_class_mean_profiles.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# =============================================================================
# C. MASTER VISUALIZATION RUNNER
# =============================================================================

def generate_all_visualizations(
    df: pd.DataFrame,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute all plotting routines and save publication-quality images.

    Parameters
    ----------
    df : pd.DataFrame
        Wine DataFrame.
    output_dir : Path, optional
        Destination directory. Defaults to 'evidence/plots'.

    Returns
    -------
    Dict[str, Any]
        Dictionary of generated plot filenames and metadata.
    """
    if output_dir is None:
        module_dir = Path(__file__).resolve().parent
        output_dir = module_dir.parent / "evidence" / "plots"
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    generated_plots = {}

    # Matplotlib plots
    p1 = plot_matplotlib_feature_distribution(df, output_dir)
    generated_plots["matplotlib_feature_distribution"] = p1.name

    p2 = plot_matplotlib_multipanel_distributions(df, output_dir)
    generated_plots["matplotlib_multipanel_distributions"] = p2.name

    p3 = plot_matplotlib_scatter_class_separation(df, output_dir)
    generated_plots["matplotlib_scatter_class_separation"] = p3.name

    p4 = plot_matplotlib_annotated_scatter(df, output_dir)
    generated_plots["matplotlib_annotated_scatter"] = p4.name

    # Seaborn plots
    p5 = plot_seaborn_class_countplot(df, output_dir)
    generated_plots["seaborn_class_countplot"] = p5.name

    p6 = plot_seaborn_correlation_heatmap(df, output_dir)
    generated_plots["seaborn_correlation_heatmap"] = p6.name

    p7 = plot_seaborn_feature_boxplots(df, output_dir)
    generated_plots["seaborn_feature_boxplots"] = p7.name

    p8 = plot_seaborn_feature_violinplots(df, output_dir)
    generated_plots["seaborn_feature_violinplots"] = p8.name

    p9 = plot_seaborn_pairplot_subset(df, output_dir)
    generated_plots["seaborn_pairplot_subset"] = p9.name

    p10 = plot_seaborn_class_mean_profiles(df, output_dir)
    generated_plots["seaborn_class_mean_profiles"] = p10.name

    return {
        "output_directory": str(output_dir),
        "total_plots_generated": len(generated_plots),
        "plots": generated_plots,
        "plot_files": list(generated_plots.values()),
    }
