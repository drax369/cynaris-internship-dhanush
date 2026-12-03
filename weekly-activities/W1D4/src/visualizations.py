"""W1D4 — Visualizations Module for Titanic Exploratory Data Analysis.

Generates and saves publication-quality distribution plots for continuous and discrete
numeric features, a Pearson correlation heatmap, and systematic top-10 categorical
frequency count plots to the evidence/plots/ directory.
"""

from pathlib import Path
from typing import Dict, List, Optional, Any
import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


def setup_plotting_style():
    """Configure aesthetic Seaborn and Matplotlib styling defaults."""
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
        "figure.titlesize": 14,
    })


def identify_feature_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Systematically categorize DataFrame columns into continuous, discrete, and categorical types.

    Parameters
    ----------
    df : pd.DataFrame
        Titanic dataset.

    Returns
    -------
    Dict[str, List[str]]
        Dictionary mapping 'continuous_numeric', 'discrete_numeric', and 'categorical_like'
        to their respective column lists.
    """
    continuous_numeric = []
    discrete_numeric = []
    categorical_like = []

    for col in df.columns:
        if col in ["survived", "pclass"]:
            # Numeric-coded categorical features
            categorical_like.append(col)
        elif pd.api.types.is_bool_dtype(df[col]):
            categorical_like.append(col)
        elif pd.api.types.is_float_dtype(df[col]):
            if df[col].nunique() > 10:
                continuous_numeric.append(col)
            else:
                discrete_numeric.append(col)
        elif pd.api.types.is_integer_dtype(df[col]):
            if df[col].nunique() <= 15:
                discrete_numeric.append(col)
            else:
                continuous_numeric.append(col)
        else:
            categorical_like.append(col)

    return {
        "continuous_numeric": continuous_numeric,
        "discrete_numeric": discrete_numeric,
        "categorical_like": categorical_like,
    }


def plot_continuous_distributions(df: pd.DataFrame, output_dir: Path) -> List[Path]:
    """Generate histogram-based distribution plots with KDE for continuous numeric features.

    Parameters
    ----------
    df : pd.DataFrame
        Titanic dataset.
    output_dir : Path
        Directory to save plot images.

    Returns
    -------
    List[Path]
        List of generated image paths.
    """
    generated = []

    # 1. Age Distribution (Continuous)
    if "age" in df.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        age_clean = df["age"].dropna()
        sns.histplot(age_clean, kde=True, color="#2b5c8f", bins=30, ax=ax)
        mean_age = age_clean.mean()
        median_age = age_clean.median()
        ax.axvline(mean_age, color="#d95f02", linestyle="--", linewidth=2, label=f"Mean: {mean_age:.1f} yrs")
        ax.axvline(median_age, color="#1b9e77", linestyle="-", linewidth=2, label=f"Median: {median_age:.1f} yrs")
        ax.set_title("Continuous Distribution of Passenger Age (Years)")
        ax.set_xlabel("Age (Years)")
        ax.set_ylabel("Passenger Frequency")
        ax.legend(frameon=True)
        fig.tight_layout()
        age_path = output_dir / "dist_age.png"
        fig.savefig(age_path, dpi=300)
        plt.close(fig)
        generated.append(age_path)

    # 2. Fare Distribution (Continuous)
    if "fare" in df.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        fare_clean = df["fare"].dropna()
        sns.histplot(fare_clean, kde=True, color="#7570b3", bins=40, ax=ax)
        mean_fare = fare_clean.mean()
        median_fare = fare_clean.median()
        ax.axvline(mean_fare, color="#d95f02", linestyle="--", linewidth=2, label=f"Mean: ${mean_fare:.2f}")
        ax.axvline(median_fare, color="#1b9e77", linestyle="-", linewidth=2, label=f"Median: ${median_fare:.2f}")
        ax.set_title("Continuous Distribution of Passenger Ticket Fare ($)")
        ax.set_xlabel("Ticket Fare ($)")
        ax.set_ylabel("Passenger Frequency")
        ax.legend(frameon=True)
        fig.tight_layout()
        fare_path = output_dir / "dist_fare.png"
        fig.savefig(fare_path, dpi=300)
        plt.close(fig)
        generated.append(fare_path)

    return generated


def plot_discrete_distributions(df: pd.DataFrame, output_dir: Path) -> List[Path]:
    """Generate count-based distribution plots for discrete numeric features.

    Parameters
    ----------
    df : pd.DataFrame
        Titanic dataset.
    output_dir : Path
        Directory to save plot images.

    Returns
    -------
    List[Path]
        List of generated image paths.
    """
    generated = []

    # 1. SibSp Distribution (Discrete)
    if "sibsp" in df.columns:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.countplot(data=df, x="sibsp", hue="survived" if "survived" in df.columns else None,
                      palette={0: "#d95f02", 1: "#1b9e77"} if "survived" in df.columns else None, ax=ax)
        ax.set_title("Discrete Distribution of Siblings / Spouses Aboard (SibSp)")
        ax.set_xlabel("Number of Siblings / Spouses")
        ax.set_ylabel("Passenger Count")
        if "survived" in df.columns:
            ax.legend(title="Outcome", labels=["Perished", "Survived"])
        fig.tight_layout()
        sibsp_path = output_dir / "dist_sibsp.png"
        fig.savefig(sibsp_path, dpi=300)
        plt.close(fig)
        generated.append(sibsp_path)

    # 2. Parch Distribution (Discrete)
    if "parch" in df.columns:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.countplot(data=df, x="parch", hue="survived" if "survived" in df.columns else None,
                      palette={0: "#d95f02", 1: "#1b9e77"} if "survived" in df.columns else None, ax=ax)
        ax.set_title("Discrete Distribution of Parents / Children Aboard (Parch)")
        ax.set_xlabel("Number of Parents / Children")
        ax.set_ylabel("Passenger Count")
        if "survived" in df.columns:
            ax.legend(title="Outcome", labels=["Perished", "Survived"])
        fig.tight_layout()
        parch_path = output_dir / "dist_parch.png"
        fig.savefig(parch_path, dpi=300)
        plt.close(fig)
        generated.append(parch_path)

    # 3. Family Size Distribution (Discrete)
    if "family_size" in df.columns:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.countplot(data=df, x="family_size", hue="survived" if "survived" in df.columns else None,
                      palette={0: "#d95f02", 1: "#1b9e77"} if "survived" in df.columns else None, ax=ax)
        ax.set_title("Discrete Distribution of Total Family Size (SibSp + Parch + 1)")
        ax.set_xlabel("Total Family Members Aboard")
        ax.set_ylabel("Passenger Count")
        if "survived" in df.columns:
            ax.legend(title="Outcome", labels=["Perished", "Survived"])
        fig.tight_layout()
        fam_path = output_dir / "dist_family_size.png"
        fig.savefig(fam_path, dpi=300)
        plt.close(fig)
        generated.append(fam_path)

    return generated


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: Path) -> Path:
    """Generate Pearson correlation heatmap across numeric and boolean features.

    Parameters
    ----------
    df : pd.DataFrame
        Titanic dataset.
    output_dir : Path
        Directory to save plot images.

    Returns
    -------
    Path
        Path to the saved correlation heatmap image.
    """
    fig, ax = plt.subplots(figsize=(9, 7))
    num_df = df.select_dtypes(include=[np.number, bool]).astype(float)
    corr = num_df.corr()

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-0.6,
        vmax=0.6,
        square=True,
        linewidths=0.8,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        ax=ax,
    )
    ax.set_title("Numeric & Boolean Feature Pearson Correlation Heatmap", pad=12)
    fig.tight_layout()
    corr_path = output_dir / "correlation_heatmap.png"
    fig.savefig(corr_path, dpi=300)
    plt.close(fig)
    return corr_path


def plot_top_categories(
    df: pd.DataFrame,
    col: str,
    output_dir: Path,
    filename: str,
    title: str,
    xlabel: str,
    top_n: int = 10,
    hue: Optional[str] = "survived",
) -> Path:
    """Reusable function to generate a top-N categorical count plot.

    Parameters
    ----------
    df : pd.DataFrame
        Titanic dataset.
    col : str
        Column name to plot.
    output_dir : Path
        Destination directory.
    filename : str
        Destination filename (e.g. 'count_pclass.png').
    title : str
        Chart title.
    xlabel : str
        X-axis label.
    top_n : int, default 10
        Maximum number of categories to show.
    hue : str, optional
        Grouping column (default 'survived').

    Returns
    -------
    Path
        Path to saved PNG.
    """
    # Calculate top categories by frequency
    val_counts = df[col].value_counts(dropna=False)
    top_categories = val_counts.head(top_n).index.tolist()

    # Filter to top categories
    sub_df = df[df[col].isin(top_categories)].copy()

    # Determine plot dimensions based on category count
    width = max(6.5, min(10.0, len(top_categories) * 1.2))
    fig, ax = plt.subplots(figsize=(width, 4.8))

    has_hue = hue is not None and hue in sub_df.columns
    palette = {0: "#d95f02", 1: "#1b9e77"} if has_hue and set(sub_df[hue].dropna().unique()).issubset({0, 1}) else "muted"

    sns.countplot(
        data=sub_df,
        x=col,
        order=top_categories,
        hue=hue if has_hue else None,
        palette=palette,
        ax=ax,
    )

    n_cats = len(top_categories)
    cat_note = f"All {n_cats} Categories" if n_cats <= top_n and len(val_counts) <= top_n else f"Top {n_cats} of {len(val_counts)} Categories"
    ax.set_title(f"{title} ({cat_note})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Passenger Count")

    if has_hue and set(sub_df[hue].dropna().unique()).issubset({0, 1}):
        ax.legend(title="Outcome", labels=["Perished", "Survived"])

    # Rotate x labels if text is long or many categories
    if max([len(str(c)) for c in top_categories]) > 8 or len(top_categories) > 5:
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

    fig.tight_layout()
    out_path = output_dir / filename
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_all_top_categorical_features(df: pd.DataFrame, output_dir: Path) -> List[Path]:
    """Generate systematic top-10 categorical frequency count plots across relevant features.

    Parameters
    ----------
    df : pd.DataFrame
        Titanic dataset.
    output_dir : Path
        Directory to save plot images.

    Returns
    -------
    List[Path]
        List of generated categorical count plot paths.
    """
    generated = []

    # 1. Pclass Count
    if "pclass" in df.columns:
        p = plot_top_categories(
            df, "pclass", output_dir, "count_pclass.png",
            "Passenger Count by Ticket Class (Pclass) & Survival",
            "Ticket Class (1 = 1st, 2 = 2nd, 3 = 3rd)", top_n=10
        )
        generated.append(p)

    # 2. Sex Count
    if "sex" in df.columns:
        p = plot_top_categories(
            df, "sex", output_dir, "count_sex.png",
            "Passenger Count by Gender & Survival",
            "Biological Sex", top_n=10
        )
        generated.append(p)

    # 3. Who Demographic Count
    if "who" in df.columns:
        p = plot_top_categories(
            df, "who", output_dir, "count_who.png",
            "Passenger Count by Demographic Cohort ('who') & Survival",
            "Demographic Cohort", top_n=10
        )
        generated.append(p)

    # 4. Embark Town Count
    embark_col = "embark_town" if "embark_town" in df.columns else ("embarked" if "embarked" in df.columns else None)
    if embark_col:
        p = plot_top_categories(
            df, embark_col, output_dir, "count_embarked.png",
            "Passenger Count by Port of Embarkation & Survival",
            "Embarkation Port", top_n=10
        )
        generated.append(p)

    # 5. Cabin Deck Count (top-10 categories of deck_imputed)
    deck_col = "deck_imputed" if "deck_imputed" in df.columns else ("deck" if "deck" in df.columns else None)
    if deck_col:
        p = plot_top_categories(
            df, deck_col, output_dir, "count_deck.png",
            "Passenger Count by Cabin Deck Allocation & Survival",
            "Cabin Deck", top_n=10
        )
        generated.append(p)

    # 6. Family Category Count
    if "family_category" in df.columns:
        p = plot_top_categories(
            df, "family_category", output_dir, "count_family_category.png",
            "Passenger Count by Binned Family Category & Survival",
            "Family Size Cohort", top_n=10
        )
        generated.append(p)

    # 7. Age Group Count
    if "age_group" in df.columns:
        p = plot_top_categories(
            df, "age_group", output_dir, "count_age_group.png",
            "Passenger Count by Life-Stage Age Group & Survival",
            "Age Group Cohort", top_n=10
        )
        generated.append(p)

    # 8. Fare Band Count
    if "fare_band" in df.columns:
        p = plot_top_categories(
            df, "fare_band", output_dir, "count_fare_band.png",
            "Passenger Count by Quartile Fare Band & Survival",
            "Fare Band Tier", top_n=10
        )
        generated.append(p)

    # 9. Overall Survived Count (Univariate summary)
    if "survived" in df.columns:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        surv_counts = df["survived"].value_counts().sort_index()
        bars = ax.bar(["Perished (0)", "Survived (1)"], surv_counts.values, color=["#d95f02", "#1b9e77"], width=0.6)
        for bar in bars:
            h = bar.get_height()
            pct = (h / len(df)) * 100
            ax.annotate(f"{h:,}\n({pct:.1f}%)", xy=(bar.get_x() + bar.get_width() / 2, h / 2),
                        ha="center", va="center", color="white", weight="bold", fontsize=11)
        ax.set_title("Overall Titanic Passenger Survival Breakdown (All 2 Categories)")
        ax.set_ylabel("Passenger Count")
        fig.tight_layout()
        surv_path = output_dir / "count_survived.png"
        fig.savefig(surv_path, dpi=300)
        plt.close(fig)
        generated.append(surv_path)

    return generated


def generate_all_visualizations(
    df: pd.DataFrame,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate and save the complete suite of EDA visualizations.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned Titanic dataset.
    output_dir : Path, optional
        Target directory for saved PNG plots. Defaults to 'evidence/plots'.

    Returns
    -------
    dict
        Dictionary containing categorized counts and file paths of all generated plots.
    """
    if output_dir is None:
        module_dir = Path(__file__).resolve().parent
        output_dir = module_dir.parent / "evidence" / "plots"

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_plotting_style()

    # 1. Feature type identification
    type_info = identify_feature_types(df)

    # 2. Continuous numeric distributions
    cont_plots = plot_continuous_distributions(df, output_dir)

    # 3. Discrete numeric distributions
    disc_plots = plot_discrete_distributions(df, output_dir)

    # 4. Correlation heatmap
    corr_plot = plot_correlation_heatmap(df, output_dir)

    # 5. Top-10 categorical frequency count plots
    cat_plots = plot_all_top_categorical_features(df, output_dir)

    all_plots = cont_plots + disc_plots + [corr_plot] + cat_plots
    plot_rel_paths = [f"evidence/plots/{p.name}" for p in all_plots]

    return {
        "output_directory": str(output_dir),
        "total_plots_generated": len(all_plots),
        "continuous_numeric_plots": [p.name for p in cont_plots],
        "discrete_numeric_plots": [p.name for p in disc_plots],
        "correlation_heatmap": corr_plot.name,
        "categorical_count_plots": [p.name for p in cat_plots],
        "top_10_categorical_columns_plotted": [
            "pclass", "sex", "who", "embark_town", "deck_imputed",
            "family_category", "age_group", "fare_band", "survived"
        ],
        "relative_paths": plot_rel_paths,
        "feature_type_classification": type_info,
    }
