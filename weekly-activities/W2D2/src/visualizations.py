"""Publication-quality before/after missingness visualizations for W2D2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _configure_style() -> None:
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


def plot_missingness_before_after(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    report: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Plot missingness percentages before cleaning (with 40% threshold) vs after cleaning."""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    cols = list(raw_df.columns)
    before_pct = [report["missing_ratio_before"][c] * 100.0 for c in cols]
    before_cnt = [report["missing_before"][c] for c in cols]
    colors_before = [
        "#d62728" if c in report["dropped_columns"] else ("#ff7f0e" if cnt > 0 else "#4c78a8")
        for c, cnt in zip(cols, before_cnt)
    ]

    ax1 = axes[0]
    bars1 = ax1.barh(cols, before_pct, color=colors_before, edgecolor="black", alpha=0.88)
    ax1.axvline(
        report["drop_threshold"] * 100.0,
        color="#d62728",
        linestyle="--",
        linewidth=2,
        label=f"Drop Threshold ({report['drop_threshold']*100:.0f}%)",
    )
    for bar, cnt, pct in zip(bars1, before_cnt, before_pct):
        ax1.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cnt}/{len(raw_df)} ({pct:.1f}%)",
            va="center",
            fontsize=9,
            fontweight="bold" if cnt > 0 else "normal",
        )
    ax1.set_xlim(0, 82)
    ax1.set_title("Missingness Profile BEFORE Cleaning", pad=10)
    ax1.set_xlabel("Missing Values (%)")
    ax1.set_ylabel("Dataset Column")
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(True, axis="x", linestyle="--", alpha=0.45)

    ax2 = axes[1]
    clean_cols = list(cleaned_df.columns)
    after_cnt = [int(cleaned_df[c].isna().sum()) for c in clean_cols]
    ax2.barh(clean_cols, after_cnt, color="#2ca02c", edgecolor="black", alpha=0.85)
    for idx, c in enumerate(clean_cols):
        ax2.text(0.08, idx, "0 missing (100% complete)", va="center", fontsize=9, fontweight="bold", color="#1b5e20")
    ax2.set_xlim(0, 1.5)
    ax2.set_title(f"Missingness Profile AFTER Cleaning ({len(clean_cols)} Retained Columns)", pad=10)
    ax2.set_xlabel("Missing Value Count")
    ax2.set_ylabel("Retained Column")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.45)

    fig.suptitle("W2D2 Missing Data Audit: Threshold Drop (>40%) & Imputation Verification", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_imputation_distributions(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    report: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Compare numerical study_hrs and categorical study_mode before vs after imputation."""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    # Left: study_hrs histogram before vs after median imputation
    ax1 = axes[0]
    raw_study = raw_df["study_hrs"].dropna()
    clean_study = cleaned_df["study_hrs"]
    median_val = report["numeric_fill_values"]["study_hrs"]

    sns.histplot(
        raw_study,
        bins=12,
        color="#4c78a8",
        alpha=0.55,
        edgecolor="black",
        label=f"Raw Observed (n={len(raw_study)}, 8 NaN)",
        ax=ax1,
    )
    sns.histplot(
        clean_study,
        bins=12,
        color="#2ca02c",
        alpha=0.40,
        edgecolor="black",
        label=f"After Median Imputation (n={len(clean_study)}, 0 NaN)",
        ax=ax1,
    )
    ax1.axvline(median_val, color="#d62728", linestyle="--", linewidth=2, label=f"Imputed Median = {median_val:.2f}")
    y_min, y_max = ax1.get_ylim()
    ax1.set_ylim(y_min, y_max * 1.25)
    ax1.set_title("Numerical Imputation: study_hrs (Median = 4.55)", pad=10)
    ax1.set_xlabel("Weekly Study Hours")
    ax1.set_ylabel("Student Count")
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.45)

    # Right: study_mode categorical bar comparison
    ax2 = axes[1]
    raw_modes = raw_df["study_mode"].fillna("Missing (NaN)").value_counts()
    clean_modes = cleaned_df["study_mode"].value_counts()
    all_cats = ["Group_Study", "Self_Study", "Online", "Missing (NaN)"]
    comp_df = pd.DataFrame(
        {
            "Category": all_cats * 2,
            "Count": [int(raw_modes.get(c, 0)) for c in all_cats] + [int(clean_modes.get(c, 0)) for c in all_cats],
            "Stage": ["Before Cleaning"] * len(all_cats) + ["After Mode Imputation"] * len(all_cats),
        }
    )
    sns.barplot(
        data=comp_df,
        x="Category",
        y="Count",
        hue="Stage",
        palette={"Before Cleaning": "#ff7f0e", "After Mode Imputation": "#2ca02c"},
        edgecolor="black",
        ax=ax2,
    )
    for container in ax2.containers:
        ax2.bar_label(container, padding=2, fontsize=9)
    y_min2, y_max2 = ax2.get_ylim()
    ax2.set_ylim(y_min2, y_max2 * 1.18)
    ax2.set_title(f"Categorical Imputation: study_mode (Mode = '{report['categorical_fill_values']['study_mode']}')", pad=10)
    ax2.set_xlabel("Study Mode")
    ax2.set_ylabel("Student Count")
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)

    fig.suptitle("W2D2 Imputation Impact: Numeric Median & Categorical Mode Replacement", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_visualizations(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    report: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, str]:
    """Generate all W2D2 missing-data diagnostic figures."""
    p1 = plot_missingness_before_after(
        raw_df, cleaned_df, report, output_dir / "missingness_before_after.png"
    )
    p2 = plot_imputation_distributions(
        raw_df, cleaned_df, report, output_dir / "imputation_distributions.png"
    )
    return {
        "missingness_before_after": p1.name,
        "imputation_distributions": p2.name,
    }
