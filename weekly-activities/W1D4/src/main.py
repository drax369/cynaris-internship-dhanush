"""W1D4 — Exploratory Data Analysis (EDA) Pipeline Orchestrator.

Main entry-point for the W1D4 pipeline: loads raw Titanic passenger data, cleans anomalies,
computes comprehensive EDA metrics, generates visualizations, and exports summaries.
"""

from pathlib import Path
import sys
import json
import pandas as pd

from data_loader import load_titanic_dataset, get_raw_dataset_profile
from data_cleaning import clean_titanic_dataset
from eda_analysis import perform_eda_analysis
from visualizations import generate_all_visualizations


def run_full_pipeline(base_dir: Path = None) -> int:
    """Execute the end-to-end W1D4 EDA pipeline.

    Parameters
    ----------
    base_dir : Path, optional
        W1D4 directory. Defaults to parent of src.

    Returns
    -------
    int
        0 on success, non-zero on failure.
    """
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent.parent

    print("=" * 80)
    print("W1D4 — EXPLORATORY DATA ANALYSIS (EDA) PIPELINE: TITANIC PASSENGER DATASET")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # STEP 1: Load and Validate Raw Dataset
    # -------------------------------------------------------------------------
    print("\n[STEP 1] Ingesting Raw Titanic Passenger Dataset...")
    raw_path = base_dir / "data" / "raw" / "titanic.csv"
    try:
        raw_df = load_titanic_dataset(raw_path)
    except Exception as e:
        print(f"CRITICAL ERROR loading raw dataset: {e}")
        return 1

    profile = get_raw_dataset_profile(raw_df)
    print(f"  - Dataset Source        : {profile['source']}")
    print(f"  - Raw Dimensions        : {profile['total_rows']} rows x {profile['total_columns']} columns")
    print(f"  - Columns ({len(profile['columns'])}): {', '.join(profile['columns'][:8])}...")
    print(f"  - Duplicate Rows        : {profile['total_duplicate_rows']}")
    print("  - Missing Values Profile:")
    for col, count in profile["missing_value_counts"].items():
        if count > 0:
            pct = profile["missing_value_percentages"][col]
            print(f"      * {col:15}: {count:3d} missing ({pct:5.2f}%)")

    # -------------------------------------------------------------------------
    # STEP 2: Clean Data & Audit Invariants
    # -------------------------------------------------------------------------
    print("\n[STEP 2] Cleaning Dataset & Engineering Features...")
    processed_dir = base_dir / "data" / "processed"
    try:
        cleaned_df, cleaning_report = clean_titanic_dataset(raw_df, export_dir=processed_dir)
    except Exception as e:
        print(f"CRITICAL ERROR during data cleaning: {e}")
        return 1

    print(f"  - Initial Records       : {cleaning_report['initial_record_count']}")
    print(f"  - Retained Records      : {cleaning_report['final_record_count']} (100.0% retention)")
    print(f"  - Final Columns         : {cleaning_report['final_column_count']} (engineered 8 new features)")
    print(f"  - Embarked Imputation   : {cleaning_report['imputation_decisions']['embarked']}")
    print(f"  - Age Imputation        : {cleaning_report['imputation_decisions']['age']}")
    print(f"  - Deck Handling         : {cleaning_report['imputation_decisions']['deck']}")
    print(f"  - Duplicate Handling    : {cleaning_report['duplicate_handling_decision'][:80]}...")
    print(f"  - Exported Cleaned CSV  : {cleaning_report['exported_csv_path']}")
    print(f"  - Exported Clean Summary: {cleaning_report['exported_json_path']}")

    # -------------------------------------------------------------------------
    # STEP 3: Execute Exploratory Data Analysis (EDA)
    # -------------------------------------------------------------------------
    print("\n[STEP 3] Performing Comprehensive Exploratory Statistical Analysis...")
    try:
        eda_summary = perform_eda_analysis(cleaned_df, export_dir=processed_dir)
    except Exception as e:
        print(f"CRITICAL ERROR during EDA analysis: {e}")
        return 1

    print("  - Descriptive Statistics (Numerical Summary):")
    desc_df = cleaned_df[["age", "fare", "family_size"]].describe().round(2)
    print(desc_df.to_string())

    print("\n  - Linear Correlations with Survival:")
    for feat, corr in list(eda_summary["survived_correlations"].items())[:6]:
        print(f"      * {feat:15}: r = {corr:+.4f}")

    print("\n  - Top-10 Categorical Evaluation Columns:")
    print(f"      * {', '.join(eda_summary['top_10_columns_evaluated'])}")

    print("\n  - Survival Rate by Gender:")
    for sex, stats in eda_summary["categorical_breakdowns"]["sex"]["survival_breakdown"].items():
        print(f"      * {sex:10}: {stats['survival_rate_pct']}% ({stats['survivors']}/{stats['total_count']})")

    print("\n  - Survival Rate by Class:")
    for pcls, stats in eda_summary["categorical_breakdowns"]["pclass"]["survival_breakdown"].items():
        print(f"      * Class {pcls}: {stats['survival_rate_pct']}% ({stats['survivors']}/{stats['total_count']})")

    print(f"\n  - Exported EDA Summary  : {eda_summary['exported_json_path']}")

    # -------------------------------------------------------------------------
    # STEP 4: Generate Visualizations
    # -------------------------------------------------------------------------
    print("\n[STEP 4] Generating Publication-Quality EDA Visualizations...")
    plots_dir = base_dir / "evidence" / "plots"
    try:
        viz_report = generate_all_visualizations(cleaned_df, output_dir=plots_dir)
    except Exception as e:
        print(f"CRITICAL ERROR generating visualizations: {e}")
        return 1

    print(f"  - Plots Directory       : {viz_report['output_directory']}")
    print(f"  - Total Plots Created   : {viz_report['total_plots_generated']}")
    print(f"  - Continuous Numeric    : {', '.join(viz_report['continuous_numeric_plots'])}")
    print(f"  - Discrete Numeric      : {', '.join(viz_report['discrete_numeric_plots'])}")
    print(f"  - Correlation Heatmap   : {viz_report['correlation_heatmap']}")
    print(f"  - Top-10 Categorical    : {', '.join(viz_report['categorical_count_plots'])}")

    # -------------------------------------------------------------------------
    # STEP 5: Five Formulated Observations
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("FIVE KEY EMPIRICAL OBSERVATIONS")
    print("=" * 80)
    for obs in eda_summary["five_observations"]:
        print(f"\n[Observation {obs['id']}] {obs['title']}")
        print(f"  Finding                     : {obs['finding']}")
        print(f"  Significance                : {obs['significance']}")
        print(f"  Limitations & Interpretation: {obs['limitations_and_interpretations']}")

    # -------------------------------------------------------------------------
    # STEP 6: EDA Narrative
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print(f"EDA NARRATIVE (Word Count: {eda_summary['eda_narrative_word_count']} words)")
    print("=" * 80)
    print(eda_summary["eda_narrative"])

    print("\n" + "=" * 80)
    print(">>> W1D4 EDA PIPELINE COMPLETED SUCCESSFULLY! <<<")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(run_full_pipeline())
