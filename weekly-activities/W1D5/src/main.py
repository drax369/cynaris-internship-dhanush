"""W1D5 — Main Pipeline Orchestrator for Wine Data Visualization.

Coordinates dataset loading, profiling, exploratory statistical analysis,
visualization generation with Matplotlib and Seaborn, and summary export.
"""

from pathlib import Path
import sys

from data_loader import load_or_export_wine_dataset
from visualization_analysis import perform_visualization_analysis
from visualizations import generate_all_visualizations


def run_pipeline(base_dir: Path = None) -> int:
    """Execute the full W1D5 visualization pipeline.

    Parameters
    ----------
    base_dir : Path, optional
        W1D5 directory. Defaults to parent of src.

    Returns
    -------
    int
        0 on success, non-zero on error.
    """
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent.parent

    print("=" * 80)
    print("W1D5 — DATA VISUALISATION PIPELINE: MATPLOTLIB & SEABORN")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # STEP 1: Ingest and Profile Dataset
    # -------------------------------------------------------------------------
    print("\n[STEP 1] Ingesting and Profiling Wine Recognition Dataset...")
    csv_path = base_dir / "data" / "raw" / "wine.csv"
    try:
        df, metadata = load_or_export_wine_dataset(csv_path=csv_path)
    except Exception as e:
        print(f"CRITICAL ERROR loading Wine dataset: {e}")
        return 1

    print(f"  - Dataset Source        : {metadata['source']}")
    print(f"  - Dataset Dimensions    : {metadata['total_rows']} rows x {metadata['total_columns']} columns")
    print(f"  - Feature Count         : {metadata['feature_count']} numerical features")
    print(f"  - Target Column         : {metadata['target_column']} ({', '.join([str(c) for c in metadata['target_classes']])})")
    print(f"  - Total Missing Values  : {metadata['total_null_values']}")
    print(f"  - Duplicate Records     : {metadata['duplicate_rows']}")
    print("  - Target Class Distribution:")
    for cls_name, count in metadata["target_distribution_counts"].items():
        pct = metadata["target_distribution_percentages"][cls_name]
        print(f"      * {cls_name:10}: {count:3d} samples ({pct:5.2f}%)")

    # -------------------------------------------------------------------------
    # STEP 2: Statistical Analysis & Correlation
    # -------------------------------------------------------------------------
    print("\n[STEP 2] Performing Statistical and Correlation Analysis...")
    processed_dir = base_dir / "data" / "processed"
    try:
        summary = perform_visualization_analysis(df, export_dir=processed_dir)
    except Exception as e:
        print(f"CRITICAL ERROR performing statistical analysis: {e}")
        return 1

    print("  - Top 3 Strongest Positive Correlations:")
    for p in summary["highest_positive_correlations"][:3]:
        print(f"      * {p['feature_1']:28} vs {p['feature_2']:28}: r = {p['correlation']:+.4f}")

    print("\n  - Top 3 Strongest Negative Correlations:")
    for p in summary["highest_negative_correlations"][:3]:
        print(f"      * {p['feature_1']:28} vs {p['feature_2']:28}: r = {p['correlation']:+.4f}")

    print("\n  - Selected Feature Means Grouped by Wine Class:")
    for feat in ["flavanoids", "proline", "color_intensity", "alcohol"]:
        c0 = summary["grouped_class_means"]["class_0"][feat]
        c1 = summary["grouped_class_means"]["class_1"][feat]
        c2 = summary["grouped_class_means"]["class_2"][feat]
        print(f"      * {feat:16}: class_0 = {c0:7.2f} | class_1 = {c1:7.2f} | class_2 = {c2:7.2f}")

    print(f"\n  - Exported Summary JSON : {summary['exported_json_path']}")

    # -------------------------------------------------------------------------
    # STEP 3: Generate Visualizations
    # -------------------------------------------------------------------------
    print("\n[STEP 3] Generating Publication-Quality Visualizations...")
    plots_dir = base_dir / "evidence" / "plots"
    try:
        viz_report = generate_all_visualizations(df, output_dir=plots_dir)
    except Exception as e:
        print(f"CRITICAL ERROR generating visualizations: {e}")
        return 1

    print(f"  - Output Directory      : {viz_report['output_directory']}")
    print(f"  - Total Plots Created   : {viz_report['total_plots_generated']}")
    print("  - Matplotlib Figures:")
    print(f"      * Single Feature Dist : {viz_report['plots']['matplotlib_feature_distribution']}")
    print(f"      * Multi-panel Subplots: {viz_report['plots']['matplotlib_multipanel_distributions']}")
    print(f"      * Class Scatter Plot  : {viz_report['plots']['matplotlib_scatter_class_separation']}")
    print(f"      * Annotated Clusters  : {viz_report['plots']['matplotlib_annotated_scatter']}")
    print("  - Seaborn Figures:")
    print(f"      * Target Count Plot   : {viz_report['plots']['seaborn_class_countplot']}")
    print(f"      * Correlation Heatmap : {viz_report['plots']['seaborn_correlation_heatmap']}")
    print(f"      * Feature Box Plots   : {viz_report['plots']['seaborn_feature_boxplots']}")
    print(f"      * Feature Violin Plots: {viz_report['plots']['seaborn_feature_violinplots']}")
    print(f"      * Selected Pair Plot  : {viz_report['plots']['seaborn_pairplot_subset']}")
    print(f"      * Class Mean Profiles : {viz_report['plots']['seaborn_class_mean_profiles']}")

    # -------------------------------------------------------------------------
    # STEP 4: Five Structured Observations
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("FIVE EVIDENCE-BASED EMPIRICAL OBSERVATIONS")
    print("=" * 80)
    for obs in summary["five_observations"]:
        print(f"\n[Observation {obs['id']}] {obs['title']}")
        print(f"  Finding       : {obs['finding']}")
        print(f"  Evidence      : {obs['numerical_evidence']}")
        print(f"  Interpretation: {obs['interpretation']}")
        print(f"  Limitations   : {obs['limitations']}")

    print("\n" + "=" * 80)
    print(">>> W1D5 VISUALIZATION PIPELINE COMPLETED SUCCESSFULLY! <<<")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(run_pipeline())
