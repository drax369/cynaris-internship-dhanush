"""W1D5 — Comprehensive Automated Test & Validation Suite.

Validates dataset ingestion and schema invariants, statistical calculations,
observation completeness, visualization artifacts via Pillow image verification,
and executed Jupyter notebook outputs.
"""

from pathlib import Path
import sys
import json
from typing import Tuple, List
import pandas as pd
import numpy as np

from data_loader import load_or_export_wine_dataset, EXPECTED_WINE_COLUMNS, WINE_FEATURE_NAMES
from visualization_analysis import perform_visualization_analysis
from visualizations import generate_all_visualizations


def verify_plot_image(plot_path: Path, min_file_size: int = 5000) -> Tuple[bool, str]:
    """Verify image artifact using Pillow: existence, file size, dimensions, and non-blank check."""
    if not plot_path.is_file():
        return False, f"File does not exist: {plot_path}"
    file_size = plot_path.stat().st_size
    if file_size < min_file_size:
        return False, f"File size too small: {file_size} bytes (minimum {min_file_size})"
    try:
        from PIL import Image
        with Image.open(plot_path) as img:
            w, h = img.size
            if w <= 0 or h <= 0:
                return False, f"Zero dimensions: {w}x{h}"
            extrema = img.getextrema()
            if isinstance(extrema, list) or (isinstance(extrema, tuple) and isinstance(extrema[0], tuple)):
                has_variation = any(ch_min < ch_max for ch_min, ch_max in extrema[:3])
            else:
                has_variation = extrema[0] < extrema[1]
            if not has_variation:
                return False, f"Blank image: zero pixel variance in {plot_path.name}"
            return True, f"{plot_path.name} ({w}x{h}, {file_size:,} bytes, pixel variance confirmed)"
    except Exception as e:
        return False, f"Pillow verification error: {e}"


def run_all_validations() -> int:
    """Run all validation checks and output detailed audit results."""
    base_dir = Path(__file__).resolve().parent.parent
    raw_csv = base_dir / "data" / "raw" / "wine.csv"
    processed_dir = base_dir / "data" / "processed"
    summary_json = processed_dir / "visualization_summary.json"
    plots_dir = base_dir / "evidence" / "plots"
    notebooks_dir = base_dir / "notebooks"

    test_results = []

    def record_test(name: str, passed: bool, details: str = ""):
        test_results.append((name, passed, details))
        status = "[PASSED]" if passed else "[FAILED]"
        print(f"{status} {name}")
        if details:
            print(f"       Details: {details}")

    print("=" * 80)
    print("RUNNING W1D5 COMPREHENSIVE AUTOMATED TEST SUITE")
    print("=" * 80)

    # =========================================================================
    # CATEGORY 1: Dataset Ingestion & Schema Invariants
    # =========================================================================
    print("\n--- Category 1: Dataset Ingestion & Schema Invariants ---")

    # Test 1.1: Raw CSV File Existence & Non-Empty
    try:
        if raw_csv.is_file() and raw_csv.stat().st_size > 0:
            record_test("Test 1.1: Raw CSV File Existence & Non-Empty", True, f"File exists ({raw_csv.stat().st_size:,} bytes).")
        else:
            record_test("Test 1.1: Raw CSV File Existence & Non-Empty", False, f"File missing or empty: {raw_csv}")
    except Exception as e:
        record_test("Test 1.1: Raw CSV File Existence & Non-Empty", False, str(e))

    # Ingest data
    wine_df = None
    try:
        wine_df, metadata = load_or_export_wine_dataset(csv_path=raw_csv)
    except Exception as e:
        print(f"CRITICAL ERROR loading wine dataset: {e}")

    # Test 1.2: Exact Row Count Integrity (178 records)
    try:
        if wine_df is not None and len(wine_df) == 178:
            record_test("Test 1.2: Exact Row Count Integrity", True, "Dataset contains exactly 178 records.")
        else:
            record_test("Test 1.2: Exact Row Count Integrity", False, f"Expected 178 rows, got {len(wine_df) if wine_df is not None else 0}")
    except Exception as e:
        record_test("Test 1.2: Exact Row Count Integrity", False, str(e))

    # Test 1.3: Column Count and Name Completeness
    try:
        if wine_df is not None:
            missing_cols = [c for c in EXPECTED_WINE_COLUMNS if c not in wine_df.columns]
            if not missing_cols and wine_df.shape[1] == 15:
                record_test("Test 1.3: Column Count and Name Completeness", True, f"All 15 columns verified ({len(WINE_FEATURE_NAMES)} features + target + target_name).")
            else:
                record_test("Test 1.3: Column Count and Name Completeness", False, f"Missing: {missing_cols}, total cols: {wine_df.shape[1]}")
        else:
            record_test("Test 1.3: Column Count and Name Completeness", False, "wine_df is None")
    except Exception as e:
        record_test("Test 1.3: Column Count and Name Completeness", False, str(e))

    # Test 1.4: Zero Missing Values Across All Features
    try:
        if wine_df is not None:
            total_nulls = int(wine_df.isnull().sum().sum())
            if total_nulls == 0:
                record_test("Test 1.4: Zero Missing Values Across All Features", True, "Confirmed 0 null values across all 15 columns.")
            else:
                record_test("Test 1.4: Zero Missing Values Across All Features", False, f"Found {total_nulls} null values.")
        else:
            record_test("Test 1.4: Zero Missing Values Across All Features", False, "wine_df is None")
    except Exception as e:
        record_test("Test 1.4: Zero Missing Values Across All Features", False, str(e))

    # Test 1.5: Target Class Distribution Integrity
    try:
        if wine_df is not None:
            counts = wine_df["target"].value_counts().sort_index().to_dict()
            expected_counts = {0: 59, 1: 71, 2: 48}
            if counts == expected_counts:
                record_test("Test 1.5: Target Class Distribution Integrity", True, f"Verified class counts: Class 0=59, Class 1=71, Class 2=48.")
            else:
                record_test("Test 1.5: Target Class Distribution Integrity", False, f"Expected {expected_counts}, got {counts}")
        else:
            record_test("Test 1.5: Target Class Distribution Integrity", False, "wine_df is None")
    except Exception as e:
        record_test("Test 1.5: Target Class Distribution Integrity", False, str(e))

    # Test 1.6: Valid Data Types (13 float64 features, 1 int64 target, 1 string label)
    try:
        if wine_df is not None:
            all_float = all(pd.api.types.is_float_dtype(wine_df[f]) for f in WINE_FEATURE_NAMES)
            target_int = pd.api.types.is_integer_dtype(wine_df["target"])
            label_str = pd.api.types.is_string_dtype(wine_df["target_name"]) or pd.api.types.is_object_dtype(wine_df["target_name"])
            if all_float and target_int and label_str:
                record_test("Test 1.6: Valid Data Types", True, "13 features are float64, target is int64, target_name is string/object.")
            else:
                record_test("Test 1.6: Valid Data Types", False, f"Types check: float={all_float}, int={target_int}, str={label_str}")
        else:
            record_test("Test 1.6: Valid Data Types", False, "wine_df is None")
    except Exception as e:
        record_test("Test 1.6: Valid Data Types", False, str(e))

    # =========================================================================
    # CATEGORY 2: Statistical Rigor & Observation Completeness
    # =========================================================================
    print("\n--- Category 2: Statistical Rigor & Observation Completeness ---")

    summary_data = None
    try:
        summary_data = perform_visualization_analysis(wine_df, export_dir=processed_dir)
    except Exception as e:
        print(f"CRITICAL ERROR performing statistical analysis: {e}")

    # Test 2.1: Visualization Summary JSON Validity & Schema
    try:
        if summary_json.is_file() and summary_json.stat().st_size > 0:
            with open(summary_json, "r", encoding="utf-8") as f:
                s_data = json.load(f)
            required_keys = ["dataset_shape", "descriptive_statistics", "correlation_matrix", "five_observations"]
            if all(k in s_data for k in required_keys):
                record_test("Test 2.1: Visualization Summary JSON Validity & Schema", True, "JSON is valid and contains all required root keys.")
            else:
                record_test("Test 2.1: Visualization Summary JSON Validity & Schema", False, f"Missing keys in JSON: {required_keys}")
        else:
            record_test("Test 2.1: Visualization Summary JSON Validity & Schema", False, f"File missing or empty: {summary_json}")
    except Exception as e:
        record_test("Test 2.1: Visualization Summary JSON Validity & Schema", False, str(e))

    # Test 2.2: Descriptive Statistics Completeness (13 features)
    try:
        desc = summary_data.get("descriptive_statistics", {})
        if all(f in desc for f in WINE_FEATURE_NAMES):
            record_test("Test 2.2: Descriptive Statistics Completeness", True, f"Descriptive statistics present for all {len(WINE_FEATURE_NAMES)} features.")
        else:
            record_test("Test 2.2: Descriptive Statistics Completeness", False, "Missing features in descriptive statistics.")
    except Exception as e:
        record_test("Test 2.2: Descriptive Statistics Completeness", False, str(e))

    # Test 2.3: Pearson Correlation Matrix Validity & Boundedness
    try:
        corr_dict = summary_data.get("correlation_matrix", {})
        dims_match = len(corr_dict) == 13 and all(len(corr_dict[f]) == 13 for f in WINE_FEATURE_NAMES)
        all_bounded = all(
            -1.0001 <= float(corr_dict[f1][f2]) <= 1.0001
            for f1 in WINE_FEATURE_NAMES for f2 in WINE_FEATURE_NAMES
        )
        if dims_match and all_bounded:
            record_test("Test 2.3: Pearson Correlation Matrix Validity & Boundedness", True, "13x13 matrix verified with all correlation values bounded within [-1, +1].")
        else:
            record_test("Test 2.3: Pearson Correlation Matrix Validity & Boundedness", False, f"dims={dims_match}, bounded={all_bounded}")
    except Exception as e:
        record_test("Test 2.3: Pearson Correlation Matrix Validity & Boundedness", False, str(e))

    # Test 2.4: Extremal Correlation Pair Calculations
    try:
        top_pos = summary_data.get("highest_positive_correlations", [])
        top_neg = summary_data.get("highest_negative_correlations", [])
        if top_pos and top_neg:
            strongest_pos = top_pos[0]
            strongest_neg = top_neg[0]
            pos_valid = strongest_pos["feature_1"] == "total_phenols" and strongest_pos["feature_2"] == "flavanoids" and 0.86 < strongest_pos["correlation"] < 0.87
            neg_valid = strongest_neg["feature_1"] == "malic_acid" and strongest_neg["feature_2"] == "hue" and -0.57 < strongest_neg["correlation"] < -0.55
            if pos_valid and neg_valid:
                record_test("Test 2.4: Extremal Correlation Pair Calculations", True, f"Verified max positive (total_phenols/flavanoids: {strongest_pos['correlation']}) and min negative (malic_acid/hue: {strongest_neg['correlation']}).")
            else:
                record_test("Test 2.4: Extremal Correlation Pair Calculations", False, f"pos_valid={pos_valid}, neg_valid={neg_valid}")
        else:
            record_test("Test 2.4: Extremal Correlation Pair Calculations", False, "Missing correlation extremes lists.")
    except Exception as e:
        record_test("Test 2.4: Extremal Correlation Pair Calculations", False, str(e))

    # Test 2.5: Five Empirical Observations Completeness & Schema Rigor
    try:
        obs_list = summary_data.get("five_observations", [])
        if len(obs_list) >= 5:
            fields = ["title", "finding", "numerical_evidence", "interpretation", "limitations"]
            all_valid = all(
                all(f in o and len(str(o[f]).strip()) > 15 for f in fields)
                for o in obs_list[:5]
            )
            if all_valid:
                record_test("Test 2.5: Five Empirical Observations Completeness & Schema Rigor", True, f"All {len(obs_list)} observations contain complete title, finding, numerical evidence, interpretation, and limitations.")
            else:
                record_test("Test 2.5: Five Empirical Observations Completeness & Schema Rigor", False, "Some observation fields are empty or too brief.")
        else:
            record_test("Test 2.5: Five Empirical Observations Completeness & Schema Rigor", False, f"Expected at least 5 observations, got {len(obs_list)}")
    except Exception as e:
        record_test("Test 2.5: Five Empirical Observations Completeness & Schema Rigor", False, str(e))

    # Test 2.6: Grouped Class Means Accuracy for Key Discriminators
    try:
        c_means = summary_data.get("grouped_class_means", {})
        c0_flav = c_means.get("class_0", {}).get("flavanoids", 0)
        c2_flav = c_means.get("class_2", {}).get("flavanoids", 0)
        c0_proline = c_means.get("class_0", {}).get("proline", 0)
        c1_proline = c_means.get("class_1", {}).get("proline", 0)
        if 2.95 < c0_flav < 3.02 and 0.75 < c2_flav < 0.82 and 1100 < c0_proline < 1130 and 510 < c1_proline < 530:
            record_test("Test 2.6: Grouped Class Means Accuracy for Key Discriminators", True, f"Verified class means (C0 flavanoids: {c0_flav}, C2: {c2_flav}; C0 proline: {c0_proline}, C1: {c1_proline}).")
        else:
            record_test("Test 2.6: Grouped Class Means Accuracy for Key Discriminators", False, f"Unexpected mean values in summary.")
    except Exception as e:
        record_test("Test 2.6: Grouped Class Means Accuracy for Key Discriminators", False, str(e))

    # =========================================================================
    # CATEGORY 3: Visualization Artifacts Verification (Pillow)
    # =========================================================================
    print("\n--- Category 3: Visualization Artifacts Verification (Pillow) ---")

    # Generate plots if needed
    try:
        generate_all_visualizations(wine_df, output_dir=plots_dir)
    except Exception as e:
        print(f"CRITICAL ERROR generating plots: {e}")

    # Test 3.1: Matplotlib Feature Distribution Plot (Pillow)
    p = plots_dir / "matplotlib_feature_distribution.png"
    passed, msg = verify_plot_image(p)
    record_test("Test 3.1: Matplotlib Feature Distribution Plot (Pillow)", passed, msg)

    # Test 3.2: Matplotlib Multi-Panel Distributions Plot (Pillow)
    p = plots_dir / "matplotlib_multipanel_distributions.png"
    passed, msg = verify_plot_image(p)
    record_test("Test 3.2: Matplotlib Multi-Panel Distributions Plot (Pillow)", passed, msg)

    # Test 3.3: Matplotlib Class Separation Scatter Plot (Pillow)
    p = plots_dir / "matplotlib_scatter_class_separation.png"
    passed, msg = verify_plot_image(p)
    record_test("Test 3.3: Matplotlib Class Separation Scatter Plot (Pillow)", passed, msg)

    # Test 3.4: Matplotlib Annotated Clusters Scatter Plot (Pillow)
    p = plots_dir / "matplotlib_annotated_scatter.png"
    passed, msg = verify_plot_image(p)
    record_test("Test 3.4: Matplotlib Annotated Clusters Scatter Plot (Pillow)", passed, msg)

    # Test 3.5: Seaborn Target Count Plot (Pillow)
    p = plots_dir / "seaborn_class_countplot.png"
    passed, msg = verify_plot_image(p)
    record_test("Test 3.5: Seaborn Target Count Plot (Pillow)", passed, msg)

    # Test 3.6: Seaborn Correlation Heatmap (Pillow)
    p = plots_dir / "seaborn_correlation_heatmap.png"
    passed, msg = verify_plot_image(p)
    record_test("Test 3.6: Seaborn Correlation Heatmap (Pillow)", passed, msg)

    # Test 3.7: Seaborn Feature Box Plots (Pillow)
    p = plots_dir / "seaborn_feature_boxplots.png"
    passed, msg = verify_plot_image(p)
    record_test("Test 3.7: Seaborn Feature Box Plots (Pillow)", passed, msg)

    # Test 3.8: Seaborn Feature Violin Plots (Pillow)
    p = plots_dir / "seaborn_feature_violinplots.png"
    passed, msg = verify_plot_image(p)
    record_test("Test 3.8: Seaborn Feature Violin Plots (Pillow)", passed, msg)

    # Test 3.9: Seaborn Selected Pair Plot Subset (Pillow)
    p = plots_dir / "seaborn_pairplot_subset.png"
    passed, msg = verify_plot_image(p)
    record_test("Test 3.9: Seaborn Selected Pair Plot Subset (Pillow)", passed, msg)

    # Test 3.10: Seaborn Standardized Class Profiles (Pillow)
    p = plots_dir / "seaborn_class_mean_profiles.png"
    passed, msg = verify_plot_image(p)
    record_test("Test 3.10: Seaborn Standardized Class Profiles (Pillow)", passed, msg)

    # =========================================================================
    # CATEGORY 4: Notebook Execution & Artifact Invariants
    # =========================================================================
    print("\n--- Category 4: Notebook Execution & Artifact Invariants ---")

    # Test 4.1: Portal Starter Training Curves Plot (Pillow)
    p_tc = plots_dir / "training_curves.png"
    if not p_tc.is_file() and (notebooks_dir / "training_curves.png").is_file():
        import shutil
        shutil.copy2(notebooks_dir / "training_curves.png", p_tc)
    passed, msg = verify_plot_image(p_tc)
    record_test("Test 4.1: Portal Starter Training Curves Plot (Pillow)", passed, msg)

    # Test 4.2: Main Notebook Execution & Cell Invariants
    nb_main_file = notebooks_dir / "wine_data_visualization.ipynb"
    try:
        import nbformat
        with open(nb_main_file, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        has_outputs = all(len(c.get("outputs", [])) > 0 for c in code_cells)
        no_errors = not any(
            any(o.get("output_type") == "error" for o in c.get("outputs", []))
            for c in code_cells
        )
        has_seq_counts = all(c.get("execution_count") is not None for c in code_cells)
        if len(nb.cells) == 18 and len(code_cells) == 11 and has_outputs and no_errors and has_seq_counts:
            record_test("Test 4.2: Main Notebook Execution & Cell Invariants", True, f"18 total cells, 11 code cells executed with sequential counts and 0 errors.")
        else:
            record_test("Test 4.2: Main Notebook Execution & Cell Invariants", False, f"cells={len(nb.cells)}, code={len(code_cells)}, outputs={has_outputs}, errors={no_errors}")
    except Exception as e:
        record_test("Test 4.2: Main Notebook Execution & Cell Invariants", False, str(e))

    # Test 4.3: Starter Notebook Execution & Cell Invariants
    nb_starter_file = notebooks_dir / "training_visualization_starter.ipynb"
    try:
        import nbformat
        with open(nb_starter_file, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        has_outputs = all(len(c.get("outputs", [])) > 0 for c in code_cells)
        no_errors = not any(
            any(o.get("output_type") == "error" for o in c.get("outputs", []))
            for c in code_cells
        )
        if len(nb.cells) == 5 and len(code_cells) == 1 and has_outputs and no_errors:
            record_test("Test 4.3: Starter Notebook Execution & Cell Invariants", True, f"5 total cells, 1 code cell executed with valid outputs and 0 errors.")
        else:
            record_test("Test 4.3: Starter Notebook Execution & Cell Invariants", False, f"cells={len(nb.cells)}, code={len(code_cells)}, outputs={has_outputs}, errors={no_errors}")
    except Exception as e:
        record_test("Test 4.3: Starter Notebook Execution & Cell Invariants", False, str(e))

    # Test 4.4: Cleaned CSV Round-Trip Reload Value Equality
    try:
        reloaded = pd.read_csv(raw_csv)
        if len(reloaded) != 178 or reloaded.shape[1] != 15:
            record_test("Test 4.4: Cleaned CSV Round-Trip Reload Value Equality", False, f"Shape mismatch: {reloaded.shape}")
        elif list(reloaded.columns) != list(wine_df.columns):
            record_test("Test 4.4: Cleaned CSV Round-Trip Reload Value Equality", False, "Column names mismatch")
        else:
            mismatches = []
            for col in wine_df.columns:
                orig_ser = wine_df[col]
                reload_ser = reloaded[col]
                if pd.api.types.is_numeric_dtype(orig_ser):
                    if not np.isclose(orig_ser.values, reload_ser.values).all():
                        mismatches.append(f"{col}: numeric difference")
                else:
                    if not (orig_ser.astype(str).values == reload_ser.astype(str).values).all():
                        mismatches.append(f"{col}: string difference")
            if not mismatches:
                record_test("Test 4.4: Cleaned CSV Round-Trip Reload Value Equality", True, "178x15 round-trip reload verified with 100% column value equality.")
            else:
                record_test("Test 4.4: Cleaned CSV Round-Trip Reload Value Equality", False, f"Mismatches: {mismatches}")
    except Exception as e:
        record_test("Test 4.4: Cleaned CSV Round-Trip Reload Value Equality", False, str(e))

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)
    passed_count = sum(1 for _, p, _ in test_results if p)
    total_count = len(test_results)
    failed_count = total_count - passed_count

    print(f"Total Tests Executed : {total_count}")
    print(f"Tests Passed         : {passed_count}")
    print(f"Tests Failed         : {failed_count}")

    if passed_count == total_count:
        print(f"\n>>> ALL {total_count} VALIDATION CHECKS PASSED SUCCESSFULLY! <<<")
        return 0
    else:
        print(f"\n>>> {failed_count} VALIDATION CHECKS FAILED! <<<")
        return 1


if __name__ == "__main__":
    sys.exit(run_all_validations())
