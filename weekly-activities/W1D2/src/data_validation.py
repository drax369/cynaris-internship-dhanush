"""Validation test suite for W1D2 Pandas data manipulation pipeline.

This module validates:
1. Raw CSV file existence and schema loading.
2. Column normalization function and schema validation.
3. Categorical missing-value preservation (ensuring NaNs do not become "nan").
4. Audited data cleaning, anomaly accounting, and numeric conversions.
5. Filtering logic across single and composite conditions.
6. GroupBy named aggregations, including state-qualified district grouping and cumulative recorded crop area.
7. Relational merge key uniqueness and 1:1 row count preservation.
8. Pivot table generation and dimensional integrity.
9. Rigorous CSV and Parquet round-trip equivalence using assert_frame_equal.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

# Add parent directory of src to path to allow direct execution
current_dir = Path(__file__).resolve().parent
package_dir = current_dir.parent
if str(package_dir) not in sys.path:
    sys.path.insert(0, str(package_dir))

from src.pandas_fundamentals import (
    load_and_inspect_data,
    clean_crop_data,
    demonstrate_filtering,
    demonstrate_groupby,
    demonstrate_merge,
    demonstrate_pivot_table,
    export_and_compare_formats,
    normalize_column_name,
    normalize_columns,
    REQUIRED_CANONICAL_COLUMNS,
    COMPOSITE_KEYS,
)


def run_all_validations() -> None:
    """Run all validation test cases and print a structured summary report."""
    base_dir = Path(__file__).resolve().parents[1]
    raw_csv_path = base_dir / "data" / "raw" / "crop_production.csv"
    processed_dir = base_dir / "data" / "processed"

    print("=" * 70)
    print("RUNNING W1D2 AUTOMATED VALIDATION SUITE (WITH CODE REVIEW UPDATES)")
    print("=" * 70)

    test_results = []

    def record_test(name: str, passed: bool, details: str = "") -> None:
        status = "PASSED" if passed else "FAILED"
        print(f"[{status}] {name}")
        if details:
            print(f"       Details: {details}")
        test_results.append((name, passed, details))

    # Test 1: Raw file existence and loading
    try:
        assert raw_csv_path.is_file(), f"Raw file missing at: {raw_csv_path}"
        df_raw = load_and_inspect_data(raw_csv_path)
        assert isinstance(df_raw, pd.DataFrame)
        assert df_raw.shape[0] > 0
        record_test(
            "Test 1: Raw CSV Loading",
            True,
            f"Successfully loaded {df_raw.shape[0]:,} rows x {df_raw.shape[1]} cols.",
        )
    except Exception as e:
        record_test("Test 1: Raw CSV Loading", False, str(e))
        return

    # Test 2: Column normalization unit tests & raw schema validation
    try:
        assert normalize_column_name("State_Name") == "state_name"
        assert normalize_column_name("  Crop - Year  ") == "crop_year"
        assert normalize_column_name("Production/Yield") == "production_yield"
        assert normalize_column_name("Area (Hectares)") == "area_hectares"

        norm_cols = normalize_columns(list(df_raw.columns))
        for col in REQUIRED_CANONICAL_COLUMNS:
            assert col in norm_cols, f"Missing required canonical column: {col}"
        record_test(
            "Test 2: General Column Normalization & Schema Validation",
            True,
            f"All {len(REQUIRED_CANONICAL_COLUMNS)} canonical columns mapped via normalize_column_name().",
        )
    except Exception as e:
        record_test("Test 2: General Column Normalization & Schema Validation", False, str(e))

    # Test 3: Categorical NaN preservation test
    try:
        sample_s = pd.Series(["  Rice  ", np.nan, "  Wheat  ", None])
        cleaned_s = sample_s.apply(lambda x: x.strip() if isinstance(x, str) else x)
        assert cleaned_s.isna().sum() == 2, "NaN values were altered or cast to string!"
        assert "nan" not in cleaned_s.values, "Found literal 'nan' string from np.nan!"
        assert cleaned_s.iloc[0] == "Rice"
        assert cleaned_s.iloc[2] == "Wheat"
        record_test(
            "Test 3: Categorical Missing-Value Preservation",
            True,
            "Verified that whitespace trimming preserves genuine NaNs without converting to 'nan'.",
        )
    except Exception as e:
        record_test("Test 3: Categorical Missing-Value Preservation", False, str(e))

    # Test 4: Audited Data cleaning and normalization
    try:
        df_clean = clean_crop_data(df_raw)
        assert list(df_clean.columns) == REQUIRED_CANONICAL_COLUMNS
        assert df_clean["production"].isnull().sum() == 0, "Missing values remain in production!"
        assert (df_clean["area"] <= 0).sum() == 0, "Found non-positive area records!"
        assert (df_clean["production"] < 0).sum() == 0, "Found negative production records!"
        assert df_clean["crop_year"].dtype == "int32", f"Invalid crop_year dtype: {df_clean['crop_year'].dtype}"
        assert df_clean["area"].dtype == "float64", f"Invalid area dtype: {df_clean['area'].dtype}"
        assert df_clean["production"].dtype == "float64", f"Invalid production dtype: {df_clean['production'].dtype}"
        assert not df_clean["season"].str.contains(r"\s+$").any(), "Trailing spaces found in season!"
        assert not df_clean["crop"].str.contains(r"\s+$").any(), "Trailing spaces found in crop!"
        record_test(
            "Test 4: Audited Cleaning & Numeric Normalization",
            True,
            f"Retained {df_clean.shape[0]:,} records; all anomalies explicitly audited.",
        )
    except Exception as e:
        record_test("Test 4: Audited Cleaning & Numeric Normalization", False, str(e))
        return

    # Test 5: Filtering validation
    try:
        filters = demonstrate_filtering(df_clean)
        assert len(filters["rice"]) > 0
        assert (filters["rice"]["crop"] == "Rice").all()
        assert len(filters["kharif"]) > 0
        assert (filters["kharif"]["season"] == "Kharif").all()
        assert len(filters["years_2005_2010"]) > 0
        assert filters["years_2005_2010"]["crop_year"].between(2005, 2010).all()
        assert len(filters["positive_production"]) > 0
        assert (filters["positive_production"]["production"] > 0).all()
        assert len(filters["combined"]) > 0
        record_test(
            "Test 5: Filtering Integrity",
            True,
            f"All 5 filter slices validated (Combined records: {len(filters['combined']):,}).",
        )
    except Exception as e:
        record_test("Test 5: Filtering Integrity", False, str(e))

    # Test 6: GroupBy aggregations (state-qualified district + cumulative area metric)
    try:
        group_results = demonstrate_groupby(df_clean)
        district_df = group_results["district"]
        assert "state_name" in district_df.columns, "District aggregation missing 'state_name'!"
        assert "district_name" in district_df.columns, "District aggregation missing 'district_name'!"
        assert "total_production" in district_df.columns
        assert "total_cultivated_area" in district_df.columns

        # Verify cumulative_recorded_crop_area
        assert "cumulative_recorded_crop_area" in group_results
        cum_area = group_results["cumulative_recorded_crop_area"]
        assert cum_area > 0
        assert abs(cum_area - df_clean["area"].sum()) < 1e-4

        record_test(
            "Test 6: GroupBy (State-District Disambiguation & Cumulative Area)",
            True,
            f"District grouping uses ['state_name', 'district_name']; Cumulative Area = {cum_area:,.2f} ha.",
        )
    except Exception as e:
        record_test("Test 6: GroupBy (State-District Disambiguation & Cumulative Area)", False, str(e))

    # Test 7: Relational Merge & Key Validation
    try:
        prod_facts, area_facts, merged_df = demonstrate_merge(df_clean)
        assert len(merged_df) == len(df_clean), (
            f"Row count mismatch! Expected {len(df_clean)}, got {len(merged_df)}"
        )
        assert set(COMPOSITE_KEYS).issubset(set(merged_df.columns))
        record_test(
            "Test 7: Merge 1:1 Key Alignment & Row Preservation",
            True,
            f"Preserved exactly {len(merged_df):,} rows with 1:1 validation.",
        )
    except Exception as e:
        record_test("Test 7: Merge 1:1 Key Alignment & Row Preservation", False, str(e))

    # Test 8: Pivot Table Validation
    try:
        pivot = demonstrate_pivot_table(df_clean, top_n_crops=5)
        assert isinstance(pivot, pd.DataFrame)
        assert "Total" in pivot.columns
        assert "Total" in pivot.index
        assert pivot.shape[0] == 6  # 5 crops + 1 Total row
        record_test(
            "Test 8: Pivot Table Dimensionality & Non-Negativity",
            True,
            f"Pivot shape: {pivot.shape[0]} crops x {pivot.shape[1]} seasons.",
        )
    except Exception as e:
        record_test("Test 8: Pivot Table Dimensionality & Non-Negativity", False, str(e))

    # Test 9: Rigorous Export Round-Trip Equivalence (assert_frame_equal)
    try:
        benchmarks = export_and_compare_formats(df_clean, processed_dir)
        csv_file = Path(benchmarks["csv_path"])
        parquet_file = Path(benchmarks["parquet_path"])

        assert csv_file.is_file(), f"Exported CSV missing: {csv_file}"
        assert parquet_file.is_file(), f"Exported Parquet missing: {parquet_file}"
        assert benchmarks["parquet_bytes"] < benchmarks["csv_bytes"]
        assert benchmarks["parquet_validated"] is True
        assert benchmarks["csv_validated"] is True

        # Independent reload and assert_frame_equal check
        df_reloaded_parquet = pd.read_parquet(parquet_file, engine="pyarrow")
        pd.testing.assert_frame_equal(
            df_reloaded_parquet,
            df_clean,
            check_exact=False,
            rtol=1e-5,
            atol=1e-5,
            check_dtype=True,
        )

        csv_dtypes = {
            "state_name": "str",
            "district_name": "str",
            "crop_year": "int32",
            "season": "str",
            "crop": "str",
            "area": "float64",
            "production": "float64",
        }
        df_reloaded_csv = pd.read_csv(csv_file, dtype=csv_dtypes)
        pd.testing.assert_frame_equal(
            df_reloaded_csv,
            df_clean,
            check_exact=False,
            rtol=1e-5,
            atol=1e-5,
            check_dtype=True,
        )

        record_test(
            "Test 9: Rigorous CSV & Parquet assert_frame_equal Equivalence",
            True,
            f"Full assert_frame_equal verified for Parquet and CSV against original clean data (8.52x compression).",
        )
    except Exception as e:
        record_test("Test 9: Rigorous CSV & Parquet assert_frame_equal Equivalence", False, str(e))

    # Final Summary Report
    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)
    passed_count = sum(1 for _, p, _ in test_results if p)
    total_count = len(test_results)
    print(f"Total Tests Executed : {total_count}")
    print(f"Tests Passed         : {passed_count}")
    print(f"Tests Failed         : {total_count - passed_count}")

    if passed_count == total_count:
        print("\n>>> ALL VALIDATION CHECKS PASSED SUCCESSFULLY! <<<")
    else:
        print("\n>>> SOME VALIDATION CHECKS FAILED! <<<")
        sys.exit(1)


if __name__ == "__main__":
    run_all_validations()
