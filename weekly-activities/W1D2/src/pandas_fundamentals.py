"""Pandas data manipulation fundamentals using Indian Crop Production Statistics.

This module provides reusable functions for loading, cleaning, filtering,
aggregating, merging, pivoting, and exporting agricultural statistics published
by the Ministry of Agriculture and Farmers Welfare, Government of India.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple
import pandas as pd


# ---------------------------------------------------------------------------
# Constants and Schema Definitions
# ---------------------------------------------------------------------------

EXPECTED_RAW_COLUMNS = [
    "State_Name",
    "District_Name",
    "Crop_Year",
    "Season",
    "Crop",
    "Area",
    "Production",
]

NORMALIZED_COLUMNS = [
    "state_name",
    "district_name",
    "crop_year",
    "season",
    "crop",
    "area",
    "production",
]

COMPOSITE_KEYS = [
    "state_name",
    "district_name",
    "crop_year",
    "season",
    "crop",
]


# ---------------------------------------------------------------------------
# A. Load and Inspect
# ---------------------------------------------------------------------------

def load_and_inspect_data(file_path: Path) -> pd.DataFrame:
    """Load a crop production CSV file into a DataFrame and inspect its schema.

    Parameters
    ----------
    file_path : Path
        Filesystem path to the raw crop production CSV dataset.

    Returns
    -------
    pd.DataFrame
        Loaded raw DataFrame.

    Raises
    ------
    FileNotFoundError
        If the specified file path does not exist.
    ValueError
        If the file does not contain all required columns.
    """
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found at: {file_path}")

    df = pd.read_csv(file_path)

    # Validate that required raw columns exist
    missing_cols = [col for col in EXPECTED_RAW_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset schema mismatch. Missing required columns: {missing_cols}. "
            f"Found columns: {list(df.columns)}"
        )

    print("=" * 70)
    print("A. DATASET LOADING & INSPECTION")
    print("=" * 70)
    print(f"Loaded file: {file_path.name}")
    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("\nColumn Data Types:")
    for col, dtype in df.dtypes.items():
        print(f"  - {col:<15}: {dtype}")

    print("\nFirst 10 Rows:")
    print(df.head(10).to_string())

    print("\nMissing Values Count:")
    missing_counts = df.isnull().sum()
    for col, count in missing_counts.items():
        pct = (count / len(df)) * 100
        print(f"  - {col:<15}: {count:>6} missing ({pct:>5.2f}%)")

    return df


# ---------------------------------------------------------------------------
# B. Data Cleaning
# ---------------------------------------------------------------------------

def clean_crop_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and normalize the crop production dataset.

    Cleaning decisions:
    1. Normalization: Column names are stripped of whitespace and converted to lowercase
       snake_case for consistent programmatic indexing.
    2. String sanitization: Categorical text columns (state_name, district_name,
       season, crop) contain extraneous whitespace in the raw dataset (e.g. 'Kharif     ').
       All string columns are stripped of leading and trailing spaces.
    3. Missing values: The 'production' column contains missing (NaN) values for
       unrecorded yields. Because yield cannot be reliably imputed without inducing
       synthetic artifacts, records with missing production are excluded and logged.
    4. Numeric conversion: 'crop_year' is cast to int32, while 'area' and 'production'
       are cast to float64.
    5. Integrity checks: Records are verified to ensure cultivated area is positive
       (area > 0) and production is non-negative (production >= 0).

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset DataFrame.

    Returns
    -------
    pd.DataFrame
        Cleaned, type-cast, and validated DataFrame.
    """
    print("\n" + "=" * 70)
    print("B. DATA CLEANING & NORMALIZATION")
    print("=" * 70)

    # 1. Normalize column names
    df_clean = df.copy()
    df_clean.columns = [col.strip().lower() for col in df_clean.columns]
    print(f"Normalized columns: {list(df_clean.columns)}")

    # 2. Strip whitespace from string columns
    string_cols = ["state_name", "district_name", "season", "crop"]
    for col in string_cols:
        df_clean[col] = df_clean[col].astype(str).str.strip()

    # 3. Handle missing values
    initial_rows = len(df_clean)
    missing_production = df_clean["production"].isnull().sum()
    print(f"Initial record count: {initial_rows:,}")
    print(f"Records with missing 'production': {missing_production:,} ({(missing_production / initial_rows) * 100:.2f}%)")

    # Drop missing production records explicitly and log the decision
    df_clean = df_clean.dropna(subset=["production"]).copy()
    post_drop_rows = len(df_clean)
    print(f"Retained complete records: {post_drop_rows:,} (dropped {initial_rows - post_drop_rows:,})")

    # 4. Type conversions
    df_clean["crop_year"] = df_clean["crop_year"].astype("int32")
    df_clean["area"] = df_clean["area"].astype("float64")
    df_clean["production"] = df_clean["production"].astype("float64")

    # 5. Integrity validation
    invalid_area = (df_clean["area"] <= 0).sum()
    invalid_production = (df_clean["production"] < 0).sum()
    print(f"Invalid area records (area <= 0): {invalid_area}")
    print(f"Invalid production records (production < 0): {invalid_production}")

    if invalid_area > 0 or invalid_production > 0:
        print("Warning: Removing invalid non-positive records.")
        df_clean = df_clean[(df_clean["area"] > 0) & (df_clean["production"] >= 0)].copy()

    # Reset index for clean ordering
    df_clean = df_clean.reset_index(drop=True)
    print(f"Final cleaned dataset shape: {df_clean.shape[0]:,} rows x {df_clean.shape[1]} columns")

    return df_clean


# ---------------------------------------------------------------------------
# C. Filtering
# ---------------------------------------------------------------------------

def demonstrate_filtering(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Demonstrate meaningful filtering operations on the cleaned dataset.

    Filters demonstrated:
    1. Crop Filter: Isolate a major national staple crop ('Rice').
    2. Season Filter: Isolate monsoon harvest season ('Kharif').
    3. Year Range Filter: Restrict observations to the 2005-2010 five-year planning window.
    4. Positive Production Filter: Filter out non-yielding or failed harvest records (production > 0).
    5. Combined Composite Filter: Intersect all four conditions simultaneously.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned crop DataFrame.

    Returns
    -------
    Dict[str, pd.DataFrame]
        Dictionary mapping filter names to filtered sub-DataFrames.
    """
    print("\n" + "=" * 70)
    print("C. FILTERING DEMONSTRATION")
    print("=" * 70)

    # 1. Selected crop filter: Rice
    # Vectorised boolean indexing tests equality across the 'crop' column
    rice_mask = df["crop"] == "Rice"
    rice_df = df[rice_mask]
    print(f"1. Crop == 'Rice': {len(rice_df):,} records")

    # 2. Selected season filter: Kharif (monsoon cycle)
    # Isolates monsoon cropping patterns across all districts
    kharif_mask = df["season"] == "Kharif"
    kharif_df = df[kharif_mask]
    print(f"2. Season == 'Kharif': {len(kharif_df):,} records")

    # 3. Selected year range filter: 2005 to 2010 (inclusive)
    # Uses between() method for clear, bounded interval filtering
    year_mask = df["crop_year"].between(2005, 2010)
    year_df = df[year_mask]
    print(f"3. Crop_Year between 2005 and 2010: {len(year_df):,} records")

    # 4. Positive production records
    # Excludes zero-yield drought or failed harvest rows
    positive_mask = df["production"] > 0
    pos_prod_df = df[positive_mask]
    zero_prod_count = len(df) - len(pos_prod_df)
    print(f"4. Positive production (production > 0): {len(pos_prod_df):,} records ({zero_prod_count:,} zero-yield rows excluded)")

    # 5. Combined composite filter
    # Demonstrates bitwise AND operator (&) chaining multiple conditions
    combined_mask = rice_mask & kharif_mask & year_mask & positive_mask
    combined_df = df[combined_mask]
    print(f"5. Combined Filter (Rice + Kharif + 2005-2010 + Positive Production): {len(combined_df):,} records")

    print("\nSample records from combined filter:")
    print(combined_df.head(5).to_string(index=False))

    return {
        "rice": rice_df,
        "kharif": kharif_df,
        "years_2005_2010": year_df,
        "positive_production": pos_prod_df,
        "combined": combined_df,
    }


# ---------------------------------------------------------------------------
# D. GroupBy
# ---------------------------------------------------------------------------

def demonstrate_groupby(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Calculate meaningful aggregations using Pandas GroupBy and NamedAgg.

    Aggregations:
    1. Total production and area by State and Crop.
    2. Total production by District.
    3. Production summary statistics (mean, sum, record count) by Season.
    4. Total cultivated area by State.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned crop DataFrame.

    Returns
    -------
    Dict[str, pd.DataFrame]
        Dictionary mapping aggregation names to summary DataFrames.
    """
    print("\n" + "=" * 70)
    print("D. GROUPBY & NAMED AGGREGATIONS")
    print("=" * 70)

    # 1. Total production and cultivated area by State and Crop
    # Uses named aggregations for explicit, clean column names in the result
    state_crop_agg = (
        df.groupby(["state_name", "crop"])
        .agg(
            total_production=pd.NamedAgg(column="production", aggfunc="sum"),
            total_area=pd.NamedAgg(column="area", aggfunc="sum"),
            record_count=pd.NamedAgg(column="production", aggfunc="count"),
        )
        .reset_index()
    )
    print("1. Total Production & Area by State and Crop (Top 5 rows):")
    print(state_crop_agg.head(5).to_string(index=False))

    # 2. Total production by District
    # Identifies highest-producing agricultural districts across the country
    district_agg = (
        df.groupby("district_name")
        .agg(
            total_production=pd.NamedAgg(column="production", aggfunc="sum"),
            total_cultivated_area=pd.NamedAgg(column="area", aggfunc="sum"),
        )
        .sort_values(by="total_production", ascending=False)
        .reset_index()
    )
    print("\n2. Top 5 Producing Districts:")
    print(district_agg.head(5).to_string(index=False))

    # 3. Average and Total production by Season
    # Evaluates agricultural output differences across crop seasons
    season_agg = (
        df.groupby("season")
        .agg(
            mean_production=pd.NamedAgg(column="production", aggfunc="mean"),
            total_production=pd.NamedAgg(column="production", aggfunc="sum"),
            total_area=pd.NamedAgg(column="area", aggfunc="sum"),
            total_records=pd.NamedAgg(column="production", aggfunc="count"),
        )
        .sort_values(by="total_production", ascending=False)
        .reset_index()
    )
    print("\n3. Seasonal Aggregation Summary:")
    print(season_agg.to_string(index=False))

    # 4. Total cultivated area nationwide
    total_area_national = df["area"].sum()
    print(f"\n4. Total National Cultivated Area Recorded: {total_area_national:,.2f} hectares")

    return {
        "state_crop": state_crop_agg,
        "district": district_agg,
        "season": season_agg,
    }


# ---------------------------------------------------------------------------
# E. Merge
# ---------------------------------------------------------------------------

def demonstrate_merge(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Demonstrate a relational Pandas merge between derived logical fact tables.

    To demonstrate a meaningful relational merge without inventing artificial external
    records, two normalized entity/fact tables are decomposed from the cleaned dataset:
    - `production_facts`: Contains composite identifiers + production metric.
    - `area_facts`: Contains composite identifiers + cultivated area metric.

    The tables are merged along their shared composite business key:
    ['state_name', 'district_name', 'crop_year', 'season', 'crop'].

    Composite key uniqueness is verified prior to joining, and the merge is executed
    with `validate='1:1'` to formally assert bijective key alignment.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned crop DataFrame.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        (production_facts, area_facts, merged_df)
    """
    print("\n" + "=" * 70)
    print("E. RELATIONAL MERGE (DECOMPOSED FACT TABLES)")
    print("=" * 70)

    # Decompose into logical tables
    production_facts = df[COMPOSITE_KEYS + ["production"]].copy()
    area_facts = df[COMPOSITE_KEYS + ["area"]].copy()

    # Pre-merge validation: confirm composite keys are unique in both tables
    is_prod_unique = not production_facts.duplicated(subset=COMPOSITE_KEYS).any()
    is_area_unique = not area_facts.duplicated(subset=COMPOSITE_KEYS).any()

    print(f"Production facts shape: {production_facts.shape}")
    print(f"Area facts shape: {area_facts.shape}")
    print(f"Composite key unique in production_facts: {is_prod_unique}")
    print(f"Composite key unique in area_facts: {is_area_unique}")

    if not is_prod_unique or not is_area_unique:
        raise ValueError("Composite key contains duplicate entries; 1:1 merge cannot be guaranteed.")

    # Execute inner merge with 1:1 validation
    # Join type: 'inner' ensures records must exist in both fact tables to be joined.
    merged_df = pd.merge(
        left=production_facts,
        right=area_facts,
        on=COMPOSITE_KEYS,
        how="inner",
        validate="1:1",
    )

    print(f"\nMerged dataset shape: {merged_df.shape}")
    print(f"Row count preservation verified: {len(merged_df) == len(df)}")
    print("\nFirst 3 rows of reconstructed merged DataFrame:")
    print(merged_df.head(3).to_string(index=False))

    return production_facts, area_facts, merged_df


# ---------------------------------------------------------------------------
# F. Pivot Table
# ---------------------------------------------------------------------------

def demonstrate_pivot_table(
    df: pd.DataFrame, top_n_crops: int = 5
) -> pd.DataFrame:
    """Create a multi-dimensional pivot table comparing crop production across seasons.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned crop DataFrame.
    top_n_crops : int, default=5
        Number of highest-producing crops to include in the pivot view for readability.

    Returns
    -------
    pd.DataFrame
        Pivot table with crops as rows and seasons as columns.
    """
    print("\n" + "=" * 70)
    print(f"F. PIVOT TABLE (TOP {top_n_crops} CROPS ACROSS SEASONS)")
    print("=" * 70)

    # Determine top N crops by total nationwide production
    top_crops = (
        df.groupby("crop")["production"]
        .sum()
        .nlargest(top_n_crops)
        .index.tolist()
    )
    print(f"Top {top_n_crops} crops selected for pivot table: {top_crops}")

    # Filter to top crops for clean tabular visualization
    subset_df = df[df["crop"].isin(top_crops)]

    # Generate pivot table
    pivot = subset_df.pivot_table(
        index="crop",
        columns="season",
        values="production",
        aggfunc="sum",
        fill_value=0.0,
        margins=True,
        margins_name="Total",
    )

    print("\nPivot Table (Production in Tonnes / Units):")
    # Format for clean terminal presentation
    formatted_pivot = pivot.map(lambda x: f"{x:,.2f}" if isinstance(x, (int, float)) else str(x))
    print(formatted_pivot.to_string())

    return pivot


# ---------------------------------------------------------------------------
# G. List Comprehensions and Lambda Functions
# ---------------------------------------------------------------------------

def demonstrate_comprehensions_and_lambdas(
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """Demonstrate list comprehensions and lambda functions for transformations.

    Examples:
    1. List comprehension: Extract uppercase names of numeric columns.
    2. List comprehension: Filter unique crop names matching a keyword pattern (e.g., 'Pulse' or 'Gram').
    3. Lambda with Series.apply(): Classify individual records into production scale tiers.
    4. Vectorised vs Lambda explanation: Yield calculation comparison.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned crop DataFrame.

    Returns
    -------
    Dict[str, Any]
        Dictionary of intermediate outputs from the demonstrations.
    """
    print("\n" + "=" * 70)
    print("G. LIST COMPREHENSIONS & LAMBDA FUNCTIONS")
    print("=" * 70)

    # 1. List comprehension: Column name transformation and dtype filtering
    numeric_col_caps = [col.upper() for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
    print(f"1. List comprehension (Numeric columns in UPPERCASE): {numeric_col_caps}")

    # 2. List comprehension: Pattern filtering on unique crop values
    unique_crops = df["crop"].unique()
    rice_varieties = [c for c in unique_crops if "rice" in c.lower()]
    print(f"2. List comprehension (Rice-related crops): {rice_varieties}")

    # 3. Lambda function for derived column classification
    # Classifies production volume into scale categories
    production_scale_fn = lambda x: (
        "Zero" if x == 0
        else "Micro (<100)" if x < 100
        else "Small (<10k)" if x < 10000
        else "Medium (<1M)" if x < 1000000
        else "Commercial (>=1M)"
    )
    scale_series = df["production"].head(10).apply(production_scale_fn)
    print("\n3. Lambda function (Production scale category for first 10 rows):")
    for prod_val, cat in zip(df["production"].head(10), scale_series):
        print(f"   Production: {prod_val:>10.2f} -> Category: {cat}")

    # 4. Comparative evaluation: Lambda vs Vectorisation
    # Note: When computing derived columns from multiple numeric series (e.g. yield = production / area),
    # vectorised operations (df['production'] / df['area']) are orders of magnitude faster
    # than row-wise lambda apply (df.apply(lambda r: ..., axis=1)), which incurs Python bytecode
    # overhead on every row. Complex non-vectorisable logic should be encapsulated in standard
    # named functions with type hints, unit tests, and error handling.
    print("\n4. Engineering Note on Lambda vs Standard Functions:")
    print("   - Simple lambdas are concise for one-off Series transformations.")
    print("   - For multi-column math (e.g., Yield = Production / Area), native vectorised expressions")
    print("     execute in compiled C code and bypass Python interpreter loops entirely.")
    print("   - When branch complexity grows beyond a single expression, standard named functions")
    print("     with docstrings, type annotations, and unit tests are strictly preferred.")

    return {
        "numeric_cols": numeric_col_caps,
        "rice_crops": rice_varieties,
        "scale_sample": scale_series,
    }


# ---------------------------------------------------------------------------
# H. Export and Format Comparison (CSV vs Parquet)
# ---------------------------------------------------------------------------

def export_and_compare_formats(
    df: pd.DataFrame, output_dir: Path
) -> Dict[str, Any]:
    """Export cleaned data to CSV and Parquet and compare storage benchmarks.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned crop DataFrame.
    output_dir : Path
        Directory where exported artifacts will be stored.

    Returns
    -------
    Dict[str, Any]
        Dictionary with file sizes, reduction ratio, and round-trip equivalence results.
    """
    print("\n" + "=" * 70)
    print("H. EXPORT & FORMAT BENCHMARK (CSV vs PARQUET)")
    print("=" * 70)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "crop_production_cleaned.csv"
    parquet_path = output_dir / "crop_production_cleaned.parquet"

    # Export to CSV
    df.to_csv(csv_path, index=False)

    # Export to Parquet with PyArrow engine
    df.to_parquet(parquet_path, engine="pyarrow", index=False)

    csv_bytes = csv_path.stat().st_size
    parquet_bytes = parquet_path.stat().st_size

    csv_kb = csv_bytes / 1024
    csv_mb = csv_bytes / (1024 * 1024)

    parquet_kb = parquet_bytes / 1024
    parquet_mb = parquet_bytes / (1024 * 1024)

    reduction_ratio = csv_bytes / parquet_bytes
    savings_pct = (1.0 - (parquet_bytes / csv_bytes)) * 100

    print("Storage Benchmark Comparison:")
    print(f"  - CSV Size    : {csv_bytes:>10,} bytes | {csv_kb:>8.2f} KB | {csv_mb:>5.2f} MB")
    print(f"  - Parquet Size: {parquet_bytes:>10,} bytes | {parquet_kb:>8.2f} KB | {parquet_mb:>5.2f} MB")
    print(f"  - Space Savings: {savings_pct:.2f}% ({reduction_ratio:.2f}x compression ratio)")
    print("\nWhy Parquet is significantly smaller:")
    print("  1. Columnar Layout: Data is organized by column rather than row, grouping homogeneous types.")
    print("  2. Dictionary Encoding: Repeated categorical strings ('state_name', 'season') are mapped to integer keys.")
    print("  3. Snappy Compression: Built-in binary compression compresses typed column chunks efficiently.")

    # Read back and validate round-trip equivalence
    df_csv_roundtrip = pd.read_csv(csv_path)
    df_parquet_roundtrip = pd.read_parquet(parquet_path)

    shapes_match = (
        df_csv_roundtrip.shape == df_parquet_roundtrip.shape == df.shape
    )
    print(f"\nRound-trip Verification:")
    print(f"  - Original shape       : {df.shape}")
    print(f"  - CSV reloaded shape   : {df_csv_roundtrip.shape}")
    print(f"  - Parquet reloaded shape: {df_parquet_roundtrip.shape}")
    print(f"  - Shapes match exactly : {shapes_match}")

    # Numeric value equivalence check
    csv_prod_sum = df_csv_roundtrip["production"].sum()
    parquet_prod_sum = df_parquet_roundtrip["production"].sum()
    diff = abs(csv_prod_sum - parquet_prod_sum)
    print(f"  - Absolute difference in total production: {diff:.6f}")

    return {
        "csv_path": str(csv_path),
        "parquet_path": str(parquet_path),
        "csv_bytes": csv_bytes,
        "parquet_bytes": parquet_bytes,
        "reduction_ratio": reduction_ratio,
        "savings_pct": savings_pct,
        "shapes_match": shapes_match,
    }


# ---------------------------------------------------------------------------
# Pipeline Orchestrator
# ---------------------------------------------------------------------------

def run_pipeline() -> None:
    """Execute the end-to-end W1D2 Pandas data manipulation pipeline."""
    base_dir = Path(__file__).resolve().parents[1]
    raw_path = base_dir / "data" / "raw" / "crop_production.csv"
    processed_dir = base_dir / "data" / "processed"

    print("Executing W1D2 Pandas Fundamentals Pipeline...")
    print(f"Target raw file: {raw_path}")

    # A. Load and inspect
    df_raw = load_and_inspect_data(raw_path)

    # B. Clean
    df_clean = clean_crop_data(df_raw)

    # C. Filtering
    demonstrate_filtering(df_clean)

    # D. GroupBy
    demonstrate_groupby(df_clean)

    # E. Merge
    demonstrate_merge(df_clean)

    # F. Pivot Table
    demonstrate_pivot_table(df_clean)

    # G. Comprehensions & Lambdas
    demonstrate_comprehensions_and_lambdas(df_clean)

    # H. Export and Compare
    export_and_compare_formats(df_clean, processed_dir)

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    run_pipeline()
