"""End-to-end pipeline orchestrator for W1D3: Data Loading, Cleaning & Inspection.

This script executes the complete data pipeline:
1. Generates and loads raw synthetic IoT sensor telemetry.
2. Cleans and validates records using domain rules and audits all anomalies.
3. Performs NumPy structural inspection and descriptive statistical analysis.
4. Executes slicing, boolean masking, and linear algebraic matrix operations.
5. Standardizes features using broadcasted Z-score normalization with zero-variance safety.
6. Exports cleaned datasets with high floating-point precision (4 decimals) and performs
   rigorous, optimization-safe round-trip reload verification.
7. Generates a portable JSON audit summary report.
"""

import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict
import numpy as np

# Ensure parent directory of src is in sys.path for direct execution
package_dir = Path(__file__).resolve().parents[1]
if str(package_dir) not in sys.path:
    sys.path.insert(0, str(package_dir))

from src.data_loader import generate_synthetic_sensor_csv, load_sensor_dataset
from src.data_cleaning import clean_sensor_data
from src.data_inspection import (
    inspect_array_metadata,
    calculate_descriptive_statistics,
    demonstrate_slicing_and_indexing,
    demonstrate_boolean_masking,
    demonstrate_matrix_operations,
    compute_feature_covariance,
    zscore_normalize_features,
)


def run_pipeline(regenerate_raw: bool = False) -> Dict[str, Any]:
    """Execute the complete W1D3 NumPy data loading, cleaning, and inspection workflow.

    Parameters
    ----------
    regenerate_raw : bool, default=False
        If True, regenerates the raw synthetic dataset even if it already exists on disk.
        If False, uses the existing file if present, or creates it if missing.

    Returns
    -------
    Dict[str, Any]
        Summary report containing cleaning metrics, array properties, and validation checks.

    Raises
    ------
    FileNotFoundError
        If raw dataset path does not exist on disk.
    TypeError
        If data inputs or parameters are of invalid type.
    ValueError
        If export verification, schema consistency, or invariant accounting checks fail.
    RuntimeError
        If numerical computation produces non-finite values.
    """
    base_dir = Path(__file__).resolve().parents[1]
    raw_dir = base_dir / "data" / "raw"
    processed_dir = base_dir / "data" / "processed"

    raw_csv_path = raw_dir / "sensor_readings_raw.csv"
    cleaned_csv_path = processed_dir / "sensor_readings_cleaned.csv"
    summary_json_path = processed_dir / "cleaning_summary.json"

    print("=" * 75)
    print("W1D3 — DATA LOADING, CLEANING & INSPECTION PIPELINE")
    print("=" * 75)

    # -----------------------------------------------------------------------
    # Step 1: Dataset Generation & Loading
    # -----------------------------------------------------------------------
    print("\n[STEP 1] Generating and Loading Raw Telemetry Dataset...")
    if regenerate_raw or not raw_csv_path.is_file():
        generate_synthetic_sensor_csv(raw_csv_path, num_records=150, seed=42)
        print(f"Generated synthetic sensor dataset at: {raw_csv_path.name}")
    else:
        print(f"Using existing raw dataset located at: {raw_csv_path.name}")

    raw_data = load_sensor_dataset(raw_csv_path)
    print(
        f"Successfully loaded {raw_data['total_rows']} raw records across "
        f"{len(raw_data['headers'])} columns."
    )
    print("Columns:", ", ".join(raw_data["headers"]))

    # -----------------------------------------------------------------------
    # Step 2: Data Cleaning & Audited Anomaly Filtering
    # -----------------------------------------------------------------------
    print("\n[STEP 2] Executing Data Cleaning & Anomaly Detection...")
    cleaned_data, cleaning_report = clean_sensor_data(raw_data)

    print("\nData Cleaning Audit Report:")
    print(f"  - Initial Raw Records               : {cleaning_report['initial_record_count']:>5}")
    print(f"  - Duplicate Records Removed         : {cleaning_report['duplicate_records_removed']:>5}")
    print(f"  - Blank / Invalid ID Records Removed: {cleaning_report.get('invalid_id_records_removed', 0):>5}")
    print(f"  - Missing Numeric Records Removed   : {cleaning_report['missing_numeric_records_removed']:>5}")
    print(f"  - Syntax Error Records Removed      : {cleaning_report['syntax_error_records_removed']:>5}")
    print(f"  - Out-of-Range Records Removed      : {cleaning_report['out_of_range_records_removed']:>5}")
    print(f"  - Invalid Status Records Removed    : {cleaning_report['invalid_status_records_removed']:>5}")
    print(f"  - Formatted Statuses Normalized     : {cleaning_report['status_casing_whitespace_normalized']:>5}")
    print(f"  - Total Records Excluded            : {cleaning_report['total_records_dropped']:>5}")
    print(
        f"  - Final Retained Valid Records      : {cleaning_report['final_retained_records']:>5} "
        f"({cleaning_report['retention_rate_pct']}%)"
    )
    print(f"  - Clean Feature Matrix Shape        : {cleaning_report['feature_matrix_shape']}")

    # -----------------------------------------------------------------------
    # Step 3: Array Inspection & Descriptive Statistics
    # -----------------------------------------------------------------------
    print("\n[STEP 3] Inspecting Array Metadata & Computing Descriptive Statistics...")
    features = cleaned_data["features"]
    feature_names = ["temperature", "humidity", "pressure"]

    meta = inspect_array_metadata(features, name="Cleaned Sensor Feature Matrix")
    print(
        f"Array Anatomy: Shape={meta['shape']}, Dtype={meta['dtype']}, "
        f"Dimensions={meta['ndim']}, Size={meta['size']}, Memory={meta['total_nbytes']} bytes"
    )

    stats = calculate_descriptive_statistics(features, feature_names)
    print("\nDescriptive Statistics (Feature-Wise):")
    print(f"{'Feature':<14} | {'Mean':>8} | {'Std':>8} | {'Min':>8} | {'Median':>8} | {'Max':>8}")
    print("-" * 65)
    for name in feature_names:
        s = stats[name]
        print(
            f"{name:<14} | {s['mean']:>8.2f} | {s['std']:>8.2f} | "
            f"{s['min']:>8.2f} | {s['median']:>8.2f} | {s['max']:>8.2f}"
        )

    # -----------------------------------------------------------------------
    # Step 4: Slicing, Indexing & Boolean Masking
    # -----------------------------------------------------------------------
    print("\n[STEP 4] Demonstrating Slicing and Boolean Masking...")
    slices = demonstrate_slicing_and_indexing(features)
    print(f"First 3 rows slice (Shape: {slices['first_5_rows'][:3].shape}):\n{slices['first_5_rows'][:3]}")

    mask_results = demonstrate_boolean_masking(features, feature_names)
    print(f"\nBoolean Masking Results:")
    print(f"  - Temperature Mean Threshold : {mask_results['temp_mean']:.2f}°C")
    print(f"  - Readings Above Mean Temp   : {mask_results['above_average_temp_count']} of {len(features)} records")
    print(
        f"  - Multi-Condition Matches    : {mask_results['multi_condition_count']} records "
        f"(Temp > 24.5°C & Humidity < 55%)"
    )

    # -----------------------------------------------------------------------
    # Step 5: Linear Algebra & Matrix Operations
    # -----------------------------------------------------------------------
    print("\n[STEP 5] Performing Matrix Operations & Covariance Analysis...")
    portal_mat_a = np.array([[1, 2], [3, 4]])
    portal_mat_b = np.array([[5, 6], [7, 8]])
    matrix_ops = demonstrate_matrix_operations(portal_mat_a, portal_mat_b)

    print(f"Matrix A (2x2):\n{portal_mat_a}")
    print(f"Matrix B (2x2):\n{portal_mat_b}")
    print(f"Matrix Addition (A + B):\n{matrix_ops['addition']}")
    print(f"Matrix Transpose (A.T):\n{matrix_ops['transpose_a']}")
    print(f"Matrix Product (A @ B):\n{matrix_ops['multiplication']}")

    cov_matrix = compute_feature_covariance(features)
    print("\nTelemetry Feature Covariance Matrix (3x3):")
    print(np.round(cov_matrix, 4))

    # -----------------------------------------------------------------------
    # Step 6: Broadcasted Z-Score Normalization
    # -----------------------------------------------------------------------
    print("\n[STEP 6] Applying Column-Wise Z-Score Normalization via Broadcasting...")
    normalized_features, col_means, col_stds = zscore_normalize_features(features)

    norm_means = np.mean(normalized_features, axis=0)
    norm_stds = np.std(normalized_features, axis=0)

    print("Normalized Feature Means (Expected ~ 0.0):", np.round(norm_means, 4))
    print("Normalized Feature Stds  (Expected ~ 1.0):", np.round(norm_stds, 4))

    # -----------------------------------------------------------------------
    # Step 7: Export Cleaned Data and Explicit Round-Trip Reload Verification
    # -----------------------------------------------------------------------
    print("\n[STEP 7] Exporting Cleaned Data and Summary Reports...")
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Save cleaned CSV with high precision (4 decimal places for floats)
    with open(cleaned_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["record_id", "timestamp", "temperature", "humidity", "pressure", "device_status"])
        for i in range(len(cleaned_data["record_id"])):
            writer.writerow([
                cleaned_data["record_id"][i],
                cleaned_data["timestamp"][i],
                f"{cleaned_data['temperature'][i]:.4f}",
                f"{cleaned_data['humidity'][i]:.4f}",
                f"{cleaned_data['pressure'][i]:.4f}",
                cleaned_data["device_status"][i],
            ])

    print(f"Saved cleaned CSV ({cleaned_csv_path.stat().st_size:,} bytes) -> {cleaned_csv_path.name}")

    # Rigorous, optimization-safe round-trip reload and numerical comparison
    reloaded_data = load_sensor_dataset(cleaned_csv_path)
    reloaded_temps = np.array([float(r["temperature"]) for r in reloaded_data["raw_records"]], dtype=np.float64)
    reloaded_humids = np.array([float(r["humidity"]) for r in reloaded_data["raw_records"]], dtype=np.float64)
    reloaded_press = np.array([float(r["pressure"]) for r in reloaded_data["raw_records"]], dtype=np.float64)
    reloaded_ids = np.array([r["record_id"] for r in reloaded_data["raw_records"]], dtype=str)
    reloaded_timestamps = np.array([r["timestamp"] for r in reloaded_data["raw_records"]], dtype=str)
    reloaded_statuses = np.array([r["device_status"] for r in reloaded_data["raw_records"]], dtype=str)

    # 1. Shape verifications
    if reloaded_temps.shape != cleaned_data["temperature"].shape:
        raise ValueError(
            f"Export verification shape mismatch: reloaded temperature {reloaded_temps.shape} "
            f"vs in-memory {cleaned_data['temperature'].shape}"
        )
    if reloaded_humids.shape != cleaned_data["humidity"].shape:
        raise ValueError(
            f"Export verification shape mismatch: reloaded humidity {reloaded_humids.shape} "
            f"vs in-memory {cleaned_data['humidity'].shape}"
        )
    if reloaded_press.shape != cleaned_data["pressure"].shape:
        raise ValueError(
            f"Export verification shape mismatch: reloaded pressure {reloaded_press.shape} "
            f"vs in-memory {cleaned_data['pressure'].shape}"
        )

    # 2. Strict absolute numerical comparison (rtol=0, atol=1e-4)
    if not np.allclose(reloaded_temps, cleaned_data["temperature"], rtol=0, atol=1e-4):
        raise ValueError("Export verification failed: reloaded temperatures do not match in-memory data within atol=1e-4.")
    if not np.allclose(reloaded_humids, cleaned_data["humidity"], rtol=0, atol=1e-4):
        raise ValueError("Export verification failed: reloaded humidity values do not match in-memory data within atol=1e-4.")
    if not np.allclose(reloaded_press, cleaned_data["pressure"], rtol=0, atol=1e-4):
        raise ValueError("Export verification failed: reloaded pressure values do not match in-memory data within atol=1e-4.")

    # 3. String columns exact equivalence
    if not np.array_equal(reloaded_ids, cleaned_data["record_id"]):
        raise ValueError("Export verification failed: reloaded record_id array does not match in-memory data.")
    if not np.array_equal(reloaded_statuses, cleaned_data["device_status"]):
        raise ValueError("Export verification failed: reloaded device_status array does not match in-memory data.")
    if not np.array_equal(reloaded_timestamps, cleaned_data["timestamp"]):
        raise ValueError("Export verification failed: reloaded timestamp array does not match in-memory data.")

    print("Round-trip export verification passed: reloaded CSV matches in-memory arrays within atol=1e-4 tolerance.")

    # Compile JSON summary with portable relative path
    portable_csv_path = "data/processed/sensor_readings_cleaned.csv"
    summary_data = {
        "dataset_name": "IoT Environmental Sensor Telemetry",
        "cleaning_report": cleaning_report,
        "feature_statistics": stats,
        "normalized_means": [float(m) for m in norm_means],
        "normalized_stds": [float(s) for s in norm_stds],
        "covariance_matrix": cov_matrix.tolist(),
        "exported_csv_path": portable_csv_path,
    }

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print(f"Saved JSON summary report ({summary_json_path.stat().st_size:,} bytes) -> {summary_json_path.name}")

    print("\n" + "=" * 75)
    print("PIPELINE EXECUTED SUCCESSFULLY!")
    print("=" * 75)

    return summary_data


if __name__ == "__main__":
    # Explicitly regenerate deterministic raw fixture for standalone / evidence runs
    run_pipeline(regenerate_raw=True)
