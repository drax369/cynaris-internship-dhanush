"""Automated validation test suite for W1D3: Data Loading, Cleaning & Inspection.

Comprehensive verification of:
1. Dataset loading (normal load, missing columns, duplicate headers, header collisions,
   malformed rows, empty files, blank rows, strict additional-column rejection,
   minimum record count, UTF-8 BOM support, invalid argument types, and permissive schema policy).
2. Data cleaning (missing values, malformed syntax, NaN/Inf, duplicate IDs,
   both duplicate conflict orders, multiple valid duplicates, blank/whitespace IDs,
   invalid status, multiple range limits, empty input handling, record-level audit accounting,
   and UTC timezone validation across all retained timestamps).
3. NumPy operations (array metadata, descriptive statistics, slicing, boolean masking,
   feature-name validation, non-numeric array rejection, matrix addition, exact portal
   matrix multiplication A @ B, transpose, incompatible multiplication inner dimensions,
   covariance calculation, zero-feature covariance rejection, Z-score normalization,
   constant-column safety, independent empty array rejections, non-finite input handling,
   and invalid epsilon rejection).
4. Export validation (CSV existence, schema reloading, strict absolute round-trip tolerance,
   JSON validity, audit count consistency, and path portability).
"""

from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Tuple
import numpy as np

# Ensure parent directory of src is in sys.path for direct execution
package_dir = Path(__file__).resolve().parents[1]
if str(package_dir) not in sys.path:
    sys.path.insert(0, str(package_dir))

from src.data_loader import (
    generate_synthetic_sensor_csv,
    load_sensor_dataset,
    REQUIRED_SENSOR_COLUMNS,
    MIN_SUPPORTED_SYNTHETIC_RECORDS,
)
from src.data_cleaning import (
    clean_sensor_data,
    TEMP_MIN_CELSIUS,
    TEMP_MAX_CELSIUS,
    HUMIDITY_MIN_PCT,
    HUMIDITY_MAX_PCT,
    PRESSURE_MIN_HPA,
    PRESSURE_MAX_HPA,
    VALID_DEVICE_STATUSES,
)
from src.data_inspection import (
    inspect_array_metadata,
    calculate_descriptive_statistics,
    demonstrate_slicing_and_indexing,
    demonstrate_boolean_masking,
    demonstrate_matrix_operations,
    compute_feature_covariance,
    zscore_normalize_features,
)
from src.main import run_pipeline


def run_all_validations() -> None:
    """Execute the comprehensive automated validation suite and output a structured report."""
    base_dir = Path(__file__).resolve().parents[1]
    raw_path = base_dir / "data" / "raw" / "sensor_readings_raw.csv"
    processed_dir = base_dir / "data" / "processed"

    print("=" * 80)
    print("RUNNING W1D3 COMPREHENSIVE AUTOMATED TEST SUITE")
    print("=" * 80)

    test_results: List[Tuple[str, bool, str]] = []

    def record_test(name: str, passed: bool, details: str = "") -> None:
        status = "PASSED" if passed else "FAILED"
        print(f"[{status}] {name}")
        if details:
            print(f"       Details: {details}")
        test_results.append((name, passed, details))

    # Ensure default raw synthetic file exists
    init_fixture_error = None
    try:
        if not raw_path.is_file():
            generate_synthetic_sensor_csv(raw_path, num_records=150, seed=42)
    except Exception as e:
        init_fixture_error = str(e)
        print(f"CRITICAL ERROR generating initial fixture: {e}")

    # =======================================================================
    # SECTION 1: DATASET LOADING TESTS
    # =======================================================================
    print("\n--- Category 1: Dataset Loading & Schema Validation ---")

    # Test 1.1: Normal Dataset Loading
    try:
        if init_fixture_error is not None:
            record_test("Test 1.1: Normal Dataset Loading", False, f"Initial fixture generation failed: {init_fixture_error}")
            raw_data = {"raw_records": [], "total_rows": 0, "headers": []}
        else:
            raw_data = load_sensor_dataset(raw_path)
            if (
                isinstance(raw_data, dict)
                and raw_data.get("total_rows") == 150
                and len(raw_data.get("headers", [])) == len(REQUIRED_SENSOR_COLUMNS)
            ):
                record_test("Test 1.1: Normal Dataset Loading", True, f"Loaded {raw_data['total_rows']} rows with correct schema.")
            else:
                record_test("Test 1.1: Normal Dataset Loading", False, f"Unexpected load result structure: {raw_data}")
    except Exception as e:
        record_test("Test 1.1: Normal Dataset Loading", False, str(e))
        raw_data = {"raw_records": [], "total_rows": 0, "headers": []}

    # Test 1.2: Missing Required Column Rejection
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "missing_col.csv"
            with open(tmp_csv, "w", encoding="utf-8") as f:
                f.write("record_id,timestamp,temperature,humidity,pressure\nREC_1,2026-11-22T08:00:00+00:00,24.5,50.0,1013.2\n")
            try:
                load_sensor_dataset(tmp_csv)
                record_test("Test 1.2: Missing Required Column Rejection", False, "Did not raise ValueError for missing column.")
            except ValueError as ve:
                if "Missing required columns" in str(ve):
                    record_test("Test 1.2: Missing Required Column Rejection", True, "Successfully raised ValueError for missing 'device_status'.")
                else:
                    record_test("Test 1.2: Missing Required Column Rejection", False, f"Unexpected error message: {ve}")
    except Exception as e:
        record_test("Test 1.2: Missing Required Column Rejection", False, str(e))

    # Test 1.3: Duplicate Headers Rejection
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "duplicate_headers.csv"
            with open(tmp_csv, "w", encoding="utf-8") as f:
                f.write("record_id,timestamp,temperature,humidity,pressure,device_status,temperature\n")
            try:
                load_sensor_dataset(tmp_csv)
                record_test("Test 1.3: Duplicate Headers Rejection", False, "Did not raise ValueError on duplicate headers.")
            except ValueError as ve:
                if "Duplicate header detected" in str(ve):
                    record_test("Test 1.3: Duplicate Headers Rejection", True, "Successfully raised ValueError for duplicate header.")
                else:
                    record_test("Test 1.3: Duplicate Headers Rejection", False, f"Unexpected error message: {ve}")
    except Exception as e:
        record_test("Test 1.3: Duplicate Headers Rejection", False, str(e))

    # Test 1.4: Header Collision via Whitespace Trimming
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "collision_headers.csv"
            with open(tmp_csv, "w", encoding="utf-8") as f:
                f.write("record_id,timestamp,temperature,humidity,pressure,device_status, temperature \n")
            try:
                load_sensor_dataset(tmp_csv)
                record_test("Test 1.4: Header Collision via Whitespace Trimming", False, "Did not reject trimmed header collision.")
            except ValueError as ve:
                if "Duplicate header detected" in str(ve):
                    record_test("Test 1.4: Header Collision via Whitespace Trimming", True, "Caught collision between 'temperature' and ' temperature '.")
                else:
                    record_test("Test 1.4: Header Collision via Whitespace Trimming", False, f"Unexpected error message: {ve}")
    except Exception as e:
        record_test("Test 1.4: Header Collision via Whitespace Trimming", False, str(e))

    # Test 1.5: Malformed Row Length Rejection
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "malformed_row.csv"
            with open(tmp_csv, "w", encoding="utf-8") as f:
                f.write("record_id,timestamp,temperature,humidity,pressure,device_status\nREC_1,2026-11-22T08:00:00+00:00,24.5\n")
            try:
                load_sensor_dataset(tmp_csv)
                record_test("Test 1.5: Malformed Row Length Rejection", False, "Did not raise ValueError on short row.")
            except ValueError as ve:
                if "Malformed row at line 2" in str(ve):
                    record_test("Test 1.5: Malformed Row Length Rejection", True, "Successfully caught row length mismatch.")
                else:
                    record_test("Test 1.5: Malformed Row Length Rejection", False, f"Unexpected error message: {ve}")
    except Exception as e:
        record_test("Test 1.5: Malformed Row Length Rejection", False, str(e))

    # Test 1.6: Empty File Handling
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "empty.csv"
            tmp_csv.touch()
            try:
                load_sensor_dataset(tmp_csv)
                record_test("Test 1.6: Empty File Handling", False, "Did not raise ValueError for empty file.")
            except ValueError as ve:
                if "Empty dataset" in str(ve):
                    record_test("Test 1.6: Empty File Handling", True, "Successfully caught empty (0-byte) file.")
                else:
                    record_test("Test 1.6: Empty File Handling", False, f"Unexpected error message: {ve}")
    except Exception as e:
        record_test("Test 1.6: Empty File Handling", False, str(e))

    # Test 1.7: Blank Rows Gracefully Skipped
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "blank_rows.csv"
            with open(tmp_csv, "w", encoding="utf-8") as f:
                f.write(
                    "record_id,timestamp,temperature,humidity,pressure,device_status\n\n"
                    "REC_1,2026-11-22T08:00:00+00:00,24.5,50.0,1013.25,ACTIVE\n"
                    "   \n"
                    "REC_2,2026-11-22T08:02:00+00:00,25.0,52.0,1014.00,ACTIVE\n\n"
                )
            loaded_blank = load_sensor_dataset(tmp_csv)
            if loaded_blank.get("total_rows") == 2:
                record_test("Test 1.7: Blank Rows Gracefully Skipped", True, "Successfully skipped blank rows and loaded 2 valid rows.")
            else:
                record_test("Test 1.7: Blank Rows Gracefully Skipped", False, f"Expected 2 rows, got {loaded_blank.get('total_rows')}")
    except Exception as e:
        record_test("Test 1.7: Blank Rows Gracefully Skipped", False, str(e))

    # Test 1.8: Strict Additional-Column Rejection
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "extra_col.csv"
            with open(tmp_csv, "w", encoding="utf-8") as f:
                f.write("record_id,timestamp,temperature,humidity,pressure,device_status,extra_battery\n")
            try:
                load_sensor_dataset(tmp_csv, allow_extra_columns=False)
                record_test("Test 1.8: Strict Additional-Column Rejection", False, "Did not reject unexpected extra column.")
            except ValueError as ve:
                if "Unexpected additional columns" in str(ve):
                    record_test("Test 1.8: Strict Additional-Column Rejection", True, "Enforced strict schema: rejected 'extra_battery'.")
                else:
                    record_test("Test 1.8: Strict Additional-Column Rejection", False, f"Unexpected error message: {ve}")
    except Exception as e:
        record_test("Test 1.8: Strict Additional-Column Rejection", False, str(e))

    # Test 1.9: Generator Minimum Records Validation
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "under_min.csv"
            try:
                generate_synthetic_sensor_csv(tmp_csv, num_records=100)
                record_test("Test 1.9: Generator Minimum Records Validation", False, "Failed to validate num_records < 126.")
            except ValueError as ve:
                if "at least 126" in str(ve):
                    record_test("Test 1.9: Generator Minimum Records Validation", True, "Enforced minimum record count requirement of 126.")
                else:
                    record_test("Test 1.9: Generator Minimum Records Validation", False, f"Unexpected error message: {ve}")
    except Exception as e:
        record_test("Test 1.9: Generator Minimum Records Validation", False, str(e))

    # Test 1.10: UTF-8 BOM CSV Loading Support
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "bom_dataset.csv"
            # Write with explicit utf-8-sig (adds UTF-8 BOM \ufeff)
            with open(tmp_csv, "w", encoding="utf-8-sig") as f:
                f.write("record_id,timestamp,temperature,humidity,pressure,device_status\n"
                        "REC_1,2026-11-22T08:00:00+00:00,24.50,50.00,1013.25,ACTIVE\n")
            loaded_bom = load_sensor_dataset(tmp_csv)
            # First header must be 'record_id' without \ufeff prefix
            if loaded_bom["headers"][0] == "record_id" and loaded_bom["total_rows"] == 1:
                record_test("Test 1.10: UTF-8 BOM CSV Loading Support", True, "Transparently loaded CSV with UTF-8 BOM without header corruption.")
            else:
                record_test("Test 1.10: UTF-8 BOM CSV Loading Support", False, f"Header corrupted by BOM: {loaded_bom['headers']}")
    except Exception as e:
        record_test("Test 1.10: UTF-8 BOM CSV Loading Support", False, str(e))

    # Test 1.11: Generator Invalid Argument Types Rejection
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "type_check.csv"
            type_errors_caught = 0
            # Test boolean rejection
            try:
                generate_synthetic_sensor_csv(tmp_csv, num_records=True)  # type: ignore
            except TypeError:
                type_errors_caught += 1
            # Test string rejection
            try:
                generate_synthetic_sensor_csv(tmp_csv, num_records="150")  # type: ignore
            except TypeError:
                type_errors_caught += 1
            # Test float rejection
            try:
                generate_synthetic_sensor_csv(tmp_csv, num_records=150.5)  # type: ignore
            except TypeError:
                type_errors_caught += 1

            if type_errors_caught == 3:
                record_test("Test 1.11: Generator Invalid Argument Types Rejection", True, "Successfully rejected boolean, string, and float arguments.")
            else:
                record_test("Test 1.11: Generator Invalid Argument Types Rejection", False, f"Caught only {type_errors_caught}/3 invalid argument types.")
    except Exception as e:
        record_test("Test 1.11: Generator Invalid Argument Types Rejection", False, str(e))

    # Test 1.12: Permissive Schema Extra-Column Policy
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "permissive_extra.csv"
            with open(tmp_csv, "w", encoding="utf-8") as f:
                f.write("record_id,timestamp,temperature,humidity,pressure,device_status,vibration_m_s2\n"
                        "REC_1,2026-11-22T08:00:00+00:00,24.50,50.00,1013.25,ACTIVE,0.015\n")
            loaded_permissive = load_sensor_dataset(tmp_csv, allow_extra_columns=True)
            if loaded_permissive["total_rows"] == 1 and "vibration_m_s2" in loaded_permissive["headers"]:
                record_test("Test 1.12: Permissive Schema Extra-Column Policy", True, "Successfully accepted extra column when allow_extra_columns=True.")
            else:
                record_test("Test 1.12: Permissive Schema Extra-Column Policy", False, f"Unexpected permissive load: {loaded_permissive}")
    except Exception as e:
        record_test("Test 1.12: Permissive Schema Extra-Column Policy", False, str(e))

    # =======================================================================
    # SECTION 2: DATA CLEANING & AUDIT TESTS
    # =======================================================================
    print("\n--- Category 2: Data Cleaning & Record-Level Audit Accounting ---")

    clean_error = None
    try:
        cleaned_data, cleaning_report = clean_sensor_data(raw_data)
    except Exception as e:
        clean_error = str(e)
        cleaned_data = {}
        cleaning_report = {}
        print(f"CRITICAL ERROR in clean_sensor_data: {e}")

    # Test 2.1: Missing Numeric Values Detection
    try:
        if clean_error is not None:
            record_test("Test 2.1: Missing Numeric Values Detection", False, f"clean_sensor_data failed: {clean_error}")
        elif not cleaning_report:
            record_test("Test 2.1: Missing Numeric Values Detection", False, "cleaning_report is unavailable.")
        else:
            missing_count = cleaning_report.get("missing_numeric_records_removed", -1)
            if missing_count == 4:
                record_test("Test 2.1: Missing Numeric Values Detection", True, f"Detected and excluded {missing_count} missing records.")
            else:
                record_test("Test 2.1: Missing Numeric Values Detection", False, f"Expected 4 missing records, found {missing_count}")
    except Exception as e:
        record_test("Test 2.1: Missing Numeric Values Detection", False, str(e))

    # Test 2.2: Malformed Syntax Values Detection
    try:
        syntax_count = cleaning_report.get("syntax_error_records_removed", -1)
        if syntax_count == 3:
            record_test("Test 2.2: Malformed Syntax Values Detection", True, f"Detected and excluded {syntax_count} syntax error records.")
        else:
            record_test("Test 2.2: Malformed Syntax Values Detection", False, f"Expected 3 syntax error records, found {syntax_count}")
    except Exception as e:
        record_test("Test 2.2: Malformed Syntax Values Detection", False, str(e))

    # Test 2.3: NaN and Infinite Float Rejection
    try:
        sample_nan_raw = {
            "raw_records": [
                {"record_id": "R1", "timestamp": "2026-11-22T08:00:00+00:00", "temperature": "NaN", "humidity": "50.0", "pressure": "1013.0", "device_status": "ACTIVE"},
                {"record_id": "R2", "timestamp": "2026-11-22T08:02:00+00:00", "temperature": "inf", "humidity": "50.0", "pressure": "1013.0", "device_status": "ACTIVE"},
                {"record_id": "R3", "timestamp": "2026-11-22T08:04:00+00:00", "temperature": "-inf", "humidity": "50.0", "pressure": "1013.0", "device_status": "ACTIVE"},
            ],
            "total_rows": 3,
        }
        _, nan_report = clean_sensor_data(sample_nan_raw)
        if nan_report.get("missing_numeric_records_removed") == 3 and nan_report.get("final_retained_records") == 0:
            record_test("Test 2.3: NaN and Infinite Float Rejection", True, "Successfully excluded NaN, inf, and -inf float strings.")
        else:
            record_test("Test 2.3: NaN and Infinite Float Rejection", False, f"Unexpected report: {nan_report}")
    except Exception as e:
        record_test("Test 2.3: NaN and Infinite Float Rejection", False, str(e))

    # Test 2.4: Duplicate Detection on Standard Dataset
    try:
        dupe_count = cleaning_report.get("duplicate_records_removed", -1)
        if dupe_count == 2:
            record_test("Test 2.4: Duplicate Detection on Standard Dataset", True, f"Detected and removed {dupe_count} duplicate records.")
        else:
            record_test("Test 2.4: Duplicate Detection on Standard Dataset", False, f"Expected 2 duplicate records, found {dupe_count}")
    except Exception as e:
        record_test("Test 2.4: Duplicate Detection on Standard Dataset", False, str(e))

    # Test 2.5: Duplicate ID Resolution (Invalid First, Valid Second)
    try:
        test_dupe_conflict_1 = {
            "raw_records": [
                # Order: Invalid first, valid second
                {"record_id": "REC_CONF_1", "timestamp": "2026-11-22T08:00:00+00:00", "temperature": "", "humidity": "50.0", "pressure": "1013.0", "device_status": "ACTIVE"},
                {"record_id": "REC_CONF_1", "timestamp": "2026-11-22T08:02:00+00:00", "temperature": "25.0", "humidity": "50.0", "pressure": "1013.0", "device_status": "ACTIVE"},
            ],
            "total_rows": 2,
        }
        res_cleaned_1, res_report_1 = clean_sensor_data(test_dupe_conflict_1)
        if (
            res_report_1.get("final_retained_records") == 1
            and res_cleaned_1["record_id"][0] == "REC_CONF_1"
            and res_cleaned_1["temperature"][0] == 25.0
            and res_report_1.get("missing_numeric_records_removed") == 1
        ):
            record_test("Test 2.5: Duplicate ID Resolution (Invalid First, Valid Second)", True, "Retained valid duplicate over earlier corrupted record.")
        else:
            record_test("Test 2.5: Duplicate ID Resolution (Invalid First, Valid Second)", False, f"Unexpected resolution: {res_report_1}")
    except Exception as e:
        record_test("Test 2.5: Duplicate ID Resolution (Invalid First, Valid Second)", False, str(e))

    # Test 2.6: Duplicate ID Resolution (Valid First, Invalid Second)
    try:
        test_dupe_conflict_2 = {
            "raw_records": [
                # Order: Valid first, invalid second
                {"record_id": "REC_CONF_2", "timestamp": "2026-11-22T08:00:00+00:00", "temperature": "25.0", "humidity": "50.0", "pressure": "1013.0", "device_status": "ACTIVE"},
                {"record_id": "REC_CONF_2", "timestamp": "2026-11-22T08:02:00+00:00", "temperature": "", "humidity": "50.0", "pressure": "1013.0", "device_status": "ACTIVE"},
            ],
            "total_rows": 2,
        }
        res_cleaned_2, res_report_2 = clean_sensor_data(test_dupe_conflict_2)
        if (
            res_report_2.get("final_retained_records") == 1
            and res_cleaned_2["record_id"][0] == "REC_CONF_2"
            and res_cleaned_2["temperature"][0] == 25.0
            and res_report_2.get("duplicate_records_removed") == 1
        ):
            record_test("Test 2.6: Duplicate ID Resolution (Valid First, Invalid Second)", True, "Retained earlier valid record and dropped later corrupted duplicate.")
        else:
            record_test("Test 2.6: Duplicate ID Resolution (Valid First, Invalid Second)", False, f"Unexpected resolution: {res_report_2}")
    except Exception as e:
        record_test("Test 2.6: Duplicate ID Resolution (Valid First, Invalid Second)", False, str(e))

    # Test 2.7: Duplicate ID Resolution (Two Valid Records Sharing Same ID)
    try:
        test_dupe_two_valid = {
            "raw_records": [
                {"record_id": "REC_TWIN", "timestamp": "2026-11-22T08:00:00+00:00", "temperature": "24.0", "humidity": "50.0", "pressure": "1013.0", "device_status": "ACTIVE"},
                {"record_id": "REC_TWIN", "timestamp": "2026-11-22T08:02:00+00:00", "temperature": "26.0", "humidity": "52.0", "pressure": "1014.0", "device_status": "ACTIVE"},
            ],
            "total_rows": 2,
        }
        res_cleaned_twins, res_report_twins = clean_sensor_data(test_dupe_two_valid)
        if (
            res_report_twins.get("final_retained_records") == 1
            and res_cleaned_twins["record_id"][0] == "REC_TWIN"
            and res_cleaned_twins["temperature"][0] == 24.0
            and res_report_twins.get("duplicate_records_removed") == 1
        ):
            record_test("Test 2.7: Duplicate ID Resolution (Two Valid Records Sharing ID)", True, "Retained first valid record and dropped subsequent valid occurrence as duplicate.")
        else:
            record_test("Test 2.7: Duplicate ID Resolution (Two Valid Records Sharing ID)", False, f"Unexpected report: {res_report_twins}")
    except Exception as e:
        record_test("Test 2.7: Duplicate ID Resolution (Two Valid Records Sharing ID)", False, str(e))

    # Test 2.8: Blank and Whitespace-Only Record ID Rejection
    try:
        test_blank_ids = {
            "raw_records": [
                {"record_id": "", "timestamp": "2026-11-22T08:00:00+00:00", "temperature": "25.0", "humidity": "50.0", "pressure": "1013.0", "device_status": "ACTIVE"},
                {"record_id": "   ", "timestamp": "2026-11-22T08:02:00+00:00", "temperature": "25.0", "humidity": "50.0", "pressure": "1013.0", "device_status": "ACTIVE"},
            ],
            "total_rows": 2,
        }
        _, res_report_blank = clean_sensor_data(test_blank_ids)
        if res_report_blank.get("invalid_id_records_removed") == 2 and res_report_blank.get("final_retained_records") == 0:
            record_test("Test 2.8: Blank and Whitespace-Only Record ID Rejection", True, "Successfully classified and excluded 2 blank/whitespace-only record IDs.")
        else:
            record_test("Test 2.8: Blank and Whitespace-Only Record ID Rejection", False, f"Unexpected report: {res_report_blank}")
    except Exception as e:
        record_test("Test 2.8: Blank and Whitespace-Only Record ID Rejection", False, str(e))

    # Test 2.9: Invalid Device Status Rejection
    try:
        status_count = cleaning_report.get("invalid_status_records_removed", -1)
        all_statuses_valid = all(st in VALID_DEVICE_STATUSES for st in cleaned_data.get("device_status", []))
        if status_count == 1 and all_statuses_valid:
            record_test("Test 2.9: Invalid Device Status Rejection", True, f"Rejected {status_count} unrecognized status code.")
        else:
            record_test("Test 2.9: Invalid Device Status Rejection", False, f"Failed status validation: count={status_count}, all_valid={all_statuses_valid}")
    except Exception as e:
        record_test("Test 2.9: Invalid Device Status Rejection", False, str(e))

    # Test 2.10: Multiple Out-of-Range Fields Single Count
    try:
        test_multi_oor = {
            "raw_records": [
                # Violates both temperature and humidity
                {"record_id": "R_OOR", "timestamp": "2026-11-22T08:00:00+00:00", "temperature": "250.0", "humidity": "-30.0", "pressure": "1013.0", "device_status": "ACTIVE"}
            ],
            "total_rows": 1,
        }
        _, oor_report = clean_sensor_data(test_multi_oor)
        if oor_report.get("out_of_range_records_removed") == 1 and oor_report.get("total_records_dropped") == 1:
            record_test("Test 2.10: Multiple Out-of-Range Fields Single Count", True, "Counted multi-limit violation exactly once.")
        else:
            record_test("Test 2.10: Multiple Out-of-Range Fields Single Count", False, f"Unexpected multi-limit count: {oor_report}")
    except Exception as e:
        record_test("Test 2.10: Multiple Out-of-Range Fields Single Count", False, str(e))

    # Test 2.11: Empty Input Safe Handling
    try:
        empty_raw = {"raw_records": [], "total_rows": 0}
        empty_clean, empty_rep = clean_sensor_data(empty_raw)
        if (
            empty_rep.get("initial_record_count") == 0
            and empty_rep.get("final_retained_records") == 0
            and empty_rep.get("total_records_dropped") == 0
            and empty_rep.get("retention_rate_pct") == 0.0
            and empty_clean["features"].shape == (0, 3)
        ):
            record_test("Test 2.11: Empty Input Safe Handling", True, "Handled 0 records without division-by-zero or crash.")
        else:
            record_test("Test 2.11: Empty Input Safe Handling", False, f"Unexpected empty result: {empty_rep}")
    except Exception as e:
        record_test("Test 2.11: Empty Input Safe Handling", False, str(e))

    # Test 2.12: Record-Level Audit Accounting Invariant
    try:
        init_c = cleaning_report.get("initial_record_count", 0)
        drop_c = cleaning_report.get("total_records_dropped", 0)
        ret_c = cleaning_report.get("final_retained_records", 0)
        dupe_c = cleaning_report.get("duplicate_records_removed", 0)
        inv_id_c = cleaning_report.get("invalid_id_records_removed", 0)
        miss_c = cleaning_report.get("missing_numeric_records_removed", 0)
        synt_c = cleaning_report.get("syntax_error_records_removed", 0)
        oor_c = cleaning_report.get("out_of_range_records_removed", 0)
        stat_c = cleaning_report.get("invalid_status_records_removed", 0)

        invariant_holds = (init_c == drop_c + ret_c)
        category_sum_matches = (drop_c == dupe_c + inv_id_c + miss_c + synt_c + oor_c + stat_c)
        array_length_matches = (ret_c == len(cleaned_data.get("temperature", [])))

        if invariant_holds and category_sum_matches and array_length_matches:
            record_test("Test 2.12: Record-Level Audit Accounting Invariant", True, f"Strict invariant verified: {init_c} = {drop_c} dropped + {ret_c} retained.")
        else:
            record_test(
                "Test 2.12: Record-Level Audit Accounting Invariant",
                False,
                f"Invariant violation: init={init_c}, drop={drop_c}, ret={ret_c}, sum_cat={category_sum_matches}",
            )
    except Exception as e:
        record_test("Test 2.12: Record-Level Audit Accounting Invariant", False, str(e))

    # Test 2.13: All Retained Timestamps UTC Timezone Validation
    try:
        all_timestamps_utc = True
        timestamps = cleaned_data.get("timestamp", [])
        if len(timestamps) == 0:
            all_timestamps_utc = False

        for ts in timestamps:
            try:
                dt = datetime.fromisoformat(str(ts))
                if dt.tzinfo is None or dt.utcoffset() != timedelta(0):
                    all_timestamps_utc = False
                    break
            except Exception:
                all_timestamps_utc = False
                break

        if all_timestamps_utc:
            record_test("Test 2.13: All Retained Timestamps UTC Timezone Validation", True, f"Verified all {len(timestamps)} retained timestamps are valid ISO-8601 with UTC offset (+00:00).")
        else:
            record_test("Test 2.13: All Retained Timestamps UTC Timezone Validation", False, "Found non-UTC or invalid timestamps among retained records.")
    except Exception as e:
        record_test("Test 2.13: All Retained Timestamps UTC Timezone Validation", False, str(e))

    # =======================================================================
    # SECTION 3: NUMPY OPERATIONS & STATISTICAL TESTS
    # =======================================================================
    print("\n--- Category 3: NumPy Array Operations & Linear Algebra ---")

    features = cleaned_data.get("features", np.empty((0, 3)))
    feature_names = ["temperature", "humidity", "pressure"]

    # Test 3.1: Array Metadata Inspection
    try:
        meta = inspect_array_metadata(features, name="Clean Features")
        if (
            meta.get("shape") == (134, 3)
            and meta.get("ndim") == 2
            and meta.get("size") == 402
            and meta.get("dtype") == "float64"
            and meta.get("total_nbytes") == 402 * 8
        ):
            record_test("Test 3.1: Array Metadata Inspection", True, f"Verified anatomy: shape={meta['shape']}, size={meta['size']}, dtype={meta['dtype']}.")
        else:
            record_test("Test 3.1: Array Metadata Inspection", False, f"Unexpected metadata: {meta}")
    except Exception as e:
        record_test("Test 3.1: Array Metadata Inspection", False, str(e))

    # Test 3.2: Descriptive Statistics Calculation
    try:
        stats = calculate_descriptive_statistics(features, feature_names)
        temp_s = stats["temperature"]
        mean_matches = abs(temp_s["mean"] - float(np.mean(cleaned_data["temperature"]))) < 1e-6
        std_matches = abs(temp_s["std"] - float(np.std(cleaned_data["temperature"]))) < 1e-6
        bounds_valid = (temp_s["min"] <= temp_s["median"] <= temp_s["max"])

        if mean_matches and std_matches and bounds_valid:
            record_test("Test 3.2: Descriptive Statistics Calculation", True, f"Verified stats for temperature: mean={temp_s['mean']:.2f}, std={temp_s['std']:.2f}.")
        else:
            record_test("Test 3.2: Descriptive Statistics Calculation", False, f"Descriptive stats discrepancy: {temp_s}")
    except Exception as e:
        record_test("Test 3.2: Descriptive Statistics Calculation", False, str(e))

    # Test 3.3: Slicing and Indexing
    try:
        slices = demonstrate_slicing_and_indexing(features)
        if (
            slices["first_5_rows"].shape == (5, 3)
            and slices["temperature_channel"].shape == (134,)
            and slices["submatrix_sample"].shape == (5, 2)
            and slices["strided_sample_every_10"].shape[0] == 14
        ):
            record_test("Test 3.3: Slicing and Indexing", True, "Verified row/col slices and strided sampling.")
        else:
            record_test("Test 3.3: Slicing and Indexing", False, "Sliced matrix dimensions mismatch.")
    except Exception as e:
        record_test("Test 3.3: Slicing and Indexing", False, str(e))

    # Test 3.4: Boolean Masking
    try:
        mask_res = demonstrate_boolean_masking(features, feature_names)
        t_arr = cleaned_data["temperature"]
        expected_above_avg = int(np.sum(t_arr > np.mean(t_arr)))
        if (
            mask_res["above_average_temp_count"] == expected_above_avg
            and len(mask_res["above_average_temps"]) == expected_above_avg
            and np.all(mask_res["above_average_temps"] > mask_res["temp_mean"])
        ):
            record_test("Test 3.4: Boolean Masking", True, f"Mask extracted {expected_above_avg} values strictly above mean threshold.")
        else:
            record_test("Test 3.4: Boolean Masking", False, f"Masking output discrepancy: {mask_res}")
    except Exception as e:
        record_test("Test 3.4: Boolean Masking", False, str(e))

    # Test 3.5: Missing Required Feature Names in Masking
    try:
        try:
            demonstrate_boolean_masking(features, ["feat_a", "feat_b", "feat_c"])
            record_test("Test 3.5: Missing Required Feature Names in Masking", False, "Failed to reject missing 'temperature'/'humidity'.")
        except ValueError as ve:
            if "Required feature names" in str(ve):
                record_test("Test 3.5: Missing Required Feature Names in Masking", True, "Successfully raised ValueError for missing required feature names.")
            else:
                record_test("Test 3.5: Missing Required Feature Names in Masking", False, f"Unexpected error: {ve}")
    except Exception as e:
        record_test("Test 3.5: Missing Required Feature Names in Masking", False, str(e))

    # Test 3.6: Feature-Name Count Mismatch in Masking
    try:
        try:
            demonstrate_boolean_masking(features, ["temperature", "humidity"])  # 2 names for 3 columns
            record_test("Test 3.6: Feature-Name Count Mismatch in Masking", False, "Failed to reject column count mismatch.")
        except ValueError as ve:
            if "does not match column count" in str(ve):
                record_test("Test 3.6: Feature-Name Count Mismatch in Masking", True, "Successfully raised ValueError when feature_names length != column count.")
            else:
                record_test("Test 3.6: Feature-Name Count Mismatch in Masking", False, f"Unexpected error: {ve}")
    except Exception as e:
        record_test("Test 3.6: Feature-Name Count Mismatch in Masking", False, str(e))

    # Test 3.7: Duplicate Feature Names in Masking
    try:
        try:
            demonstrate_boolean_masking(features, ["temperature", "temperature", "humidity"])
            record_test("Test 3.7: Duplicate Feature Names in Masking", False, "Failed to reject duplicate feature names.")
        except ValueError as ve:
            if "duplicate elements" in str(ve):
                record_test("Test 3.7: Duplicate Feature Names in Masking", True, "Successfully raised ValueError on duplicate feature names.")
            else:
                record_test("Test 3.7: Duplicate Feature Names in Masking", False, f"Unexpected error: {ve}")
    except Exception as e:
        record_test("Test 3.7: Duplicate Feature Names in Masking", False, str(e))

    # Test 3.8: Non-Numeric Array Input Rejection
    try:
        str_array = np.array([["a", "b", "c"], ["d", "e", "f"]])
        complex_array = np.array([[1.0 + 2.0j, 3.0], [4.0, 5.0]])
        string_caught = False
        complex_caught = False

        try:
            calculate_descriptive_statistics(str_array)
        except TypeError as te:
            if "must be real numeric" in str(te) or "must be numeric" in str(te):
                string_caught = True

        try:
            calculate_descriptive_statistics(complex_array)
        except TypeError as te:
            if "must be real numeric" in str(te) or "must be numeric" in str(te):
                complex_caught = True

        if string_caught and complex_caught:
            record_test("Test 3.8: Non-Numeric Array Input Rejection", True, "Successfully raised TypeError on non-numeric (string) and complex arrays.")
        else:
            record_test(
                "Test 3.8: Non-Numeric Array Input Rejection",
                False,
                f"Failed rejection check: string_caught={string_caught}, complex_caught={complex_caught}",
            )
    except Exception as e:
        record_test("Test 3.8: Non-Numeric Array Input Rejection", False, str(e))

    # Test 3.9: Matrix Addition
    try:
        mat_a = np.array([[1, 2], [3, 4]])
        mat_b = np.array([[5, 6], [7, 8]])
        ops = demonstrate_matrix_operations(mat_a, mat_b)
        expected_sum = np.array([[6, 8], [10, 12]])
        if np.array_equal(ops["addition"], expected_sum):
            record_test("Test 3.9: Matrix Addition", True, "Matrix addition verified: A + B == [[6, 8], [10, 12]].")
        else:
            record_test("Test 3.9: Matrix Addition", False, f"Addition result mismatch: {ops['addition']}")
    except Exception as e:
        record_test("Test 3.9: Matrix Addition", False, str(e))

    # Test 3.10: Exact Portal Matrix Multiplication (A @ B)
    try:
        mat_a = np.array([[1, 2], [3, 4]])
        mat_b = np.array([[5, 6], [7, 8]])
        ops = demonstrate_matrix_operations(mat_a, mat_b)
        expected_prod = np.array([[19, 22], [43, 50]])
        if np.array_equal(ops["multiplication"], expected_prod):
            record_test("Test 3.10: Exact Portal Matrix Multiplication (A @ B)", True, "Matrix product verified: A @ B == [[19, 22], [43, 50]].")
        else:
            record_test("Test 3.10: Exact Portal Matrix Multiplication (A @ B)", False, f"Product mismatch: {ops['multiplication']}")
    except Exception as e:
        record_test("Test 3.10: Exact Portal Matrix Multiplication (A @ B)", False, str(e))

    # Test 3.11: Matrix Transpose
    try:
        mat_a = np.array([[1, 2], [3, 4]])
        ops = demonstrate_matrix_operations(mat_a, mat_a)
        expected_transpose = np.array([[1, 3], [2, 4]])
        if np.array_equal(ops["transpose_a"], expected_transpose):
            record_test("Test 3.11: Matrix Transpose", True, "Matrix transposition verified: A.T == [[1, 3], [2, 4]].")
        else:
            record_test("Test 3.11: Matrix Transpose", False, f"Transpose mismatch: {ops['transpose_a']}")
    except Exception as e:
        record_test("Test 3.11: Matrix Transpose", False, str(e))

    # Test 3.12: Incompatible Matrix Multiplication Inner Dimension Rejection
    # Addition succeeds (both are 2x3), but multiplication fails (inner dimensions 3 != 2)
    try:
        mat_2x3_a = np.ones((2, 3), dtype=np.float64)
        mat_2x3_b = np.ones((2, 3), dtype=np.float64)
        try:
            demonstrate_matrix_operations(mat_2x3_a, mat_2x3_b)
            record_test("Test 3.12: Incompatible Multiplication Inner Dimensions", False, "Failed to reject inner dimension mismatch.")
        except ValueError as ve:
            if "Incompatible shapes for matrix multiplication" in str(ve) and "3 != 2" in str(ve):
                record_test("Test 3.12: Incompatible Multiplication Inner Dimensions", True, "Addition succeeded while multiplication inner dimension mismatch (3 != 2) was isolated and rejected.")
            else:
                record_test("Test 3.12: Incompatible Multiplication Inner Dimensions", False, f"Unexpected error: {ve}")
    except Exception as e:
        record_test("Test 3.12: Incompatible Multiplication Inner Dimensions", False, str(e))

    # Test 3.13: Covariance Calculation Matching np.cov
    try:
        cov = compute_feature_covariance(features)
        expected_cov = np.cov(features, rowvar=False)
        if cov.shape == (3, 3) and np.allclose(cov, expected_cov, atol=1e-6):
            record_test("Test 3.13: Covariance Calculation Matching np.cov", True, "Verified (X-μ)^T @ (X-μ)/(N-1) matches np.cov within 1e-6.")
        else:
            record_test("Test 3.13: Covariance Calculation Matching np.cov", False, f"Covariance mismatch: {cov}")
    except Exception as e:
        record_test("Test 3.13: Covariance Calculation Matching np.cov", False, str(e))

    # Test 3.14: Covariance Zero-Feature Matrix Rejection
    try:
        empty_feature_matrix = np.empty((10, 0), dtype=np.float64)
        try:
            compute_feature_covariance(empty_feature_matrix)
            record_test("Test 3.14: Covariance Zero-Feature Matrix Rejection", False, "Failed to reject zero-column array.")
        except ValueError as ve:
            if "at least 1 feature" in str(ve):
                record_test("Test 3.14: Covariance Zero-Feature Matrix Rejection", True, "Successfully raised ValueError on zero-feature (0 column) matrix.")
            else:
                record_test("Test 3.14: Covariance Zero-Feature Matrix Rejection", False, f"Unexpected error: {ve}")
    except Exception as e:
        record_test("Test 3.14: Covariance Zero-Feature Matrix Rejection", False, str(e))

    # Test 3.15: Z-Score Normalization
    try:
        norm_feat, means, stds = zscore_normalize_features(features)
        calc_means = np.mean(norm_feat, axis=0)
        calc_stds = np.std(norm_feat, axis=0)
        if np.allclose(calc_means, np.zeros(3), atol=1e-5) and np.allclose(calc_stds, np.ones(3), atol=1e-5):
            record_test("Test 3.15: Z-Score Normalization", True, "Standardized telemetry: mean ≈ 0.0, std ≈ 1.0.")
        else:
            record_test("Test 3.15: Z-Score Normalization", False, f"Normalized stats mismatch: mean={calc_means}, std={calc_stds}")
    except Exception as e:
        record_test("Test 3.15: Z-Score Normalization", False, str(e))

    # Test 3.16: Constant Column Safe Normalization
    try:
        const_mat = np.array([
            [10.0, 50.0],
            [10.0, 60.0],
            [10.0, 70.0],
            [10.0, 80.0],
        ])
        norm_c, _, _ = zscore_normalize_features(const_mat)
        if not np.isnan(norm_c).any() and not np.isinf(norm_c).any() and np.array_equal(norm_c[:, 0], np.zeros(4)):
            record_test("Test 3.16: Constant Column Safe Normalization", True, "Zero-variance column normalized safely to 0.0 without NaN/Inf.")
        else:
            record_test("Test 3.16: Constant Column Safe Normalization", False, f"Constant column normalization failed: {norm_c}")
    except Exception as e:
        record_test("Test 3.16: Constant Column Safe Normalization", False, str(e))

    # Test 3.17: Empty Array Statistics Rejection
    try:
        empty_mat = np.empty((0, 3), dtype=np.float64)
        try:
            calculate_descriptive_statistics(empty_mat)
            record_test("Test 3.17: Empty Array Statistics Rejection", False, "Failed to reject empty array in descriptive statistics.")
        except ValueError as ve:
            if "empty array" in str(ve):
                record_test("Test 3.17: Empty Array Statistics Rejection", True, "Successfully raised ValueError on empty array in statistics.")
            else:
                record_test("Test 3.17: Empty Array Statistics Rejection", False, f"Unexpected error: {ve}")
    except Exception as e:
        record_test("Test 3.17: Empty Array Statistics Rejection", False, str(e))

    # Test 3.18: Empty Array Normalization Rejection
    try:
        empty_mat = np.empty((0, 3), dtype=np.float64)
        try:
            zscore_normalize_features(empty_mat)
            record_test("Test 3.18: Empty Array Normalization Rejection", False, "Failed to reject empty array in normalization.")
        except ValueError as ve:
            if "empty" in str(ve):
                record_test("Test 3.18: Empty Array Normalization Rejection", True, "Successfully raised ValueError on empty array in normalization.")
            else:
                record_test("Test 3.18: Empty Array Normalization Rejection", False, f"Unexpected error: {ve}")
    except Exception as e:
        record_test("Test 3.18: Empty Array Normalization Rejection", False, str(e))

    # Test 3.19: Non-Finite Input Rejection Covering NaN, +Inf, -Inf
    try:
        non_finite_caught = 0
        for val in [np.nan, np.inf, -np.inf]:
            test_mat = np.array([[1.0, 2.0], [val, 4.0]])
            try:
                zscore_normalize_features(test_mat)
            except ValueError:
                non_finite_caught += 1

        if non_finite_caught == 3:
            record_test("Test 3.19: Non-Finite Input Rejection (NaN, +Inf, -Inf)", True, "Successfully rejected arrays containing NaN, +inf, and -inf.")
        else:
            record_test("Test 3.19: Non-Finite Input Rejection (NaN, +Inf, -Inf)", False, f"Caught only {non_finite_caught}/3 non-finite conditions.")
    except Exception as e:
        record_test("Test 3.19: Non-Finite Input Rejection (NaN, +Inf, -Inf)", False, str(e))

    # Test 3.20: Invalid Normalization Epsilon Rejection
    try:
        test_mat = np.array([[1.0, 2.0], [3.0, 4.0]])
        invalid_eps_caught = 0
        for bad_eps in [-1.0, 0.0, True, np.nan, "1e-8"]:
            try:
                zscore_normalize_features(test_mat, eps=bad_eps)  # type: ignore
            except ValueError:
                invalid_eps_caught += 1

        if invalid_eps_caught == 5:
            record_test("Test 3.20: Invalid Normalization Epsilon Rejection", True, "Successfully rejected negative, zero, boolean, NaN, and string epsilons.")
        else:
            record_test("Test 3.20: Invalid Normalization Epsilon Rejection", False, f"Caught only {invalid_eps_caught}/5 invalid epsilon conditions.")
    except Exception as e:
        record_test("Test 3.20: Invalid Normalization Epsilon Rejection", False, str(e))

    # =======================================================================
    # SECTION 4: EXPORT & ARTIFACT VALIDATION TESTS
    # =======================================================================
    print("\n--- Category 4: Export Artifacts & Round-Trip Validation ---")

    # Run pipeline to generate output files
    pipeline_error = None
    try:
        run_pipeline(regenerate_raw=False)
    except Exception as e:
        pipeline_error = str(e)
        print(f"CRITICAL ERROR running pipeline: {e}")

    cleaned_csv = processed_dir / "sensor_readings_cleaned.csv"
    summary_json = processed_dir / "cleaning_summary.json"

    # Test 4.1: Cleaned CSV File Existence
    try:
        if pipeline_error is not None:
            record_test("Test 4.1: Cleaned CSV File Existence", False, f"Pipeline execution failed: {pipeline_error}")
        elif cleaned_csv.is_file() and cleaned_csv.stat().st_size > 0:
            record_test("Test 4.1: Cleaned CSV File Existence", True, f"CSV exists ({cleaned_csv.stat().st_size:,} bytes).")
        else:
            record_test("Test 4.1: Cleaned CSV File Existence", False, f"CSV missing or empty: {cleaned_csv}")
    except Exception as e:
        record_test("Test 4.1: Cleaned CSV File Existence", False, str(e))

    # Test 4.2: Cleaned CSV Schema Reloading
    try:
        if pipeline_error is not None:
            record_test("Test 4.2: Cleaned CSV Schema Reloading", False, f"Pipeline execution failed: {pipeline_error}")
        else:
            reloaded = load_sensor_dataset(cleaned_csv)
            if reloaded.get("total_rows") == 134 and reloaded.get("headers") == REQUIRED_SENSOR_COLUMNS:
                record_test("Test 4.2: Cleaned CSV Schema Reloading", True, f"Successfully reloaded {reloaded['total_rows']} rows with correct schema.")
            else:
                record_test("Test 4.2: Cleaned CSV Schema Reloading", False, f"Unexpected reloaded schema: {reloaded}")
    except Exception as e:
        record_test("Test 4.2: Cleaned CSV Schema Reloading", False, str(e))

    # Test 4.3: Strict Absolute Round-Trip Equivalence (rtol=0, atol=1e-4)
    try:
        if pipeline_error is not None:
            record_test("Test 4.3: Strict Absolute Round-Trip Equivalence", False, f"Pipeline execution failed: {pipeline_error}")
        else:
            reloaded = load_sensor_dataset(cleaned_csv)
            reloaded_temps = np.array([float(r["temperature"]) for r in reloaded["raw_records"]], dtype=np.float64)
            reloaded_humids = np.array([float(r["humidity"]) for r in reloaded["raw_records"]], dtype=np.float64)
            reloaded_press = np.array([float(r["pressure"]) for r in reloaded["raw_records"]], dtype=np.float64)
            reloaded_ids = np.array([r["record_id"] for r in reloaded["raw_records"]], dtype=str)
            reloaded_ts = np.array([r["timestamp"] for r in reloaded["raw_records"]], dtype=str)
            reloaded_st = np.array([r["device_status"] for r in reloaded["raw_records"]], dtype=str)

            temps_match = np.allclose(reloaded_temps, cleaned_data["temperature"], rtol=0, atol=1e-4)
            humids_match = np.allclose(reloaded_humids, cleaned_data["humidity"], rtol=0, atol=1e-4)
            press_match = np.allclose(reloaded_press, cleaned_data["pressure"], rtol=0, atol=1e-4)
            ids_match = np.array_equal(reloaded_ids, cleaned_data["record_id"])
            ts_match = np.array_equal(reloaded_ts, cleaned_data["timestamp"])
            st_match = np.array_equal(reloaded_st, cleaned_data["device_status"])

            if temps_match and humids_match and press_match and ids_match and ts_match and st_match:
                record_test("Test 4.3: Strict Absolute Round-Trip Equivalence", True, "Reloaded numeric and categorical values match in-memory data with rtol=0, atol=1e-4.")
            else:
                record_test(
                    "Test 4.3: Strict Absolute Round-Trip Equivalence",
                    False,
                    f"Discrepancy: temps={temps_match}, humids={humids_match}, press={press_match}, ids={ids_match}, ts={ts_match}, st={st_match}",
                )
    except Exception as e:
        record_test("Test 4.3: Strict Absolute Round-Trip Equivalence", False, str(e))

    # Test 4.4: JSON Summary File Validity
    try:
        if pipeline_error is not None:
            record_test("Test 4.4: JSON Summary File Validity", False, f"Pipeline execution failed: {pipeline_error}")
        elif summary_json.is_file() and summary_json.stat().st_size > 0:
            with open(summary_json, "r", encoding="utf-8") as f:
                summary_content = json.load(f)
            if isinstance(summary_content, dict) and "cleaning_report" in summary_content and "feature_statistics" in summary_content:
                record_test("Test 4.4: JSON Summary File Validity", True, "JSON summary parsed and verified as valid dictionary.")
            else:
                record_test("Test 4.4: JSON Summary File Validity", False, "Missing required keys in JSON summary.")
        else:
            record_test("Test 4.4: JSON Summary File Validity", False, f"JSON summary missing or empty: {summary_json}")
    except Exception as e:
        record_test("Test 4.4: JSON Summary File Validity", False, str(e))

    # Test 4.5: JSON Summary Counts Consistency
    try:
        if pipeline_error is not None:
            record_test("Test 4.5: JSON Summary Counts Consistency", False, f"Pipeline execution failed: {pipeline_error}")
        else:
            with open(summary_json, "r", encoding="utf-8") as f:
                summary_content = json.load(f)
            rep = summary_content["cleaning_report"]
            if (
                rep.get("initial_record_count") == 150
                and rep.get("final_retained_records") == 134
                and rep.get("total_records_dropped") == 16
            ):
                record_test("Test 4.5: JSON Summary Counts Consistency", True, "JSON audit numbers match pipeline execution exactly.")
            else:
                record_test("Test 4.5: JSON Summary Counts Consistency", False, f"JSON audit count mismatch: {rep}")
    except Exception as e:
        record_test("Test 4.5: JSON Summary Counts Consistency", False, str(e))

    # Test 4.6: JSON Paths Portability
    try:
        if pipeline_error is not None:
            record_test("Test 4.6: JSON Paths Portability", False, f"Pipeline execution failed: {pipeline_error}")
        else:
            with open(summary_json, "r", encoding="utf-8") as f:
                summary_content = json.load(f)
            csv_path_in_json = summary_content.get("exported_csv_path", "")
            if not Path(csv_path_in_json).is_absolute() and "\\" not in csv_path_in_json and csv_path_in_json == "data/processed/sensor_readings_cleaned.csv":
                record_test("Test 4.6: JSON Paths Portability", True, f"Verified relative portable POSIX path: '{csv_path_in_json}'.")
            else:
                record_test("Test 4.6: JSON Paths Portability", False, f"Non-portable path in JSON: '{csv_path_in_json}'")
    except Exception as e:
        record_test("Test 4.6: JSON Paths Portability", False, str(e))

    # =======================================================================
    # FINAL SUMMARY REPORT
    # =======================================================================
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
    else:
        print(f"\n>>> {failed_count} VALIDATION CHECKS FAILED! <<<")
        sys.exit(1)


if __name__ == "__main__":
    run_all_validations()
