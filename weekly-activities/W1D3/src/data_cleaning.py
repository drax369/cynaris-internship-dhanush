"""Data cleaning and validation module for IoT sensor telemetry.

This module provides functions to:
1. Enforce domain physical range constraints (temperature, humidity, atmospheric pressure).
2. Distinguish missing numeric values from malformed syntax errors and reject non-finite inputs.
3. Normalize categorical fields (trimming whitespace and enforcing canonical uppercase).
4. Reject blank or whitespace-only record IDs with an explicit audit classification.
5. Implement a deterministic duplicate resolution policy (preferring valid records over invalid records).
6. Maintain a strict, mutually exclusive record-level audit accounting invariant:
   initial_records = total_records_dropped + final_retained_records
7. Package cleaned observations into NumPy ndarrays and a 2D feature matrix.

Timestamp and Non-Finite Value Policies:
----------------------------------------
- Non-Finite Numeric Values: Values of NaN, +Inf, -Inf (and string representations
  such as 'nan', 'null', 'none') are classified under `missing_numeric_records_removed`
  because they denote unmeasurable or absent physical telemetry readings.
- Timestamps: Ingested and preserved as ISO-8601 string identifiers. Timezone-awareness
  (UTC +00:00) is established by the ingestion/generator source and verified across all
  retained records in the validation test suite. The cleaner preserves timestamps as
  recorded without mutating them.
- Blank/Whitespace IDs: Telemetry records lacking an identifiable non-empty `record_id`
  fail intrinsic validation and are classified under `invalid_id_records_removed`.
"""

from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Physical Validation Boundaries & Approved Categorical Domain
# ---------------------------------------------------------------------------

# Domain validation limits for industrial environmental clean rooms:
TEMP_MIN_CELSIUS = -10.0
TEMP_MAX_CELSIUS = 60.0

HUMIDITY_MIN_PCT = 0.0
HUMIDITY_MAX_PCT = 100.0

PRESSURE_MIN_HPA = 850.0
PRESSURE_MAX_HPA = 1100.0

VALID_DEVICE_STATUSES: Set[str] = {"ACTIVE", "WARNING", "ERROR", "OFFLINE"}


# ---------------------------------------------------------------------------
# Internal Record Evaluator
# ---------------------------------------------------------------------------

def _evaluate_single_record(
    rec: Dict[str, str],
) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]]]:
    """Evaluate a single raw telemetry record on intrinsic validity.

    Evaluation hierarchy for intrinsic failures:
    1. Blank / Whitespace-only record_id ('INVALID_ID')
    2. Missing / Non-finite numeric values ('MISSING')
    3. Malformed syntax errors ('SYNTAX')
    4. Physical range violations ('RANGE')
    5. Invalid device status ('STATUS')

    Parameters
    ----------
    rec : Dict[str, str]
        Raw telemetry record dictionary.

    Returns
    -------
    Tuple[bool, Optional[str], Optional[Dict[str, Any]]]
        - is_valid: True if record satisfies all domain criteria.
        - primary_anomaly: One of 'INVALID_ID', 'MISSING', 'SYNTAX', 'RANGE', 'STATUS', or None if valid.
        - parsed_data: Dictionary of parsed and normalized values if valid, else None.
    """
    clean_id = rec.get("record_id", "").strip()

    # 1. Blank or whitespace-only record_id check
    if not clean_id:
        return False, "INVALID_ID", None

    raw_status = rec.get("device_status", "")
    norm_status = raw_status.strip().upper()

    # Helper to parse float or identify specific error type
    def parse_numeric(val: str) -> Tuple[Optional[float], Optional[str]]:
        cleaned = val.strip().lower()
        if cleaned in {"", "nan", "null", "none"}:
            return None, "MISSING"
        try:
            parsed = float(val)
            if np.isnan(parsed) or np.isinf(parsed):
                return None, "MISSING"
            return parsed, None
        except ValueError:
            return None, "SYNTAX"

    temp_val, temp_err = parse_numeric(rec.get("temperature", ""))
    humid_val, humid_err = parse_numeric(rec.get("humidity", ""))
    press_val, press_err = parse_numeric(rec.get("pressure", ""))

    # 2. Missing numeric values and non-finite check
    if "MISSING" in (temp_err, humid_err, press_err):
        return False, "MISSING", None

    # 3. Syntax errors check
    if "SYNTAX" in (temp_err, humid_err, press_err):
        return False, "SYNTAX", None

    # Validate parsed floats are finite and not None
    if temp_val is None or humid_val is None or press_val is None:
        raise ValueError("Parsed numeric telemetry values cannot be None for valid records.")

    # 4. Domain physical range check
    temp_in_range = TEMP_MIN_CELSIUS <= temp_val <= TEMP_MAX_CELSIUS
    humid_in_range = HUMIDITY_MIN_PCT <= humid_val <= HUMIDITY_MAX_PCT
    press_in_range = PRESSURE_MIN_HPA <= press_val <= PRESSURE_MAX_HPA

    if not (temp_in_range and humid_in_range and press_in_range):
        return False, "RANGE", None

    # 5. Device status validity check
    if norm_status not in VALID_DEVICE_STATUSES:
        return False, "STATUS", None

    # Record is valid
    parsed_record = {
        "record_id": clean_id,
        "timestamp": rec.get("timestamp", "").strip(),
        "device_status": norm_status,
        "temperature": temp_val,
        "humidity": humid_val,
        "pressure": press_val,
        "status_was_formatted": (raw_status != norm_status),
    }
    return True, None, parsed_record


# ---------------------------------------------------------------------------
# Data Cleaning Pipeline
# ---------------------------------------------------------------------------

def clean_sensor_data(
    raw_data: Dict[str, Any],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Clean, sanitize, and validate raw sensor records into NumPy arrays.

    Deterministic Duplicate Resolution Policy:
    -------------------------------------------
    - Records are evaluated for intrinsic validity (passing status, numeric syntax,
      and physical boundary checks).
    - If multiple occurrences share the same `record_id`:
      * The FIRST intrinsically valid occurrence is retained in the cleaned dataset.
      * Any duplicate occurrence following an already retained record is classified
        as a 'duplicate_records_removed'.
      * An invalid occurrence preceding a valid occurrence (or when no valid record
        exists for that ID) is classified under its primary intrinsic error category.
    - This ensures a valid duplicate is never erroneously discarded due to an
      earlier corrupted occurrence sharing the same record ID.

    Accounting Invariant:
    ---------------------
    initial_records = total_records_dropped + final_retained_records
    total_records_dropped = (duplicate_records_removed +
                             invalid_id_records_removed +
                             missing_numeric_records_removed +
                             syntax_error_records_removed +
                             out_of_range_records_removed +
                             invalid_status_records_removed)

    Parameters
    ----------
    raw_data : Dict[str, Any]
        Dictionary from `load_sensor_dataset` containing 'raw_records' and 'total_rows'.

    Returns
    -------
    Tuple[Dict[str, np.ndarray], Dict[str, Any]]
        - Cleaned data dictionary with NumPy arrays:
          'record_id', 'timestamp', 'device_status', 'temperature', 'humidity',
          'pressure', and 2D 'features' matrix (shape N x 3).
        - Audited cleaning summary report dictionary.

    Raises
    ------
    TypeError
        If raw_data is not a dictionary or raw_records is not a list.
    """
    if not isinstance(raw_data, dict) or "raw_records" not in raw_data:
        raise TypeError("raw_data must be a dictionary containing 'raw_records'")

    raw_records: List[Dict[str, str]] = raw_data["raw_records"]
    if not isinstance(raw_records, list):
        raise TypeError("raw_records must be a list of record dictionaries")

    initial_count = len(raw_records)

    # Validate structure of each record
    required_keys = {"record_id", "timestamp", "temperature", "humidity", "pressure", "device_status"}
    for idx, rec in enumerate(raw_records):
        if not isinstance(rec, dict):
            raise TypeError(f"Record at index {idx} is not a dictionary: {rec}")
        missing_keys = required_keys - set(rec.keys())
        if missing_keys:
            raise ValueError(f"Record at index {idx} is missing required fields: {missing_keys}")

    # Handle empty dataset edge case
    if initial_count == 0:
        empty_cleaned = {
            "record_id": np.array([], dtype=str),
            "timestamp": np.array([], dtype=str),
            "device_status": np.array([], dtype=str),
            "temperature": np.array([], dtype=np.float64),
            "humidity": np.array([], dtype=np.float64),
            "pressure": np.array([], dtype=np.float64),
            "features": np.empty((0, 3), dtype=np.float64),
        }
        empty_report = {
            "initial_record_count": 0,
            "duplicate_records_removed": 0,
            "invalid_id_records_removed": 0,
            "missing_numeric_records_removed": 0,
            "syntax_error_records_removed": 0,
            "out_of_range_records_removed": 0,
            "invalid_status_records_removed": 0,
            "status_casing_whitespace_normalized": 0,
            "total_records_dropped": 0,
            "final_retained_records": 0,
            "retention_rate_pct": 0.0,
            "feature_matrix_shape": [0, 3],
        }
        return empty_cleaned, empty_report

    # Pass 1: Intrinsic evaluation of all records
    evaluations: List[Tuple[bool, Optional[str], Optional[Dict[str, Any]]]] = []
    for rec in raw_records:
        evaluations.append(_evaluate_single_record(rec))

    # Pass 2: Select first valid occurrence for each non-empty record_id
    first_valid_index_per_id: Dict[str, int] = {}
    for idx, (rec, (is_valid, _, _)) in enumerate(zip(raw_records, evaluations)):
        rec_id = rec.get("record_id", "").strip()
        if is_valid and rec_id and rec_id not in first_valid_index_per_id:
            first_valid_index_per_id[rec_id] = idx

    # Pass 3: Process in original order and apply deterministic resolution & accounting
    retained_records: List[Dict[str, Any]] = []
    retained_ids: Set[str] = set()

    duplicate_dropped_count = 0
    invalid_id_dropped_count = 0
    missing_numeric_dropped_count = 0
    syntax_error_dropped_count = 0
    out_of_range_dropped_count = 0
    invalid_status_dropped_count = 0
    status_normalized_count = 0

    for idx, (rec, (is_valid, anomaly, parsed_data)) in enumerate(zip(raw_records, evaluations)):
        rec_id = rec.get("record_id", "").strip()

        # Is this the designated retained record for this record_id?
        if rec_id and first_valid_index_per_id.get(rec_id) == idx:
            if parsed_data is None:
                raise ValueError(f"Internal error: parsed_data is None for valid record at index {idx}.")
            retained_records.append(parsed_data)
            retained_ids.add(rec_id)
            if parsed_data["status_was_formatted"]:
                status_normalized_count += 1
        else:
            # Record is excluded. Determine primary exclusion category.
            # Hierarchy:
            # 1. Duplicate of retained record: if non-empty record_id was already retained (or is valid duplicate)
            if rec_id and (rec_id in retained_ids or is_valid):
                duplicate_dropped_count += 1
            elif anomaly == "INVALID_ID":
                invalid_id_dropped_count += 1
            elif anomaly == "MISSING":
                missing_numeric_dropped_count += 1
            elif anomaly == "SYNTAX":
                syntax_error_dropped_count += 1
            elif anomaly == "RANGE":
                out_of_range_dropped_count += 1
            elif anomaly == "STATUS":
                invalid_status_dropped_count += 1
            else:
                # Catch-all fallback
                duplicate_dropped_count += 1

    # Convert retained records to structured NumPy arrays
    cleaned_data = {
        "record_id": np.array([r["record_id"] for r in retained_records], dtype=str),
        "timestamp": np.array([r["timestamp"] for r in retained_records], dtype=str),
        "device_status": np.array([r["device_status"] for r in retained_records], dtype=str),
        "temperature": np.array([r["temperature"] for r in retained_records], dtype=np.float64),
        "humidity": np.array([r["humidity"] for r in retained_records], dtype=np.float64),
        "pressure": np.array([r["pressure"] for r in retained_records], dtype=np.float64),
    }

    # Assemble 2D numeric feature matrix: shape (N, 3)
    if len(retained_records) > 0:
        feature_matrix = np.column_stack([
            cleaned_data["temperature"],
            cleaned_data["humidity"],
            cleaned_data["pressure"],
        ])
    else:
        feature_matrix = np.empty((0, 3), dtype=np.float64)

    cleaned_data["features"] = feature_matrix

    # Verify accounting invariant
    final_count = len(retained_records)
    total_dropped = (
        duplicate_dropped_count
        + invalid_id_dropped_count
        + missing_numeric_dropped_count
        + syntax_error_dropped_count
        + out_of_range_dropped_count
        + invalid_status_dropped_count
    )

    if initial_count != total_dropped + final_count:
        raise ValueError(
            f"Accounting invariant violation: initial ({initial_count}) != "
            f"dropped ({total_dropped}) + retained ({final_count})"
        )

    cleaning_report = {
        "initial_record_count": initial_count,
        "duplicate_records_removed": duplicate_dropped_count,
        "invalid_id_records_removed": invalid_id_dropped_count,
        "missing_numeric_records_removed": missing_numeric_dropped_count,
        "syntax_error_records_removed": syntax_error_dropped_count,
        "out_of_range_records_removed": out_of_range_dropped_count,
        "invalid_status_records_removed": invalid_status_dropped_count,
        "status_casing_whitespace_normalized": status_normalized_count,
        "total_records_dropped": total_dropped,
        "final_retained_records": final_count,
        "retention_rate_pct": round((final_count / initial_count) * 100, 2),
        "feature_matrix_shape": list(feature_matrix.shape),
    }

    return cleaned_data, cleaning_report
