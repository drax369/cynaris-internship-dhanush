"""Data loader and synthetic dataset generator for industrial sensor readings.

This module provides functions to:
1. Generate a reproducible synthetic sensor dataset containing realistic anomalies
   (missing values, syntax errors, duplicates, out-of-range readings, and formatting issues).
2. Load and validate tabular CSV datasets into structured Python/NumPy data containers
   with strict schema, header validation, and transparent UTF-8 / UTF-8 BOM support.
"""

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List
import numpy as np


# ---------------------------------------------------------------------------
# Schema Definitions and Constants
# ---------------------------------------------------------------------------

REQUIRED_SENSOR_COLUMNS = [
    "record_id",
    "timestamp",
    "temperature",
    "humidity",
    "pressure",
    "device_status",
]

MIN_SUPPORTED_SYNTHETIC_RECORDS = 126


# ---------------------------------------------------------------------------
# Synthetic Dataset Generator
# ---------------------------------------------------------------------------

def generate_synthetic_sensor_csv(
    output_path: Path,
    num_records: int = 150,
    seed: int = 42,
) -> Path:
    """Generate a reproducible raw CSV dataset simulating IoT sensor telemetry.

    The generated dataset incorporates realistic industrial data quality issues:
    - Missing values (empty strings, 'NaN', 'null')
    - Malformed syntax (non-numeric text strings such as 'ERR_SENSOR', 'FAULT', '--')
    - Duplicate records (identical record IDs and readings)
    - Physical out-of-range measurements (e.g. 425.5°C temperature, -25% humidity)
    - Inconsistent categorical status strings with variable whitespace and casing

    Parameters
    ----------
    output_path : Path
        Target filesystem path for the output CSV file.
    num_records : int, default=150
        Number of initial telemetry records to generate. Must be an integer >= 126 to
        accommodate all deterministic anomaly indices.
    seed : int, default=42
        Integer seed ensuring bitwise deterministic repeatability.

    Returns
    -------
    Path
        Absolute path to the created CSV file.

    Raises
    ------
    TypeError
        If num_records is a boolean or not a Python integer.
    ValueError
        If num_records is less than MIN_SUPPORTED_SYNTHETIC_RECORDS (126).
    """
    if isinstance(num_records, bool) or not isinstance(num_records, int):
        raise TypeError(
            f"num_records must be an integer, got {type(num_records).__name__}: {num_records}"
        )

    if num_records < MIN_SUPPORTED_SYNTHETIC_RECORDS:
        raise ValueError(
            f"num_records must be at least {MIN_SUPPORTED_SYNTHETIC_RECORDS} "
            f"to accommodate all deterministic anomaly indices (got {num_records})."
        )

    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Use timezone-aware UTC timestamps
    start_time = datetime(2026, 11, 22, 8, 0, 0, tzinfo=timezone.utc)
    records: List[List[str]] = []

    # Normal distribution parameters for industrial clean room telemetry:
    # Temperature: mean = 24.5°C, std = 2.0°C
    # Humidity: mean = 55.0%, std = 5.0%
    # Pressure: mean = 1013.25 hPa, std = 3.5 hPa
    temps = rng.normal(loc=24.5, scale=2.0, size=num_records)
    humids = rng.normal(loc=55.0, scale=5.0, size=num_records)
    press = rng.normal(loc=1013.25, scale=3.5, size=num_records)

    statuses = ["ACTIVE", "ACTIVE", "ACTIVE", "WARNING", "ERROR", "OFFLINE"]

    for i in range(num_records):
        rec_id = f"REC_{1000 + i + 1}"
        ts = (start_time + timedelta(minutes=i * 2)).isoformat()
        t_val = f"{temps[i]:.2f}"
        h_val = f"{humids[i]:.2f}"
        p_val = f"{press[i]:.2f}"
        status_val = str(rng.choice(statuses))

        records.append([rec_id, ts, t_val, h_val, p_val, status_val])

    # Deterministic Anomaly Injections at specific indices:
    # 1. Duplicate records (Indices 15 and 45 duplicate previous records)
    records[15] = records[14].copy()
    records[45] = records[44].copy()

    # 2. Missing numeric values (Empty string, 'NaN', 'null', whitespace)
    records[22][2] = ""           # Missing temperature
    records[38][3] = "NaN"        # Explicit NaN string for humidity
    records[57][4] = "null"       # Null string for pressure
    records[80][2] = "   "        # Whitespace-only temperature

    # 3. Malformed syntax entries (non-numeric text strings)
    records[31][2] = "ERR_SENSOR" # Corrupt sensor reading
    records[68][3] = "FAULT"      # Hardware fault tag
    records[95][4] = "--"         # Dash sentinel

    # 4. Out-of-range physical measurements
    records[10][2] = "425.50"     # Extreme temperature (normal: -10°C to 60°C)
    records[72][2] = "-85.00"     # Extreme cold outlier
    records[50][3] = "-25.00"     # Negative humidity (normal: 0% to 100%)
    records[110][3] = "175.20"    # Impossible humidity (> 100%)
    records[63][4] = "185.00"     # Atmospheric pressure drop (normal: 850 - 1100 hPa)
    records[125][4] = "2450.00"   # Hyperbaric pressure spike

    # 5. Inconsistent categorical status formatting (casing, whitespace)
    records[5][5] = " active "
    records[28][5] = "Active"
    records[40][5] = " error "
    records[75][5] = "warning"
    records[102][5] = " OFFLINE "
    records[118][5] = "DECOMMISSIONED"  # Unrecognized status code

    # Write records to CSV
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(REQUIRED_SENSOR_COLUMNS)
        writer.writerows(records)

    return output_path


# ---------------------------------------------------------------------------
# Dataset Loader & Schema Validator
# ---------------------------------------------------------------------------

def load_sensor_dataset(
    file_path: Path,
    allow_extra_columns: bool = False,
) -> Dict[str, Any]:
    """Load and validate the raw sensor CSV dataset.

    Supports UTF-8 and UTF-8 with BOM (Byte Order Mark) encodings transparently.

    Validates:
    - File existence.
    - Non-empty dataset.
    - Header whitespace normalization.
    - Rejection of duplicate headers (including collisions caused by whitespace).
    - Presence of all required columns.
    - Rejection of unexpected additional columns when allow_extra_columns=False (default).
    - Acceptance of additional columns when allow_extra_columns=True.
    - Consistency of row lengths against headers.
    - Graceful skipping of completely blank lines.

    Parameters
    ----------
    file_path : Path
        Filesystem path to the CSV file.
    allow_extra_columns : bool, default=False
        If False, raises ValueError if the CSV contains columns not defined in
        REQUIRED_SENSOR_COLUMNS. If True, additional columns are permitted.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing:
        - 'headers': List of normalized column names.
        - 'raw_records': List of row dictionaries mapping column names to string values.
        - 'total_rows': Integer count of records loaded.

    Raises
    ------
    FileNotFoundError
        If the specified file path does not exist on disk.
    ValueError
        If the file is empty, headers are duplicate or missing required columns,
        unexpected additional columns are present (with allow_extra_columns=False),
        or any row is malformed.
    """
    file_path = Path(file_path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Sensor dataset file not found at: {file_path}")

    # Check for empty file (0 bytes)
    if file_path.stat().st_size == 0:
        raise ValueError(f"Empty dataset file encountered (0 bytes) at: {file_path}")

    # Use utf-8-sig to automatically handle both standard UTF-8 and UTF-8 with BOM
    with open(file_path, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        try:
            raw_header_row = next(reader)
        except StopIteration:
            raise ValueError(f"Empty dataset encountered at: {file_path}")

        # Check for empty header row
        if not raw_header_row or all(h.strip() == "" for h in raw_header_row):
            raise ValueError(f"Empty or missing header row in dataset: {file_path}")

        # Normalize whitespace
        headers = [h.strip() for h in raw_header_row]

        # Check for duplicate headers (including collisions caused by whitespace trimming)
        if len(headers) != len(set(headers)):
            seen_headers = set()
            duplicates = []
            for h in headers:
                if h in seen_headers and h not in duplicates:
                    duplicates.append(h)
                seen_headers.add(h)
            raise ValueError(
                f"Duplicate header detected in CSV {file_path.name}: {duplicates}. "
                f"Full header list: {headers}"
            )

        # Validate required columns
        missing_cols = [c for c in REQUIRED_SENSOR_COLUMNS if c not in headers]
        if missing_cols:
            raise ValueError(
                f"Dataset schema mismatch at {file_path.name}. "
                f"Missing required columns: {missing_cols}. "
                f"Found headers: {headers}"
            )

        # Validate additional columns according to policy
        if not allow_extra_columns:
            extra_cols = [c for c in headers if c not in REQUIRED_SENSOR_COLUMNS]
            if extra_cols:
                raise ValueError(
                    f"Unexpected additional columns detected in {file_path.name}: {extra_cols}. "
                    f"Strict schema policy rejects extra columns."
                )

        raw_records: List[Dict[str, str]] = []
        for line_num, row in enumerate(reader, start=2):
            # Skip completely blank lines
            if not row or all(field.strip() == "" for field in row):
                continue

            if len(row) != len(headers):
                raise ValueError(
                    f"Malformed row at line {line_num}: expected {len(headers)} fields, "
                    f"got {len(row)}: {row}"
                )
            record_dict = {k: v for k, v in zip(headers, row)}
            raw_records.append(record_dict)

    return {
        "headers": headers,
        "raw_records": raw_records,
        "total_rows": len(raw_records),
    }
