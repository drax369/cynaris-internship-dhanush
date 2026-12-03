# W1D3 — Python for ML: Data Loading, Cleaning & Inspection

## Overview

This activity implements a comprehensive, robust data loading, cleaning, and inspection pipeline built with **NumPy** and standard library tools. Operating on a deterministic synthetic IoT environmental sensor dataset, the project exercises core numerical computing techniques: multi-dimensional array inspection, record-level data sanitization, feature-wise statistics, advanced slicing/indexing, boolean masking, linear algebraic matrix operations, and column-wise Z-score normalization using NumPy broadcasting with safe zero-variance handling.

---

## Learning Objectives

- Load and parse tabular CSV telemetry datasets with strict schema and header validation, supporting UTF-8 and UTF-8 with BOM transparently.
- Detect and handle real-world data quality anomalies: duplicates, blank IDs, missing values, malformed syntax strings, physical range violations, and inconsistent status formatting.
- Inspect NumPy ndarray anatomical properties: `shape`, `ndim`, `size`, `dtype`, `itemsize`, and buffer memory consumption (`nbytes`).
- Calculate multi-dimensional descriptive statistics: mean, standard deviation, variance, minimum, maximum, median, and percentiles.
- Extract multidimensional sub-arrays using striding, slicing, and coordinate indexing.
- Filter and isolate anomalous observations using vectorised boolean masks.
- Execute fundamental matrix operations: addition, transpose (`.T`), matrix multiplication (`@`), and feature covariance estimation.
- Implement column-wise Z-score feature standardization via NumPy broadcasting, safely safeguarding constant (zero-variance) columns against division-by-zero artifacts.
- Implement all four exact portal playground exercises in an interactive Jupyter notebook.

---

## Scope Note on AI/ML 2M Stack

The portal curriculum references the approved AI/ML 2M technology stack: **Ollama, ChromaDB, LangChain, Haystack, and LlamaIndex**.

However, the W1D3 lesson objectives focus strictly on foundational **NumPy** numerical operations, array manipulation, and data sanitization workflows. The curriculum outlines no task requiring local LLM inference, embedding generation, RAG retrieval pipelines, or vector database indexing. To preserve codebase hygiene, adhere to minimal dependency principles, and avoid artificial bloat, these technologies were intentionally not installed or mocked. The implementation remains 100% focused on mastering core NumPy array operations and data-cleaning fundamentals.

---

## Project Structure

```text
weekly-activities/W1D3/
├── README.md
├── SELF_REVIEW.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── sensor_readings_raw.csv
│   └── processed/
│       ├── sensor_readings_cleaned.csv
│       └── cleaning_summary.json
├── evidence/
│   ├── 01_pipeline_execution.txt
│   └── 02_data_validation.txt
├── notebooks/
│   └── data_loading_cleaning_inspection.ipynb
└── src/
    ├── __init__.py
    ├── data_loader.py
    ├── data_cleaning.py
    ├── data_inspection.py
    ├── data_validation.py
    └── main.py
```

---

## Dataset Description

The project utilizes a deterministic, synthetic industrial telemetry dataset simulating an environmental cleanroom monitoring system.

### Telemetry Schema

| Column Name | Raw Type | Clean Type | Domain / Physical Bounds | Description |
| :--- | :--- | :--- | :--- | :--- |
| `record_id` | string | string | `REC_1001` .. `REC_1150` | Raw records may contain duplicate IDs; uniqueness is strictly enforced in the cleaned output |
| `timestamp` | string | string | ISO-8601 UTC format (`YYYY-MM-DDTHH:MM:SS+00:00`) | Generated with fixed UTC start timestamp (`2026-11-22T08:00:00+00:00`) and preserved as ingested |
| `temperature` | string / float | float64 | [-10.0°C, 60.0°C] | Ambient environmental temperature |
| `humidity` | string / float | float64 | [0.0%, 100.0%] | Relative environmental humidity |
| `pressure` | string / float | float64 | [850.0 hPa, 1100.0 hPa] | Atmospheric barometric pressure |
| `device_status` | string | string | `ACTIVE`, `WARNING`, `ERROR`, `OFFLINE` | Operational device health status |

### Timestamp Policy & Validation Scope

- **Fixture Generation:** Timestamps are generated deterministically as ISO-8601 strings with an explicit UTC timezone offset (`2026-11-22T08:00:00+00:00`), stepping by 2 minutes per record.
- **Cleaning Behavior:** Timestamps serve as temporal record identifiers and are preserved as ingested without custom mutation.
- **Validation Scope:** Automated test `Test 2.13` validates that every retained timestamp in the generated synthetic cleanroom fixture parses to a valid UTC datetime with an offset equal to `timedelta(0)`. This test validates the integrity of the generated fixture and pipeline preservation; it does not claim to universally validate arbitrary or unconstrained external timezone formats.

### Injected Data Quality Anomalies

The synthetic generator (`generate_synthetic_sensor_csv`, seed=42) requires a minimum record count of 126 (`num_records >= 126`) because deterministic anomaly indices extend up to index 125:
1. **Duplicates:** Repeated records at indices 15 and 45.
2. **Missing Numeric Values:** Empty strings (`""`), explicit `"NaN"`, `"null"`, and whitespace-only strings.
3. **Malformed Syntax:** Non-numeric strings (e.g. `"ERR_SENSOR"`, `"FAULT"`, `"--"`).
4. **Physical Outliers:** Extreme readings outside sensor physical limits (e.g., 425.50°C, -85.00°C, -25.00% humidity, 175.20% humidity, 185.00 hPa, 2450.00 hPa).
5. **Inconsistent Categorical Formatting:** Irregular casing and variable whitespace (e.g. `" active "`, `"Active"`, `" error "`, `" OFFLINE "`) and unrecognized statuses (`"DECOMMISSIONED"`).

---

## Data Loading & Strict Schema Validation Policy

The loader module (`src/data_loader.py`) enforces strict defensive validation:
1. **Encoding Support:** Reads files using `utf-8-sig`, providing transparent decoding for both standard UTF-8 and UTF-8 with Byte Order Mark (BOM) without header corruption.
2. **Empty File & Header Handling:** Rejects 0-byte files, empty header rows, or unreadable CSV files.
3. **Whitespace Normalization & Collision Detection:** Normalizes header whitespace and rejects duplicates, specifically preventing collisions caused by surrounding whitespace (e.g. `col` vs ` col `).
4. **Required Columns Enforcement:** Ensures all six mandatory telemetry columns are present.
5. **Configurable Additional Columns Policy:** Unexpected additional columns are rejected by default (`allow_extra_columns=False`) to prevent silent schema drift. When explicitly configured (`allow_extra_columns=True`), additional columns are loaded into records.
6. **Row Length Validation:** Verifies that every record matches the header column count, raising descriptive errors for malformed or truncated rows. Completely blank lines are gracefully ignored.
7. **Type-Safe Generation Arguments:** `num_records` validates strictly that the argument is a positive integer, rejecting booleans, floats, strings, and values below 126 with clear exceptions.

---

## Data Cleaning Methodology & Audited Accounting

The cleaning module (`src/data_cleaning.py`) implements a three-pass validation and duplicate resolution architecture without silently discarding records:

### Implementation Scope & Three-Pass Architecture

1. **Pass 1 — Intrinsic Evaluation:** Evaluates every record independently via `_evaluate_single_record` to check mixed-type constraints: verifying non-blank `record_id`s, absence of missing numeric cells, absence of malformed text syntax, adherence to physical range boundaries, and membership in approved status codes.
2. **Pass 2 — Global Valid Indexing:** Scans the evaluated records to identify and record the index of the first intrinsically valid occurrence for each non-empty `record_id` (`first_valid_index_per_id`).
3. **Pass 3 — Ordered Resolution & Audited Accounting:** Processes records in their original dataset sequence. If a record matches the designated valid index for its ID, it is normalized, accepted into the clean dataset, and its ID is marked as retained. Otherwise, the record is excluded and classified into exactly one primary exclusion category based on a strict deterministic hierarchy.

Once sanitized, all numerical operations, descriptive statistics, and normalizations transition entirely into contiguous NumPy ndarrays and vectorised array mathematics.

### Deterministic Duplicate Resolution Policy

When duplicate `record_id` occurrences conflict, the pipeline prioritizes data retention by preferring valid records over corrupted records:
- The first intrinsically valid occurrence of a `record_id` is retained in the cleaned dataset.
- Redundant occurrences following an already retained valid record are classified as `duplicate_records_removed`.
- An invalid occurrence preceding a valid occurrence (or when no valid occurrence exists for that ID) is classified under its primary intrinsic flaw.
- If two valid records share the same ID, the earlier valid record is retained and the later occurrence is dropped as a duplicate.

### Blank / Whitespace-Only Record ID Policy

Telemetry records lacking an identifiable, non-empty `record_id` fail intrinsic validation and are classified under `invalid_id_records_removed`.

### Mutually Exclusive Primary Exclusion Classification

Each dropped record is assigned to exactly one primary exclusion category under a strict hierarchy:
1. **Duplicate of Retained Record** (`duplicate_records_removed`)
2. **Blank / Whitespace-Only Record ID** (`invalid_id_records_removed`)
3. **Missing / Non-Finite Numeric Values** (`missing_numeric_records_removed`: includes empty strings, explicit sentinels, NaN, +Inf, -Inf)
4. **Malformed Syntax Errors** (`syntax_error_records_removed`)
5. **Physical Range Violations** (`out_of_range_records_removed`, counted once even if multiple limits are exceeded)
6. **Invalid Status Category** (`invalid_status_records_removed`)

### Accounting Invariant

The following invariant is guaranteed mathematically and validated programmatically:
$$\text{initial\_records} = \text{total\_records\_dropped} + \text{final\_retained\_records}$$
$$\text{total\_records\_dropped} = \sum \text{category\_exclusions}$$

```text
Data Cleaning Audit Report:
  - Initial Raw Records               :   150
  - Duplicate Records Removed         :     2
  - Blank / Invalid ID Records Removed:     0
  - Missing Numeric Records Removed   :     4
  - Syntax Error Records Removed      :     3
  - Out-of-Range Records Removed      :     6
  - Invalid Status Records Removed    :     1
  - Formatted Statuses Normalized     :     5
  - Total Records Excluded            :    16
  - Final Retained Valid Records      :   134 (89.33%)
  - Clean Feature Matrix Shape        : [134, 3]
```

---

## Portal Playground Exercises Alignment

The practical exercises in `notebooks/data_loading_cleaning_inspection.ipynb` directly implement the exact portal playground specifications:

| Exercise | Required Input / Specification | Operations Demonstrated | Expected Output / Verification |
| :--- | :--- | :--- | :--- |
| **Exercise 1: Array Statistics** | `data = np.array([23, 45, 12, 67, 34, 89, 56, 78, 90, 11])` | Shape, Mean, Population Std (`ddof=0`), Min, Max | Shape: `(10,)`, Mean: `50.5`, Std: `28.64`, Min: `11`, Max: `90` |
| **Exercise 2: Boolean Masking** | Reusing exact `data` array from Ex 1 | `threshold = data.mean()`, `above_avg = data[data > threshold]` | Threshold: `50.50`, Filtered values: `[67, 89, 56, 78, 90]` (Count: 5) |
| **Exercise 3: Matrix Operations** | $A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}, B = \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix}$ | Matrix addition $A + B$, matrix multiplication $A @ B$, transpose $A^T$ | $A + B = \begin{bmatrix} 6 & 8 \\ 10 & 12 \end{bmatrix}$, $A @ B = \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}$, $A^T = \begin{bmatrix} 1 & 3 \\ 2 & 4 \end{bmatrix}$ |
| **Exercise 4: Broadcasting & Normalization** | Reproducible $5 \times 3$ integer matrix with range 10 to 99 (`np.random.default_rng(seed=42)`) | Column-wise Z-score along `axis=0`: $X_{\text{norm}} = (X - \mu) / \sigma$ | Normalized means $\approx 0.0$, normalized stds $\approx 1.0$; broadcasting mechanics explained |
| **Supplementary: Constant Column Safety** | Input matrix with constant feature ($\sigma = 0$) | Safe divisor clamping to 1.0, normalized column forced to 0.0 | Guarantees zero `NaN` or `inf` values |

---

## Core NumPy Concepts Demonstrated

### 1. Array Anatomy and Inspection
NumPy ndarrays store homogeneous data in contiguous memory blocks:
- `ndim`: Array dimension count (1D series vs 2D feature matrix).
- `shape`: Tuple denoting length along each axis (`(134, 3)`).
- `dtype`: Element representation (`float64`, 8 bytes per float).
- `nbytes`: Memory consumed by the raw array element buffer (`134 * 3 * 8 = 3,216 bytes`, excluding Python wrapper overhead).

### 2. Descriptive Statistics
Computed along column axes (`axis=0`):
$$\mu = \frac{1}{N}\sum_{i=1}^N x_i, \quad \sigma = \sqrt{\frac{1}{N}\sum_{i=1}^N (x_i - \mu)^2}$$
- Temperature: $\mu = 24.33^\circ\text{C}, \sigma = 1.69^\circ\text{C}$
- Humidity: $\mu = 55.13\%, \sigma = 5.09\%$
- Pressure: $\mu = 1013.33\text{ hPa}, \sigma = 3.52\text{ hPa}$

### 3. Slicing, Striding and Submatrix Extraction
Extracting contiguous and non-contiguous views without memory copies (visibly demonstrated in Cell 20):
- First 5 rows slice: `features[:5, :]` (Shape `(5, 3)`)
- Temperature column channel: `features[:, 0]` (First 10 scalar readings)
- Humidity column channel: `features[:, 1]` (First 10 scalar readings)
- Submatrix block: `features[5:10, 0:2]` (Rows 5–9, Temperature and Humidity channels)
- Decimated strided sample: `features[::10, :]` (Every 10th observation, 14 samples)
- Decimated strided sample: `features[::15, :]` (Every 15th observation, 9 samples)

### 4. Vectorised Boolean Masking
Relational expressions create boolean arrays matching the data shape. Indexing with `features[mask]` selects elements where `mask == True`:
- Single Condition: `temp > np.mean(temp)` isolates 66 elevated readings above the $24.33^\circ\text{C}$ mean threshold.
- Multi-Condition: `(temp > 24.5) & (humidity < 55.0)` isolates 31 warm, dry observations.

### 5. Matrix Operations & Covariance
- Matrix Addition: $C = A + B$
- Matrix Transpose: $A^T$ swaps row and column indices.
- Matrix Multiplication: $C = A @ B$ using the `@` operator.
- Sample Covariance: $\Sigma = \frac{1}{N-1} (X - \mu)^T (X - \mu)$ computed via centered matrix multiplication matching `np.cov`.

### 6. Broadcasting & Safe Z-Score Normalization
Broadcasting allows element-wise operations between arrays of differing but compatible shapes:
- Feature matrix $X \in \mathbb{R}^{N \times D}$
- Mean vector $\mu \in \mathbb{R}^{D}$ and std vector $\sigma \in \mathbb{R}^{D}$
- When evaluating $(X - \mu) / \sigma$, NumPy automatically broadcasts the 1D vectors along axis 0 across all $N$ rows.
- **Zero-Variance Safety:** For constant features where $\sigma < \epsilon$, the divisor is clamped to 1.0 and the normalized column is explicitly forced to 0.0, guaranteeing zero `NaN` or `inf` values.

---

## Setup & Execution Instructions

### Setup Virtual Environment

Activate the virtual environment from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install requirements:

```powershell
python -m pip install -r weekly-activities/W1D3/requirements.txt
```

### Run Pipeline

Execute the end-to-end data pipeline from the repository root (explicitly regenerates the deterministic raw fixture via `run_pipeline(regenerate_raw=True)`):

```powershell
python weekly-activities/W1D3/src/main.py
```

### Run Automated Validation Suite

Execute the comprehensive 51-test automated validation suite:

```powershell
python weekly-activities/W1D3/src/data_validation.py
```

The suite validates all 51 test checks across 4 categories:
- **Category 1: Dataset Loading & Schema Validation (12 tests):** Normal load, missing columns, duplicate headers, header collisions, malformed row length, empty file, blank row skipping, strict extra-column rejection, minimum record count, UTF-8 BOM CSV loading, invalid argument types, permissive extra columns.
- **Category 2: Data Cleaning & Record-Level Audit Accounting (13 tests):** Missing numeric values, syntax errors, NaN/Inf rejection, duplicate detection, valid-preferred duplicate resolution (invalid first, valid second), duplicate resolution (valid first, invalid second), duplicate resolution (two valid records sharing ID), blank/whitespace ID rejection, invalid device status, multiple out-of-range fields counted once, empty input safe handling, record-level audit accounting invariant ($150 = 16 \text{ dropped} + 134 \text{ retained}$), fixture retained timestamps UTC timezone offset verification.
- **Category 3: NumPy Array Operations & Linear Algebra (20 tests):** Array metadata inspection, descriptive statistics calculation, slicing and indexing, boolean masking, missing required feature names, feature count mismatch, duplicate feature names, non-numeric and complex array rejection, matrix addition, exact portal matrix multiplication ($A @ B$), matrix transpose, incompatible multiplication inner dimensions, sample covariance matching `np.cov`, zero-feature covariance rejection, Z-score normalization, constant column safe normalization, empty array statistics rejection, empty array normalization rejection, non-finite input rejection (NaN/+Inf/-Inf), invalid normalization epsilon rejection.
- **Category 4: Export Artifacts & Round-Trip Validation (6 tests):** Cleaned CSV file existence, cleaned CSV schema reloading, strict absolute round-trip equivalence (`rtol=0, atol=1e-4`), JSON summary validity, JSON audit count consistency, JSON portable relative POSIX path.

### Launch Jupyter Notebook

Launch the notebook interface:

```powershell
python -m notebook weekly-activities/W1D3/notebooks
```

Open `data_loading_cleaning_inspection.ipynb` and run all cells sequentially.

---

## Output Artifacts & Evidence Inventory

- Raw Telemetry: `data/raw/sensor_readings_raw.csv` (150 records, timezone-aware UTC timestamps, seed 42)
- Cleaned Dataset: `data/processed/sensor_readings_cleaned.csv` (134 records, 4-decimal float precision, round-trip verified with `rtol=0, atol=1e-4`)
- Audit Summary Report: `data/processed/cleaning_summary.json` (portable relative POSIX path `data/processed/sensor_readings_cleaned.csv`)
- Pipeline Execution Evidence: `evidence/01_pipeline_execution.txt` (UTF-8 with BOM, execution metadata header, exit code 0)
- Validation Suite Evidence: `evidence/02_data_validation.txt` (UTF-8 with BOM, execution metadata header, 51 / 51 tests passed)
- Notebook Manual Screenshot Capture Points (Exact 24-Cell / 11-Code-Cell Structure):
  1. Header & environment setup showing NumPy version: **Cell 0 & Cell 1 (Code #1)**.
  2. Raw telemetry loading & sample inspection: **Cell 2 & Cell 3 (Code #2)**.
  3. Data cleaning audit report table (150 raw -> 16 dropped -> 134 retained): **Cell 4 & Cell 5 (Code #3)**.
  4. Feature descriptive statistics table: **Cell 6 & Cell 7 (Code #4)**.
  5. Portal Exercise 1: Array statistics output for 10-element array: **Cell 9 & Cell 10 (Code #5)**.
  6. Portal Exercise 2: Boolean masking output and threshold: **Cell 11 & Cell 12 (Code #6)**.
  7. Portal Exercise 3: Matrix operations ($A + B, A @ B, A^T$): **Cell 13 & Cell 14 (Code #7)**.
  8. Portal Exercise 4: Broadcasting and normalization along `axis=0`: **Cell 15 & Cell 16 (Code #8)**.
  9. Supplementary Demo: Constant column safe zero-variance normalization: **Cell 17 & Cell 18 (Code #9)**.
  10. Cleaned Telemetry Slicing, Boolean Masking & Covariance: **Cell 19 & Cell 20 (Code #10)**.
  11. Final full telemetry standardization and quality check: **Cell 21 & Cell 22 (Code #11)**.
