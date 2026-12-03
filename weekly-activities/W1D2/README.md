# W1D2 — Python for ML: Pandas Data Manipulation

## Overview

This activity explores fundamental and advanced Pandas data manipulation techniques using official agricultural statistics published by the Ministry of Agriculture and Farmers Welfare, Government of India. The exercise covers data acquisition, schema inspection, robust column normalization, audited data cleaning, vectorised filtering, multi-level aggregations with administrative disambiguation, relational table decomposition with 1:1 validation merging, cross-tabular pivot summaries, Python list comprehensions and lambdas, and binary storage benchmarks comparing CSV and Apache Parquet with rigorous round-trip verification.

## Learning Objectives

- Load, inspect, and programmatically validate tabular schemas using Pandas.
- Implement reliable column-name normalization converting irregular headers to lowercase snake_case while handling unexpected spaces and punctuation.
- Clean dirty real-world data, preserve genuine missing categorical values without literal `"nan"` conversion, and report an audited breakdown of data anomalies without double-counting.
- Execute single-condition and multi-condition vectorised boolean filtering.
- Compute multi-dimensional aggregations using `groupby()` and `pd.NamedAgg`, including state-qualified district disambiguation (`['state_name', 'district_name']`).
- Distinguish cumulative recorded crop area from national net cultivated land area.
- Decompose monolithic tabular data into normalized relational fact tables and reconstruct them using `pd.merge()` with strict `1:1` validation.
- Construct cross-tabular seasonal summaries using `pivot_table()`.
- Evaluate practical trade-offs between list comprehensions, lambda expressions, and compiled C-level vectorised operations.
- Export cleaned datasets to CSV and Apache Parquet (via PyArrow) and validate round-trip data fidelity using `pandas.testing.assert_frame_equal()`.

## Technology Stack

- Python 3.11
- Pandas 3.1.1
- PyArrow 26.0.1
- NumPy 2.4.6
- Jupyter Notebook & IPykernel

## Project Structure

```text
weekly-activities/W1D2/
├── README.md
├── SELF_REVIEW.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── crop_production.csv
│   └── processed/
│       ├── crop_production_cleaned.csv
│       └── crop_production_cleaned.parquet
├── evidence/
│   ├── 01_pipeline_execution.txt
│   └── 02_data_validation.txt
├── notebooks/
│   └── pandas_fundamentals.ipynb
└── src/
    ├── __init__.py
    ├── pandas_fundamentals.py
    └── data_validation.py
```

## Setup Instructions

Activate the project's virtual environment from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```powershell
python -m pip install -r weekly-activities/W1D2/requirements.txt
```

## Execution

### Run the Main Pipeline Script

Execute the core pipeline from the repository root:

```powershell
python weekly-activities/W1D2/src/pandas_fundamentals.py
```

### Run the Automated Validation Suite

Execute the validation tests:

```powershell
python weekly-activities/W1D2/src/data_validation.py
```

### Launch Jupyter Notebook

Launch the notebook interface from the repository root:

```powershell
python -m notebook weekly-activities/W1D2/notebooks
```

Open `pandas_fundamentals.ipynb` and execute cells sequentially.

---

## Dataset Attribution & Provenance

- **Dataset:** District-wise, season-wise crop production statistics from 1997
- **Official Source URL:** [Open Government Data (OGD) Platform India](https://www.data.gov.in/resource/district-wise-season-wise-crop-production-statistics-1997)
- **Publishing Authority:** Ministry of Agriculture and Farmers Welfare, Department of Agriculture and Farmers Welfare, Directorate of Economics and Statistics (DES)
- **Jurisdiction:** All India
- **License:** [Government Open Data License - India (GODL)](https://data.gov.in/government-open-data-license-india)
- **Temporal Coverage:** 1997 – 2015
- **Raw File Size:** 15,316,741 bytes (~14.61 MB / 15.3 MB)
- **Total Raw Records:** 246,091 rows, 7 columns
- **Preserved Location:** `data/raw/crop_production.csv`

### Raw Schema

| Column Name | Raw Type | Canonical Normalized Name | Description |
| :--- | :--- | :--- | :--- |
| `State_Name` | string | `state_name` | Indian State or Union Territory name |
| `District_Name` | string | `district_name` | Administrative district name |
| `Crop_Year` | int64 | `crop_year` | Agricultural crop harvest year (1997–2015) |
| `Season` | string | `season` | Cropping season (Kharif, Rabi, Summer, Whole Year, Autumn, Winter) |
| `Crop` | string | `crop` | Cultivated crop variety name |
| `Area` | float64 | `area` | Total land area cultivated (in hectares) |
| `Production` | float64 | `production` | Total harvest production (in metric tonnes or counting units) |

---

## General Column Normalization

Column names in incoming datasets frequently contain inconsistent casing, irregular spacing, dashes, or punctuation. The pipeline implements a dedicated normalizer `normalize_column_name()`:

```python
def normalize_column_name(col: str) -> str:
    cleaned = col.strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    return cleaned.strip("_")
```

This transforms headers such as `"State_Name"` to `"state_name"`, `"  Crop - Year  "` to `"crop_year"`, and `"Production/Yield"` to `"production_yield"`, while still validating that all canonical columns (`REQUIRED_CANONICAL_COLUMNS`) are present.

---

## Data Cleaning Decisions & Audited Accounting

The cleaning process in `clean_crop_data()` implements strict data hygiene and full audit transparency:

1. **Column Normalization:** Sanitized all header names into uniform lowercase snake_case.
2. **Missing-Value-Preserving Categorical Cleaning:** Whitespace in categorical string columns (`state_name`, `district_name`, `season`, `crop`) is stripped using `.apply(lambda x: x.strip() if isinstance(x, str) else x)`. This avoids the anti-pattern of `.astype(str).str.strip()`, which converts missing `NaN` values into the literal string `"nan"`.
3. **Multi-Category Anomaly Audit:** Each issue is evaluated across all observations:
   - Missing `production` rows: 3,730
   - Missing `area` rows: 0
   - Missing `crop_year` rows: 0
   - Missing or empty categorical key rows: 0
   - Invalid area rows (`area <= 0`): 0
   - Invalid production rows (`production < 0`): 0
   - Invalid crop_year rows: 0
4. **Deduplicated Removal (No Double-Counting):** All condition masks are combined via logical OR (`|`). Exactly **3,730 unique records (1.52%)** were flagged and safely excluded, ensuring zero double-counting.
5. **Retained Records:** Exactly **242,361 complete records** are retained.
6. **Type Casting:** `crop_year` -> `int32`, `area` -> `float64`, `production` -> `float64`, categorical keys -> `str`.

---

## Core Pandas Operations Explained

### 1. Filtering (`Boolean Indexing` & `between()`)
Filtering isolates targeted subsets of data based on vectorised boolean masks:
- **Crop Filter:** `df["crop"] == "Rice"` isolates 15,082 Rice records.
- **Season Filter:** `df["season"] == "Kharif"` isolates 94,283 monsoon records.
- **Year Range Filter:** `df["crop_year"].between(2005, 2010)` selects 83,554 records within the Five-Year Planning window.
- **Positive Yield Filter:** `df["production"] > 0` filters out failed harvests (238,838 records retained, 3,523 zero-yield rows excluded).
- **Composite Intersection:** Chaining masks with bitwise `&` isolates exactly 2,339 records.

### 2. GroupBy & Named Aggregations (`pd.NamedAgg`)
Aggregations use `groupby()` paired with `pd.NamedAgg` to generate clean, unflattened column names:
- **State and Crop Output:** Aggregates total production, area, and record count.
- **District Output with State Disambiguation:** Districts are aggregated by `["state_name", "district_name"]`. This prevents accidental collisions between identically named districts existing in different states (e.g. *Bilaspur* in Chhattisgarh vs Himachal Pradesh; *Pratapgarh* in Uttar Pradesh vs Rajasthan; *Hamirpur* in UP vs Himachal Pradesh).
- **Seasonal Distribution:** Summarizes seasonal production and area patterns.
- **Cumulative Recorded Crop Area:** Explicitly documented as the cumulative sum of recorded crop-area observations across all years, seasons, crops, and districts (gross recorded crop area), rather than India's net geographical cultivated land area.

### 3. Relational Decomposition & Merge (`pd.merge()` with `validate="1:1"`)
The dataset was decomposed into two normalized entity-fact tables sharing the composite business key `['state_name', 'district_name', 'crop_year', 'season', 'crop']`:
- **`production_facts`**: Composite keys + `production` (shape: 242,361 × 6)
- **`area_facts`**: Composite keys + `area` (shape: 242,361 × 6)

Pre-merge uniqueness checks confirmed that the composite key is 100% unique across all rows in both tables. Merging with `how="inner"` and `validate="1:1"` formally verified bijective correspondence, reconstructing the complete 242,361-row dataset without data loss or row duplication.

### 4. Pivot Tables (`pivot_table()`)
`pivot_table()` reorganizes multi-dimensional data into a cross-tabulation. Here, the top 5 nationwide crops serve as row indices, agricultural seasons serve as column headers, and total production is aggregated with row/column `Total` margins and `fill_value=0.0`.

### 5. List Comprehensions vs Lambda Functions vs Vectorisation
- **List Comprehensions:** Idiomatic and performant for metadata introspection (e.g. `[col.upper() for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]`).
- **Lambda with `.apply()`:** Suitable for element-wise custom categorization along a single Series (e.g. assigning scale tiers `Micro`, `Small`, `Medium`, `Commercial`).
- **Vectorisation:** Multi-column math (e.g. `yield = production / area`) should strictly use native NumPy/Pandas vectorisation (`df["production"] / df["area"]`). Vectorised operations execute in compiled C/Fortran routines, operating orders of magnitude faster than Python bytecode loops triggered by row-wise `.apply(..., axis=1)`.

---

## File Format Benchmark & Rigorous Round-Trip Validation

Both exports were generated from the cleaned dataset (242,361 rows × 7 columns) and benchmarked:

| Format | Engine / Compression | File Size (Bytes) | File Size (KB) | File Size (MB) | Compression Ratio | Space Savings |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: |
| **CSV** | Plain Text UTF-8 | 13,508,094 | 13,191.50 KB | 12.88 MB | 1.00x (Baseline) | 0.00% |
| **Parquet** | PyArrow (Snappy) | 1,584,589 | 1,547.45 KB | 1.51 MB | **8.52x** | **88.27%** |

### Rigorous Equivalence Verification
Rather than relying solely on matching shapes or production sums, `export_and_compare_formats()` executes comprehensive validation:
1. **Column Order & Names:** Asserts that reloaded columns exactly match the original cleaned DataFrame in name and position.
2. **Row Count & Value Alignment:** Asserts row count equality (242,361 rows).
3. **Data Type Fidelity:** Validates that Parquet restores exact native types (`int32`, `float64`, `str`).
4. **Explicit CSV Dtype Handling:** Passes explicit dtype dictionary (`dtype={"crop_year": "int32", ...}`) during CSV reload to prevent bitwidth inference drift.
5. **Full Frame Equality:** Executes `pandas.testing.assert_frame_equal(reloaded, original, check_exact=False, rtol=1e-5, atol=1e-5, check_dtype=True)` on both reloaded files, asserting complete value and index alignment within floating-point tolerance.

---

## Actual Results and Agricultural Observations

### Top 5 Agricultural Producing Crops Nationwide

| Crop | Total Production (Tonnes / Counting Units) | Primary Season |
| :--- | ---: | :--- |
| **Coconut** | 129,981,629,216.29 | Whole Year (Plantation) |
| **Sugarcane** | 5,535,681,525.92 | Kharif & Whole Year |
| **Rice** | 1,605,470,383.37 | Kharif, Winter, Autumn |
| **Wheat** | 1,332,825,656.80 | Rabi |
| **Potato** | 424,826,343.86 | Rabi & Whole Year |

### Seasonal Breakdown Summary

| Season | Total Records | Cumulative Area (ha) | Mean Production (Tonnes) | Total Production (Tonnes) |
| :--- | ---: | ---: | ---: | ---: |
| **Whole Year** | 56,127 | 254,649,380.00 | 2,395,012.00 | 134,424,800,000.00 |
| **Kharif** | 94,283 | 1,403,367,000.00 | 42,743.34 | 4,029,970,000.00 |
| **Rabi** | 66,160 | 947,909,100.00 | 31,011.00 | 2,051,688,000.00 |
| **Winter** | 6,050 | 219,597,900.00 | 71,826.42 | 434,549,800.00 |
| **Summer** | 14,811 | 75,314,110.00 | 11,522.38 | 170,657,900.00 |
| **Autumn** | 4,930 | 48,069,090.00 | 13,065.67 | 64,413,770.00 |

### Top 5 State-Qualified Agricultural Producing Districts

1. **Kerala — Kozhikode:** 1.528 × 10^10 units
2. **Kerala — Malappuram:** 1.452 × 10^10 units
3. **Kerala — Thiruvananthapuram:** 1.002 × 10^10 units
4. **Kerala — Thrissur:** 9.924 × 10^9 units
5. **Kerala — Kannur:** 9.783 × 10^9 units

*(Note: High aggregate production figures in Kerala districts reflect coconut counting units, where yields are enumerated per thousand nuts rather than weight in metric tonnes).*

### Cumulative Recorded Crop Area vs Net Land Area
- **Cumulative Recorded Crop Area:** **2,948,906,741.25 hectares**
- **Interpretation:** This represents the gross sum of all crop-level area observations across all seasons, crops, districts, and years in the dataset (gross recorded crop area). Because multiple crops are planted sequentially on the same parcel of land across cropping seasons and across multiple historical years (1997–2015), this metric must NOT be confused with India's net geographical cultivated land area (which is approximately 140 million hectares).

---

## Evidence

Execution artifacts and validation outputs are documented in the `evidence/` directory:
- `01_pipeline_execution.txt`: Output log from `pandas_fundamentals.py`.
- `02_data_validation.txt`: Full test output from `data_validation.py`.
