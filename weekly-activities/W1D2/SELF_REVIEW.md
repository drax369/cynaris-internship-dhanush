# W1D2 — Self-Review Checklist

## 1. Environment Setup

- [x] Python virtual environment verified.
- [x] Pandas installed and verified (`pandas==3.1.1`).
- [x] PyArrow installed and verified (`pyarrow==26.0.1`).
- [x] Jupyter Notebook and IPykernel verified.
- [ ] Dedicated Git branch created for W1D2 (to be handled by intern).

## 2. Dataset Acquisition & Integrity

- [x] Acquired official Government of India crop production dataset (1997–2015).
- [x] Preserved raw dataset under `data/raw/crop_production.csv` (15,316,741 bytes, 246,091 records).
- [x] Documented official data source, attribution, and license (GODL India).
- [x] Inspected raw CSV headers prior to transformations (`State_Name`, `District_Name`, `Crop_Year`, `Season`, `Crop`, `Area`, `Production`).
- [x] Avoided fabricating or silently substituting any records.

## 3. Implementation of Code Review Corrections

### A. General Column Normalization
- [x] Implemented dedicated `normalize_column_name()` function.
- [x] Converts column headers to lowercase snake_case.
- [x] Strips irregular whitespace, hyphens, slashes, and punctuation.
- [x] Validates that all canonical columns (`REQUIRED_CANONICAL_COLUMNS`) are present.

### B. Audited Data Cleaning & Categorical NaN Preservation
- [x] Replaced `.astype(str).str.strip()` with missing-value-preserving categorical string trimming (`.apply(lambda x: x.strip() if isinstance(x, str) else x)`).
- [x] Verified genuine missing `NaN` values are preserved and NOT converted into the literal string `"nan"`.
- [x] Implemented transparent, multi-category anomaly audit reporting:
  - Missing production: 3,730
  - Missing area: 0
  - Missing crop-year: 0
  - Missing categorical keys: 0
  - Invalid area (<= 0): 0
  - Invalid production (< 0): 0
- [x] Excluded records using a unified logical OR mask (3,730 unique records / 1.52%) to eliminate double-counting.
- [x] Retained 242,361 clean records with explicit type casting.

### C. Filtering
- [x] Implemented selected crop filter (`Rice`: 15,082 records).
- [x] Implemented selected season filter (`Kharif`: 94,283 records).
- [x] Implemented selected year range filter (`2005` to `2010`: 83,554 records).
- [x] Implemented positive production filter (`production > 0`: 238,838 records).
- [x] Implemented combined multi-condition filter (2,339 records).
- [x] Added detailed comments explaining boolean indexing and vectorised masking.

### D. GroupBy with State-District Disambiguation & Cumulative Area
- [x] Updated district-level aggregation from grouping only by `district_name` to grouping by `["state_name", "district_name"]`.
- [x] Disambiguated homonymous districts across states while preserving total production, area, and descending ranking.
- [x] Renamed national area metric to `cumulative_recorded_crop_area` (2,948,906,741.25 ha).
- [x] Clearly explained that cumulative recorded crop area represents gross crop-area observations across multiple seasons, crops, districts, and years, NOT India's net geographical cultivated land area.

### E. Relational Merge
- [x] Decomposed dataset into logical tables (`production_facts` and `area_facts`).
- [x] Verified composite key uniqueness on `['state_name', 'district_name', 'crop_year', 'season', 'crop']`.
- [x] Performed inner merge with formal `validate='1:1'`.
- [x] Verified exact row count preservation (242,361 rows reconstructed).

### F. Pivot Table
- [x] Created multi-dimensional pivot table (Index: top crops, Columns: season, Values: production, Aggregation: sum).
- [x] Handled missing cells with `fill_value=0.0`.
- [x] Added row and column margin totals (`margins=True`).

### G. List Comprehensions and Lambda Functions
- [x] Demonstrated list comprehension for column selection and string casing.
- [x] Demonstrated list comprehension for pattern filtering on unique values.
- [x] Demonstrated lambda function for custom production scale categorization.
- [x] Documented architectural comparison: lambda vs vectorised C-speed operations vs named functions.

### H. Strengthened Export Round-Trip Validation
- [x] Exported cleaned dataset to CSV (13,508,094 bytes / 12.88 MB) and Parquet (1,584,589 bytes / 1.51 MB).
- [x] Documented 8.52x compression ratio (88.27% space savings) via PyArrow and Snappy.
- [x] Validated column names and column order on reloaded files.
- [x] Validated row counts and individual values.
- [x] Validated numeric values within floating-point tolerance (`rtol=1e-5`, `atol=1e-5`).
- [x] Validated Parquet data types directly.
- [x] Explicitly passed dtype mapping during CSV reload to handle bitwidth inference.
- [x] Executed `pandas.testing.assert_frame_equal()` on both CSV and Parquet against original cleaned data.
- [x] Raised informative errors if any discrepancy is detected.

## 4. Code Quality

- [x] Structured code into modular, single-responsibility functions.
- [x] Added type hints across all function signatures.
- [x] Used descriptive, meaningful variable names.
- [x] Added comprehensive module and function docstrings.
- [x] Used `pathlib.Path` for working-directory-independent path resolution.
- [x] Kept dependencies minimal (`pandas`, `pyarrow`, `numpy`, `notebook`, `ipykernel`).
- [x] Preserved existing repository coding standards from W1D1.

## 5. Notebook Execution

- [x] Updated `notebooks/pandas_fundamentals.ipynb` with all corrections.
- [x] Included markdown explanations and contextual narrative for every section.
- [x] Imported reusable logic from `src/pandas_fundamentals.py`.
- [x] Successfully executed all cells from top to bottom with zero errors.
- [x] Verified all output tables and figures are populated and readable.

## 6. Documentation & Evidence

- [x] Created comprehensive `README.md` with dataset attribution, setup instructions, and analysis.
- [x] Created `SELF_REVIEW.md` checklist.
- [x] Captured updated execution evidence in `evidence/01_pipeline_execution.txt`.
- [x] Captured updated validation evidence in `evidence/02_data_validation.txt`.

## 7. AI Usage and Review (Pending Intern Action)

- [ ] Complete CIA interaction using Full Stack Mentor Mode (to be handled by intern).
- [ ] Review `pandas_fundamentals.py` and `data_validation.py` with CIA mentor.
- [ ] Capture and record CIA review screenshots in `evidence/` (to be handled by intern).

## 8. Git Workflow (Pending Intern Action)

- [ ] Review staged changes before committing (to be handled by intern).
- [ ] Complete descriptive Git commits (to be handled by intern).
- [ ] Push feature branch to GitHub (to be handled by intern).
- [ ] Create or update pull request on GitHub (to be handled by intern).

## 9. Final Verification

- [x] Automated test suite `src/data_validation.py` executed: 9 / 9 tests passed.
- [x] Pipeline script `src/pandas_fundamentals.py` executed without errors.
- [x] Notebook executed and verified end-to-end.
- [x] W1D1 files remain untouched and unmodified.
- [x] No unauthorized Git commands executed.
