# W1D3 — Self-Review Checklist

## 1. Environment Setup

- [x] Python virtual environment verified (`python==3.11.9`).
- [x] NumPy installed and verified (`numpy==2.4.6`).
- [x] Jupyter Notebook and IPykernel verified (`notebook==7.6.5`, `ipykernel==7.4.0`).
- [ ] Dedicated Git branch created for W1D3 (to be verified and handled by intern).

## 2. Dataset Generation & Schema Validation

- [x] Deterministic synthetic generator created (`generate_synthetic_sensor_csv`, seed=42).
- [x] Minimum record count validation enforced (>= 126 records required for anomaly indices).
- [x] Timezone-aware UTC ISO-8601 timestamps generated (`2026-11-22T08:00:00+00:00`).
- [x] Raw telemetry preserved in `data/raw/sensor_readings_raw.csv` (150 rows).
- [x] Realistic anomalies injected: duplicates, missing numeric entries, malformed text syntax, physical outliers, and inconsistent categorical casing/whitespace.
- [x] Strict schema validation implemented (`load_sensor_dataset`):
  - [x] Rejection of empty (0-byte) files and empty headers.
  - [x] Header whitespace normalization and collision detection (e.g. `col` vs ` col `).
  - [x] Enforcement of all required telemetry columns.
  - [x] Strict rejection of unexpected extra columns (`allow_extra_columns=False`).
  - [x] Detection of row length mismatches and graceful skipping of blank rows.

## 3. Data Cleaning & Audited Normalization

- [x] Implemented three-pass deterministic duplicate resolution policy: prefers retaining a valid record over an earlier corrupted duplicate.
- [x] Implemented whitespace trimming and uppercase normalization on `device_status` (5 normalized).
- [x] Preserved genuine missing values and distinguished them from non-numeric syntax errors (4 missing values, 3 syntax errors removed).
- [x] Rejected non-finite float strings (`NaN`, `inf`, `-inf`).
- [x] Enforced physical range bounds for temperature, humidity, and pressure (6 outliers removed, multi-limit violations counted once).
- [x] Rejected unrecognized device status codes (1 invalid status removed).
- [x] Handled empty dataset inputs gracefully without division-by-zero (0.0% retention rate).
- [x] Verified non-double-counted accounting invariant: 150 initial = 16 excluded + 134 retained (89.33% retention).
- [x] Output packaged into structured NumPy arrays and 2D feature matrix (shape: 134 × 3).

## 4. NumPy Inspection & Linear Algebra

- [x] Implemented ndarray structural inspection (`shape`, `ndim`, `size`, `dtype`, `itemsize`, `nbytes`).
- [x] Implemented feature-wise descriptive statistics (mean, std, min, max, median, percentiles).
- [x] Implemented dimensional slicing, coordinate extraction, and striding.
- [x] Implemented single-condition and multi-condition boolean masking.
- [x] Implemented linear algebraic matrix operations: addition, transpose (`.T`), and matrix multiplication (`@`).
- [x] Implemented sample covariance matrix calculation via centered matrix multiplication: $(X - \mu)^T (X - \mu) / (N - 1)$.
- [x] Implemented column-wise Z-score normalization via NumPy broadcasting along `axis=0`.
- [x] Implemented safe zero-variance handling safeguarding constant columns against `NaN` and `inf` division artifacts.

## 5. Portal Playground Exercises (Implemented in Notebook)

- [x] **Exercise 1 — Create and Explore Arrays:**
  - [x] Used exact specified array: `data = np.array([23, 45, 12, 67, 34, 89, 56, 78, 90, 11])`.
  - [x] Displayed shape (`(10,)`), mean (`50.5`), population standard deviation (`ddof=0`, `28.64`), minimum (`11`), and maximum (`90`).
- [x] **Exercise 2 — Boolean Masking:**
  - [x] Reused exact same `data` array from Exercise 1.
  - [x] Calculated threshold: `threshold = data.mean()`.
  - [x] Filtered elements strictly above threshold: `above_avg = data[data > threshold]`.
  - [x] Displayed threshold (`50.50`) and filtered values (`[67, 89, 56, 78, 90]`, count: 5).
  - [x] Documented element-wise relational evaluation and boolean indexing mechanics.
- [x] **Exercise 3 — Matrix Operations:**
  - [x] Used exact supplied $2 \times 2$ matrices: $A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$ and $B = \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix}$.
  - [x] Demonstrated matrix addition: $A + B = \begin{bmatrix} 6 & 8 \\ 10 & 12 \end{bmatrix}$.
  - [x] Demonstrated matrix multiplication: $A @ B = \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}$ (verified $A @ B$, not $A @ B^T$).
  - [x] Demonstrated matrix transposition: $A^T = \begin{bmatrix} 1 & 3 \\ 2 & 4 \end{bmatrix}$.
- [x] **Exercise 4 — Broadcasting & Normalization:**
  - [x] Used reproducible $5 \times 3$ random integer matrix generated in range 10 to 99 inclusive using `np.random.default_rng(seed=42)`.
  - [x] Performed column-wise Z-score normalization along `axis=0` using original formula: $X_{\text{norm}} = (X - \mu) / \sigma$.
  - [x] Explained broadcasting mechanics along `axis=0`.
  - [x] Implemented separate supplementary demonstration for constant-column safe zero-variance normalization.

## 6. Code Quality & Standards

- [x] Followed PEP 8 conventions.
- [x] Used modular architecture across `data_loader.py`, `data_cleaning.py`, `data_inspection.py`, and `main.py`.
- [x] Added strict type hints across all function signatures.
- [x] Used descriptive variable and function names.
- [x] Added comprehensive docstrings and engineering comments.
- [x] Used `pathlib.Path` for working-directory-independent relative path resolution.
- [x] Avoided hardcoded machine-specific absolute paths.
- [x] Exported clean CSV with high precision (4 decimal places) and verified round-trip reload within 1e-4 tolerance.
- [x] Maintained minimal dependencies (`numpy`, `notebook`, `ipykernel`).
- [x] Transparently documented the scope note regarding the AI/ML 2M stack.

## 7. Notebook Execution

- [x] Created `notebooks/data_loading_cleaning_inspection.ipynb`.
- [x] Imported logic from `src` modules rather than copy-pasting implementations.
- [x] Executed notebook sequentially from beginning to end with zero errors using `nbclient` (24 cells, 11 code cells, execution counts 1–11).
- [x] Verified all outputs, tables, slicing views, masking counts, covariance, and formatted print statements are rendered.

## 8. Validation and Testing

- [x] Implemented dedicated automated test suite in `src/data_validation.py`.
- [x] Executed all 51 automated test checks across 4 categories:
  - [x] **Category 1: Dataset Loading & Schema Validation (12 tests)**
    - [x] Test 1.1: Normal Dataset Loading
    - [x] Test 1.2: Missing Required Column Rejection
    - [x] Test 1.3: Duplicate Headers Rejection
    - [x] Test 1.4: Header Collision via Whitespace Trimming
    - [x] Test 1.5: Malformed Row Length Rejection
    - [x] Test 1.6: Empty File Handling
    - [x] Test 1.7: Blank Rows Gracefully Skipped
    - [x] Test 1.8: Strict Additional-Column Rejection
    - [x] Test 1.9: Generator Minimum Records Validation
    - [x] Test 1.10: UTF-8 BOM CSV Loading Support
    - [x] Test 1.11: Generator Invalid Argument Types Rejection
    - [x] Test 1.12: Permissive Schema Extra-Column Policy
  - [x] **Category 2: Data Cleaning & Record-Level Audit (13 tests)**
    - [x] Test 2.1: Missing Numeric Values Detection
    - [x] Test 2.2: Malformed Syntax Values Detection
    - [x] Test 2.3: NaN and Infinite Float Rejection
    - [x] Test 2.4: Duplicate Detection on Standard Dataset
    - [x] Test 2.5: Duplicate ID Resolution (Invalid First, Valid Second)
    - [x] Test 2.6: Duplicate ID Resolution (Valid First, Invalid Second)
    - [x] Test 2.7: Duplicate ID Resolution (Two Valid Records Sharing ID)
    - [x] Test 2.8: Blank and Whitespace-Only Record ID Rejection
    - [x] Test 2.9: Invalid Device Status Rejection
    - [x] Test 2.10: Multiple Out-of-Range Fields Single Count
    - [x] Test 2.11: Empty Input Safe Handling
    - [x] Test 2.12: Record-Level Audit Accounting Invariant
    - [x] Test 2.13: All Retained Timestamps UTC Timezone Validation
  - [x] **Category 3: NumPy Array Operations & Linear Algebra (20 tests)**
    - [x] Test 3.1: Array Metadata Inspection
    - [x] Test 3.2: Descriptive Statistics Calculation
    - [x] Test 3.3: Slicing and Indexing
    - [x] Test 3.4: Boolean Masking
    - [x] Test 3.5: Missing Required Feature Names in Masking
    - [x] Test 3.6: Feature-Name Count Mismatch in Masking
    - [x] Test 3.7: Duplicate Feature Names in Masking
    - [x] Test 3.8: Non-Numeric Array Input Rejection
    - [x] Test 3.9: Matrix Addition
    - [x] Test 3.10: Exact Portal Matrix Multiplication (A @ B)
    - [x] Test 3.11: Matrix Transpose
    - [x] Test 3.12: Incompatible Multiplication Inner Dimensions
    - [x] Test 3.13: Covariance Calculation Matching np.cov
    - [x] Test 3.14: Covariance Zero-Feature Matrix Rejection
    - [x] Test 3.15: Z-Score Normalization
    - [x] Test 3.16: Constant Column Safe Normalization
    - [x] Test 3.17: Empty Array Statistics Rejection
    - [x] Test 3.18: Empty Array Normalization Rejection
    - [x] Test 3.19: Non-Finite Input Rejection (NaN, +Inf, -Inf)
    - [x] Test 3.20: Invalid Normalization Epsilon Rejection
  - [x] **Category 4: Export Artifacts & Round-Trip Validation (6 tests)**
    - [x] Test 4.1: Cleaned CSV File Existence
    - [x] Test 4.2: Cleaned CSV Schema Reloading
    - [x] Test 4.3: Strict Absolute Round-Trip Equivalence
    - [x] Test 4.4: JSON Summary File Validity
    - [x] Test 4.5: JSON Summary Counts Consistency
    - [x] Test 4.6: JSON Paths Portability
- [x] Verified 100% test pass rate (51 / 51 passed).

## 9. Output and Evidence

- [x] Generated raw telemetry in `data/raw/sensor_readings_raw.csv` (150 records, seed 42).
- [x] Generated cleaned data in `data/processed/sensor_readings_cleaned.csv` (134 records, 4-decimal float precision).
- [x] Generated JSON audit report in `data/processed/cleaning_summary.json` (portable POSIX path).
- [x] Captured pipeline execution log in `evidence/01_pipeline_execution.txt` (UTF-8 with BOM, exit code 0).
- [x] Captured validation test log in `evidence/02_data_validation.txt` (UTF-8 with BOM, 51 / 51 passed).

## 10. AI Usage and Review (Pending Intern Action)

- [ ] Complete CIA interaction using Full Stack Mentor Mode (to be handled by intern).
- [ ] Review W1D3 implementation with CIA mentor.
- [ ] Save CIA review screenshots to `evidence/` (to be handled by intern).

## 11. Git Workflow (Pending Intern Action)

- [ ] Review staged changes before committing (to be handled by intern).
- [ ] Complete descriptive Git commits (to be handled by intern).
- [ ] Push feature branch to GitHub (to be handled by intern).
- [ ] Create or update pull request on GitHub (to be handled by intern).

## 12. Engineering Verification (W1D3 Technical Implementation Complete; Final Delivery Pending Intern CIA/Git Actions)

- [x] Main pipeline script `src/main.py` executed cleanly with deterministic raw regeneration.
- [x] Test suite `src/data_validation.py` passed (51 / 51 across all 4 categories).
- [x] Notebook executed end-to-end without errors (24 cells, 11 code cells).
- [x] Evidence logs regenerated and verified for clean UTF-8 rendering.
- [x] No modifications made to W1D1, W1D2, or root configuration files.
- [x] No unauthorized Git commands executed.
- [ ] Complete CIA mentor review and GitHub PR workflow (to be completed by intern).
