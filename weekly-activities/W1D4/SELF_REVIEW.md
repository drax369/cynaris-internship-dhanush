# W1D4 — Self-Review & Quality Assurance Checklist

## 1. Requirement Verification Matrix

| Requirement | Implementation Module / Artifact | Status | Verification Evidence |
| :--- | :--- | :--- | :--- |
| **Strict Directory Scope** | `weekly-activities/W1D4/` | **PASSED** | Only files in `W1D4/` modified. Zero mutations to W1D1, W1D2, W1D3, or repository-root configuration. |
| **Dataset Ingestion & Immutability** | `src/data_loader.py` | **PASSED** | Loaded benchmark Titanic passenger dataset from Seaborn repository into `data/raw/titanic.csv` (891 rows, 15 columns). Deep copy preserves raw immutability. |
| **Required Pandas Operations** | `src/eda_analysis.py`, Notebooks | **PASSED** | Explicitly executed and preserved outputs for `df.describe()`, `df.info()`, `df.isnull().sum()`, `df.dtypes`, `df.shape`, and `df.duplicated().sum()`. |
| **Audited Missing Value Handling** | `src/data_cleaning.py` | **PASSED** | - `age` (177 missing, 19.87%): Conditional median imputation by `(pclass, sex)` + `age_was_missing` indicator.<br>- `embarked` / `embark_town` (2 missing, 0.22%): Modal port (`'S'`) imputation.<br>- `deck` (688 missing, 77.22%): Preserved recording pattern, created `has_deck` boolean and `'Unknown'` in `deck_imputed`. |
| **Duplicate Profile Documentation** | `src/data_cleaning.py` | **PASSED** | 107 duplicate feature profiles across 15 recorded attributes audited. Documented that without unique passenger IDs, they cannot be confirmed as distinct passengers or duplicate entries; preserved to avoid arbitrary row exclusion. |
| **Feature Engineering** | `src/data_cleaning.py` | **PASSED** | Created `family_size`, `is_alone`, `family_category`, `age_group` (mathematical intervals matching fractional ages), `fare_band` (audited 4 quartile cuts), `has_deck`, `deck_imputed`, `age_was_missing`. |
| **Continuous vs Discrete Distributions** | `src/visualizations.py` | **PASSED** | - Continuous (`age`, `fare`): Histograms with KDE curves (`dist_age.png`, `dist_fare.png`).<br>- Discrete (`sibsp`, `parch`, `family_size`): Count-based bar charts with survival overlays (`dist_sibsp.png`, `dist_parch.png`, `dist_family_size.png`). |
| **Top-10 Categorical Frequency Analysis** | `src/visualizations.py`, `src/eda_analysis.py` | **PASSED** | Reusable `plot_top_categories()` function selecting the top-10 most frequent categories (or all if $\le 10$) across 9 features (`pclass`, `sex`, `who`, `embark_town`, `deck_imputed`, `family_category`, `age_group`, `fare_band`, `survived`). |
| **Five Corrected Empirical Observations** | `src/eda_analysis.py`, `README.md` | **PASSED** | Separated each observation into: (1) Measured finding, (2) Statistical significance / relevance, and (3) Limitations & possible interpretations. Avoided unsupported causal claims. |
| **EDA Narrative (~200 Words)** | `src/eda_analysis.py`, `README.md` | **PASSED** | Rigorous narrative synthesizing findings, quality challenges, cleaning decisions, and observational limitations. Explicitly documents expansion from 15 raw to 23 cleaned columns. Word count: **exactly 211 words** (target 190–220 words). |
| **Terminology Compliance** | All files in `W1D4/` | **PASSED** | Replaced inaccurate occurrences of "Titanic telemetry dataset" with "Titanic passenger dataset". Verified 0 occurrences in source and narrative. |
| **Jupyter Notebook Execution** | `notebooks/titanic_exploratory_data_analysis.ipynb` | **PASSED** | Executed end-to-end via `nbclient` using internship `.venv` interpreter (`cynaris-w1d1`). 22 cells, 13 code cells, sequential counts 1–13, zero errors. |
| **Companion Starter Notebook** | `notebooks/student_starter_exercise.ipynb` | **PASSED** | Preserves Cynaris portal student starter exercise cleanly separated from real-world data analysis. 11 cells, 5 code cells, sequential counts 1–5, zero errors. |
| **Requirements Specification** | `requirements.txt` | **PASSED** | Minimal specification (`pandas`, `numpy`, `matplotlib`, `seaborn`, `notebook`, `ipykernel`). Excluded unused AI/ML stack frameworks. |
| **Automated Test Validation** | `src/data_validation.py` | **PASSED** | 35 hardened tests executed across 4 categories (Raw Ingestion: 6, Cleaning Invariants: 9, Statistical Rigor: 10, Visualizations: 10). All 35 passed (100%). |
| **Evidence Documentation** | `evidence/*.txt` | **PASSED** | Saved `01_pipeline_execution.txt` and `02_eda_validation.txt` with execution metadata headers, UTF-8 BOM (`utf-8-sig`), and zero mojibake. |
| **Git & CIA Boundary Adherence** | Repository state | **PASSED** | Zero Git mutations (`git add`, `commit`, `push`, `branch`) and zero CIA portal interactions. |

---

## 2. Notebook Execution Verification

### Primary Notebook: `titanic_exploratory_data_analysis.ipynb`
- **Total Cells:** 22
- **Markdown Cells:** 9
- **Code Cells:** 13
- **Sequential Execution Counts:** 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13
- **Execution Errors:** 0
- **Visual Output Verification:** Inline continuous histograms with KDE curves, discrete numeric count plots, Pearson correlation heatmap, and systematic top-10 categorical count plots render with high resolution and complete legends.

### Companion Notebook: `student_starter_exercise.ipynb`
- **Total Cells:** 11
- **Markdown Cells:** 6
- **Code Cells:** 5
- **Sequential Execution Counts:** 1, 2, 3, 4, 5
- **Execution Errors:** 0
- **Scope Distinction:** Clearly documented as an introductory synthetic starter exercise without misrepresenting it as real observational data.

---

## 3. Data Integrity & Validation Audit Summary

Validation suite execution results (`src/data_validation.py`):

```text
================================================================================
VALIDATION SUMMARY
================================================================================
Total Tests Executed : 35
Tests Passed         : 35
Tests Failed         : 0

>>> ALL 35 VALIDATION CHECKS PASSED SUCCESSFULLY! <<<
```

### Category Breakdown
- **Category 1: Raw Ingestion & Schema Validation:** 6 / 6 Passed
- **Category 2: Data Cleaning & Feature Engineering Invariants:** 9 / 9 Passed (Includes Age Imputation Rigor, Interval Binning, and Quartile Cut Audit)
- **Category 3: Exploratory Statistical & Observation Rigor:** 10 / 10 Passed (Includes Independent Top-10 Counts & Percentages, Tripartite Observations, and Column Expansion Narrative)
- **Category 4: Export Artifacts & Visualization Verification:** 10 / 10 Passed (Includes 891x23 Round-Trip CSV Reload, Summary JSONs, and Pillow Image Verification)

---

## 4. Visual Evidence Inventory (`evidence/plots/`)

All 15 plot artifacts verified via Pillow (`PIL.Image.open`), confirming non-zero dimensions, file existence, and non-blank status through pixel extrema variance checks:
1. `dist_age.png` (135,819 bytes) — Continuous age distribution with KDE and mean/median lines
2. `dist_fare.png` (114,754 bytes) — Continuous fare distribution showing positive skewness
3. `dist_sibsp.png` (87,839 bytes) — Discrete siblings/spouses count with survival hue
4. `dist_parch.png` (74,037 bytes) — Discrete parents/children count with survival hue
5. `dist_family_size.png` (88,065 bytes) — Discrete total family size with survival hue
6. `correlation_heatmap.png` (458,501 bytes) — 9x9 Pearson correlation heatmap
7. `count_pclass.png` (76,653 bytes) — Top-10 Ticket Class (Pclass) count by survival
8. `count_sex.png` (61,607 bytes) — Top-10 Gender count by survival
9. `count_who.png` (68,466 bytes) — Top-10 Demographic cohort count by survival
10. `count_embarked.png` (84,929 bytes) — Top-10 Embarkation port count by survival
11. `count_deck.png` (92,410 bytes) — Top-10 Cabin deck allocation count by survival
12. `count_family_category.png` (79,837 bytes) — Top-10 Family size category count by survival
13. `count_age_group.png` (84,215 bytes) — Top-10 Age group category count by survival
14. `count_fare_band.png` (81,390 bytes) — Top-10 Quartile fare band count by survival
15. `count_survived.png` (78,145 bytes) — Overall passenger survival breakdown

---

## 5. Character Encoding & Mojibake Audit

Both evidence files (`01_pipeline_execution.txt` and `02_eda_validation.txt`) were verified:
- UTF-8 with BOM signature (`0xEF 0xBB 0xBF`) confirmed present at file start.
- Programmatic scan for corruption markers (`â€”`, `Â°C`, `Î¼`, `â‰ˆ`, `Â`, `Ã`) returned 0 occurrences across all files.
- Unicode characters (em dash `—`, degree Celsius `°C`, dollar `$`) render cleanly in PowerShell and standard editors.

---

## 6. Genuine Analytical Limitations & Edge Cases

1. **Benchmark Identifier Omission:** The benchmark dataset omits `PassengerId`, `Name`, `Ticket`, and `Cabin` (except `deck`). This produces 107 exact duplicate feature profiles across the 15 recorded attributes. Without unique identifiers, they cannot be established as definitely separate individuals or definitely clerical duplicates; retaining all 891 records prevents arbitrary data deletion.
2. **Cabin Deck Missingness:** The 77.22% missingness in cabin decks reflects unknown record-collection and preservation practices rather than a confirmed theoretical missingness mechanism (such as MNAR). While an empirical survival difference is observed (66.99% for recorded vs 29.94% for missing), it should be documented as an observed association rather than a verified historical causation.
3. **Zero Fares:** Exactly 15 passenger records show a fare of $0.00 across all three classes (all male; 1 survivor). Without external archival manifests, their status (e.g. complimentary passes, company employees, or recording omissions) cannot be verified from the dataset.
4. **Observational Confounding:** While gender, class, and family size correlate strongly with survival, they represent observational statistical associations rather than direct biological or monetary causal mechanisms. Crucial behavioral variables (evacuation timing, physical mobility, language barriers) were not recorded.
