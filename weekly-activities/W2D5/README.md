# W2D5 — End-to-End Titanic Preprocessing Pipeline

## Project Overview

This activity implements a production-style, leakage-safe preprocessing pipeline for the Titanic survival dataset (`data/raw/titanic.csv`, copied from `W1D4` without modifying `W1D4`). The entry module `preprocessing/pipeline.py` exposes `preprocess(df)` alongside a modular `ColumnTransformer` + `Pipeline` architecture that handles feature engineering, target separation without column-position assumptions, missing-value imputation, categorical one-hot encoding with unseen-category safety, numerical scaling, and model serialization.

## Learning Objectives

1. Construct an end-to-end `scikit-learn` `ColumnTransformer` + `Pipeline` combining numerical imputation/scaling and separate low/high-missingness categorical encoding.
2. Prevent target leakage by isolating `survived` regardless of column index and excluding target-proxy (`alive`) and redundant derived columns (`class`, `who`, `adult_male`, `embark_town`, `alone`).
3. Engineer domain-relevant, zero-denominator-safe features (`family_size`, `is_alone`, `has_deck`, `fare_per_person`).
4. Enforce train-only fitting via stratified `80/20` splitting prior to any transformer fit, and serialize the fitted preprocessor (`models/titanic_preprocessing_pipeline.pkl`).
5. Validate schema integrity, pipeline serialization round-trips, plots, and Jupyter notebook execution with automated tests.

## Folder Structure

```text
W2D5/
├── README.md
├── SELF_REVIEW.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── titanic.csv
│   └── processed/
│       ├── titanic_train_processed.csv
│       ├── titanic_test_processed.csv
│       └── titanic_pipeline_summary.json
├── evidence/
│   ├── 01_pipeline_execution.txt
│   ├── 02_validation_results.txt
│   ├── 03_pytest_results.txt
│   ├── CIA_review_requests.md
│   └── plots/
│       ├── titanic_missingness_profile.png
│       ├── titanic_engineered_features.png
│       └── titanic_numeric_scaling_comparison.png
├── models/
│   └── titanic_preprocessing_pipeline.pkl
├── notebooks/
│   └── titanic_preprocessing_pipeline.ipynb
├── preprocessing/
│   ├── __init__.py
│   └── pipeline.py
├── src/
│   ├── __init__.py
│   └── data_validation.py
└── tests/
    ├── __init__.py
    ├── test_pipeline.py
    └── test_validation.py
```

## Pipeline Architecture & Feature Engineering

### Input Schema & Missingness (`891 × 15`)
- Target column: `survived` (binary `0`: 549, `1`: 342) — located at column index 0 rather than the final column, demonstrating why positional slicing (`iloc[:, :-1]`) is unsafe.
- Raw missing counts: `age` (`177`, 19.9%), `deck` (`688`, 77.2%), `embarked` (`2`, 0.2%), `embark_town` (`2`, 0.2%).

### Target Leakage & Redundancy Safeguards
- **Excluded leakage column:** `alive` (`"yes"`/`"no"` exact 1:1 proxy of `survived`).
- **Excluded redundant duplicates:** `class` (duplicates `pclass`), `embark_town` (duplicates `embarked`), `who` / `adult_male` (derived from `sex` and `age`), `alone` (replaced cleanly by engineered `is_alone`).

### Engineered Features (Inputs Only)
- `family_size = sibsp + parch + 1`
- `is_alone = (family_size == 1)`
- `has_deck = deck.notna().astype(int)`
- `fare_per_person = fare / max(family_size, 1)` (guards against zero division)

### `ColumnTransformer` Branches
1. **Numeric (`9` features: `pclass`, `age`, `sibsp`, `parch`, `fare`, `family_size`, `is_alone`, `has_deck`, `fare_per_person`):** `SimpleImputer(strategy="median")` → `StandardScaler()`.
2. **Low-missingness Categoricals (`sex`, `embarked`):** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
3. **High-missingness Categorical (`deck`):** `SimpleImputer(strategy="constant", fill_value="Unknown")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

Output space after train-only fit: `22` transformed features (`(712, 22)` train, `(179, 22)` test, `0` remaining missing values).

## Downstream Baseline Check (Leakage-Free Verification)

Using `LogisticRegression(max_iter=1000, random_state=42)` wrapped inside `Pipeline` with 5-fold `StratifiedKFold` exclusively on the 712 training rows and evaluated once on the 179 held-out test rows:
- 5-fold Train CV Accuracy: `0.7964 ± 0.0180`
- 5-fold Train CV ROC-AUC: `0.8592`
- Holdout Test Accuracy: `0.8156`
- Holdout Test ROC-AUC: `0.8465`

## Execution Instructions

Run from `weekly-activities/W2D5/`:

```powershell
# 1. End-to-end preprocessing workflow
..\..\.venv\Scripts\python.exe preprocessing/pipeline.py

# 2. Automated validation suite
..\..\.venv\Scripts\python.exe -m src.data_validation

# Optional: live notebook re-execution check
..\..\.venv\Scripts\python.exe -m src.data_validation --execute-notebook

# 3. Unit and integration tests
..\..\.venv\Scripts\python.exe -m pytest -v
```

*(If running from the main worktree alongside the sibling venv used during development, point Python to the configured `.venv\Scripts\python.exe`.)*

## Known Non-Blocking Warnings

`pytest` reports `2` non-blocking upstream `MatplotlibDeprecationWarning` notices inside `seaborn/categorical.py:700` (`vert: bool` deprecated in Matplotlib 3.11) during `sns.boxplot` rendering in `test_end_to_end_workflow_and_pickle_roundtrip_in_tmp_path`. Warnings are intentionally preserved without suppression.


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W2D5.html`](evidence/CIA_review_W2D5.html) and [`evidence/CIA_review_W2D5.png`](evidence/CIA_review_W2D5.png).
- **Verified Automated Suite:** `11 passed, 2 warnings` (`pytest -v weekly-activities/W2D5/tests`); `8/8` data validation checks pass.
- **Captured Screenshots:** [`W2D5_01_pipeline_execution.png`](evidence/W2D5_01_pipeline_execution.png), [`W2D5_02_data_validation.png`](evidence/W2D5_02_data_validation.png), [`W2D5_03_pytest_results.png`](evidence/W2D5_03_pytest_results.png).
- **Pending External Action:** Live external CIA portal submissions (`evidence/CIA_review_requests.md`).
