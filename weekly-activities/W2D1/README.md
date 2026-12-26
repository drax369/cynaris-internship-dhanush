# W2D1 — Feature Engineering & Encoding

## 1. Overview

This activity implements a complete, modular, reproducible, and leakage-safe **Feature Engineering & Encoding** pipeline for **Week 2 Day 1 (W2D1)** of the Cynaris Solutions AI/ML Internship. Built around a synthetic student performance dataset (`n = 80`, `seed = 7`), the project demonstrates input-only feature engineering, chronological train/test splitting prior to fitting transformations, training-set-only missing-value imputation, categorical encoding (`LabelEncoder`, `OneHotEncoder`, `OrdinalEncoder`), numerical scaling (`StandardScaler`, `MinMaxScaler`, `RobustScaler`), and univariate feature selection (`SelectKBest` with `f_regression`, `k = 5`).

---

## 2. Learning Objectives

- Apply `LabelEncoder`, `OneHotEncoder`, and `OrdinalEncoder` to categorical data and explain their mathematical and structural trade-offs.
- Apply `StandardScaler`, `MinMaxScaler`, and `RobustScaler` to numerical predictors and compare distributions before and after scaling.
- Use `SelectKBest(f_regression, k=5)` to select the top five predictors of `final_score` and interpret their statistical relevance and limitations.
- Maintain reproducible, leakage-safe preprocessing by splitting before fitting any dataset-dependent transformer and excluding target-derived columns from feature matrices.

---

## 3. Dataset Description

The dataset at [`data/raw/student_performance.csv`](data/raw/student_performance.csv) contains **80 rows** and **6 columns**:

| Column | Dtype | Missing Count | Missing (%) | Range / Categories | Role |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `age` | `int64` | 0 | 0.00% | `19` to `27` years | Numerical predictor |
| `study_hrs` | `float64` | **8** | **10.00%** | `1.1` to `8.0` hours/week (72 non-null) | Numerical predictor |
| `assignments` | `int64` | 0 | 0.00% | `0` to `9` completed | Numerical predictor |
| `midterm` | `int64` | 0 | 0.00% | `30` to `99` points | Numerical predictor |
| `final_score` | `float64` | 0 | 0.00% | `28.5` to `100.0` points | Regression target |
| `grade` | `object` / `category` | 0 | 0.00% | `F` (26), `C` (23), `B` (16), `A` (15) | Target-derived label |

---

## 4. Dataset Generation Methodology

Generated deterministically in [`src/data_loader.py`](src/data_loader.py) using `np.random.seed(7)` and `n = 80`:
- `age`, `study_hrs`, `assignments`, `midterm` sampled uniformly within integer/float bounds.
- `final_score = (study_hrs * 8 + midterm * 0.5 + Normal(0, 5)).clip(0, 100).round(1)`.
- Eight unique indices (`[77, 69, 62, 0, 79, 60, 44, 13]`) assigned `np.nan` in `study_hrs` and preserved in raw CSV without silent row deletion.
- `grade` binned from `final_score` across `[0, 59, 74, 89, 100]` into `["F", "C", "B", "A"]` (`include_lowest=True`), yielding zero missing grade labels.

**Synthetic Limitations:** Because `final_score` follows a known linear formula over `study_hrs` and `midterm` with Gaussian noise, observed feature-selection rankings validate the pipeline mechanics cleanly but do not represent real educational behavior or causal academic dynamics.

---

## 5. Project Structure

```text
weekly-activities/W2D1/
├── README.md
├── SELF_REVIEW.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── student_performance.csv
│   └── processed/
│       ├── student_performance_processed.csv
│       ├── encoding_summary.json
│       ├── scaling_summary.json
│       ├── feature_selection_summary.json
│       └── pipeline_summary.json
├── evidence/
│   ├── 01_pipeline_execution.txt
│   ├── 02_validation_results.txt
│   ├── vscode_execution_record.txt
│   ├── W2D1_CIA_review_interaction_1.md
│   ├── W2D1_CIA_review_interaction_2.md
│   ├── W2D1_pipeline_execution.png
│   ├── W2D1_pipeline_execution_final.png
│   ├── W2D1_validation_results.png
│   ├── W2D1_validation_results_final.png
│   ├── W2D1_pytest_results.png
│   ├── W2D1_pytest_results_final.png
│   └── plots/
│       ├── original_distributions.png
│       ├── standard_scaler_distributions.png
│       ├── minmax_scaler_distributions.png
│       ├── robust_scaler_distributions.png
│       ├── scaling_comparison.png
│       ├── feature_selection_scores.png
│       └── selected_features.png
├── notebooks/
│   └── feature_engineering_encoding.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── data_validation.py
│   ├── preprocessing.py
│   ├── encoding.py
│   ├── scaling.py
│   ├── feature_selection.py
│   ├── pipeline_builder.py
│   ├── visualizations.py
│   └── main.py
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_data_validation.py
    ├── test_encoding.py
    ├── test_scaling.py
    ├── test_feature_selection.py
    └── test_pipeline_builder.py
```

---

## 6. Feature Engineering Methodology & Unified Pipeline

### A. Input-Only Feature Engineering ([`src/preprocessing.py`](src/preprocessing.py))
Implemented using predictor columns only (`final_score` and `grade` are strictly excluded):
1. **`assignment_band` (Ordered Categorical):** `low` (`0–2` assignments), `medium` (`3–6`), `high` (`7+` via open upper bound `inf`, preventing unseen `> 9` inputs like `11` from becoming literal `"nan"` strings; negative/missing inputs raise `ValueError`).
2. **`age_group` (Ordered Categorical):** `19-21` (`<= 21`), `22-24` (`22–24`), `25-27` (`25+` via open upper bound `inf`, preventing unseen `> 27` inputs like `29` from becoming literal `"nan"` strings; non-positive/missing inputs raise `ValueError`).
3. **`study_hrs_was_missing` (Binary Indicator):** `1` if raw `study_hrs` was missing, `0` otherwise.
4. **`student_profile` (Nominal Categorical):** Derived **after** training-set median imputation of `study_hrs` using fixed domain cutoffs (`study_hrs >= 4.5`, `assignments >= 5`), creating four nominal groups:
   - `Intensive_Consistent` (`study_hrs >= 4.5` and `assignments >= 5`)
   - `Focused_Scholar` (`study_hrs >= 4.5` and `assignments < 5`)
   - `Task_Oriented` (`study_hrs < 4.5` and `assignments >= 5`)
   - `Light_Engagement` (`study_hrs < 4.5` and `assignments < 5`)

### B. Unified Scikit-Learn Pipeline ([`src/pipeline_builder.py`](src/pipeline_builder.py))
In addition to the step-by-step educational modules, `build_sklearn_preprocessing_pipeline(scaler=StandardScaler(), k=5)` composes a single DataFrame-compatible `sklearn.pipeline.Pipeline` (`set_output(transform="pandas")`):
1. `leakage_guard` (`TargetLeakageGuard`): fail-fast rejection of `final_score`, `grade`, and `grade_encoded`.
2. `impute_stage` (`ColumnTransformer`): fits median `SimpleImputer` strictly on training `study_hrs`, extracts `study_hrs_was_missing`, and passes `age`, `assignments`, `midterm` cleanly.
3. `feature_engineering` (`StudentFeatureEngineer`): applies input-only open-ended binning and post-imputation `student_profile` derivation.
4. `encode_and_scale` (`ColumnTransformer`): scales numerical predictors with the configured scaler (default `StandardScaler`), passes `study_hrs_was_missing`, encodes `assignment_band` and `age_group` via `OrdinalEncoder`, and encodes `student_profile` via `OneHotEncoder(handle_unknown="ignore")`.
5. `feature_selection` (`SelectKBest(score_func=f_regression, k=5)`): selects the top five predictors on training data only.

**Difference vs. Imperative Walkthrough:** The imperative educational workflow keeps `age`, `study_hrs`, `assignments`, and `midterm` unscaled for `SelectKBest` and names ordinal outputs `assignment_band_ord` / `age_group_ord`, whereas the unified pipeline applies `StandardScaler` before `SelectKBest` and preserves base column names `assignment_band` / `age_group`. Because `f_regression` is invariant to positive affine scaling, all 11 candidate F-scores and top-5 selected features match identically across both approaches.

---

## 7. Encoding Comparison and Trade-Offs

Implemented in [`src/encoding.py`](src/encoding.py) and exported to [`data/processed/encoding_summary.json`](data/processed/encoding_summary.json):

| Encoder | Applied Column(s) | Output Shape / Mapping | Trade-Offs & Proper Use Case |
| :--- | :--- | :--- | :--- |
| **`LabelEncoder`** | `grade` (target demo only) | 1D array: `{'A': 0, 'B': 1, 'C': 2, 'F': 3}` | Sorts strings lexicographically (`A=0` < `F=3`, inverting grade rank). Suitable **only for target labels**, never nominal or ordinal predictors (and `grade` is excluded from predicting `final_score`). |
| **`OneHotEncoder`** | `student_profile` (nominal) | `(64, 4)` train / `(16, 4)` test binary columns; unseen `"Unseen_Transfer_Student"` $\to [0, 0, 0, 0]$ | Eliminates false numerical magnitude/order between unrelated categories; `handle_unknown="ignore"` prevents inference crashes on unseen categories at the cost of higher dimensionality. |
| **`OrdinalEncoder`** | `assignment_band`, `age_group` (ordered) | `assignment_band`: `low=0, medium=1, high=2`; `age_group`: `19-21=0, 22-24=1, 25-27=2` | Preserves explicit, domain-justified monotonic rank in a single column per feature; assumes equal spacing between adjacent integers unless models handle non-linear thresholds. |

---

## 8. Scaling Comparison

Implemented in [`src/scaling.py`](src/scaling.py) across `['age', 'study_hrs', 'assignments', 'midterm']` using training data (`n = 64`) only:

| Scaler | Formula | Training Output Properties | Outlier Sensitivity |
| :--- | :--- | :--- | :--- |
| **`StandardScaler`** | $(x - \mu) / \sigma$ | Centered at exact `mean = 0.0`, `std = 1.0` | **Sensitive:** Mean and standard deviation inflate dramatically under extreme outliers, compressing normal inliers into a narrow band. |
| **`MinMaxScaler`** | $(x - x_{\min}) / (x_{\max} - x_{\min})$ | Bounded in `[0.0, 1.0]` on training set | **Highly sensitive:** A single outlier shifts $x_{\max}$ or $x_{\min}$, squashing nearly all normal observations near `0` or `1`. Test values below train min (e.g. `study_hrs = 1.1` vs train min `1.3`) map outside `[0, 1]` (`-0.0299`). |
| **`RobustScaler`** | $(x - \text{median}) / \text{IQR}$ | Centered at `median = 0.0`, `IQR = 1.0` | **Robust:** Relies on median and interquartile range ($Q_3 - Q_1$), leaving inlier scaling stable when isolated outliers exist (verified via isolated toy vector in `scaling_summary.json` without altering `student_performance.csv`). |

---

## 9. Feature Selection Methodology (`SelectKBest`)

Implemented in [`src/feature_selection.py`](src/feature_selection.py) using `SelectKBest(score_func=f_regression, k=5)` on an `11`-feature candidate matrix (`age`, `study_hrs`, `assignments`, `midterm`, `study_hrs_was_missing`, `assignment_band_ord`, `age_group_ord`, plus the 4 one-hot `student_profile_*` indicators). Both `final_score` and `grade` (plus `grade_encoded`) are blocked at runtime via explicit leakage assertions.

---

## 10. Data Leakage Prevention

- **How leakage occurs:** Fitting imputers, scalers, encoders, or feature selectors on the combined dataset leaks test-set summary statistics (means, medians, mins/maxes, category counts, F-scores) into training features; similarly, keeping `grade` in `X` leaks `final_score` directly because `grade` is binned from `final_score`.
- **How this pipeline prevents it:**
  1. Drops `final_score` and `grade` from candidate inputs prior to splitting (`split_train_test`).
  2. Executes `train_test_split(..., test_size=0.2, random_state=42)` **before** fitting `SimpleImputer`, `OneHotEncoder`, `OrdinalEncoder`, all three scalers, and `SelectKBest`.
  3. Fits every transformer strictly on `X_train` (`n = 64`) — verified concretely because the training-fitted `study_hrs` median (`4.70` hours) differs from the full-dataset median (`4.55` hours), and test `MinMaxScaler` minimum on `study_hrs` reaches `-0.0299` rather than `0.0`.

---

## 11. Pipeline Execution Instructions

From `weekly-activities/W2D1/` with the internship virtual environment activated:

```powershell
python -m src.main
```

---

## 12. Notebook Execution Instructions

Open and execute [`notebooks/feature_engineering_encoding.ipynb`](notebooks/feature_engineering_encoding.ipynb) sequentially from cell 1 to 9 using the `.venv` Python kernel (`Python 3.11.9`). All 17 cells (8 Markdown, 9 code) have been executed sequentially (`[1..9]`) with **0 errors**.

---

## 13. Testing & Validation Instructions

```powershell
# Run full artifact, expanded schema, JSON, Pillow image, and saved-notebook validation suite
python -m src.data_validation

# Optional: re-execute the Jupyter notebook live via nbclient during validation
python -m src.data_validation --execute-notebook

# Run isolated unit and integration pytest suite (uses tmp_path; leaves data/ and evidence/ untouched)
python -m pytest -v
```

Expanded schema checks in `validate_raw_dataset()` enforce `study_hrs > 0` (non-null), `0 <= assignments <= 9`, `0 <= midterm <= 100`, `0 <= final_score <= 100`, `19 <= age <= 27`, and `grade`-to-`final_score` consistency across `[0, 59, 74, 89, 100]` (`include_lowest=True`). `split_train_test()` validates `0 < test_size < 1` and supports `stratify_by_grade=True` (balancing `grade` strata purely for splitting while never passing `grade` as a predictor), with an automatic stratified fallback if any rare target class would otherwise be dropped from training labels.

---

## 14. Actual Execution Results

- **`python -m src.main`:** Exit code `0` (`14/14` runtime artifact checks passed; exported `80 x 19` processed CSV, 4 JSON reports, 7 300-DPI PNG plots, and verified unified sklearn pipeline parity).
- **`python -m src.data_validation`:** Exit code `0` (`15/15` validation checks passed in both default saved-notebook mode and `--execute-notebook` live `nbclient` mode).
- **`python -m pytest -v`:** Exit code `0` (`31/31` tests passed across `test_data_validation.py`, `test_encoding.py`, `test_scaling.py`, `test_feature_selection.py`, and `test_pipeline_builder.py` using shared fixtures in `tests/conftest.py` and `tmp_path` isolation). During full runs, pytest reports `44` non-blocking upstream Seaborn/Matplotlib `MatplotlibDeprecationWarning` notices (`22` per full-pipeline plot run in `seaborn/categorical.py:700` regarding Matplotlib 3.11's `vert: bool` deprecation slated for Matplotlib 3.13); warnings are intentionally kept unsuppressed and dependencies remain minimal and unchanged.

### Top-5 Selected Features (`SelectKBest(f_regression, k=5)` on `X_train`, `n=64`)

| Rank | Feature | F-Score | p-value | Train Pearson $r$ | Statistical Interpretation |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **1** | `study_hrs` | `93.1416` | `5.78e-14` | `+0.7748` | Strongest positive linear predictor of `final_score` in training split. |
| **2** | `midterm` | `47.8589` | `2.98e-09` | `+0.6600` | Second strongest positive linear association with `final_score`. |
| **3** | `student_profile_Light_Engagement` | `11.3224` | `1.32e-03` | `-0.3930` | Captures low-study/low-assignment group associated with lower `final_score`. |
| **4** | `student_profile_Task_Oriented` | `10.1126` | `2.30e-03` | `-0.3745` | Captures `< 4.5` study hours group despite `>= 5` assignments. |
| **5** | `student_profile_Focused_Scholar` | `7.1999` | `9.34e-03` | `+0.3226` | Captures `>= 4.5` study hours group associated with higher `final_score`. |

### Selected-Feature Correlation Diagnostics (`feature_selection_summary.json`)
- Pairwise Pearson correlations across the 5 selected features are computed on `X_train_selected` solely as a collinearity diagnostic (correlation never implies causation, and the top-5 univariate ranking is left unaltered).
- **Maximum off-diagonal pairwise correlation:** `|r| = 0.5456` (`r = -0.5456` between `study_hrs` and `student_profile_Task_Oriented`), followed by `study_hrs` vs. `student_profile_Focused_Scholar` (`r = +0.3989`) and `study_hrs` vs. `student_profile_Light_Engagement` (`r = -0.3973`).
- *(Note: Because `student_profile` is threshold-derived from `study_hrs`, univariate filtering selects redundant profile dummies alongside `study_hrs` rather than penalizing collinearity.)*

---

## 15. Visualization Gallery

| Visualization | Path | Description |
| :--- | :--- | :--- |
| **Original Distributions** | [`evidence/plots/original_distributions.png`](evidence/plots/original_distributions.png) | 2x2 histogram/KDE grid of unscaled training predictors with mean & median lines. |
| **StandardScaler Distributions** | [`evidence/plots/standard_scaler_distributions.png`](evidence/plots/standard_scaler_distributions.png) | Distributions centered at `mean = 0` and scaled by `std = 1`. |
| **MinMaxScaler Distributions** | [`evidence/plots/minmax_scaler_distributions.png`](evidence/plots/minmax_scaler_distributions.png) | Distributions linearly rescaled to `[0, 1]` on training data. |
| **RobustScaler Distributions** | [`evidence/plots/robust_scaler_distributions.png`](evidence/plots/robust_scaler_distributions.png) | Distributions centered at `median = 0` and scaled by IQR. |
| **Scaling Comparison Boxplots** | [`evidence/plots/scaling_comparison.png`](evidence/plots/scaling_comparison.png) | 2x2 comparative boxplots across Unscaled, Standard, MinMax, and Robust scaling. |
| **Feature Selection F-Scores** | [`evidence/plots/feature_selection_scores.png`](evidence/plots/feature_selection_scores.png) | Ranked horizontal bar chart of all 11 candidate features highlighting top 5. |
| **Top-5 Selected Features** | [`evidence/plots/selected_features.png`](evidence/plots/selected_features.png) | Regplots and binary group boxplots for the 5 selected features vs `final_score`. |

---

## 16. Viva Questions and Answers

1. **OneHotEncoder vs OrdinalEncoder?**  
   `OneHotEncoder` expands a categorical column into separate binary indicator columns (`0/1`), making it appropriate for **nominal** variables (`student_profile`) where no inherent numerical ranking exists—preventing models from assuming false order or distance between categories. `OrdinalEncoder` assigns single integer codes (`0, 1, 2, ...`) in an explicitly specified order, making it appropriate for **ordinal** variables (`assignment_band`, `age_group`) where monotonic progression is domain-meaningful.
2. **Why is StandardScaler poor with outliers?**  
   `StandardScaler` centers by the sample **mean** and scales by the sample **standard deviation**, both of which are non-robust statistics. A single extreme outlier pulls the mean toward itself and greatly inflates the standard deviation, compressing normal inlier observations into a tight cluster near zero (as demonstrated in `scaling_summary.json` where an outlier shifts inliers from `[-1.41, 0.71]` to `[-0.55, -0.45]`). `RobustScaler` uses the **median** and **interquartile range (IQR)**, remaining unaffected by extreme tail values.
3. **What is feature leakage, and how can it be prevented?**  
   Feature leakage occurs when target-derived information (such as `grade`, which is binned from `final_score`) or held-out test-set statistics (full-dataset imputation medians, scaler means/min/max, or `SelectKBest` scores computed before splitting) enter the training pipeline, producing overly optimistic offline metrics that fail in production. It is prevented by dropping target-derived columns from `X`, splitting train/test **before** any statistical computation, fitting all preprocessing transformers exclusively on `X_train`, and applying `.transform()` to `X_test`.

---

## 17. Limitations and Future Improvements

- **Synthetic Data Scope:** `n = 80` records generated from an explicit linear additive equation cannot capture complex non-linear academic interactions or real-world missingness mechanisms.
- **Univariate Redundancy:** `SelectKBest(f_regression)` ignores inter-feature correlation; incorporating multivariate embedded/wrapper selection (e.g., LassoCV or RFE inside a scikit-learn `Pipeline` + `ColumnTransformer`) is a natural next step.
- **Small Test Split Variance:** With `test_size = 0.2`, `X_test` contains `16` records (`1` missing `study_hrs`), so cross-validated evaluation (`KFold`) inside a `Pipeline` would reduce split sensitivity when moving to predictive modeling.


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; distinct from the completed external portal records `W2D1_CIA_review_interaction_1.md` and `W2D1_CIA_review_interaction_2.md`).
- **Artifacts:** [`evidence/CIA_review_W2D1.html`](evidence/CIA_review_W2D1.html) and [`evidence/CIA_review_W2D1.png`](evidence/CIA_review_W2D1.png).
- **Verified Automated Suite:** `31 passed, 44 warnings` (`pytest -v weekly-activities/W2D1/tests`).
- **Captured Screenshots:** 3 baseline + 3 final VS Code PNGs preserved in `evidence/`.
