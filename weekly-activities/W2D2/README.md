# W2D2 — Missing Data Handling

## 1. Overview & Objective

This activity implements a complete, reproducible, and type-aware **Missing Data Handling** pipeline for **Week 2 Day 2 (W2D2)** of the Cynaris Solutions AI/ML Internship. Starting from a synthetic student performance dataset (`80` rows $\times$ `8` columns) containing missing numerical values (`study_hrs`), missing categorical values (`study_mode`), and a high-missingness sparse column (`optional_notes`), the pipeline audits missingness via `df.isnull().sum()`, drops columns strictly above a `40%` threshold, imputes numerical features by median and categorical features by mode (with `"Unknown"` fallback), verifies zero remaining nulls, generates diagnostic plots, and exports cleaned outputs and JSON audit reports.

---

## 2. Dataset Details (`data/raw/sample_dataset.csv`)

| Column | Dtype | Missing Count | Missing (%) | Role & Handling Decision |
| :--- | :--- | :---: | :---: | :--- |
| `age` | `int64` | 0 | 0.00% | Numerical predictor (complete) |
| `study_hrs` | `float64` | **8** | **10.00%** | Numerical predictor $\to$ **median imputation (`4.55`)** |
| `assignments` | `int64` | 0 | 0.00% | Numerical predictor (complete) |
| `midterm` | `int64` | 0 | 0.00% | Numerical predictor (complete) |
| `final_score` | `float64` | 0 | 0.00% | Continuous regression target |
| `grade` | `str` | 0 | 0.00% | **Target-derived label** (binned from `final_score` — do NOT use as predictor for `final_score`) |
| `study_mode` | `str` | **5** | **6.25%** | Categorical predictor $\to$ **mode imputation (`Group_Study`)** |
| `optional_notes` | `str` | **50** | **62.50%** | Sparse column ($> 40\%$) $\to$ **dropped** |

**Tie-breaking observation:** In `study_mode`, `Group_Study` (`26` rows) and `Self_Study` (`26` rows) tie as the highest-frequency category (`Online` has `23`, `NaN` has `5`). `pd.Series.mode()` breaks ties lexicographically, deterministically selecting `"Group_Study"`.

---

## 3. Architecture & Folder Structure

```text
weekly-activities/W2D2/
├── README.md
├── SELF_REVIEW.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── sample_dataset.csv
│   ├── cleaned_dataset.csv
│   └── processed/
│       ├── cleaned_dataset.csv
│       └── cleaning_report.json
├── evidence/
│   ├── 01_pipeline_execution.txt
│   ├── 02_validation_results.txt
│   ├── 03_pytest_results.txt
│   ├── CIA_review_requests.md
│   └── plots/
│       ├── missingness_before_after.png
│       └── imputation_distributions.png
├── notebooks/
│   └── missing_data_handling.ipynb
├── src/
│   ├── __init__.py
│   ├── missing_data.py
│   ├── visualizations.py
│   ├── data_validation.py
│   └── main.py
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_missing_data.py
    └── test_validation.py
```

---

## 4. Implementation & Design Choices

- **Immutability:** `clean_missing_data(df, drop_threshold=0.40)` deep-copies `df` prior to mutating columns, leaving the caller's DataFrame intact.
- **Strict `>` Threshold Rule:** Columns are dropped strictly when `missing_ratio > drop_threshold` (so a column with exactly `40.0%` missingness is retained and imputed rather than dropped).
- **Boundary & Error Guards:** Rejects invalid `drop_threshold` values (outside `[0, 1]` or booleans), empty DataFrames, and entirely missing numeric columns (raising `ValueError` when retained); entirely missing categorical columns fall back to `"Unknown"`.
- **Target Leakage Safeguard:** Explicitly documents in `cleaning_report.json` that `grade` is derived directly from `final_score` via `pd.cut([0, 59, 74, 89, 100])` and must never enter predictors for `final_score`. Moreover, in train/test predictive pipelines, imputation statistics (`median`, `mode`) must be fitted strictly on `X_train` after splitting (demonstrated in `W2D1` and `W2D4`).

---

## 5. Execution & Testing Commands

From `weekly-activities/W2D2/` with `.venv` active:

```powershell
# Run end-to-end missing-data cleaning pipeline
python -m src.main

# Run automated artifact, schema, Pillow plot, and notebook validation
python -m src.data_validation
python -m src.data_validation --execute-notebook

# Run isolated pytest suite
python -m pytest -v
```

---

## 6. Actual Results

- **`python -m src.main`:** Exit code `0` (`6/6` artifact checks passed); `80 x 8` raw $\to$ `80 x 7` cleaned, `0` remaining missing values, `optional_notes` dropped (`62.5%`), `study_hrs` imputed with `4.55`, `study_mode` imputed with `'Group_Study'`.
- **`python -m src.data_validation`:** Exit code `0` (`7/7` checks passed, including executed notebook `missing_data_handling.ipynb`: `9` cells, `4` code cells, counts `[1, 2, 3, 4]`, `0` errors).
- **`python -m pytest -v`:** Exit code `0` (`11/11` tests passed, `0` warnings).

---

## 7. Generated Visual Evidence

- [`evidence/plots/missingness_before_after.png`](evidence/plots/missingness_before_after.png) — Before/after missingness percentages showing the `40%` drop threshold and `optional_notes` removal.
- [`evidence/plots/imputation_distributions.png`](evidence/plots/imputation_distributions.png) — Before/after `study_hrs` histogram and `study_mode` categorical counts.

---

## 8. Viva Questions & Cross-Reference

1. **OneHotEncoder vs. OrdinalEncoder?**  
   `OneHotEncoder` creates orthogonal binary indicator columns (`0/1`) for *nominal* categories without implied order (preventing arbitrary rank distortion), whereas `OrdinalEncoder` maps naturally *ordered* categories (`low < medium < high`) to integers preserving user-defined rank. *(Implemented and benchmarked in [`../W2D1/`](../W2D1/README.md).)*
2. **StandardScaler and the impact of outliers?**  
   `StandardScaler` relies on sample **mean** and **standard deviation**, both non-robust statistics heavily pulled by extreme tail values—compressing normal inliers into a narrow band near zero. `RobustScaler` uses **median** and **IQR**, staying invariant to moderate outliers. *(Demonstrated quantitatively in [`../W2D1/`](../W2D1/README.md) and [`../W2D4/`](../W2D4/README.md).)*
3. **What is feature leakage, and how can it be prevented?**  
   Feature leakage occurs when target-derived attributes (such as `grade`, which is binned from `final_score`) or held-out test statistics (full-dataset imputation medians/modes, scaler means, feature selection scores) influence training features. Prevent it by removing target-derived columns from `X`, splitting train/test **before** fitting preprocessing transformers, and fitting imputers/scalers/encoders strictly on `X_train`.


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W2D2.html`](evidence/CIA_review_W2D2.html) and [`evidence/CIA_review_W2D2.png`](evidence/CIA_review_W2D2.png).
- **Verified Automated Suite:** `11 passed` (`pytest -v weekly-activities/W2D2/tests`); `7/7` data validation checks pass.
- **Captured Screenshots:** [`W2D2_01_pipeline_execution.png`](evidence/W2D2_01_pipeline_execution.png), [`W2D2_02_data_validation.png`](evidence/W2D2_02_data_validation.png), [`W2D2_03_pytest_results.png`](evidence/W2D2_03_pytest_results.png).
- **Pending External Action:** Live external CIA portal submissions (`evidence/CIA_review_requests.md`).
