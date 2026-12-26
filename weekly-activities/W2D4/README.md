# W2D4 — Normalisation, Scaling & Leakage-Safe Cross-Validation

## 1. Overview & Objective

This activity implements a complete, leakage-safe **Normalisation, Scaling, and Cross-Validation** workflow for **Week 2 Day 4 (W2D4)** of the Cynaris Solutions AI/ML Internship. Starting from the engineered dataset produced in [`../W2D3/data/engineered_dataset.csv`](../W2D3/data/engineered_dataset.csv) (`80` rows $\times$ `13` columns), the pipeline isolates predictor inputs from `final_score` (target) and `grade` (target-derived leak), splits `80/20` before fitting any transformer, compares `StandardScaler`, `MinMaxScaler`, and `RobustScaler`, quantifies full-dataset leakage drift, evaluates all three scalers inside a 5-fold `Pipeline`-wrapped cross-validation workflow, persists `models/scaler.pkl` and `models/preprocessing_pipeline.pkl`, and verifies every output via automated tests and notebook execution.

---

## 2. Lesson Title vs. Deliverable Scope Note

The portal lesson title covers *Train/Test Splitting & Cross-Validation*, whereas the starter deliverables specify *Normalisation & Scaling* (`notebooks/scaling.ipynb`, `models/scaler.pkl`, `docs/scaling_comparison.png`). This deliverable integrates **both**: train/test splitting prior to transformation, `KFold` cross-validation strictly inside `sklearn.pipeline.Pipeline`, explicit full-dataset leakage demonstration, and comparative scaler persistence.

---

## 3. Predictors, Target Isolation & Expected Input Schema

- **Target (`target_scaled = False`):** `final_score` (never scaled).
- **Leakage Excluded:** `grade` (binned directly from `final_score`).
- **8 Continuous Predictors Persisted in `models/scaler.pkl` (Exact Input Order):**
  `['age', 'study_hrs', 'assignments', 'midterm', 'study_hrs_per_assignment', 'workload_efficiency_index', 'prep_intensity_score', 'midterm_per_study_hr']`
- **3 Additional Predictors Handled by `models/preprocessing_pipeline.pkl`:**
  Binary `['has_zero_assignments', 'is_collaborative_study']` (passthrough) and nominal `['study_mode']` (`OneHotEncoder(handle_unknown="ignore")`).

```python
import joblib
scaler = joblib.load("models/scaler.pkl")
scaled_X = scaler.transform(df[list(scaler.feature_names_in_)])
```

---

## 4. When Each Scaler Is Appropriate

| Scaler | Transformation | Best Used When | Sensitivity & Limitations |
| :--- | :--- | :--- | :--- |
| **`StandardScaler`** | $(x - \mu) / \sigma$ | Roughly symmetric numerical features fed into linear/ridge/logistic/SVM/PCA models. | Mean and standard deviation inflate under heavy outliers. |
| **`MinMaxScaler`** | $(x - x_{\min}) / (x_{\max} - x_{\min})$ | Bounded `[0, 1]` feature ranges needed (e.g., neural nets, image/distance bounded inputs). | Highly sensitive to single min/max outliers; unseen test values outside train `[min, max]` leave `[0, 1]`. |
| **`RobustScaler`** | $(x - \text{median}) / \text{IQR}$ | Skewed features or datasets contaminated by extreme tail outliers. | Does not bound features into a fixed `[0, 1]` interval. |

---

## 5. Folder Structure

```text
weekly-activities/W2D4/
├── README.md
├── SELF_REVIEW.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── engineered_dataset.csv
│   └── processed/
│       └── scaling_report.json
├── docs/
│   └── scaling_comparison.png
├── evidence/
│   ├── 01_pipeline_execution.txt
│   ├── 02_validation_results.txt
│   ├── 03_pytest_results.txt
│   ├── CIA_review_requests.md
│   └── plots/
│       ├── scaling_comparison.png
│       ├── distributions_before_after.png
│       └── cv_comparison.png
├── models/
│   ├── scaler.pkl
│   └── preprocessing_pipeline.pkl
├── notebooks/
│   └── scaling.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── scaling_pipeline.py
│   ├── visualizations.py
│   ├── data_validation.py
│   └── main.py
└── tests/
    ├── __init__.py
    ├── test_scaling_cv.py
    └── test_validation.py
```

---

## 6. Execution & Testing Commands

From `weekly-activities/W2D4/` with `.venv` active:

```powershell
python -m src.main
python -m src.data_validation
python -m src.data_validation --execute-notebook
python -m pytest -v
```

---

## 7. Actual Results (Leakage-Safe Split `64/16`, `Ridge(alpha=1.0)`, 5-Fold CV)

| Scaler in `Pipeline` | 5-Fold CV RMSE (Train) | 5-Fold CV $R^2$ | Holdout Test RMSE (`n=16`) | Holdout Test $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| **`StandardScaler`** | `6.9514 ± 2.5783` | `0.7924` | `7.6402` | `0.8628` |
| **`MinMaxScaler`** | `7.2546 ± 2.3479` | `0.7793` | `7.7317` | `0.8595` |
| **`RobustScaler`** | `6.9448 ± 2.5303` | `0.7927` | `7.6624` | `0.8620` |

*(Evaluation note: Small differences across scalers occur because `Ridge(alpha=1.0)` L2 regularization penalizes coefficient magnitudes relative to feature variance scales; this does not mean scaling mechanically improves unregularized OLS predictions.)*

- **`python -m src.main`:** Exit code `0` (`7/7` artifact checks passed).
- **`python -m src.data_validation`:** Exit code `0` (`8/8` checks passed, including executed `notebooks/scaling.ipynb`: `9` cells, `4` code cells, `0` errors).
- **`python -m pytest -v`:** Exit code `0` (`4/4` tests passed; `32` non-blocking upstream Seaborn/Matplotlib `MatplotlibDeprecationWarning` notices from `seaborn/categorical.py:700` regarding Matplotlib 3.11's `vert: bool` deprecation slated for 3.13, left unsuppressed).

---

## 8. Viva Preparation

- **Why is train/test splitting before scaling essential?** Fitting scalers on the full dataset leaks test `mean`, `std`, `min`, and `max` into training representations (demonstrated in `scaling_report.json`), inflating offline optimism on unseen evaluation data.
- **How does `Pipeline` prevent cross-validation leakage?** Passing `Pipeline([("preprocessor", ...), ("regressor", ...)])` into `cross_validate(..., cv=5)` fits the scaler and one-hot encoder independently inside each fold's 4 training partitions before transforming the 5th validation partition.


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W2D4.html`](evidence/CIA_review_W2D4.html) and [`evidence/CIA_review_W2D4.png`](evidence/CIA_review_W2D4.png).
- **Verified Automated Suite:** `4 passed, 32 warnings` (`pytest -v weekly-activities/W2D4/tests`); `8/8` data validation checks pass.
- **Captured Screenshots:** [`W2D4_01_pipeline_execution.png`](evidence/W2D4_01_pipeline_execution.png), [`W2D4_02_data_validation.png`](evidence/W2D4_02_data_validation.png), [`W2D4_03_pytest_results.png`](evidence/W2D4_03_pytest_results.png).
- **Pending External Action:** Live external CIA portal submissions (`evidence/CIA_review_requests.md`).
