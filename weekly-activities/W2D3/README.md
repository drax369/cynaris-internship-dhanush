# W2D3 — Feature Engineering

## 1. Overview & Objective

This activity implements a reproducible, zero-denominator-safe, and leakage-free **Feature Engineering** pipeline for **Week 2 Day 3 (W2D3)** of the Cynaris Solutions AI/ML Internship. Starting from the cleaned student dataset produced in [`../W2D2/data/cleaned_dataset.csv`](../W2D2/data/cleaned_dataset.csv) (`80` rows $\times$ `7` columns, `0` missing values), the pipeline creates six new predictor features exclusively from input attributes, reruns Exploratory Data Analysis (EDA) before and after feature creation, exports `data/engineered_dataset.csv` (`80` rows $\times$ `13` columns) and `data/processed/feature_engineering_summary.json`, and verifies every invariant through `pytest` and automated validation checks.

---

## 2. Lesson Title vs. Deliverable Mismatch (SMOTE Notice)

While the portal lesson title references *SMOTE and Imbalanced Data*, the actual project deliverable requires **feature engineering** on the student-performance dataset whose primary target `final_score` is continuous (`28.5` to `100.0`). Because **SMOTE (Synthetic Minority Over-sampling Technique)** operates on discrete imbalanced class labels in classification tasks and is mathematically inapplicable to continuous regression targets, SMOTE was intentionally **not** applied here. Instead, the mismatch is documented transparently across `README.md`, `SELF_REVIEW.md`, `feature_engineering.ipynb`, and `feature_engineering_summary.json`.

---

## 3. Dataset & Engineered Feature Definitions

- **Input:** `../W2D2/data/cleaned_dataset.csv` (`80 x 7`, snapshotted locally at `data/raw/cleaned_dataset.csv`).
- **Output:** `data/engineered_dataset.csv` and `data/processed/engineered_dataset.csv` (`80 x 13`, `0` missing values).
- **Target Leakage Safeguard:** Neither `final_score` nor `grade` (which is binned directly from `final_score`) is used in any engineered predictor formula.

| Engineered Feature | Mathematical Definition | Zero-Denominator / Safety Guard | Why It Matters |
| :--- | :--- | :--- | :--- |
| `has_zero_assignments` | `1` if `assignments == 0` else `0` | Prevents silent confounding | Preserves structural distinction for the `10` students with `0` assignments when dividing by `max(assignments, 1)`. |
| `study_hrs_per_assignment` | `study_hrs / max(assignments, 1)` | Clips denominator at `1.0` | Measures weekly study hours allocated per completed assignment (`r = +0.2762` with `final_score`). |
| `workload_efficiency_index` | `study_hrs * (assignments + 1)` | `+1` offset avoids `0` collapse | Captures multiplicative engagement combining study hours and assignment volume (`r = +0.4466`). |
| `prep_intensity_score` | `0.5 * (study_hrs / 8.0) + 0.5 * (midterm / 100.0)` | Bounded in `[0, 1]` | Normalized readiness index blending study effort and midterm score (`r = +0.9239`). |
| `midterm_per_study_hr` | `midterm / study_hrs` | Guarded (`study_hrs > 0` enforced) | Captures exam score efficiency per study hour (`r = -0.2432`). |
| `is_collaborative_study` | `1` if `study_mode == "Group_Study"` else `0` | Explicit string match | Binary collaborative study indicator without adding target leakage (`r = +0.1849`). |

*(No unsupported variables such as attendance were invented because no attendance column exists in the dataset.)*

---

## 4. Folder Structure

```text
weekly-activities/W2D3/
├── README.md
├── SELF_REVIEW.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── cleaned_dataset.csv
│   ├── engineered_dataset.csv
│   └── processed/
│       ├── engineered_dataset.csv
│       └── feature_engineering_summary.json
├── evidence/
│   ├── 01_pipeline_execution.txt
│   ├── 02_validation_results.txt
│   ├── 03_pytest_results.txt
│   ├── CIA_review_requests.md
│   └── plots/
│       ├── engineered_distributions.png
│       ├── correlation_before_after.png
│       └── feature_target_relationships.png
├── notebooks/
│   └── feature_engineering.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── eda_comparison.py
│   ├── visualizations.py
│   ├── data_validation.py
│   └── main.py
└── tests/
    ├── __init__.py
    ├── test_feature_engineering.py
    └── test_validation.py
```

---

## 5. Execution & Testing Commands

From `weekly-activities/W2D3/` with `.venv` active:

```powershell
python -m src.main
python -m src.data_validation
python -m src.data_validation --execute-notebook
python -m pytest -v
```

---

## 6. Actual Results & Visual Evidence

- **`python -m src.main`:** Exit code `0` (`5/5` artifact checks passed); `80 x 7` $\to$ `80 x 13`, `0` nulls, all numerical features finite.
- **`python -m src.data_validation`:** Exit code `0` (`6/6` checks passed, including executed notebook `feature_engineering.ipynb`: `9` cells, `4` code cells, counts `[1..4]`, `0` errors).
- **`python -m pytest -v`:** Exit code `0` (`7/7` tests passed, with `2` non-blocking upstream Seaborn/Matplotlib `MatplotlibDeprecationWarning` notices from `seaborn/categorical.py:700` regarding Matplotlib 3.11's `vert: bool` deprecation slated for 3.13; left unsuppressed).
- **Plots:** [`engineered_distributions.png`](evidence/plots/engineered_distributions.png), [`correlation_before_after.png`](evidence/plots/correlation_before_after.png), [`feature_target_relationships.png`](evidence/plots/feature_target_relationships.png).

---

## 7. Viva Questions & Answers

1. **Why were these engineered features chosen?**  
   `prep_intensity_score` combines study time and midterm exam performance on commensurate normalized scales (`r = +0.9239`); `workload_efficiency_index` and `study_hrs_per_assignment` capture effort-per-task interactions; `has_zero_assignments` preserves zero-assignment semantics; and `is_collaborative_study` isolates collaborative mode cleanly without touching `final_score` or `grade`.
2. **What was the hardest implementation challenge?**  
   Safely handling the `10` rows where `assignments == 0` without dividing by zero or distorting them into `assignments == 1` — solved by combining `max(assignments, 1)` clipping with an explicit `has_zero_assignments` indicator flag.
3. **What could be improved in a production version?**  
   Wrap deterministic feature generation inside a scikit-learn `Pipeline` alongside train-only scalers/imputers, and evaluate cross-validated Ridge/Lasso RMSE to quantify whether collinear derived features like `prep_intensity_score` improve generalization over base `study_hrs` and `midterm`.

---

## 8. Limitations

- All features derive from a small `n = 80` synthetic dataset whose additive linear target structure limits generalization claims.
- `prep_intensity_score` (`r = +0.9239`) is a linear combination of `study_hrs` and `midterm`, so downstream regularized/linear models must account for collinearity (handled via scaling & cross-validation in `W2D4`).


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W2D3.html`](evidence/CIA_review_W2D3.html) and [`evidence/CIA_review_W2D3.png`](evidence/CIA_review_W2D3.png).
- **Verified Automated Suite:** `7 passed, 2 warnings` (`pytest -v weekly-activities/W2D3/tests`); `6/6` data validation checks pass.
- **Captured Screenshots:** [`W2D3_01_pipeline_execution.png`](evidence/W2D3_01_pipeline_execution.png), [`W2D3_02_data_validation.png`](evidence/W2D3_02_data_validation.png), [`W2D3_03_pytest_results.png`](evidence/W2D3_03_pytest_results.png).
- **Pending External Action:** Live external CIA portal submissions (`evidence/CIA_review_requests.md`).
