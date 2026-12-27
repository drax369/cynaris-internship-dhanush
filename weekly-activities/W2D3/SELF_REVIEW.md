# W2D3 — Self-Review & Quality Assurance Checklist

## 1. Requirement & Implementation Checklist

- [x] **Lesson-vs-deliverable mismatch documented:** Clearly documented why SMOTE (classification oversampling) was intentionally omitted on this continuous `final_score` regression dataset.
- [x] **Source inspection & chaining:** Ingested cleaned `80 x 7` dataset from `../W2D2/data/cleaned_dataset.csv` without modifying W2D2.
- [x] **Six leak-free engineered features:** Created `has_zero_assignments`, `study_hrs_per_assignment`, `workload_efficiency_index`, `prep_intensity_score`, `midterm_per_study_hr`, and `is_collaborative_study` using strictly predictor columns (`final_score` and `grade` excluded).
- [x] **Zero-denominator & invalid-input safety:** Guarded `assignments == 0` and `study_hrs <= 0` cleanly; invalid `NaN` or negative inputs raise explicit `ValueError`.
- [x] **Before vs. after EDA & visualizations:** Exported `data/engineered_dataset.csv`, `data/processed/engineered_dataset.csv` (`80 x 13`), `data/processed/feature_engineering_summary.json`, and 3 300-DPI PNG plots in `evidence/plots/`.

## 2. Testing, Notebook & Evidence Checklist

- [x] **Unit & integration tests:** `python -m pytest -v` passed **`7/7`** tests (`2` non-blocking upstream Seaborn/Matplotlib `MatplotlibDeprecationWarning` notices documented without suppression) using `tmp_path` isolation.
- [x] **Validation suite:** `python -m src.data_validation` passed **`6/6`** checks (CSV parity, finite numeric outputs, JSON schema, 3 Pillow plots, notebook integrity).
- [x] **Executed notebook:** `notebooks/feature_engineering.ipynb` executed end-to-end via `nbclient` (`9` cells, `4` code cells, sequential `[1..4]`, `0` errors).
- [x] **Terminal execution logs:** Saved genuine UTF-8-BOM outputs in `evidence/01_pipeline_execution.txt`, `evidence/02_validation_results.txt`, and `evidence/03_pytest_results.txt`.

## 3. Pending User Actions (CIA Reviews, Desktop Screenshots, Git)

- [x] **Offline technical review reference (`CIA Review — Offline Reference`):** Generated [`evidence/CIA_review_W2D3.html`](evidence/CIA_review_W2D3.html) and [`evidence/CIA_review_W2D3.png`](evidence/CIA_review_W2D3.png) (`Offline AI-Assisted Code Reviewer`; not an external CIA/Grok portal response); `7/7` tests passing (`2` upstream warnings), zero blocking defects.
- [x] **Captured terminal screenshots (`evidence/`):** Preserved genuine terminal UI screenshots (`W2D3_01_pipeline_execution.png`, `W2D3_02_data_validation.png`, `W2D3_03_pytest_results.png`) alongside `evidence/*.txt`.
- [ ] **External CIA Full Stack Mentor Mode reviews (`W2D3_CIA_review_interaction_1.md` & `W2D3_CIA_review_interaction_2.md`):** Pending user's two live external CIA portal interactions; prepared prompts available in [`evidence/CIA_review_requests.md`](evidence/CIA_review_requests.md).
- [x] **Git staging & commits (`feat/aiml-W2-dhanush`):** W2D3 implementation, preserved evidence, and offline technical review reference committed and published.
