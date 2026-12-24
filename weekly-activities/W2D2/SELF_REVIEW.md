# W2D2 — Self-Review & Quality Assurance Checklist

## 1. Requirement & Implementation Checklist

- [x] **Missingness inspection:** Audited `df.isnull().sum()` across all `8` raw columns (`study_hrs=8`, `study_mode=5`, `optional_notes=50`).
- [x] **Strict `>` 40% column drop:** Dropped `optional_notes` (`50/80 = 62.5% > 40%`), preserving columns $\le 40\%$.
- [x] **Type-aware imputation:** Imputed numerical `study_hrs` by median (`4.55`) and categorical `study_mode` by mode (`Group_Study`), with `"Unknown"` fallback for all-null categorical columns and explicit `ValueError` for all-null numeric columns.
- [x] **Edge-case guards & immutability:** Preserved original DataFrame; validated empty inputs, boolean/out-of-range `drop_threshold`, and verified `0` remaining missing values.
- [x] **Target leakage note:** Explicitly documented that `grade` is derived from `final_score` and must not be used as an independent predictor.
- [x] **Outputs & dual CSV export:** Generated `data/cleaned_dataset.csv`, `data/processed/cleaned_dataset.csv` (`80 x 7`, identical), `data/processed/cleaning_report.json`, and 2 high-DPI plots in `evidence/plots/`.

## 2. Testing, Notebook & Evidence Checklist

- [x] **Unit & integration tests:** `python -m pytest -v` passed **`11/11`** tests (`0` warnings) using `tmp_path` isolation for end-to-end tests.
- [x] **Validation suite:** `python -m src.data_validation` passed **`7/7`** checks (raw schema, CSV parity, grade-score consistency, JSON report, 2 Pillow plots, notebook integrity).
- [x] **Executed notebook:** `notebooks/missing_data_handling.ipynb` executed end-to-end via `nbclient` (`9` cells, `4` code cells, sequential `[1..4]`, `0` errors).
- [x] **Terminal execution logs:** Saved genuine UTF-8-BOM execution outputs in `evidence/01_pipeline_execution.txt`, `evidence/02_validation_results.txt`, and `evidence/03_pytest_results.txt`.

## 3. Pending User Actions (CIA Reviews, Desktop Screenshots, Git)

- [ ] **VS Code desktop screenshots:** Pending user capture inside VS Code terminal if visual desktop screenshots are desired alongside `evidence/*.txt` logs.
- [ ] **CIA Full Stack Mentor Mode reviews (`W2D2_CIA_review_interaction_1.md` & `W2D2_CIA_review_interaction_2.md`):** Pending user's two live CIA interactions; ready-to-use review prompts prepared in [`evidence/CIA_review_requests.md`](evidence/CIA_review_requests.md).
- [ ] **Git staging & commits:** Pending user approval and CIA completion before running `git add` / `git commit` / `git push`.
