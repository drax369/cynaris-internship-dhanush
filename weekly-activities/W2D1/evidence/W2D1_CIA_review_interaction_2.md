# W2D1 — CIA Technical Code Review: Interaction 2 (Follow-Up)

**Scope Reviewed:** [`weekly-activities/W2D1/`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1)  
**Active Branch:** `feat/aiml-W2-dhanush`  
**Previous Verdict (Interaction 1):** Conditional — Changes Requested Before Final Commit  
**Independent Verification Executed:**
- `python -m pytest -v`: Exit code **`0`** (**`31 passed, 44 warnings in 20.17s`**)
- `python -m src.data_validation --execute-notebook`: Exit code **`0`** (**`15/15` checks passed**, live `nbclient` execution: `17` cells, `9` code cells, sequential counts `1..9`, `0` errors)
- `git branch --show-current` & `git status -s`: `feat/aiml-W2-dhanush`, `?? weekly-activities/W2D1/` only (all other directories clean)

---

## 1. Re-Evaluation of Interaction 1 Findings

### Finding 1 (High) — Unified `sklearn` Pipeline Composition
- **Files & Functions Inspected:** [`src/pipeline_builder.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/src/pipeline_builder.py#L57-L224) (`TargetLeakageGuard`, `StudentFeatureEngineer`, `build_sklearn_preprocessing_pipeline`), [`src/main.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/src/main.py#L196-L206), [`tests/test_pipeline_builder.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/test_pipeline_builder.py#L23-L133), [`data/processed/pipeline_summary.json`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/data/processed/pipeline_summary.json#L109-L128)
- **Status:** **Genuinely Complete**
- **Technical Assessment:** `build_sklearn_preprocessing_pipeline()` chains five DataFrame-preserving steps (`set_output(transform="pandas")`): `TargetLeakageGuard` $\to$ `impute_stage` (`ColumnTransformer` with median `SimpleImputer` + missingness flag) $\to$ `StudentFeatureEngineer` $\to$ `encode_and_scale` (`ColumnTransformer` with configurable scaler defaulting to `StandardScaler`, `OrdinalEncoder`, and `OneHotEncoder(handle_unknown="ignore")`) $\to$ `SelectKBest(f_regression, k=5)`. Step 0 fail-fast `TargetLeakageGuard` blocks target leakage *before* `ColumnTransformer` drops unselected columns.
- **Evidence:** [`test_unified_pipeline_fit_transform_and_parity`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/test_pipeline_builder.py#L23-L58) passes, confirming `(64, 5)` train / `(16, 5)` test shapes, exact feature-name parity, and `np.allclose(..., atol=1e-3)` across all 11 `f_regression` scores vs. the imperative pipeline (`pipeline_summary.json`: `"matches_imperative_selection": true`).

---

### Finding 2 (Medium) — Category Engineering Boundaries & `"nan"` String Prevention
- **Files & Functions Inspected:** [`src/preprocessing.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/src/preprocessing.py#L16-L77) (`ASSIGNMENT_BAND_BINS`, `AGE_GROUP_BINS`, `engineer_deterministic_features`), [`src/pipeline_builder.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/src/pipeline_builder.py#L94-L115), [`tests/test_data_validation.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/test_data_validation.py#L77-L102)
- **Status:** **Genuinely Complete**
- **Technical Assessment:** Upper bounds were switched to `float("inf")` (`[-1.0, 2.0, 6.0, float("inf")]` and `[0.0, 21.0, 24.0, float("inf")]`), paired with explicit guards rejecting missing (`NaN`) or negative/non-positive values (`assignments < 0`, `age <= 0`) before `.astype(str)`. Exact ordinal ranks (`low < medium < high` and `19-21 < 22-24 < 25-27`) remain intact, while unseen out-of-range test inputs like `assignments = 11` and `age = 29` map cleanly to `'high'` and `'25-27'` rather than literal `"nan"`.
- **Evidence:** [`test_category_engineering_boundaries_and_out_of_range`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/test_data_validation.py#L77-L102) and [`test_unified_pipeline_handles_unseen_categories_and_open_bounds`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/test_pipeline_builder.py#L99-L112) both pass. *(Minor note: `age = 18` would bin into `'19-21'` via open lower range `[0, 21]` if supplied to `engineer_deterministic_features`, while `validate_raw_dataset` strictly restricts training/raw records to `[19, 27]`, which is safe and consistent.)*

---

### Finding 3 (Medium) — Pytest Isolation From Live Submission Artifacts
- **Files & Functions Inspected:** [`tests/test_feature_selection.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/test_feature_selection.py#L75-L108) (`test_end_to_end_pipeline_and_artifacts_isolated`), [`tests/test_data_validation.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/test_data_validation.py#L140-L150) (`test_processed_csv_round_trip_fidelity`)
- **Status:** **Genuinely Complete**
- **Technical Assessment:** Both full-pipeline integration tests execute `run_full_pipeline(base_dir=tmp_path)` inside pytest's isolated `tmp_path` directory and validate artifacts within `tmp_path`. In addition, `test_end_to_end_pipeline_and_artifacts_isolated` captures nanosecond modification timestamps (`st_mtime_ns`) of live `data/raw/`, `data/processed/`, and `evidence/plots/` files before and after execution and asserts equality.
- **Evidence:** Both tests passed during our independent `pytest -v` run with zero mutation to live `data/` or `evidence/`.

---

### Finding 4 (Medium) — Expanded Raw Schema & Notebook Validation
- **Files & Functions Inspected:** [`src/data_validation.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/src/data_validation.py#L96-L132) (`validate_raw_dataset`) and [`src/data_validation.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/src/data_validation.py#L275-L369) (`run_all_validations`)
- **Status:** **Genuinely Complete**
- **Technical Assessment:** `validate_raw_dataset` checks finite positive `study_hrs > 0` wherever non-null, `0 <= assignments <= 9`, `0 <= midterm <= 100`, `0 <= final_score <= 100`, `19 <= age <= 27`, and exact `grade` label consistency against `pd.cut(final_score, bins=[0, 59, 74, 89, 100], labels=["F", "C", "B", "A"], include_lowest=True)`. `run_all_validations` preserves fast default saved-output checks and supports `--execute-notebook` to re-execute an in-memory copy via `nbclient`, clearly reporting the mode (`mode=saved outputs inspection` vs. `mode=live nbclient execution`).
- **Evidence:** Parameterized corruption tests in [`test_data_validation.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/test_data_validation.py#L46-L74) pass (8 cases + `(0.0, "F")` boundary check), and independent execution of `python -m src.data_validation --execute-notebook` passed `15/15`.

---

### Finding 5 (Medium/Low) — Split Safety & Target-Label Encoding Guards
- **Files & Functions Inspected:** [`src/preprocessing.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/src/preprocessing.py#L103-L157) (`split_train_test`), [`src/encoding.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/src/encoding.py#L23-L45) (`apply_label_encoding`), [`tests/test_data_validation.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/test_data_validation.py#L105-L115), [`tests/test_encoding.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/test_encoding.py#L31-L40)
- **Status:** **Genuinely Complete**
- **Technical Assessment:** `split_train_test` validates numeric non-boolean `0.0 < test_size < 1.0`, supports `stratify_by_grade=True` (using `grade` strictly for split balancing while keeping it excluded from `X_train`/`X_test`), and includes an automatic stratified fallback if any target class in `y_grade` is absent from `grade_train`. `apply_label_encoding` checks for unseen labels in `grade_test`, raising a descriptive `ValueError`, or supports `expected_classes` when fixed label vocabularies are passed.
- **Evidence:** `test_split_validation_and_stratification` and `test_label_encoder_blocks_unseen_test_class_or_uses_expected_classes` both pass.

---

### Finding 6 (Medium) — Quantitative Selected-Feature Correlation Diagnostics
- **Files & Functions Inspected:** [`src/feature_selection.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/src/feature_selection.py#L160-L216), [`data/processed/feature_selection_summary.json`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/data/processed/feature_selection_summary.json#L152-L197)
- **Status:** **Genuinely Complete**
- **Technical Assessment:** Computes the 5x5 pairwise Pearson correlation matrix across `X_train_selected` (`selected_feature_correlation_matrix`), reports `max_abs_off_diagonal_correlation` (`0.5456`, signed `r = -0.5456` between `study_hrs` and `student_profile_Task_Oriented`), preserves the exact top-5 univariate selection without cherry-picking, and explicitly labels the matrix as a non-causal collinearity diagnostic (`correlation_diagnostic_note`).
- **Evidence:** Checked against `feature_selection_summary.json` and [`test_select_k_best_selects_five_and_prevents_leakage`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/test_feature_selection.py#L45-L50) (verifying 5x5 symmetry, unit diagonal, and `[0, 1]` bounds).

---

### Finding 7 (Low) — Shared Fixtures & Edge-Case Coverage
- **Files & Functions Inspected:** [`tests/conftest.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/conftest.py#L20-L59), [`tests/test_scaling.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/test_scaling.py#L56-L68), [`tests/test_feature_selection.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/test_feature_selection.py#L53-L64), [`tests/test_data_validation.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/test_data_validation.py#L118-L150), [`tests/test_pipeline_builder.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/tests/test_pipeline_builder.py#L114-L133)
- **Status:** **Genuinely Complete**
- **Technical Assessment:** Eliminated test setup duplication cleanly via `conftest.py` (`raw_student_df`, `split_and_clean_data`, `encoding_bundle`) and added meaningful boundary assertions for `k=99 > 11` (`ValueError`), zero-variance constant-column scaling (finite `0.0` outputs across all three scalers), un-imputed `NaN` in `assign_student_profile()` (`ValueError`), processed CSV round-trip fidelity, invalid category inputs, and unseen `student_profile` strings in the unified pipeline.

---

### Finding 8 (Low) — Legacy RNG Retention & Deprecation Warning Transparency
- **Files Inspected:** [`src/data_loader.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/src/data_loader.py#L67-L69), [`README.md`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/README.md#L208-L209), [`SELF_REVIEW.md`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W2D1/SELF_REVIEW.md#L15)
- **Status:** **Genuinely Complete**
- **Technical Assessment:** Inline comment in `src/data_loader.py` accurately explains why `np.random.seed(seed)` is intentionally retained (`seed=7, n=80` task-sheet parity). The `44` upstream Seaborn/Matplotlib `MatplotlibDeprecationWarning` notices (`seaborn/categorical.py:700`, `vert: bool` deprecated in Matplotlib 3.11) are transparently documented without artificial warning filters or dependency downgrades.

---

## 2. Fresh Cross-Cutting Review

- **Data Leakage & Train/Test Contamination:** **Clean.** Split (`64/16`) occurs strictly before imputation, encoding, scaling, and `SelectKBest`. Both imperative `build_candidate_feature_matrix` and pipeline `TargetLeakageGuard` reject `final_score`, `grade`, and `grade_encoded`. Train-only median (`4.70` vs. raw `4.55`) and test `MinMaxScaler` minimum (`-0.0299`) empirically confirm test statistics do not leak.
- **Pipeline Correctness & Reproducibility:** **Clean.** Both imperative walkthrough (`src/main.py`) and unified `build_sklearn_preprocessing_pipeline()` yield identical F-scores and identical top-5 features (`study_hrs`, `midterm`, `student_profile_Light_Engagement`, `student_profile_Task_Oriented`, `student_profile_Focused_Scholar`).
- **Feature Engineering & Encoding Semantics:** **Clean.** `LabelEncoder` is isolated to `grade` as a target demonstration; `OneHotEncoder(handle_unknown="ignore")` handles nominal `student_profile` safely; `OrdinalEncoder` enforces meaningful explicit rank ordering (`assignment_band`, `age_group`).
- **Test Quality & Notebook Reproducibility:** **Strong (`31/31` passing, `0` live mutations).** `feature_engineering_encoding.ipynb` executes cleanly under `nbclient` (`17` cells, `9` code cells, sequential `[1..9]`, `0` errors).
- **Documentation & Maintainability:** **Accurate & Cleanly Scoped.** `README.md` and `SELF_REVIEW.md` match implemented modules, test totals (`31/31`), correlation numbers (`|r| = 0.5456`), and pending status (`Interaction 2` and `Git commits` kept `[ ]` prior to sign-off).

### Documented Non-Blocking Observations
1. **Upstream Seaborn/Matplotlib Warnings:** `pytest -v` emits `44` upstream `MatplotlibDeprecationWarning` notices (`seaborn/categorical.py:700`, `vert: bool` deprecated in Matplotlib 3.11 $\to$ 3.13); non-blocking and documented accurately.
2. **Baseline VS Code Screenshots & Notebook Scope:** The saved PNG screenshots (`W2D1_pipeline_execution.png`, `W2D1_validation_results.png`, `W2D1_pytest_results.png`) capture the initial pre-Interaction-1 run (`12/12` pytest tests), whereas `01_pipeline_execution.txt`, `02_validation_results.txt`, and `vscode_execution_record.txt` reflect the latest `31/31` run. Re-capturing updated VS Code screenshots (especially showing `31 passed`) and saving this Interaction 2 review artifact (`*_CIA_review*`) before committing is recommended for complete auditability, though not a technical defect in the code.

---

## 3. Final Verdict

**PASS WITH WARNINGS — Ready for final commit, with clearly documented non-blocking issues.**

All eight findings from Interaction 1 are genuinely resolved and verified against code, executed validation (`15/15`), live notebook execution (`0` errors), isolated `pytest` (`31/31`), and Git scope (`?? weekly-activities/W2D1/` on `feat/aiml-W2-dhanush`). No further code changes are required before staging and committing W2D1 once you save your genuine CIA Interaction 1 & 2 evidence and update `SELF_REVIEW.md`.
