W2D1 Technical Code Review — Interaction 1

Scope Reviewed: weekly-activities/W2D1/ on branch feat/aiml-W2-dhanush
Reviewer Assessment Posture: Critical static & behavioral review against production ML preprocessing standards, scikit-learn architecture best practices, validation rigor, and test isolation.

Executive Summary of Strengths
Leakage-Safe Imperative Sequencing: train_test_split executes prior to SimpleImputer, encoders, all three scalers, and SelectKBest, with concrete proof of split isolation (train median 4.7 hrs vs. raw median 4.55 hrs; test MinMaxScaler minimum -0.0299 on study_hrs).
Explicit Target Protection: build_candidate_feature_matrix blocks final_score, grade, and grade_encoded at runtime and writes a structured leakage_audit to JSON.
Clear Separation of Concerns: Logic is cleanly modularized across 8 focused modules in src/ paired with dedicated pytest modules and high-DPI visualizations.
Findings (Ordered by Severity)
Finding 1 — No Unified sklearn.pipeline.Pipeline / ColumnTransformer Artifact
Severity: High
Location: src/main.py, src/feature_selection.py, src/scaling.py
Technical Explanation: The preprocessing, encoding, scaling, and feature-selection transformers are fit and invoked imperatively across separate functions and reassembled manually via pd.concat([...reset_index(drop=True)...]) in build_candidate_feature_matrix (src/feature_selection.py lines 34–42). Additionally, run_scaling_pipeline runs as a standalone side branch whose scaled outputs are visualized and summarized but never passed into a unified modeling pipeline. In real cross-validation (cross_val_score / GridSearchCV) or serving inference, imperative manual assembly breaks reproducibility, risks subtle index misalignment, and cannot be serialized as a single atomic Pipeline.
Recommended Correction: Add a build_sklearn_preprocessing_pipeline() helper (using ColumnTransformer + Pipeline chaining imputation, OneHotEncoder, OrdinalEncoder, a configurable scaler, and SelectKBest(f_regression, k=5)) alongside the existing educational step-by-step comparison functions, and add a pytest check verifying end-to-end .fit(X_train, y_train) / .transform(X_test) consistency against the manual step outputs.
Must Fix Before Commit: Yes (Recommended High-Priority Architectural Fix)
Finding 2 — Silent "nan" Category Generation on Out-of-Bounds Inputs in pd.cut
Severity: Medium
Location: src/preprocessing.py (ASSIGNMENT_BAND_BINS, AGE_GROUP_BINS, engineer_deterministic_features)
Technical Explanation: pd.cut(engineered["assignments"], bins=[-1, 2, 6, 9], ...).astype(str) and pd.cut(engineered["age"], bins=[18, 21, 24, 27], ...).astype(str) assume inputs never exceed 9 or fall outside [19, 27]. If an unseen inference record has assignments = 11 or age = 29, pd.cut returns NaN, and .astype(str) silently converts it into the literal category string "nan", which then enters OrdinalEncoder(..., handle_unknown="use_encoded_value", unknown_value=-1) disguised as a string rather than failing explicitly or binning cleanly.
Recommended Correction: Use open outer bounds where domain-valid (e.g., [-1, 2, 6, np.inf] for assignments, [0, 21, 24, np.inf] for age) or explicitly validate for unexpected NaN values from pd.cut before .astype(str). Add a boundary test in tests/test_encoding.py or tests/test_data_validation.py.
Must Fix Before Commit: Yes
Finding 3 — test_end_to_end_pipeline_and_artifacts Mutates Live Evidence/Data Artifacts During pytest
Severity: Medium
Location: tests/test_feature_selection.py (test_end_to_end_pipeline_and_artifacts)
Technical Explanation: Calling run_full_pipeline(base_dir=PROJECT_ROOT) inside a pytest test overwrites live artifacts under data/raw/, data/processed/, and evidence/plots/ (regenerating timestamps and file sizes on every pytest run). Automated unit/integration tests should be side-effect free with respect to committed or screenshot-captured deliverables.
Recommended Correction: Use pytest's tmp_path fixture (copying or generating raw data inside tmp_path and passing base_dir=tmp_path to run_full_pipeline and validate_pipeline_artifacts) so pytest verifies end-to-end artifact generation without mutating weekly-activities/W2D1/data/ or evidence/.
Must Fix Before Commit: Yes
Finding 4 — Incomplete Schema Bounds & Non-Executing Notebook Check in src/data_validation.py
Severity: Medium
Location: src/data_validation.py and src/data_validation.py
Technical Explanation:
validate_raw_dataset checks value bounds for final_score ([0, 100]) and age ([19, 27]), but omits range checks for assignments ([0, 9]), midterm ([0, 100]), and positive study_hrs, and does not verify that raw grade labels match the pd.cut(final_score, [0, 59, 74, 89, 100]) contract.
Test 4.1 (run_all_validations) only inspects saved JSON fields (execution_count, outputs) inside notebooks/feature_engineering_encoding.ipynb rather than confirming notebook output consistency or optionally re-executing via nbclient — meaning stale saved outputs could pass validation after a code edit.
Recommended Correction: Add explicit domain range assertions for study_hrs > 0, 0 <= assignments <= 9, 0 <= midterm <= 100, and grade consistency with final_score in validate_raw_dataset; add an optional --execute-notebook flag (or verify processed output parity) in data_validation.py.
Must Fix Before Commit: Yes (schema assertions); Recommended (notebook re-execution flag)
Finding 5 — LabelEncoder Vulnerability to Missing Target Classes on Small Splits (n=80)
Severity: Medium
Location: src/preprocessing.py (split_train_test) and src/encoding.py
Technical Explanation: split_train_test uses an unstratified train_test_split, and apply_label_encoding fits LabelEncoder strictly on grade_train. With only 15 "A" records in n = 80, an unlucky split or higher test_size could leave a class out of grade_train, causing le.transform(grade_test) to raise ValueError: y contains previously unseen labels. Furthermore, split_train_test does not validate 0 < test_size < 1.
Recommended Correction: Validate 0.0 < test_size < 1.0 in split_train_test, consider stratify=y_grade (or document why unstratified regression splitting was chosen and handle rare-class target encoding safely in tests).
Must Fix Before Commit: Recommended
Finding 6 — High Collinearity Among 4 of 5 SelectKBest Selected Features
Severity: Medium
Location: src/preprocessing.py, src/feature_selection.py
Technical Explanation: Because student_profile is threshold-derived from study_hrs >= 4.5 and assignments >= 5, SelectKBest(f_regression, k=5) selects study_hrs, midterm, and three student_profile_* one-hot dummies (Light_Engagement, Task_Oriented, Focused_Scholar). Thus 4 of the 5 selected features directly encode study_hrs. Although feature_selection.py notes this limitation qualitatively in prose, no quantitative inter-feature correlation check among the top 5 selected features is computed or exported.
Recommended Correction: Export a selected_feature_intercorrelations matrix (or max pairwise 
∣
𝑟
∣
∣r∣ / variance-inflation diagnostic) inside feature_selection_summary.json so multicollinearity among selected features is explicitly quantified.
Must Fix Before Commit: Recommended
Finding 7 — Missing Edge-Case Tests & Duplicated Pytest Setup Helpers
Severity: Low
Location: tests/test_encoding.py, tests/test_scaling.py, tests/test_feature_selection.py
Technical Explanation:
_prepare_clean_splits() is duplicated across three test files instead of living in a shared tests/conftest.py fixture.
Important edge cases lack unit tests:
run_feature_selection(..., k=99) (k > n_candidates) raising ValueError (src/feature_selection.py lines 103–106).
Constant (zero-variance) columns passed to StandardScaler, MinMaxScaler, and RobustScaler.
assign_student_profile raising ValueError when un-imputed NaNs remain in study_hrs (src/preprocessing.py lines 72–76).
Round-trip numerical equality on data/processed/student_performance_processed.csv.
Recommended Correction: Extract shared setup into tests/conftest.py and add unit tests covering those four boundary conditions.
Must Fix Before Commit: Recommended (at least k > n_candidates, constant column scaling, and assign_student_profile NaN guard)
Finding 8 — Minor Code & Configuration Polish Items
Severity: Low
Location: src/data_loader.py, src/main.py, src/visualizations.py
Technical Explanation:
generate_student_dataset uses legacy np.random.seed(seed) mutating global RNG state (strictly necessary here only to match the exact task-sheet generator output; should be explicitly documented in a comment).
main.py has no CLI arguments (argparse) for test_size, random_state, or k.
sns.boxplot in visualizations.py triggers 22 upstream Matplotlib 3.11 deprecation warnings (vert: bool), which are non-blocking and already documented in README.md.
Recommended Correction: Add a brief inline comment explaining why np.random.seed(seed) is retained for byte-exact task-sheet compatibility; optionally expose CLI overrides in main.py (--test-size, --random-state, --k).
Must Fix Before Commit: Optional
Overall Assessment

Status: Conditional — Changes Requested Before Final Commit (Follow-Up Review Needed)

The core W2D1 requirements—reproducible synthetic data generation, strict train/test isolation before imputation/encoding/scaling/selection, accurate comparisons of all three encoders and three scalers, SelectKBest(f_regression, k=5) without target leakage, documentation, executed notebook, and genuine VS Code evidence—are strongly implemented and empirically verified. However, addressing the pytest workspace mutation (tmp_path), pd.cut out-of-range handling, raw schema validation gaps, and adding a unified sklearn.pipeline.Pipeline + ColumnTransformer composition will elevate this from a good educational pipeline to a genuinely production-grade AI/ML internship submission.

Prioritized List of Required Changes
[High — Must Fix] Implement a unified sklearn.pipeline.Pipeline + ColumnTransformer wrapper (e.g., in src/preprocessing.py or src/pipeline_builder.py) and validate parity against the imperative steps.
[Medium — Must Fix] Isolate test_end_to_end_pipeline_and_artifacts in tests/test_feature_selection.py using pytest tmp_path so running pytest never mutates data/ or evidence/.
[Medium — Must Fix] Harden pd.cut bins in src/preprocessing.py against out-of-range values turning into literal "nan" strings, and validate 0 < test_size < 1.
[Medium — Must Fix] Expand validate_raw_dataset in src/data_validation.py to check assignments, midterm, study_hrs > 0, and grade-to-final_score consistency.
[Medium/Low — Recommended] Add shared fixtures in tests/conftest.py, add missing boundary tests (k > n_candidates, zero-variance scaling, assign_student_profile NaN error, processed CSV round-trip), and export pairwise correlation diagnostics among the top-5 SelectKBest features.

When you have applied your revisions, return for Review Interaction 2 and re-run python -m src.main, python -m src.data_validation, and python -m pytest -v.