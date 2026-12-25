# W4D2 — CIA Review Request Prompts (Full Stack Mentor Mode)

> Prepared prompts for manual submission in the Cynaris Intelligent Assistant (CIA) portal. Do not fabricate responses or claim mentor interactions completed before executing them on the portal.

## Interaction 1 — Initial Code & Tuning Methodology Review Prompt

```text
Switch to Full Stack Mentor Mode. Please review my Week 4 Day 2 (W4D2) Hyperparameter Tuning submission in `weekly-activities/W4D2/` before committing:

1. Estimator Justification & Search Space (`src/tuning.py`):
   - Instead of blindly replacing W3D4/W4D1 LogisticRegression, compared BOTH `LogisticRegression` (4 params, 36 combinations) and `RandomForestClassifier` (4 params, 81 combinations) via `RandomizedSearchCV(n_iter=20, cv=StratifiedKFold(5), scoring="roc_auc", random_state=42)`.
   - Wraps `FunctionTransformer(engineer_titanic_features)` + `ColumnTransformer` + estimator inside every CV fold on raw Titanic DataFrames (`712` train only; `179` holdout isolated until post-selection evaluation).
2. Measured Results & Honest Reporting (`models/model_card.md`, `models/tuning_results.csv`, `models/results.csv`):
   - `RandomForestClassifier` won 5-fold Train CV ROC-AUC (`0.8835` vs W4D1 baseline `0.8592`, `+0.0243`), saved to `models/tuned_model.pkl`, while tuned `LogisticRegression(C=0.1)` scored `0.8601` CV / `0.8491` holdout.
   - Holdout evaluation shows `RandomForestClassifier` achieved `0.8300` ROC-AUC (`+0.0052` vs W3D2 untuned RF, but `-0.0165` below W3D4 LR baseline `0.8465`), clearly documented without claiming unverified improvement.
3. Verification:
   - `pytest`: 4/4 passed (`0` warnings), covering search-space bounds, bitwise holdout-corruption invariance (`0` leakage), reproducibility, winner selection, raw-input unseen-category serialization, and `tmp_path` isolation.
   - `src.data_validation`: 7/7 passed; executed notebook: 4 cells (`3` code cells, `0` errors).

Please critically review tuning design, leakage prevention, model selection fairness, holdout interpretation, and test coverage, and list actionable improvements before commit.
```

## Interaction 2 — Follow-Up Verification Prompt (Use After Addressing Interaction 1 Feedback)

```text
Follow-up review of `weekly-activities/W4D2/` after addressing Interaction 1 feedback. Re-check `src/tuning.py`, `src/main.py`, `src/data_validation.py`, `tests/test_w4d2.py`, `models/model_card.md`, and `README.md`, and provide a final commit-readiness verdict.
```
