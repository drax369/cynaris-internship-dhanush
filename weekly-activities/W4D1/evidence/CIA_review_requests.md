# W4D1 — CIA Review Request Prompts (Full Stack Mentor Mode)

> Prepared prompts for manual submission in the Cynaris Intelligent Assistant (CIA) portal. Do not fabricate responses or mark completed until genuine mentor interactions occur.

## Interaction 1 — Initial Code & CV Methodology Review Prompt

```text
Switch to Full Stack Mentor Mode. Please review my Week 4 Day 1 (W4D1) implementation in `weekly-activities/W4D1/` before committing:

1. Implementation & Input Contract (`src/cv_evaluation.py`, `src/main.py`):
   - Loads `W3D4/models/best_model.pkl` (`Pipeline(['feature_engineering', 'preprocessor', 'classifier'])`) via isolated `importlib` symbol registration so `W4D1/src` never collides with `W3D4/src`.
   - Passes raw Titanic DataFrames directly to `cross_validate`, `cross_val_predict`, and `learning_curve` using `clone(pipeline)` so `SimpleImputer`, `OneHotEncoder`, and `StandardScaler` fit independently inside each of the 5 StratifiedKFold splits.
2. Leakage & Holdout Isolation:
   - Splits `891` Titanic records (`712` train / `179` holdout, `stratify=survived`, `random_state=42`) BEFORE running CV; the 179-row holdout test set never enters CV or learning-curve fitting (`test_cv_and_learning_curve_strictly_ignores_holdout_test_set` verifies invariance under holdout corruption).
3. Metrics & Artifacts:
   - 5-fold CV Accuracy: `[0.7902, 0.7832, 0.8239, 0.7746, 0.8099]` (mean `0.7964 ± 0.0180`), ROC-AUC: `[0.8620, 0.8262, 0.8797, 0.8442, 0.8838]` (mean `0.8592 ± 0.0217`), Precision `0.7409 ± 0.0454`, Recall `0.7291 ± 0.0301`, F1 `0.7333 ± 0.0160`, OOF PR-AUC `0.8276`.
   - Generated 8-size learning curves (`[56, 130, 203, 276, 349, 422, 495, 569]`) saved to `models/learning_curve.png` and `evidence/plots/learning_curve.png`, plus `models/results.csv` (`26` rows, `0` duplicates).
   - Verified with `src.data_validation` (`7/7`), live executed notebook (`4` cells, `0` errors), and `pytest` (`3 passed`, `0` warnings).

Please critically evaluate CV methodology, leakage prevention, Precision/Recall/AUC reporting, test coverage, and code modularity, and list actionable improvements before committing.
```

## Interaction 2 — Follow-Up Verification Prompt (Use After Addressing Interaction 1 Feedback)

```text
Follow-up review of `weekly-activities/W4D1/` after addressing Interaction 1 feedback. Re-check `src/cv_evaluation.py`, `src/data_validation.py`, `tests/test_w4d1.py`, `models/results.csv`, and `README.md`, and provide a final commit-readiness verdict.
```
