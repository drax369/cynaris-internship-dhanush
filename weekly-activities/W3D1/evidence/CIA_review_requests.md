# W3D1 — CIA Review Request Prompts (Full Stack Mentor Mode)

## Interaction 1 — Initial Code Review Prompt

```text
Switch to Full Stack Mentor Mode. Please review weekly-activities/W3D1/ before committing:
- `src/linear_regression_exercise.py`: OLS, Ridge, Lasso on offline `load_diabetes` (RMSE 53.85 / R2 0.4526 baseline), plus predicted-vs-actual and residuals plots.
- `src/project_baseline.py`: Reuses `W2D5/preprocessing/pipeline.py` (strictly split 712/179 before fit) with `LogisticRegression` (`roc_auc=0.8465`, `accuracy=0.8156`, `f1=0.7442`) saved to `models/linear_predictions.csv` and `models/results.csv`.
- Verified with `src.data_validation` (7/7), executed `notebooks/linear_regression_and_baseline.ipynb`, and `pytest` (`1 passed`).
Identify any architectural, leakage, validation, or documentation improvements needed before commit.
```

## Interaction 2 — Follow-Up Review Prompt

```text
Follow-up review of weekly-activities/W3D1/ after addressing Interaction 1 feedback. Please confirm whether `W3D1` meets submission quality and provide a final verdict.
```
