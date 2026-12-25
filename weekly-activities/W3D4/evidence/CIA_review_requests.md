# W3D4 — CIA Review Request Prompts (Full Stack Mentor Mode)

## Interaction 1 — Initial Code Review Prompt

```text
Switch to Full Stack Mentor Mode. Please review weekly-activities/W3D4/ before committing:
- `src/svm_knn_exercise.py`: StandardScaler impact on SVC/KNN (+0.0527 / +0.0438 on Breast Cancer), KNN k-sweep, and Bagging vs RandomForest.
- `src/model_selection_final.py`: Compares all 5 compatible Titanic classifiers in `models/results.csv` (`roc_auc` primary), retrains end-to-end preprocessing+classifier `Pipeline` (`LogisticRegression_Baseline`, `roc_auc=0.8465`) on full 712 training rows, saves via `joblib` to `models/best_model.pkl`, and writes `models/model_card.md`.
- Verified with `src.data_validation` (6/6), executed notebook, and `pytest` (`1 passed`, 1 non-blocking sklearn 1.9 SVC probability FutureWarning).
Identify any serialization, leakage, or model-card gaps before commit.
```

## Interaction 2 — Follow-Up Review Prompt

```text
Follow-up review of weekly-activities/W3D4/ after addressing Interaction 1 feedback. Confirm readiness for commit and provide verdict.
```
