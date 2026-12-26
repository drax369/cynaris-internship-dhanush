# W3D2 — Logistic Regression & Random Forest Classification

## Learning Exercise (`src/classification_exercise.py`)

- **Sigmoid Activation & Decision Boundaries:** Visualized numerically stable $\sigma(z) = 1 / (1 + e^{-z})$ alongside Iris petal decision regions (`evidence/plots/w3d2_sigmoid_and_boundaries.png`).
- **Binary Classification (`load_breast_cancer`):** `StandardScaler` + `LogisticRegression` achieved `accuracy=0.9825`, `precision=0.9861`, `recall=0.9861`, `f1=0.9861`, `roc_auc=0.9954` (confusion matrix `[[41, 1], [1, 71]]`).
- **Multiclass Classification (`load_iris`):** `accuracy=0.9333`, `f1_macro=0.9333` (confusion matrix `[[10, 0, 0], [0, 9, 1], [0, 1, 9]]`, plotted in `evidence/plots/w3d2_confusion_matrices.png`).

## Project Task (`RandomForestClassifier` vs W3D1 Baseline)

- **Identical Split:** `712` train / `179` test (`random_state=42`, stratified on `survived`), transformed strictly with `W2D5`'s training-fitted preprocessing pipeline.
- **Holdout Metrics:** `accuracy=0.7821` (`-0.0335` vs baseline), `roc_auc=0.8248` (`-0.0217` vs baseline), `f1=0.7068`, `precision=0.7344`, `recall=0.6812`. Untuned full-depth random forest trees slightly overfit the 712 training rows compared to linear `LogisticRegression` (`roc_auc=0.8465`).
- **Top Five Feature Importances:** `num__age` (`0.1957`), `num__fare_per_person` (`0.1421`), `cat_low__sex_male` (`0.1374`), `num__fare` (`0.1344`), `cat_low__sex_female` (`0.1250`).
- **Artifacts:** `data/scored_records.csv` (`179` test predictions) and cumulative `models/results.csv` (`6` rows across both models).

## Verification Commands

```powershell
..\..\.venv\Scripts\python.exe -m src.main
..\..\.venv\Scripts\python.exe -m src.data_validation --execute-notebook
..\..\.venv\Scripts\python.exe -m pytest -v
```


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W3D2.html`](evidence/CIA_review_W3D2.html) and [`evidence/CIA_review_W3D2.png`](evidence/CIA_review_W3D2.png).
- **Verified Automated Suite:** `2 passed` (`pytest -v weekly-activities/W3D2/tests`); `6/6` data validation checks pass.
- **Captured Screenshot:** [`evidence/W3D2_VSCode_Terminal_Execution.png`](evidence/W3D2_VSCode_Terminal_Execution.png).
- **Pending External Action:** Live external CIA portal mentor review interactions.
