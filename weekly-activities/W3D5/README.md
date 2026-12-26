# W3D5 — Hyperparameter Tuning & Week 4 Enhancement Plan

## Learning Exercise (`src/tuning_exercise.py`)

- **GridSearchCV & RandomizedSearchCV (`load_breast_cancer`, 5-fold StratifiedKFold inside `StandardScaler` Pipeline):**
  - `SVM`: Untuned `0.9825` -> GridSearchCV `0.9964` CV AUC / `0.9825` test acc (`C=10.0, gamma=0.01, kernel='rbf'`), RandomizedSearchCV `0.9825` test acc.
  - `KNN`: Untuned `0.9561` -> GridSearchCV `0.9928` CV AUC / `0.9737` test acc (`n_neighbors=13, weights='distance', metric='euclidean'`), RandomizedSearchCV `0.9737` test acc.
- **Titanic Train-Only 5-fold CV Tuning (`712` Train / `179` Holdout):**
  - `SVC_GridSearchCV_Tuned` (`C=1.0, gamma=0.01, kernel='rbf'`): CV ROC-AUC `0.8666`, holdout `roc_auc=0.8427` (`+0.0078` over untuned `SVC_RBF_Scaled`), `accuracy=0.7989`, `f1=0.7188`.
  - `KNN_GridSearchCV_Tuned` (`n_neighbors=15, weights='uniform'`): CV ROC-AUC `0.8434`, holdout `roc_auc=0.7945`, `accuracy=0.7542`, `f1=0.6765`.
  - All 7 Week 3 models (`21` rows) appended to `models/results.csv` and plotted in `evidence/plots/w3d5_tuned_vs_untuned.png`.

## Project Task (`docs/enhancement_plan.md`)

Generated a mentor-ready Week 4 proposal targeting **metadata filtering** and **multi-query retrieval** to improve RAG answer accuracy, explicitly documenting that RAG does not yet exist in the current repository and anchoring to the verified `models/results.csv` best score (`LogisticRegression_Baseline`, `roc_auc=0.8465`, `accuracy=0.8156`).

## Verification Commands

```powershell
..\..\.venv\Scripts\python.exe -m src.main
..\..\.venv\Scripts\python.exe -m src.data_validation --execute-notebook
..\..\.venv\Scripts\python.exe -m pytest -v
```


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W3D5.html`](evidence/CIA_review_W3D5.html) and [`evidence/CIA_review_W3D5.png`](evidence/CIA_review_W3D5.png).
- **Verified Automated Suite:** `1 passed` (`pytest -v weekly-activities/W3D5/tests`); `5/5` data validation checks pass.
- **Captured Screenshot:** [`evidence/W3D5_VSCode_Terminal_Execution.png`](evidence/W3D5_VSCode_Terminal_Execution.png).
- **Pending External Action:** Live external CIA portal mentor review interactions.
