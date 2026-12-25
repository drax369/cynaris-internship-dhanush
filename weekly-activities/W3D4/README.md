# W3D4 — SVM, KNN, Bagging & Final Titanic Model

## Learning Exercise (`src/svm_knn_exercise.py`)

- **Scaling Necessity (`load_breast_cancer`):** Applying `StandardScaler` inside a `Pipeline` improved `SVC(RBF)` test accuracy from `0.9298` to `0.9825` (`+0.0527`) and `KNN(k=5)` from `0.9123` to `0.9561` (`+0.0438`), visualized in `evidence/plots/w3d4_svm_knn_scaling_impact.png`.
- **Bagging vs Random Forests:** Single `DecisionTreeClassifier` (`0.9123`) < `BaggingClassifier` (`0.9386`) < `RandomForestClassifier(max_features="sqrt")` (`0.9561`), illustrating variance reduction via bootstrap aggregation + random feature subsampling.

## Project Task (`models/results.csv`, `models/best_model.pkl`, `models/model_card.md`)

- Evaluated `SVC_RBF_Scaled` (`roc_auc=0.8349`, `accuracy=0.8212`, `f1=0.7538`) and `KNN_k7_Scaled` (`roc_auc=0.8182`, `accuracy=0.7709`, `f1=0.7092`) on the shared `712/179` split and merged with W3D1–W3D3 rows (`15` total rows across `5` models).
- Selected `LogisticRegression_Baseline` as best model by primary compatible metric (`roc_auc=0.8465`, `accuracy=0.8156`, `f1=0.7442`), retrained the end-to-end preprocessing + classifier `Pipeline` on all `712` training rows, saved via `joblib` to `models/best_model.pkl`, and populated `models/model_card.md` from observed results.

## Non-Blocking Dependency Warning

`pytest` reports `1` non-blocking `FutureWarning` from `scikit-learn 1.9.1` (`sklearn/svm/_base.py:236`) noting `SVC(probability=True)` deprecation in favor of `CalibratedClassifierCV`. Preserved unsuppressed cleanly.

## Verification Commands

```powershell
..\..\.venv\Scripts\python.exe -m src.main
..\..\.venv\Scripts\python.exe -m src.data_validation --execute-notebook
..\..\.venv\Scripts\python.exe -m pytest -v
```
