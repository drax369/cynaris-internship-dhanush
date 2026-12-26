# W4D2 — Hyperparameter Tuning (`RandomizedSearchCV`)

## Overview & Estimator Justification

Rather than blindly replacing W3D4/W4D1's `LogisticRegression` champion (`0.8592` 5-fold CV ROC-AUC, `0.8465` holdout ROC-AUC), **W4D2** evaluates **both** `LogisticRegression` (with `solver="saga"`, `l1_ratio` regularization, `C`, `class_weight`, `fit_intercept`) and `RandomForestClassifier` (with depth/leaf regularization) using **`RandomizedSearchCV(n_iter=20, cv=StratifiedKFold(5), scoring="roc_auc", random_state=42)`** strictly inside the `712`-row training partition.

- **Scoring Choice (`roc_auc`):** Evaluates threshold-independent ranking separation across the mild class imbalance (`61.6%` class `0` / `38.4%` class `1`).
- **Leakage-Safe Architecture:** Full pipeline `['feature_engineering', 'preprocessor', 'classifier']` fits `engineer_titanic_features` + `ColumnTransformer` (`SimpleImputer`, `OneHotEncoder(handle_unknown="ignore")`, `StandardScaler`) independently inside every fold on raw Titanic DataFrames; the `179`-row holdout split stays untouched until after selection.

## Parameter Search Spaces (4 Parameters, 2–3 Values Each)

- **`LogisticRegression` (`36` configs → `n_iter=20`):** `C`: `[0.1, 1.0, 10.0]`, `l1_ratio`: `[0.0, 0.5, 1.0]`, `class_weight`: `[None, "balanced"]`, `fit_intercept`: `[True, False]`.
- **`RandomForestClassifier` (`81` configs → `n_iter=20`):** `n_estimators`: `[100, 200, 400]`, `max_depth`: `[4, 6, 10]`, `min_samples_split`: `[2, 5, 10]`, `min_samples_leaf`: `[1, 2, 4]`.

## Tuning Results & Honest Baseline Comparison

| Model | Best 5-Fold Train CV ROC-AUC | Untouched Holdout ROC-AUC | Holdout Accuracy | Holdout Precision | Holdout Recall | Holdout F1 |
|---|---:|---:|---:|---:|---:|---:|
| W3D4/W4D1 `LogisticRegression` Baseline | `0.8592` | `0.8465` | `0.8156` | — | — | `0.7442` |
| W4D2 Tuned `LogisticRegression` (`C=0.1, l1_ratio=0.0`) | `0.8601` (`+0.0009`) | **`0.8491`** (`+0.0026`) | `0.8101` | `0.7778` | `0.7101` | `0.7424` |
| **W4D2 Tuned `RandomForestClassifier` (Selected CV Winner)** | **`0.8835`** (`+0.0243`) | `0.8300` (`-0.0165`) | `0.7821` | `0.7679` | `0.6232` | `0.6880` |

- **Selected Model (`models/tuned_model.pkl`):** `RandomForestClassifier` (`n_estimators=400, max_depth=6, min_samples_split=10, min_samples_leaf=1`), selected solely by highest 5-fold training CV ROC-AUC (`0.8835`) without holdout peeking.
- **Measured Holdout Reality Check:** `RandomForestClassifier` improved over W3D2 untuned RandomForest (`0.8248 → 0.8300`) but registered a `-0.0165` holdout ROC-AUC regression vs W3D4 `LogisticRegression_Baseline` (`0.8465`), while regularized `LogisticRegression(C=0.1)` reached `0.8491`. Both results are documented candidly in [`models/model_card.md`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D2/models/model_card.md).

## Artifacts & Verification Commands

- `models/tuned_model.pkl`, `models/model_card.md`, `models/tuning_results.csv` (`40` trials), `models/results.csv` (`34` rows, `10` models, `0` duplicates)
- `evidence/plots/w4d2_tuning_comparison.png`, `notebooks/hyperparameter_tuning.ipynb` (`4` cells, `3` code cells, `0` errors)

```powershell
..\..\.venv\Scripts\python.exe -m src.main
..\..\.venv\Scripts\python.exe -m src.data_validation --execute-notebook
..\..\.venv\Scripts\python.exe -m pytest -v
```


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W4D2.html`](evidence/CIA_review_W4D2.html) and [`evidence/CIA_review_W4D2.png`](evidence/CIA_review_W4D2.png).
- **Verified Automated Suite:** `4 passed` (`pytest -v weekly-activities/W4D2/tests`); `7/7` data validation checks pass.
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W4D2_VSCode_Terminal_Execution.png`) and external CIA portal mentor review interactions.
