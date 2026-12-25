# Model Card — W4D2 Tuned Titanic Classifier (`RandomForestClassifier`)

## 1. Model Details & Architecture
- **Selected Estimator (by 5-Fold Train CV ROC-AUC):** `RandomForestClassifier`
- **Full Pipeline Architecture:** `sklearn.pipeline.Pipeline` with steps `['feature_engineering', 'preprocessor', 'classifier']` (`FunctionTransformer(engineer_titanic_features)` → `ColumnTransformer` median/mode/`Unknown` imputation + `OneHotEncoder(handle_unknown="ignore")` + `StandardScaler` → `RandomForestClassifier`).
- **Serialization Path:** `models/tuned_model.pkl` (`joblib`), accepting **raw Titanic DataFrames** directly without external preprocessing.
- **Estimator Selection Rationale:** Instead of blindly swapping out W3D4's `LogisticRegression`, W4D2 tunes **both** `LogisticRegression` (with `solver="saga"`, `l1_ratio`, `C`, `class_weight`, `fit_intercept`) and `RandomForestClassifier` (with regularized depth/leaf bounds `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`) using identical inside-fold preprocessing pipelines (`RandomizedSearchCV(n_iter=20, cv=5, scoring="roc_auc")`).

## 2. Intended Use
- Educational benchmarking of leakage-safe `RandomizedSearchCV` hyperparameter optimization and empirical CV-vs-holdout generalization on the Cynaris Week 4 Titanic survival classification track. Not intended for clinical, maritime, or production decision-making.

## 3. Training Dataset & Split
- **Dataset:** Local Titanic survival dataset (`891` passengers, `15` raw columns; sourced read-only from `W2D5/data/raw/titanic.csv`).
- **Target:** `survived` (`0` / `1`); direct target-proxy `alive` and redundant columns excluded inside `engineer_titanic_features`.
- **Train / Holdout Split:** Stratified `80/20` (`random_state=42`): `712` training rows used exclusively for `StratifiedKFold(n_splits=5)` tuning and final re-fit; `179` holdout rows kept strictly untouched until after model selection.

## 4. Baseline Metrics (W3D4 & W4D1)
- **W3D4 Holdout Baseline (`LogisticRegression_Baseline`):** ROC-AUC `0.8465`, Accuracy `0.8156`, F1 `0.7442`.
- **W4D1 5-Fold Train CV Baseline (`LogisticRegression_BestModel_5Fold_CV`):** CV ROC-AUC `0.8592`, CV Accuracy `0.7964`.

## 5. Tuned Hyperparameters & Search Configuration
- **Scoring Metric & Rationale:** `roc_auc` (threshold-independent ranking quality across mild `61.6% / 38.4%` class imbalance).
- **Winner (`RandomForestClassifier`):** `{'classifier__n_estimators': 400, 'classifier__min_samples_split': 10, 'classifier__min_samples_leaf': 1, 'classifier__max_depth': 6}`
- **Tuned `LogisticRegression` Comparison:** `{'classifier__l1_ratio': 0.0, 'classifier__fit_intercept': True, 'classifier__class_weight': None, 'classifier__C': 0.1}`

## 6. Cross-Validation Score (`n = 712`, 5-Fold StratifiedKFold)
- **`RandomForestClassifier` Best CV ROC-AUC:** `0.8835` (vs W4D1 LR baseline `0.8592`, delta `+0.0243`)
- **Tuned `LogisticRegression` CV ROC-AUC:** `0.8601` (delta `+0.0009`)

## 7. Untouched Holdout Evaluation Metrics (`n = 179`, Post-Selection Only)

| Model | 5-Fold CV ROC-AUC | Holdout ROC-AUC | Holdout Accuracy | Holdout Precision | Holdout Recall | Holdout F1 |
|---|---:|---:|---:|---:|---:|---:|
| W3D4/W4D1 `LogisticRegression` Baseline | 0.8592 | 0.8465 | 0.8156 | — | — | 0.7442 |
| W4D2 Tuned `LogisticRegression` | 0.8601 | 0.8491 | 0.8101 | 0.7778 | 0.7101 | 0.7424 |
| **W4D2 Tuned `RandomForestClassifier` (Selected Winner)** | **0.8835** | **0.8300** | **0.7821** | **0.7679** | **0.6232** | **0.6880** |

## 8. Comparison & Measured Improvement vs Regression
- **Cross-Validation Result:** Depth-regularized `RandomForestClassifier(n_estimators=400, max_depth=6, min_samples_split=10, min_samples_leaf=1)` achieved `+0.0243` higher 5-fold CV ROC-AUC (`0.8835` vs W4D1 `0.8592`), and regularized `LogisticRegression(C=0.1, l1_ratio=0.0)` improved CV ROC-AUC slightly (`+0.0009` to `0.8601`).
- **Holdout Generalization Reality Check:** Evaluated post-selection on the untouched `179`-row holdout split, selected `RandomForestClassifier` achieved `0.8300` ROC-AUC — a measured `+0.0052` gain over W3D2 untuned RandomForest (`0.8248`), **but a `-0.0165` holdout ROC-AUC regression (`-0.0165`) and `-0.0335` accuracy delta relative to W3D4 `LogisticRegression_Baseline` (`0.8465` ROC-AUC / `0.8156` accuracy)**. Meanwhile tuned `LogisticRegression(C=0.1)` reached `0.8491` holdout ROC-AUC (`+0.0026`).
- **Takeaway:** On small tabular splits (`n=712` train / `179` test), higher training-CV tree scores do not automatically guarantee superior holdout ranking; retaining honest side-by-side reporting prevents false improvement claims.

## 9. Limitations & Ethical Considerations
- Historical 1912 passenger demographic survival bias does not transfer to modern safety domains.
- High raw missingness in `deck` (`77.2%`) and `age` (`19.9%`) means imputation variance influences fold-by-fold splits.
- Demographic features (`sex`, `age`, `pclass`) strongly drive predictions and require fairness auditing before any real-world scoring use.

## 10. Reproducibility Information
- Global split seed: `random_state=42` (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `RandomizedSearchCV(..., n_iter=20, random_state=42)`).
- Search logs saved to `models/tuning_results.csv` (`40` trials) and `data/processed/w4d2_tuning_summary.json`.
