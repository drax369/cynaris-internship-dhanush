# Model Card — Titanic Survival Predictor (`LogisticRegression_Baseline`)

## 1. Model Details
- **Selected Model Name:** `LogisticRegression_Baseline`
- **Algorithm:** `LogisticRegression` wrapped inside end-to-end scikit-learn `Pipeline` (`engineer_raw_titanic_wrapper` -> `ColumnTransformer` -> classifier).
- **Serialization Path:** `models/best_model.pkl` (saved via `joblib`).
- **Selection Criterion:** Highest `roc_auc` across compatible binary classification models in `models/results.csv` (tie-breaker: `accuracy`).

## 2. Training Dataset & Split
- **Dataset:** Local Titanic survival CSV (`891` passengers, `15` raw columns; sourced from `W2D5/data/raw/titanic.csv`).
- **Target:** `survived` (`0` = did not survive, `1` = survived).
- **Train / Holdout Split:** Stratified `80/20` (`random_state=42`): `712` training rows used for full training re-fit; `179` holdout rows kept strictly isolated for evaluation.

## 3. Input Features & Preprocessing
- **Included Raw Predictors:** `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`, `deck`.
- **Engineered Predictors (Inputs Only):** `family_size`, `is_alone`, `has_deck`, `fare_per_person`.
- **Excluded Target-Leakage / Redundant Columns:** `survived` (target), `alive` (`yes`/`no` exact target proxy), `class`, `who`, `adult_male`, `embark_town`, `alone`.
- **Transformations (Fit on Train Only):** Median imputation + `StandardScaler` on `9` numeric features; `most_frequent` imputation + `OneHotEncoder(handle_unknown="ignore")` on `sex` and `embarked`; `"Unknown"` constant imputation + `OneHotEncoder(handle_unknown="ignore")` on `deck` -> `22` output features.

## 4. Compatible Model Comparison (`models/results.csv`)

| Model | ROC-AUC | Accuracy | F1 |
|---|---:|---:|---:|
| `LogisticRegression_Baseline` | 0.8465 | 0.8156 | 0.7442 |
| `SVC_RBF_Scaled` | 0.8349 | 0.8212 | 0.7538 |
| `RandomForestClassifier` | 0.8248 | 0.7821 | 0.7068 |
| `KNN_k7_Scaled` | 0.8182 | 0.7709 | 0.7092 |
| `DecisionTreeClassifier_max_depth_5` | 0.7926 | 0.7709 | 0.6612 |

## 5. Final Verified Holdout Performance (`n = 179`)
- **ROC-AUC:** `0.8465` (table `0.8465`)
- **Accuracy:** `0.8156` (table `0.8156`)
- **F1 Score:** `0.7442`

## 6. Known Limitations
- Historical 1912 passenger sample (`n = 891`) reflects domain-specific demographic survival patterns that do not generalize to modern maritime scenarios.
- `deck` is missing in `77.2%` of raw records and `age` in `19.9%`; cabin imputation relies on `"Unknown"` category + binary `has_deck` indicator.
- Untuned `LogisticRegression` outperforms untuned non-linear tree/kernel defaults on this small `712`-row split; further tuning in W3D5 evaluates whether regularized ensembles or SVMs improve CV scores.

## 7. Intended Usage & Retraining
- Intended strictly for educational benchmarking within Cynaris Internship Week 3.
- Accepts raw Titanic-schema DataFrames directly via `joblib.load("models/best_model.pkl").predict(df)` without manual preprocessing.
- Retrain periodically if new labeled records arrive; re-evaluate stratification, `handle_unknown="ignore"` rare categories, and probability calibration before any operational deployment.
