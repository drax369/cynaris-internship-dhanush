# W4D1 — Cross-Validation, Learning Curves & Precision / Recall / AUC

## Overview & Pipeline Input Contract

This module evaluates the approved Week 3 best model ([`W3D4/models/best_model.pkl`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W3D4/models/best_model.pkl)) using **Stratified 5-Fold Cross-Validation** and an **8-point Learning Curve** strictly inside the `712`-row training partition of the Titanic dataset (`891 × 15`, target `survived`), keeping the `179`-row holdout test partition untouched.

- **Pipeline Input Contract:** `W3D4/models/best_model.pkl` is a complete `sklearn.pipeline.Pipeline` (`['feature_engineering', 'preprocessor', 'classifier']`) ending with `LogisticRegression(max_iter=1000, random_state=42)`. It accepts **raw Titanic DataFrames** directly rather than already-preprocessed arrays.
- **Leakage Prevention:** `cross_validate`, `cross_val_predict`, and `learning_curve` clone the full end-to-end `Pipeline`, so `SimpleImputer`, `OneHotEncoder`, and `StandardScaler` fit independently inside every CV fold using only that fold's training indices (`test_size=0.2`, `random_state=42` holdout excluded).

## Stratified 5-Fold CV Results (`712` Training Rows)

| Metric | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean ± Std |
|---|---:|---:|---:|---:|---:|---:|
| **Accuracy** | 0.7902 | 0.7832 | 0.8239 | 0.7746 | 0.8099 | **0.7964 ± 0.0180** |
| **ROC-AUC** | 0.8620 | 0.8262 | 0.8797 | 0.8442 | 0.8838 | **0.8592 ± 0.0217** |
| **Precision** | 0.7193 | 0.7308 | 0.8125 | 0.6774 | 0.7647 | **0.7409 ± 0.0454** |
| **Recall** | 0.7455 | 0.6909 | 0.7091 | 0.7778 | 0.7222 | **0.7291 ± 0.0301** |
| **F1 Score** | 0.7321 | 0.7103 | 0.7573 | 0.7241 | 0.7429 | **0.7333 ± 0.0160** |

- **Out-of-Fold Precision-Recall AUC (OOF PR-AUC):** `0.8276`
- **8-Point Learning Curve Training Sizes:** `[56, 130, 203, 276, 349, 422, 495, 569]`
  - Accuracy rises from `0.7767` (56 rows) to `0.7964` (569 rows), converging tightly with training accuracy (`0.8186`), indicating low variance and slight bias typical of a regularized linear baseline.
  - ROC-AUC rises steadily from `0.8021` (56 rows) to `0.8592` (569 rows).

## Artifacts & Results Ledger

- `models/learning_curve.png` & `evidence/plots/learning_curve.png` (`1929 × 726` px)
- `evidence/plots/w4d1_cv_metrics_and_curves.png` (`2226 × 666` px — fold bars + OOF ROC & Precision-Recall curves)
- `models/results.csv`: Carried forward all `21` Week 3 rows cleanly and appended `5` CV metrics under `LogisticRegression_BestModel_5Fold_CV` (`26` rows total, `8` unique models, `0` duplicates).
- `data/processed/w4d1_cv_summary.json` & `notebooks/cv_learning_curves_metrics.ipynb`

## Execution & Verification Commands

```powershell
..\..\.venv\Scripts\python.exe -m src.main
..\..\.venv\Scripts\python.exe -m src.data_validation --execute-notebook
..\..\.venv\Scripts\python.exe -m pytest -v
```


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W4D1.html`](evidence/CIA_review_W4D1.html) and [`evidence/CIA_review_W4D1.png`](evidence/CIA_review_W4D1.png).
- **Verified Automated Suite:** `3 passed` (`pytest -v weekly-activities/W4D1/tests`); `7/7` data validation checks pass.
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W4D1_VSCode_Terminal_Execution.png`) and external CIA portal mentor review interactions.
