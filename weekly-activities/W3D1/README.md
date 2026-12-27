# W3D1 — Linear Regression & Titanic Baseline Model

## Initial Repository Audit Summary

- **Branch & Git State:** `feat/aiml-W2-dhanush`, clean working tree (`W1D1`–`W1D5`, `W2D1`–`W2D5`, and `projects/project-01` completed).
- **Primary Tabular Pipeline (`W2D5/preprocessing/pipeline.py`):** Loads Titanic (`891 × 15`, target `survived` binary `0`/`1`, proxy column `alive` excluded alongside redundant duplicates). Stratified `80/20` split yields `712` training and `179` holdout rows with `22` transformed features and `0` missing values.
- **Secondary Dataset (`W2D2/data/cleaned_dataset.csv`):** Synthetic student dataset (`80 × 7`, regression target `final_score`).
- **Task Alignment:** Because the project pipeline targets binary classification (`survived`), W3D1 trains `LogisticRegression` as the project classification baseline rather than forcing `LinearRegression` onto categorical labels, while completing the `LinearRegression` / `Ridge` / `Lasso` learning exercise on the offline scikit-learn `load_diabetes` (`442 × 10`) dataset.

## Learning Exercise Results (`load_diabetes`, 353 Train / 89 Test)

- `LinearRegression` OLS Standardized Intercept: `153.7365`
- Coefficients: `age`: `1.7538`, `sex`: `-11.5118`, `bmi`: `25.6071`, `bp`: `16.8289`, `s1`: `-44.4489`, `s2`: `24.641`, `s3`: `7.677`, `s4`: `13.1388`, `s5`: `35.1612`, `s6`: `2.3514`.

| Model | MSE | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| `LinearRegression` | 2900.1936 | 53.8534 | 42.7941 | 0.4526 |
| `Ridge(alpha=1.0)` | 2892.0146 | 53.7775 | 42.8120 | 0.4541 |
| `Lasso(alpha=0.1)` | 2884.6243 | 53.7087 | 42.8052 | 0.4555 |

Plots: `evidence/plots/w3d1_predicted_vs_actual.png`, `evidence/plots/w3d1_residuals_comparison.png`.

## Project Baseline Results (`Titanic LogisticRegression`, 712 Train / 179 Test)

- **Holdout Metrics:** `accuracy=0.8156`, `roc_auc=0.8465`, `f1=0.7442`, `precision=0.8000`, `recall=0.6957`
- **Artifacts:** `models/linear_predictions.csv` (`179` rows), `models/results.csv` (`model_name,metric_name,score,date`)
- **Sample Five Holdout Predictions:** `row 565 (actual=0, pred=0, p=0.0835)`, `row 160 (actual=0, pred=0, p=0.0717)`, `row 553 (actual=1, pred=0, p=0.1434)`, `row 860 (actual=0, pred=0, p=0.0450)`, `row 241 (actual=1, pred=1, p=0.7443)`.

## Verification Commands

```powershell
..\..\.venv\Scripts\python.exe -m src.main
..\..\.venv\Scripts\python.exe -m src.data_validation --execute-notebook
..\..\.venv\Scripts\python.exe -m pytest -v
```

## Evidence Inventory

- Execution & validation logs: `evidence/01_pipeline_execution.txt`, `evidence/02_validation_results.txt`, `evidence/03_pytest_results.txt`
- Terminal screenshot: `evidence/W3D1_VSCode_Terminal_Execution.png` (`1203×885`, `90,425` bytes; shows `src.data_validation` `7/7 PASSED` and `pytest` `1 passed`)
- Plots: `evidence/plots/w3d1_predicted_vs_actual.png`, `evidence/plots/w3d1_residuals_comparison.png`
- CIA review prompts prepared: `evidence/CIA_review_requests.md` (portal review pending manual session)


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W3D1.html`](evidence/CIA_review_W3D1.html) and [`evidence/CIA_review_W3D1.png`](evidence/CIA_review_W3D1.png).
- **Verified Automated Suite:** `1 passed` (`pytest -v weekly-activities/W3D1/tests`); `7/7` data validation checks pass.
- **Captured Screenshot:** [`evidence/W3D1_VSCode_Terminal_Execution.png`](evidence/W3D1_VSCode_Terminal_Execution.png).
- **Pending External Action:** Live external CIA portal mentor review interactions.
