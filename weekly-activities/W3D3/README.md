# W3D3 — Decision Trees & Random Forests

## Learning Exercise (`src/trees_exercise.py`)

- **Gini Impurity & Information Gain:** Analytical split (`[50, 50] -> [[45, 5], [5, 45]]`) yields `0.5310` bits information gain and `0.1800` child Gini impurity; binary impurity curves plotted in `evidence/plots/w3d3_impurity_and_overfitting.png`.
- **Overfitting Prevention (`load_breast_cancer`):** Unpruned trees hit `1.0000` train accuracy while test accuracy degrades to `0.9123`, whereas depth-pruning peaks at `max_depth=3` (`0.9386` test accuracy).
- **Visual Interpretation:** Interpretable pruned tree rendered to `evidence/plots/w3d3_sample_tree.png`.

## Project Task (`DecisionTreeClassifier(max_depth=5)`)

- **Model & Split:** Trained `DecisionTreeClassifier(max_depth=5, random_state=42)` on the identical `712/179` stratified Titanic split (`tree_depth=5`, `24` leaves).
- **Holdout Metrics:** `roc_auc=0.7926`, `accuracy=0.7709`, `f1=0.6612`, `precision=0.7692`, `recall=0.5797`.
- **Top Five Gini Importances:** `cat_low__sex_male` (`0.5055`), `num__pclass` (`0.1461`), `num__age` (`0.1251`), `num__fare_per_person` (`0.1104`), `num__family_size` (`0.0393`).
- **Artifacts:** `models/decision_tree_rules.txt` (`70` lines via `export_text()`), `models/feature_importances.png`, and cumulative `models/results.csv` (`9` rows).

## Verification Commands

```powershell
..\..\.venv\Scripts\python.exe -m src.main
..\..\.venv\Scripts\python.exe -m src.data_validation --execute-notebook
..\..\.venv\Scripts\python.exe -m pytest -v
```


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W3D3.html`](evidence/CIA_review_W3D3.html) and [`evidence/CIA_review_W3D3.png`](evidence/CIA_review_W3D3.png).
- **Verified Automated Suite:** `2 passed` (`pytest -v weekly-activities/W3D3/tests`); `7/7` data validation checks pass.
- **Captured Screenshot:** [`evidence/W3D3_VSCode_Terminal_Execution.png`](evidence/W3D3_VSCode_Terminal_Execution.png).
- **Pending External Action:** Live external CIA portal mentor review interactions.
