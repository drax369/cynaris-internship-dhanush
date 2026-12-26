# W3D3 — CIA Review Request Prompts (Full Stack Mentor Mode)

## Interaction 1 — Initial Code Review Prompt

```text
Switch to Full Stack Mentor Mode. Please review weekly-activities/W3D3/ before committing:
- `src/trees_exercise.py`: Gini/Entropy curves, analytical Information Gain, Breast Cancer max_depth sweep (peaking at depth 3 = 0.9386 vs unpruned overfitting), and pruned `plot_tree` diagram.
- `src/decision_tree_project.py`: `DecisionTreeClassifier(max_depth=5)` on shared 712/179 Titanic split (`roc_auc=0.7926`, `accuracy=0.7709`, `f1=0.6612`), `models/decision_tree_rules.txt` (`export_text()`), `models/feature_importances.png`, and cumulative `models/results.csv`.
- Verified with `src.data_validation` (7/7), executed notebook, and `pytest` (`2 passed`).
Identify any code, tree interpretation, or test gaps before commit.
```

## Interaction 2 — Follow-Up Review Prompt

```text
Follow-up review of weekly-activities/W3D3/ after addressing Interaction 1 feedback. Confirm commit readiness and verdict.
```
