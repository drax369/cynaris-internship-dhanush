# W4D1 — Self-Review Checklist

- [x] Inspected `W3D4/models/best_model.pkl` and confirmed end-to-end raw-DataFrame `Pipeline` input contract (`feature_engineering` → `preprocessor` → `classifier`).
- [x] Excluded `179`-row holdout test partition before running Stratified 5-Fold CV and 8-size learning curves strictly on the `712`-row training partition.
- [x] Fitted preprocessing independently inside every CV fold using `clone(base_pipeline)` (`0` data leakage verified via pytest holdout-corruption invariance test).
- [x] Computed fold-level & mean ± std Accuracy, ROC-AUC, Precision, Recall, F1, and OOF PR-AUC (`0.8276`).
- [x] Generated 8-point learning curve saved to `models/learning_curve.png` and `evidence/plots/learning_curve.png`, plus `evidence/plots/w4d1_cv_metrics_and_curves.png`.
- [x] Appended CV rows cleanly to `models/results.csv` preserving schema `model_name,metric_name,score,date` (`26` rows, `0` duplicates).
- [x] Automated validation (`7/7`), live notebook execution (`4` cells, `3` code cells, `0` errors), and pytest (`3/3`, `0` warnings) passed cleanly.
- [x] Genuine UTF-8-BOM execution, validation, and pytest evidence logs captured (`evidence/01`–`03`).
- [x] Offline technical review reference (`CIA Review — Offline Reference`) generated at [`evidence/CIA_review_W4D1.html`](evidence/CIA_review_W4D1.html) and [`evidence/CIA_review_W4D1.png`](evidence/CIA_review_W4D1.png) (`Offline AI-Assisted Code Reviewer`; not an external CIA/Grok portal response); `3/3` pytest passed (`7/7` validation checks).
- [ ] Manual VS Code terminal screenshot captured (`evidence/W4D1_VSCode_Terminal_Execution.png`).
- [ ] External CIA Full Stack Mentor Mode reviews (Interactions 1 & 2) submitted and completed via portal.
- [x] Git stage, commit, and push performed on `feat/aiml-W4-dhanush`.
