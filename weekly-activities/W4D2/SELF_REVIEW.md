# W4D2 — Self-Review Checklist

- [x] Inspected W3D4 `best_model.pkl`, W3D5 comparison, and W4D1 CV implementation before tuning.
- [x] Defined explicit 4-parameter search spaces (2–3 candidate values each) for both `LogisticRegression` and `RandomForestClassifier` instead of blindly replacing LogisticRegression.
- [x] Used `RandomizedSearchCV(n_iter=20, cv=StratifiedKFold(5), scoring="roc_auc", random_state=42)` strictly on `712` training rows (`179` holdout untouched).
- [x] Included preprocessing (`FunctionTransformer(engineer_titanic_features)` + `ColumnTransformer`) inside the tunable pipeline so every CV fold fits independently (`0` leakage verified by pytest).
- [x] Selected winner (`RandomForestClassifier`, CV `0.8835`) strictly on CV score, retrained on full training partition, serialized to `models/tuned_model.pkl`, and verified raw DataFrame predictions including unseen categories.
- [x] Completed [`models/model_card.md`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D2/models/model_card.md) reporting measured CV gain alongside the `-0.0165` holdout regression honestly without overclaiming.
- [x] Executed live notebook (`4` cells, `3` code cells, `0` errors), validation suite (`7/7 PASSED`), and pytest (`4/4 PASSED`, `0` warnings).
- [x] Captured genuine UTF-8-BOM execution, validation, and pytest logs (`evidence/01`–`03`).
- [x] Offline technical review reference (`CIA Review — Offline Reference`) generated at [`evidence/CIA_review_W4D2.html`](evidence/CIA_review_W4D2.html) and [`evidence/CIA_review_W4D2.png`](evidence/CIA_review_W4D2.png) (`Offline AI-Assisted Code Reviewer`; not an external CIA/Grok portal response); `4/4` pytest passed (`7/7` validation checks).
- [ ] Manual VS Code terminal screenshot captured (`evidence/W4D2_VSCode_Terminal_Execution.png`).
- [ ] External CIA Full Stack Mentor Mode reviews (Interactions 1 & 2) submitted and completed via portal.
- [x] Git stage, commit, and push performed on `feat/aiml-W4-dhanush`.
