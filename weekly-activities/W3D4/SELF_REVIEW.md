# W3D4 — Self-Review Checklist

- [x] SVM and KNN scaling necessity demonstrated quantitatively and plotted (`w3d4_svm_knn_scaling_impact.png`).
- [x] KNN `n_neighbors` sensitivity and Bagging vs `RandomForestClassifier` feature subsampling demonstrated.
- [x] `SVC_RBF_Scaled` and `KNN_k7_Scaled` appended cleanly to `models/results.csv` (`15` rows, `5` models).
- [x] Best model (`LogisticRegression_Baseline`, `roc_auc=0.8465`) selected by compatible metric direction and retrained end-to-end on the full `712`-row training split inside a `Pipeline`.
- [x] Final pipeline serialized with `joblib` to `models/best_model.pkl` and verified on unseen raw DataFrame inputs; `models/model_card.md` populated with actual results.
- [x] Automated validation (`6/6`), live notebook execution (`4` cells, `3` code cells, `0` errors), and pytest (`1/1`, `1` non-blocking `SVC(probability=True)` FutureWarning) passed cleanly.
- [x] Offline technical review reference (`CIA Review — Offline Reference`) generated at [`evidence/CIA_review_W3D4.html`](evidence/CIA_review_W3D4.html) and [`evidence/CIA_review_W3D4.png`](evidence/CIA_review_W3D4.png) (`Offline AI-Assisted Code Reviewer`; not an external CIA/Grok portal response); `1/1` pytest passed (`6/6` validation checks).
- [x] Manual VS Code terminal screenshot preserved (`evidence/W3D4_VSCode_Terminal_Execution.png`).
- [ ] External CIA Full Stack Mentor Mode reviews (Interactions 1 & 2) submitted and completed.
- [x] Git stage, commit, and push performed on `feat/aiml-W3-dhanush`.
