# W4D6 Self-Review — Responsible AI: Bias, Fairness & Transparency

## Verification Checklist

- [x] **Dataset Acquisition & Provenance:** Official UCI Adult Income dataset archived (`adult_income.csv`, `dataset_source_metadata.json`); `48,842` raw -> `48,790` clean rows after deduplication; `?` preserved for explicit auditing and imputed strictly inside training pipeline (`src/adult_income_pipeline.py`).
- [x] **AIF360 Fairness Audit & Training-Only Reweighing:** Favorable (`>50K`) and protected (`sex`: `Male=1`, `Female=0`) definitions explicit; baseline metrics (`DI=0.3068`, `SPD=-0.1767`, `EOD=-0.0842`, `AOD=-0.0814`) and post-Reweighing metrics (`DI=0.6706`, `SPD=-0.0670`, `EOD=0.2007`, `AOD=0.1000`, `Acc=0.8429`) evaluated on untouched test split (`src/fairness_audit.py`).
- [x] **SHAP LinearExplainer Explainability:** Exact closed-form `shap.LinearExplainer` aligned across `105` preprocessed features (`E[f(x)]=-1.7474`), producing beeswarm, mean |SHAP| bar, and local waterfall plots (`src/explainability.py`).
- [x] **Week 4 Evaluation Model Card PDF:** One-page `reportlab` PDF verified via `pypdf` (`1` page, all `12` sections present, explicit zero-demographic disclosure for **W4D5 `LogisticRegression_TFIDF`**, cleanly separated from W4D2 Titanic & W4D6 Adult Income).
- [x] **Indian AI Bias Case Study:** Primary-source case summary (`reports/india_bias_case.md`) separating documented findings (NITI Aayog Nov 2022, Scroll.in Aug 2021, *Sadhan Haldar*, IFF) from proposed technical fixes.
- [x] **Notebook & Automated Checks:** [`notebooks/responsible_ai_bias_fairness.ipynb`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/notebooks/responsible_ai_bias_fairness.ipynb) executed end-to-end with zero errors (`10/10` validation checks passing; `6/6` pytest cases passing).
- [x] **Offline Technical Review Reference (`CIA Review — Offline Reference`):** Generated [`evidence/CIA_review_W4D6.html`](evidence/CIA_review_W4D6.html) and [`evidence/CIA_review_W4D6.png`](evidence/CIA_review_W4D6.png) (`Offline AI-Assisted Code Reviewer`; not an external CIA/Grok portal response); `6/6` pytest passed (`10/10` validation checks).
- [ ] **Manual VS Code Terminal Screenshot:** Pending manual capture in VS Code integrated terminal after reviewing outputs.
- [ ] **External CIA Full Stack Mentor Interactions (x2):** Requests prepared in `evidence/CIA_review_requests.md`; portal interaction pending.
- [x] **Git Stage / Commit / Push:** Published on `feat/aiml-W4-dhanush`.

## Evidence Artifacts

- [`evidence/01_dataset_and_execution.txt`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/evidence/01_dataset_and_execution.txt)
- [`evidence/02_fairness_metrics.txt`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/evidence/02_fairness_metrics.txt)
- [`evidence/03_mitigation_results.txt`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/evidence/03_mitigation_results.txt)
- [`evidence/04_shap_results.txt`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/evidence/04_shap_results.txt)
- [`evidence/05_model_card_validation.txt`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/evidence/05_model_card_validation.txt)
- [`evidence/06_pytest_results.txt`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/evidence/06_pytest_results.txt)
- [`evidence/CIA_review_requests.md`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/evidence/CIA_review_requests.md)
- Plots under [`evidence/plots/`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/evidence/plots): `fairness_before_after_metrics.png`, `fairness_vs_utility_tradeoff.png`, `shap_summary_beeswarm.png`, `shap_feature_importance_bar.png`, `shap_local_waterfall.png`
