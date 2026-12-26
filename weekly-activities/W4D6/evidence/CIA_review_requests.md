# W4D6 — CIA Full Stack Mentor Mode Review Requests

> **Note:** Genuine Cynaris Intelligent Assistant (CIA) portal mentor interactions have not been executed yet. These two structured requests are prepared for submission to the CIA portal once you are ready.

---

## Interaction 1 — AIF360 Fairness Audit, Reweighing Methodology & SHAP LinearExplainer Review

Please review my W4D6 Responsible AI implementation (`weekly-activities/W4D6/`):

1. **UCI Adult Income Fairness Audit (`src/adult_income_pipeline.py`, `src/fairness_audit.py`):**
   - Acquired raw UCI Adult (`48,842` rows), preserved `?` missing indicators for inspection, deduplicated `52` exact rows before splitting (`48,790` clean rows), and stratified `80/20` (`39,032` train / `9,758` test) on `(income_binary, sex_binary)`.
   - Defined favorable outcome `>50K (1)`, unfavorable `<=50K (0)`, privileged `sex_binary=1 (Male)`, unprivileged `sex_binary=0 (Female)`.
   - Computed baseline LogisticRegression metrics (`Accuracy=0.8473`, `F1=0.6496`, `ROC-AUC=0.9011`, `Disparate Impact=0.3068`, `SPD=-0.1767`, `EOD=-0.0842`, `AOD=-0.0814`) and applied `aif360.algorithms.preprocessing.Reweighing` strictly on the training `BinaryLabelDataset` (`Female >50K` weight `2.1896`, `Male >50K` weight `0.7877`), improving `Disparate Impact` to `0.6706` and narrowing `SPD` to `-0.0670` while highlighting the empirical parity vs. equal opportunity trade-off (`EOD=+0.2007`, `Accuracy=0.8429`).
2. **Explainability (`src/explainability.py`):**
   - Used `shap.LinearExplainer` directly on preprocessed standardized + one-hot feature matrices aligned via `get_feature_names_out()` (`105` features), generating beeswarm, feature-importance bar, and local waterfall explanations.

**Review Questions:**
- Are training-only imputation/scaling, deduplication prior to split, and training-only `Reweighing` weights free of test leakage?
- Is the interpretation of the 80% rule as a heuristic (and the parity vs. equal-opportunity divergence) statistically accurate?
- Are there edge cases or robustness tests missing from `tests/test_w4d6.py`?

---

## Interaction 2 — Week 4 Model Card PDF, Cross-Day Model Separation & Indian AI Bias Case Review

Please review the transparency deliverables in `weekly-activities/W4D6/reports/`:

1. **Model Card PDF (`src/model_card.py` -> `reports/model_card.pdf`):**
   - Covers all 12 standard sections on a single validated page (`pypdf`) for **W4D5 `LogisticRegression_TFIDF`** (`Accuracy=0.7956`, `F1=0.7953`, `ROC-AUC=0.8930` on `597` deduplicated UCI Sentiment reviews), explicitly disclosing that the text dataset lacks demographic attributes while clearly separating this model from W4D2 Titanic `RandomForestClassifier` and the W4D6 Adult Income audit classifier.
2. **Indian AI Bias Case Study (`src/india_bias_case.py` -> `reports/india_bias_case.md`):**
   - Synthesizes verified primary disclosures across NITI Aayog's November 2022 Facial Recognition Technology paper, Scroll.in's August 2021 commercial FRT audit on Indian electoral rolls (`0.5%` men vs. `3%` women error rate), and *Sadhan Haldar v. NCT of Delhi* (Delhi HC / IFF RTI `80%` similarity threshold), separating documented facts from our proposed technical safeguards.

**Review Questions:**
- Does `reports/model_card.pdf` accurately reflect W4D5's model scope, limitations, and zero-demographic disclosure without misattributing Adult Income or Titanic metrics?
- Does `reports/india_bias_case.md` strictly separate verified primary facts from our proposed operational remediations?
