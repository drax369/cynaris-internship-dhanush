# W4D6 — Responsible AI: Bias, Fairness & Transparency

Comprehensive Responsible AI workflow covering IBM AIF360 demographic fairness auditing and `Reweighing` mitigation on UCI Adult Income, exact additive model explainability with `shap.LinearExplainer`, an industry-standard one-page Model Card PDF for the **W4D5 Week 4 Evaluation Model**, and a primary-source Indian AI bias case study.

---

## 1. Cross-Day Model Separation (No Scope Confusion)

| Scope | Model Identifier | Dataset | Purpose in W4D6 |
|---|---|---|---|
| **W4D5 Evaluation Model** *(Model Card target)* | `LogisticRegression_TFIDF` (`W4D5/models/sentiment_model.pkl`, `79,993` bytes) | UCI *Sentiment Labelled Sentences* (`2,983` unique text reviews, zero demographic columns) | Documented in [`reports/model_card.pdf`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/reports/model_card.pdf) across all 12 standard sections |
| **W4D2 Tabular Classifier** *(Distinct reference)* | `RandomForestClassifier` (`W4D2/models/tuned_model.pkl`) | Titanic survival (`891` rows) | Explicitly distinguished in the Model Card overview; not retrained or altered |
| **W4D6 Fairness Audit Model** *(Built here)* | `LogisticRegression` (`models/adult_baseline_logreg.pkl`, `models/adult_reweighted_logreg.pkl`) | UCI Adult Income (`48,790` clean rows; `sex` protected attribute) | Audited with IBM `aif360`, explained with `shap.LinearExplainer`, mitigated with training-only `Reweighing` |

---

## 2. UCI Adult Income Dataset, Fairness Audit & Reweighing Results

- **Source:** UCI Machine Learning Repository (`https://archive.ics.uci.edu/static/public/2/adult.zip`, page `https://archive.ics.uci.edu/dataset/2/adult`, citation Kohavi 1996, CC BY 4.0; provenance in [`data/raw/dataset_source_metadata.json`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/data/raw/dataset_source_metadata.json)).
- **Cleaning & Split Hygiene:** Raw `48,842` rows (`?` missing counts: `workclass=2,799`, `occupation=2,809`, `native_country=857`), removed `52` exact duplicate rows before splitting -> `48,790` clean rows (`<=50K: 37,109`, `>50K: 11,681`; `Male: 32,614`, `Female: 16,176`). Jointly stratified `80/20` split (`39,032` train / `9,758` test, `random_state=42`) before any imputation, scaling, one-hot encoding, or reweighing.
- **Definitions:** Favorable outcome `>50K` (`income_binary=1`), unfavorable `<=50K` (`0`), privileged `Male` (`sex_binary=1`), unprivileged `Female` (`0`). Ground-truth base rate: `Male=0.3039`, `Female=0.1093`.

| Stage (Untouched Test n=9,758) | Accuracy | Precision | Recall | F1 | ROC-AUC | Disparate Impact | Stat. Parity Diff | Equal Opp. Diff | Avg Odds Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline `LogisticRegression`** | 0.8473 | 0.7208 | 0.5912 | 0.6496 | 0.9011 | 0.3068 | -0.1767 | -0.0842 | -0.0814 |
| **`Reweighing` + `LogisticRegression`** | 0.8429 | 0.7272 | 0.5501 | 0.6264 | 0.8919 | **0.6706** | **-0.0670** | 0.2007 | 0.1000 |

- **80% Heuristic & Trade-Off Insight:** Baseline Disparate Impact (`0.3068`) falls well below the `0.80` screening heuristic (note: `0.80` is a screening rule, not definitive legal proof). Training-only `Reweighing` applied subgroup weights (`Female_gt50K=2.1896`, `Female_le50K=0.8540`, `Male_gt50K=0.7877`, `Male_le50K=1.0927`), more than doubling Disparate Impact (`0.3068 -> 0.6706`) and cutting demographic parity gap (`-0.1767 -> -0.0670`) for only `-0.0044` Accuracy cost, while shifting Equal Opportunity Difference from `-0.0842` to `+0.2007`—illustrating the mathematical trade-off between demographic parity and true-positive parity.

---

## 3. SHAP `LinearExplainer` & Generated Reports

- **SHAP Attribution (`src/explainability.py`):** Exact additive log-odds decomposition across `105` preprocessed features (`E[f(x)] = -1.7474`), led globally by `marital_status_Married-civ-spouse` (`mean|SHAP|=0.7681`), `capital_gain` (`0.6944`), `education_num` (`0.5227`), `marital_status_Never-married` (`0.4865`), and `sex_Female` (`0.4274`). Visualized via [`evidence/plots/shap_summary_beeswarm.png`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/evidence/plots/shap_summary_beeswarm.png), [`evidence/plots/shap_feature_importance_bar.png`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/evidence/plots/shap_feature_importance_bar.png), and local instance Test Row `#308` [`evidence/plots/shap_local_waterfall.png`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/evidence/plots/shap_local_waterfall.png).
- **One-Page Model Card PDF ([`reports/model_card.pdf`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/reports/model_card.pdf)):** Built with `reportlab` and validated via `pypdf` (`1` page, `4,953` bytes, `3,529` extracted characters, all `12` required sections present, explicit zero-demographic disclosure for W4D5 text sentiment data).
- **Indian AI Bias Case Study ([`reports/india_bias_case.md`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D6/reports/india_bias_case.md)):** Synthesizes verified primary disclosures across NITI Aayog's Nov 2022 Facial Recognition Technology paper (`0.5%` men vs. `3%` women error rate across four commercial FRT tools per Scroll.in Aug 2021 audit), *Sadhan Haldar v. NCT of Delhi* (`2%` initial accuracy), and IFF RTI (`80%` match threshold), distinguishing documented facts from proposed operational safeguards.

---

## 4. Verification Commands

```powershell
..\..\.venv\Scripts\python.exe -m src.main
..\..\.venv\Scripts\python.exe -m src.data_validation --execute-notebook
..\..\.venv\Scripts\python.exe -m pytest -v
```


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W4D6.html`](evidence/CIA_review_W4D6.html) and [`evidence/CIA_review_W4D6.png`](evidence/CIA_review_W4D6.png).
- **Verified Automated Suite:** `6 passed, 3 warnings` (`pytest -v weekly-activities/W4D6/tests`); `10/10` validation checks pass.
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W4D6_VSCode_Terminal_Execution.png`) and external CIA portal mentor review interactions (`evidence/CIA_review_requests.md`).
