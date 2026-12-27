# Responsible AI Fairness Audits and Model Cards

## 1. Group Fairness Metrics and Pre-Processing Mitigation
Fairness auditing evaluates protected subgroups using Disparate Impact (with an acceptable four-fifths lower bound of 0.80), Statistical Parity Difference (target close to 0.0), Equal Opportunity Difference, and Average Odds Difference. AIF360 Reweighing adjusts training sample weights strictly on the training partition before model fitting, raising Disparate Impact on Adult Income from 0.3068 to 0.6706 while keeping holdout evaluation data untouched.

## 2. Model Explainability and Demographic Scope Disclosure
Linear models support exact closed-form Shapley attribution via shap.LinearExplainer without Monte Carlo perturbation variance. Model cards must explicitly disclose dataset limits and abstain from fabricating demographic bias statistics when a deployed model, such as a text sentiment classifier, was trained without demographic attributes.

## 3. Audit Trail Reproducibility
Every fairness audit archives dataset provenance SHA checksums, split sizes, mitigation trade-off plots, and automated pytest checks.
