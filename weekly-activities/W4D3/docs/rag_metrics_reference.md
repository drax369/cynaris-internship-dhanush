# Choose the Right Metrics — Classification & Evaluation Reference

## 1. Binary Classification Metric Selection Guide
- **Accuracy:** Measures total correct predictions divided by total instances `(TP + TN) / N`. Reliable only when classes are balanced and false-positive / false-negative costs are roughly equal.
- **Precision (`TP / (TP + FP)`):** Crucial when false positives are expensive (e.g., spam filtering or flagging safe transactions as fraud).
- **Recall / Sensitivity (`TP / (TP + FN)`):** Crucial when missed positives / false negatives carry high cost (e.g., medical screening, manufacturing defect detection, or missing survival recoveries).
- **F1-Score:** Harmonic mean of Precision and Recall (`2 * P * R / (P + R)`), preventing inflated scores when a classifier predicts the majority class exclusively.
- **ROC-AUC:** Evaluates probability ranking across every possible decision threshold (`0.0` to `1.0`). Chosen as the primary optimization metric in W4D1 and W4D2 so model selection does not depend on an arbitrary `0.50` cutoff.

## 2. Generalization & Evaluation Hygiene
- Never fit scalers, imputers, encoders, or hyperparameter tuning loops on the held-out test split.
- Cross-validation (Stratified K-Fold) estimates variance across training folds, while an untouched holdout set verifies out-of-sample performance after selection is frozen.
- In small tabular benchmarks (`712` train / `179` test Titanic records), tuned non-linear ensembles can score higher during 5-fold CV (`0.8835` ROC-AUC) yet regress slightly on a single small holdout split (`0.8300` vs `0.8465` LogisticRegression baseline), requiring transparent reporting of both metrics.
