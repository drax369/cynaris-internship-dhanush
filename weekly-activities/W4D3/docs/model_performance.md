# W4D3 — Model Performance & Serialization Report

## 1. Evaluated Artifact & Split Integrity
- **Source Model:** `W4D2/models/tuned_model.pkl` (`RandomForestClassifier` inside end-to-end `Pipeline`, verified binary format: `pickle protocol 4 (written by joblib.dump uncompressed)`, `2,001,131` bytes).
- **Split:** Exact stratified `80/20` Titanic split (`random_state=42`): `712` training rows (never refitted here) / `179` holdout rows (`0`: `110`, `1`: `69`).

## 2. Measured Holdout Evaluation Metrics (`n = 179`)

| Metric | Value | Why It Matters for Binary Classification (`survived`) |
|---|---:|---|
| **Accuracy** | **0.7821** | Overall fraction correct (`(43 + 97) / 179`); useful alongside class-aware metrics under mild `61.5% / 38.5%` class split. |
| **Precision** | **0.7679** | Positive predictive value (`TP / (TP + FP) = 43 / 56`); limits false survival predictions. |
| **Recall** | **0.6232** | True positive sensitivity (`TP / (TP + FN) = 43 / 69`); captures how many actual survivors are recovered. |
| **F1-Score** | **0.6880** | Harmonic mean balancing Precision (`0.7679`) and Recall (`0.6232`) on class `1`. |
| **ROC-AUC** | **0.8300** | Threshold-independent ranking metric chosen as primary tuning objective to compare probability separation without relying on a single cutoff (`0.50`). |

### Classification Report
```text
precision    recall  f1-score   support

Did Not Survive (0)     0.7886    0.8818    0.8326       110
       Survived (1)     0.7679    0.6232    0.6880        69

           accuracy                         0.7821       179
          macro avg     0.7782    0.7525    0.7603       179
       weighted avg     0.7806    0.7821    0.7769       179
```

## 3. Confusion Matrix Interpretation (`docs/confusion_matrix.png`)
- **True Negatives (TN = 97):** Correctly identified non-survivors (`97 / 110 = 88.2%`).
- **False Positives (FP = 13):** Non-survivors mistakenly predicted as surviving.
- **False Negatives (FN = 26):** Actual survivors missed by the `0.50` threshold (`26 / 69 = 37.7%` of positive class missed), explaining why Recall (`0.6232`) lags Precision (`0.7679`).
- **True Positives (TP = 43):** Correctly identified survivors (`43 / 69 = 62.3%`).

## 4. Honest Cross-Day Comparison (`W4D1` / `W4D2` / `W3D4`)
- **Tuning Optimization Metric (`roc_auc`):** `W4D2_RandomForest_Tuned` achieved **`0.8835`** 5-fold Train CV ROC-AUC (up `+0.0243` over `W4D1` LogisticRegression CV `0.8592`), which justified selecting it cleanly from training CV alone.
- **Holdout Comparison:** On the untouched `179`-row holdout split, `W4D2` RandomForest scores **`0.8300`** ROC-AUC (`-0.0165` vs W3D4 `LogisticRegression_Baseline` `0.8465`), confirming small-sample CV variance (`n = 712`) and showing why both CV and holdout reporting are essential before claiming production gains.

## 5. Serialization Verification (`joblib` vs `pickle`) & Security

| Method | Artifact Size | Save Time | Load Time | Prediction Parity |
|---|---:|---:|---:|---|
| joblib (compress=0) | 2,001,563 bytes | 0.0695s | 0.0482s | True (diff=0.0e+00) |
| joblib (compress=3) | 522,512 bytes | 0.0860s | 0.0559s | True (diff=0.0e+00) |
| stdlib pickle (HIGHEST_PROTOCOL) | 1,955,629 bytes | 0.0087s | 0.0087s | True (diff=0.0e+00) |

- **Comparison:** Uncompressed `joblib` stores NumPy arrays cleanly via pickle protocol 4 (`2,001,563` bytes), while `joblib(..., compress=3)` reduces disk footprint by `73.9%` (`522,512` bytes) at minimal CPU overhead, making `joblib` preferable over raw `pickle` for scikit-learn forests containing large numerical split arrays.
- **Security Consideration:** SECURITY NOTICE: Never deserialize untrusted .pkl or .joblib files. Both pickle and joblib rely on Python's pickle VM, which can execute arbitrary code via __reduce__ opcodes during loading. Only load artifacts produced inside verified, integrity-checked environments.
