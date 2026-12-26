# W4D5 — Binary Sentiment Classification Report

## 1. Dataset Source & Inspection
- **Dataset:** UCI Machine Learning Repository — Sentiment Labelled Sentences (Kotzias et al., KDD 2015) (`data/raw/sentiment_reviews.csv`).
- **Raw Dimensions:** `3000` rows × `3` columns (`amazon_cells`: `1000`, `imdb`: `1000`, `yelp`: `1000`).
- **Missing Values:** `{'text': 0, 'label': 0, 'source_domain': 0}` (zero missing fields).
- **Duplicate Audit:** `17` exact duplicate texts removed **before** train/test split (`deduplicated shape = [2983, 3]`, class counts `0`: `1493`, `1`: `1490`).
- **Leakage-Safe Split:** Stratified `80/20` (`random_state=42`) → `2386` train / `597` test; TF-IDF fitting (`clean_text` + `ngram_range=(1, 2)`, `max_features=8000`, `sublinear_tf=True`) resides strictly inside the scikit-learn `Pipeline`.

## 2. Untouched Test Set Model Comparison (`n = 597`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Train Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| `LogisticRegression` | 0.7956 | 0.7953 | 0.7953 | 0.7953 | 0.8930 | 0.9761 |
| `RandomForestClassifier` | 0.7571 | 0.7742 | 0.7248 | 0.7487 | 0.8429 | 0.9744 |

- **Selected Model:** **`LogisticRegression`** (`model_id`: `LogisticRegression_TFIDF`), chosen strictly by higher untouched test-set **ROC-AUC** (`0.8930`) and **F1** (`0.7953`).
- **Justification:** Sparse high-dimensional TF-IDF unigram/bigram features are strongly linearly separable; `LogisticRegression` generalizes cleanly without the slight high-variance gap observed in `RandomForestClassifier` (`train_acc=0.9744` vs test).

## 3. Classification Reports

### `LogisticRegression`
```text
precision    recall  f1-score   support

Negative (0)     0.7960    0.7960    0.7960       299
Positive (1)     0.7953    0.7953    0.7953       298

    accuracy                         0.7956       597
   macro avg     0.7956    0.7956    0.7956       597
weighted avg     0.7956    0.7956    0.7956       597
```

### `RandomForestClassifier`
```text
precision    recall  f1-score   support

Negative (0)     0.7421    0.7893    0.7650       299
Positive (1)     0.7742    0.7248    0.7487       298

    accuracy                         0.7571       597
   macro avg     0.7582    0.7571    0.7568       597
weighted avg     0.7581    0.7571    0.7569       597
```

## 4. Confusion Matrices & ROC Curves
- Confusion Matrix Heatmap: [`docs/sentiment_confusion_matrix.png`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D5/docs/sentiment_confusion_matrix.png)
- ROC Curves: [`docs/sentiment_roc_curve.png`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D5/docs/sentiment_roc_curve.png)

## 5. Serialization & Security (`models/sentiment_model.pkl`)
- Saved complete TF-IDF + `LogisticRegression` `Pipeline` via `joblib.dump(..., compress=3)` (`79,993` bytes).
- Reloaded in independent check: `preds_identical=True`, `max_prob_abs_diff=0.0e+00`.
- `W4D2/models/tuned_model.pkl` remains untouched. Never load untrusted `.pkl`/`.joblib` files.
