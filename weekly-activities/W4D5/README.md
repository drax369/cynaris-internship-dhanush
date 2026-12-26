# W4D5 — Sentiment Classifier Capstone + FastAPI Serving

## 1. Sentiment Classification Pipeline (`src/sentiment_pipeline.py`)

- **Dataset (`data/raw/sentiment_reviews.csv`):** UCI Machine Learning Repository — *Sentiment Labelled Sentences* (Kotzias et al., KDD 2015), `3,000` genuine human reviews (`amazon_cells`: `1,000`, `imdb`: `1,000`, `yelp`: `1,000`; `0` nulls; raw balance `1,500` neg / `1,500` pos).
- **Deduplication & Split Hygiene:** Removed `17` exact duplicate text strings **before** splitting (`2,983` unique reviews: `1,493` neg / `1,490` pos), then applied stratified `80/20` splitting (`2,386` train / `597` test, `random_state=42`). All TF-IDF normalization/vectorization fits strictly inside the scikit-learn `Pipeline`.

| Model | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Train Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| **`LogisticRegression`** *(Selected)* | **0.7956** | **0.7953** | **0.7953** | **0.7953** | **0.8930** | 0.9761 |
| `RandomForestClassifier` | 0.7571 | 0.7742 | 0.7248 | 0.7487 | 0.8429 | 0.9744 |

- **Selection & Serialization:** `LogisticRegression` won on untouched test **ROC-AUC (`0.8930` vs `0.8429`)** and **F1 (`0.7953` vs `0.7487`)** because high-dimensional sparse TF-IDF n-grams are strongly linearly separable. Saved complete pipeline (`79,993` bytes, `joblib compress=3`) to [`models/sentiment_model.pkl`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D5/models/sentiment_model.pkl) with `0.0e+00` probability diff upon reload. [`W4D2/models/tuned_model.pkl`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D5/../W4D2/models/tuned_model.pkl) remains untouched.
- **Reports & Plots:** [`docs/sentiment_report.md`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D5/docs/sentiment_report.md), [`docs/sentiment_confusion_matrix.png`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D5/docs/sentiment_confusion_matrix.png), [`docs/sentiment_roc_curve.png`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D5/docs/sentiment_roc_curve.png).

## 2. FastAPI Serving Layer (`app.py`, `src/app.py`, `src/schemas.py`, `src/rag_service.py`)

- **Startup / Shutdown Lifecycle:** Uses FastAPI `lifespan` to load `models/sentiment_model.pkl`, initialize the W4D3/W4D4 LangChain + ChromaDB (`69` metadata chunks) RAG service, and expose the optional W4D2 Titanic model once at startup, releasing ChromaDB handles cleanly on shutdown.
- **Endpoints:**
  - `GET /health` → Returns `200` (`status="healthy"`, `ready=true`, model/RAG status) or `503` if mandatory sentiment initialization fails.
  - `POST /predict` → Validates `{"text": "..."}` (`422` on blank/invalid input) and returns `sentiment`, `label`, `confidence`, `probabilities`, and `model_id`.
  - `POST /predict/tabular` → Separate typed endpoint preserving the W4D2 Titanic classifier without ever mixing tabular fields with text sentiment.
  - `POST /query` → Validates `{"question": "...", "top_k": 3, "metadata_filter": ...}` (`422` on invalid `top_k` or blank query), executing W4D4 metadata-filtered multi-query retrieval + local `ChatOllama(llama3.2:latest)` live generation (`ollama_live:llama3.2:latest`) or transparent `extractive_offline_fallback`.
  - `GET /docs` → Interactive OpenAPI Swagger documentation (`200`).

### Example Requests & Responses
```bash
# Sentiment
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"text":"Excellent battery life!"}'
# -> {"sentiment":"positive","label":1,"confidence":0.7823,"probabilities":{"negative":0.2177,"positive":0.7823},"model_id":"LogisticRegression_TFIDF"}

# RAG Query
curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" -d '{"question":"Why choose ROC-AUC instead of accuracy alone?","top_k":3,"metadata_filter":{"week_id":"W4D3"}}'
```

## 3. Verification & Uvicorn Launch Commands

```powershell
# Train, validate, test
..\..\.venv\Scripts\python.exe -m src.main
..\..\.venv\Scripts\python.exe -m src.data_validation --execute-notebook
..\..\.venv\Scripts\python.exe -m pytest -v

# Launch real Uvicorn ASGI server
..\..\.venv\Scripts\python.exe -m uvicorn app:app --reload
```


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W4D5.html`](evidence/CIA_review_W4D5.html) and [`evidence/CIA_review_W4D5.png`](evidence/CIA_review_W4D5.png).
- **Verified Automated Suite:** `5 passed` (`pytest -v weekly-activities/W4D5/tests`); `7/7` data validation checks pass.
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W4D5_VSCode_Terminal_Execution.png`) and external CIA portal mentor review interactions.
