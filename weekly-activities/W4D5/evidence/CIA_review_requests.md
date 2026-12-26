# W4D5 — CIA Review Request Prompts (Full Stack Mentor Mode)

> Prepared prompts for manual submission in the Cynaris Intelligent Assistant (CIA) portal. Do not fabricate responses or mark interactions completed until genuine portal sessions occur.

## Interaction 1 — Initial Code, Sentiment Model & FastAPI Architecture Review Prompt

```text
Switch to Full Stack Mentor Mode. Please review my Week 4 Day 5 (W4D5) Capstone in `weekly-activities/W4D5/` before committing:

1. Binary Sentiment Classification (`src/sentiment_pipeline.py`):
   - Uses real UCI Sentiment Labelled Sentences (`3,000` Amazon/IMDb/Yelp reviews), removes `17` duplicate strings before `80/20` split (`2,386` train / `597` test), and keeps `clean_text` + TF-IDF inside sklearn `Pipeline`.
   - Compares `LogisticRegression` (Test `Acc=0.7956, F1=0.7953, ROC-AUC=0.8930`) vs `RandomForestClassifier` (`Acc=0.7571, F1=0.7487, ROC-AUC=0.8429`), persists winning TF-IDF + LR pipeline (`models/sentiment_model.pkl`, `0.0` probability diff), and leaves `W4D2/models/tuned_model.pkl` untouched.
2. FastAPI Serving & RAG Integration (`app.py`, `src/app.py`, `src/schemas.py`, `src/rag_service.py`):
   - `lifespan` loads sentiment model, optional W4D2 tabular model, and W4D3/W4D4 RAG service once at startup and releases Chroma handles cleanly on shutdown.
   - `/health` returns `503` if sentiment model failed to load; `/predict` classifies sentiment text with confidence & `422` validation on blank input; separate `/predict/tabular` preserves W4D2 without mixing schemas; `/query` integrates W4D4 metadata filtering + multi-query + live Ollama / offline fallback transparently.
3. Verification & Compatibility:
   - Verified with live `uvicorn app:app` HTTP probe (`GET /health 200`, `POST /predict 200`, `POST /query 200 ollama_live:llama3.2:latest`, `GET /docs 200`), `pytest` (`5 passed`, `0` warnings), `src.data_validation --execute-notebook` (`7/7 PASSED`), and W4D3/W4D4 regression tests.

Please critically inspect API error handling, model separation, RAG lifecycle cleanup, security, and test coverage before committing.
```

## Interaction 2 — Follow-Up Verification Prompt (Use After Addressing Interaction 1 Feedback)

```text
Follow-up review of `weekly-activities/W4D5/` after addressing Interaction 1 feedback. Re-check `src/sentiment_pipeline.py`, `src/app.py`, `src/rag_service.py`, `tests/test_w4d5.py`, and `README.md`, and provide a final commit-readiness verdict.
```
