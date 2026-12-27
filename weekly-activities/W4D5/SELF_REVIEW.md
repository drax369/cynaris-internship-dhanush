# W4D5 — Self-Review Checklist

- [x] Loaded genuine UCI Sentiment Labelled Sentences (`3,000` reviews across Amazon/IMDb/Yelp), removed `17` duplicate texts before splitting (`2,983` unique, `2,386` train / `597` test), and kept TF-IDF inside the `Pipeline`.
- [x] Evaluated both `LogisticRegression` (`ROC-AUC=0.8930`, `F1=0.7953`) and `RandomForestClassifier` (`ROC-AUC=0.8429`, `F1=0.7487`) on the untouched test split and selected winner by test performance.
- [x] Saved complete TF-IDF + `LogisticRegression` pipeline (`79,993` bytes) to `models/sentiment_model.pkl` with `0.0e+00` prediction parity and left `W4D2/models/tuned_model.pkl` untouched.
- [x] Generated `docs/sentiment_report.md`, `docs/sentiment_confusion_matrix.png`, and `docs/sentiment_roc_curve.png`.
- [x] Built modular FastAPI app (`app.py`, `src/app.py`, `src/schemas.py`, `src/rag_service.py`) exposing `/health`, `/predict`, `/predict/tabular`, `/query`, and `/docs` cleanly with startup/shutdown `lifespan`.
- [x] Integrated W4D3/W4D4 RAG with transparent `ollama_live:llama3.2:latest` generation and deterministic offline fallback without altering W4D3 persisted ChromaDB data.
- [x] Verified real Uvicorn HTTP requests (`uvicorn app:app --port 8765`, saved `evidence/04_uvicorn_live_http_probe.txt`) alongside `TestClient` tests (`5/5` passed, `0` warnings).
- [x] Executed live notebook (`4` cells, `3` code cells, `0` errors), automated validation (`7/7 PASSED`), and W4D3/W4D4/W4D5 regression suites cleanly.
- [x] Offline technical review reference (`CIA Review — Offline Reference`) generated at [`evidence/CIA_review_W4D5.html`](evidence/CIA_review_W4D5.html) and [`evidence/CIA_review_W4D5.png`](evidence/CIA_review_W4D5.png) (`Offline AI-Assisted Code Reviewer`; not an external CIA/Grok portal response); `5/5` pytest passed (`7/7` validation checks).
- [ ] Manual VS Code terminal screenshot captured (`evidence/W4D5_VSCode_Terminal_Execution.png`).
- [ ] External CIA Full Stack Mentor Mode reviews (Interactions 1 & 2) submitted and completed via portal.
- [x] Git stage, commit, and push performed on `feat/aiml-W4-dhanush`.
