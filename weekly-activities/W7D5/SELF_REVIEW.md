# W7D5 Self-Review - Multi-Document RAG Capstone

- [x] Integrated Haystack BM25, persistent ChromaDB cosine storage, RRF fusion (`rrf_k=60`), LlamaIndex `ChromaVectorStore` interop, LangGraph (`StateGraph`), MLflow (`3.19.0` SQLite backend), and Ragas (`0.4.4`) cleanly in modular files.
- [x] Documented exact `crewai==1.15.54` exclusion (`openai` conflict with `haystack-ai==3.6.0`) and Ragas 3B judge parser/timeout behavior honestly without fabricating scores.
- [x] Built polished Streamlit UI [`src/app.py`](src/app.py) and verified ingestion, deduplication, conversational follow-up memory, citations, abstentions, and `AppTest` UI rendering (`2/2 passed`).
- [x] Captured live Ollama + MLflow + Ragas execution evidence in [`evidence/01_capstone_live_qa_and_mlops.txt`](evidence/01_capstone_live_qa_and_mlops.txt) and pytest evidence in [`evidence/02_w7d5_pytest.txt`](evidence/02_w7d5_pytest.txt).
- [x] **Offline Technical Review Reference (`CIA Review — Offline Reference`):** Generated [`evidence/CIA_review_W7D5.html`](evidence/CIA_review_W7D5.html) and [`evidence/CIA_review_W7D5.png`](evidence/CIA_review_W7D5.png) (`Offline AI-Assisted Code Reviewer`; not external portal output); `2/2` pytest passing (`W7 10/10`, includes `AppTest`).
- [ ] **Genuine Screenshots (VS Code Terminal & Live Streamlit UI):** Pending manual capture in `W7D5/evidence/`.
- [ ] **External CIA Mentor Interactions (x2):** Requests prepared in [`evidence/W7D5_CIA_review_requests.md`](evidence/W7D5_CIA_review_requests.md); portal interaction pending.
- [x] **Git Publication (`feat/aiml-W7-dhanush`):** Implementation and offline review evidence committed and published (`data/chroma_store/` and `data/mlruns/` excluded).
