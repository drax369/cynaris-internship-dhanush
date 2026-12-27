# W5D5 Self-Review - Local Q&A Bot

- [x] Unified W5D1-W5D4 components cleanly inside [`src/rag_pipeline.py`](src/rag_pipeline.py) and built Streamlit UI [`src/qa_app.py`](src/qa_app.py) (verified via `AppTest`).
- [x] Verified multi-PDF ingestion (`12` chunks across `2` PDFs), duplicate skip (`12`), disk restart persistence, corrupted PDF error handling, and offline Ollama safety.
- [x] Documented all 4 evaluation categories honestly, including conservative 3B refusal behavior on `QA2` cross-document synthesis.
- [x] Verified `2/2` pytest integration tests cleanly.
- [x] **Offline Technical Review Reference (`CIA Review — Offline Reference`):** Generated [`evidence/CIA_review_W5D5.html`](evidence/CIA_review_W5D5.html) and [`evidence/CIA_review_W5D5.png`](evidence/CIA_review_W5D5.png) (`Offline AI-Assisted Code Reviewer`; not external portal output); `2/2` pytest passing (`0` warnings).
- [ ] **Genuine Screenshots (VS Code Terminal & Streamlit UI):** Pending manual capture in `W5D5/evidence/`.
- [ ] **External CIA Mentor Interactions (x2):** Requests prepared in [`evidence/W5D5_CIA_review_requests.md`](evidence/W5D5_CIA_review_requests.md); portal execution pending.
- [x] **Git Publication (`feat/aiml-W5-dhanush`):** Implementation and offline review evidence committed and published (`data/chroma_store/` runtime files excluded).
