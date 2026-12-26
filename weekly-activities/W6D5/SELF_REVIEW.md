# W6D5 Self-Review - Integrated Document Chatbot

- [x] Unified W6D1-W6D4 components cleanly inside [`src/chatbot.py`](src/chatbot.py) with zero duplicated chain/memory/agent code.
- [x] Built polished Streamlit UI [`src/app.py`](src/app.py) supporting PDF upload, sample loading, RAG follow-up memory, grounded citations, two-tool agent mode, empty/loading/error states, verified via `AppTest`.
- [x] Executed live follow-up document Q&A, absent-fact refusal, duplicate skip, and shared 5-chain/5-turn/3-agent checks on `llama3.2:3b`.
- [x] Verified `2/2` pytest tests cleanly (`0` warnings).
- [x] **Offline Technical Review Reference (`CIA Review — Offline Reference`):** Generated [`evidence/CIA_review_W6D5.html`](evidence/CIA_review_W6D5.html) and [`evidence/CIA_review_W6D5.png`](evidence/CIA_review_W6D5.png) (`Offline AI-Assisted Code Reviewer`; not external portal output); `2/2` pytest passing (`0` warnings, includes `AppTest`).
- [ ] **Genuine Screenshots (VS Code Terminal & Live Streamlit UI):** Pending manual capture in `W6D5/evidence/`.
- [ ] **External CIA Mentor Interactions (x2):** Requests prepared in [`evidence/W6D5_CIA_review_requests.md`](evidence/W6D5_CIA_review_requests.md); portal interaction pending.
- [x] **Git Publication (`feat/aiml-W6-dhanush`):** Implementation and offline review evidence committed and published (`data/chroma_store/` runtime files excluded).
