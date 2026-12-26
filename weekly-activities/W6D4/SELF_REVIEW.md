# W6D4 Self-Review - RAG Pipeline: LangChain + ChromaDB

- [x] Verified `chromadb==1.5.9` + `langchain-chroma==1.2.0` + `nomic-embed-text` (`768-D`) persistent cosine collection (`25` chunks: `20` docs + `5` PDF chunks).
- [x] Verified similarity ranking, metadata `where` filtering, PDF chunking, top-3 retrieval, and grounded Ollama answers against actual PDF content.
- [x] Documented exact command to regenerate runtime `chroma_store/` deterministically.
- [x] Verified pytest unit test (`test_w6d4.py`) cleanly.
- [x] **Offline Technical Review Reference (`CIA Review — Offline Reference`):** Generated [`evidence/CIA_review_W6D4.html`](evidence/CIA_review_W6D4.html) and [`evidence/CIA_review_W6D4.png`](evidence/CIA_review_W6D4.png) (`Offline AI-Assisted Code Reviewer`; not external portal output); `1/1` pytest passing (`0` warnings).
- [ ] **Genuine VS Code Terminal Screenshot:** Pending manual capture in `W6D4/evidence/`.
- [ ] **External CIA Mentor Interactions (x2):** Requests prepared in [`evidence/W6D4_CIA_review_requests.md`](evidence/W6D4_CIA_review_requests.md); portal interaction pending.
- [x] **Git Publication (`feat/aiml-W6-dhanush`):** Implementation and offline review evidence committed and published (`data/chroma_store/` runtime files excluded).
