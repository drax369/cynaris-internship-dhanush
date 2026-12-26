# W7D2 Self-Review - Haystack BM25 vs Dense Retrieval

- [x] Reused exact W7D1 5-PDF corpus (`18` identical chunks) and 10 shared questions for fair comparison.
- [x] Evaluated both `InMemoryBM25Retriever` and `InMemoryEmbeddingRetriever` (`nomic-embed-text`) across `Precision@1`, `Precision@3`, `Precision@5`, `Recall@5`, `MRR`, and query latency, plus 4 contrast probes.
- [x] Saved comparison chart PNG, CSV, JSON, Markdown report, and live terminal log (`evidence/01_bm25_vs_dense_eval.txt`).
- [x] Executed offline unit test (`evidence/02_w7d2_pytest.txt`).
- [x] **Offline Technical Review Reference (`CIA Review — Offline Reference`):** Generated [`evidence/CIA_review_W7D2.html`](evidence/CIA_review_W7D2.html) and [`evidence/CIA_review_W7D2.png`](evidence/CIA_review_W7D2.png) (`Offline AI-Assisted Code Reviewer`; not external portal output); `1/1` pytest passing (`W7 10/10`).
- [ ] **Genuine VS Code Terminal Screenshot:** Pending manual capture in `W7D2/evidence/`.
- [ ] **External CIA Mentor Interactions (x2):** Requests prepared in [`evidence/W7D2_CIA_review_requests.md`](evidence/W7D2_CIA_review_requests.md); portal interaction pending.
- [x] **Git Publication (`feat/aiml-W7-dhanush`):** Implementation and offline review evidence committed and published.
