# W7D3 Self-Review - LlamaIndex Document Indexing and Querying

- [x] Loaded multi-file `.txt` corpus via `SimpleDirectoryReader` and configured `OllamaEmbedding(nomic-embed-text)` + `Ollama(llama3.2:3b)`.
- [x] Executed 10 queries on in-memory `VectorStoreIndex` and identical 10 queries after disk reload of persistent `ChromaVectorStore` (`10/10` citation hits on both; `17.62 ms` reload).
- [x] Separated ingestion/indexing latency, disk reload latency, and online query/generation latency cleanly.
- [x] Verified offline pytest + persistence reload suite (`evidence/02_w7d3_pytest.txt`).
- [x] **Offline Technical Review Reference (`CIA Review — Offline Reference`):** Generated [`evidence/CIA_review_W7D3.html`](evidence/CIA_review_W7D3.html) and [`evidence/CIA_review_W7D3.png`](evidence/CIA_review_W7D3.png) (`Offline AI-Assisted Code Reviewer`; not external portal output); `1/1` pytest passing (`W7 10/10`).
- [ ] **Genuine VS Code Terminal Screenshot:** Pending manual capture in `W7D3/evidence/`.
- [ ] **External CIA Mentor Interactions (x2):** Requests prepared in [`evidence/W7D3_CIA_review_requests.md`](evidence/W7D3_CIA_review_requests.md); portal interaction pending.
- [x] **Git Publication (`feat/aiml-W7-dhanush`):** Implementation and offline review evidence committed and published (`data/chroma_store/` runtime files excluded).
