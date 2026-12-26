# W7D1 Self-Review - Haystack Pipeline Architecture

- [x] Mapped conceptual `FileConverter -> DocumentStore -> BM25Retriever -> Reader` explicitly to `haystack-ai==3.6.0` + `ollama-haystack==7.2.5` (`PyPDFToDocument`, `DocumentSplitter`, `InMemoryDocumentStore`, `InMemoryBM25Retriever`, `ChatPromptBuilder`, `OllamaChatGenerator`).
- [x] Indexed all `5` PDFs (`18` chunks in `27.96 ms`) and evaluated all `10` predefined questions (`MRR=1.0`, `mean BM25 latency=0.51 ms`).
- [x] Saved raw JSON telemetry, manual chunk audit report, and live Ollama execution evidence (`evidence/01_haystack_indexing_and_10qa.txt`).
- [x] Executed offline unit test (`evidence/02_w7d1_pytest.txt`).
- [ ] **Genuine VS Code Terminal Screenshot:** Pending manual capture in `W7D1/evidence/`.
- [ ] **CIA Mentor Interactions (x2):** Requests prepared in [`evidence/W7D1_CIA_review_requests.md`](evidence/W7D1_CIA_review_requests.md); portal interaction pending.
