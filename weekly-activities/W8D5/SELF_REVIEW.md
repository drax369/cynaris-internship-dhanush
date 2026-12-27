# W8D5 Self-Review

## 1. Reflection & Engineering Takeaways

- **Why Pure-Python Okapi BM25 + Persistent ChromaDB RRF Worked Best:** Inspecting `.venv` showed `rank-bm25` was not installed. Implementing deterministic persistent `PersistentBM25Index` (`bm25_index.json`) paired with ChromaDB (`PersistentClient`) delivered exact rare-symbol matching (`HYB-RRF-101`, `rrf_k=60`) plus semantic recall without unnecessary package churn.
- **Empirical Calibration Caught During Live Ollama Verification (Interaction 1 -> Interaction 2):**
  1. Live smoke testing revealed `nomic-embed-text` cosine similarity on completely unrelated text (`"quarterly cocoa harvest yield in Antarctica during 1994"`) still reached `0.4553` (above initial threshold `0.34`), and `llama3.2:3b`'s polite refusal sentence wasn't caught cleanly if only checking the literal default phrase across the whole reply.
  2. Raising `min_dense_similarity` to `0.50` (`W8D5Settings`) and inspecting only the synthesized answer section (plus `"evidence quotes:\nnone"`) eliminated spurious citations on abstentions **without** falsely flagging valid cited answers that quote the abstention standard (`test_abstention_quote_in_grounded_answer_stays_cited`).
- **Windows File Lock Hygiene:** Explicit `close()` teardown (`_system.stop()` + `SharedSystemClient.clear_system_cache()` wrapped in `contextlib.suppress`) prevented `PermissionError` in `tmp_path` test teardown.

## 2. Completion Checklist

- [x] Multi-format ingestion (`.pdf`, `.txt`, `.md`) + SHA-256 deduplication + document removal
- [x] Persistent ChromaDB + Okapi BM25 + RRF hybrid retrieval with inline citations
- [x] Prompt-injection detection & `<untrusted_passage>` isolation + honest abstention gate
- [x] Refined Streamlit UI + live Chrome capture (`Streamlit_UI_W8D5.png`)
- [x] `ruff` `0` errors + `8/8` offline/UI pytest pass + real Ollama smoke verified
- [x] Two offline CIA technical review interactions recorded (`W8D5_CIA_review_records.md`, `CIA_review_W8D5*.png`)
- [ ] External live CIA portal interaction & user native desktop screenshot (Pending user portal action)
