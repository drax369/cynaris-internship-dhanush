# W8D5 — Local AI Research Assistant Capstone (Ollama + ChromaDB + Hybrid RAG)

## 1. Learning Objective & System Capabilities

W8D5 integrates all Week 8 RAG, security, persistence, testing, and serving practices into a privacy-first **Local AI Research Assistant Capstone** executing **100% locally** (`http://127.0.0.1:11434`, zero external cloud LLM calls):

- **Streaming Multi-Format Ingestion ([`src/ingestion.py`](src/ingestion.py)):** Bounded-buffer ingestion supporting **PDF (`pypdf`)**, **TXT**, and **Markdown (`.md`)**, tracking `doc_id`, `source`, `file_type`, `page_or_section`, `chunk_index`, and `content_hash`, with typed validation errors (`IngestionError`) for unsupported, empty, oversized, or corrupted files.
- **Persistent Hybrid Storage & Deduplication ([`src/vector_store.py`](src/vector_store.py), [`src/bm25_retriever.py`](src/bm25_retriever.py), [`src/hybrid_retriever.py`](src/hybrid_retriever.py)):**
  - Persistent **ChromaDB** (`PersistentClient`, `hnsw:space="cosine"`) using local `nomic-embed-text` vectors alongside persistent pure-Python **Okapi BM25** (`k1=1.5`, `b=0.75`).
  - Streaming **SHA-256** fingerprinting skips unchanged duplicate re-uploads (`duplicate_skipped: true`) and atomic `delete_document(doc_id)` removes chunks cleanly from both ChromaDB and BM25.
  - **Reciprocal Rank Fusion (`rrf_k=60`)** fuses dense and sparse rankings, deduplicates by `content_hash`, and emits inline citations `[Source: <filename>, <page_or_section>]`.
- **Grounded Generation, Security & Honest Abstention ([`src/generator.py`](src/generator.py), [`src/security.py`](src/security.py)):**
  - Wraps retrieved text in `<untrusted_passage>` delimiters, strips spoofed chat-control tags (`<|im_start|>`, etc.), and surfaces `security_warnings` when indirect prompt-injection directives appear.
  - Calibrated abstention gate (`min_dense_similarity=0.50` OR `min_bm25_fallback_score=2.25`) plus semantic abstention detection ensures unsupported queries return `"Insufficient evidence in retrieved context."` cleanly with zero fabricated citations.
- **Interactive Streamlit UI ([`src/ui_app.py`](src/ui_app.py)):** Refined slate/indigo dark hero banner, live Ollama status badge, KPI metrics, multi-file uploader, sample research corpus loader, per-document delete controls, multi-turn chat with expandable RRF/dense/BM25 evidence passages, and JSON/Markdown transcript downloads.

> **Excluded Runtime Storage Note:** Generated `data/chroma_store/` files created during live smoke runs are ignored via [`.gitignore`](.gitignore) and excluded from version control cleanly.

---

## 2. Project Structure

```text
weekly-activities/W8D5/
├── __init__.py
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── README.md
├── SELF_REVIEW.md
├── data/
│   ├── sample_docs/
│   │   ├── 01_hybrid_rag_rrf_architecture.pdf
│   │   ├── 02_local_persistence_dedup_guide.md
│   │   └── 03_security_abstention_protocols.txt
│   └── processed/
│       └── w8d5_smoke_report.json
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingestion.py
│   ├── bm25_retriever.py
│   ├── vector_store.py
│   ├── hybrid_retriever.py
│   ├── security.py
│   ├── generator.py
│   ├── assistant_service.py
│   ├── sample_corpus.py
│   ├── ui_app.py
│   └── main.py
├── tests/
│   ├── conftest.py
│   └── test_w8d5.py
└── evidence/
    ├── 01_w8d5_live_ollama_smoke.txt
    ├── 02_lint_and_pytest.txt
    ├── Streamlit_UI_W8D5.png
    ├── W8D5_CIA_review_records.md
    ├── CIA_review_W8D5.html / .png
    ├── CIA_review_W8D5_02.html / .png
    └── VSCode_{Implementation,Lint,Pytest,Terminal}_W8D5.png
```

---

## 3. Reproducible Verification Commands

Run from `weekly-activities/`:

```powershell
# 1. Ruff lint check (0 errors)
ruff check --config W8D5/pyproject.toml W8D5

# 2. Offline deterministic unit + Streamlit AppTest suite (8 tests)
python -m pytest -v W8D5/tests

# 3. Live local Ollama + persistent ChromaDB end-to-end smoke check (requires local Ollama)
python -u -m W8D5.src.main

# 4. Launch interactive Streamlit web UI
streamlit run W8D5/src/ui_app.py
```

---

## 4. Verified Results Summary

| Verification Check | Measured Result |
|---|---|
| `ruff check` (`W8D5/pyproject.toml`) | `All checks passed!` (`0` errors) |
| Offline Unit & UI Suite (`pytest -v W8D5/tests`) | `8 passed in 14.34s` (`0` warnings, includes Streamlit `AppTest`) |
| Live Ollama Smoke (`llama3.2:3b` + `nomic-embed-text`) | `3` sample docs (`7` chunks), SHA-256 duplicate re-upload skipped `3/3`, persisted reload verified, cited PDF/MD answers (`3164.8 ms` / `1758.03 ms`), out-of-scope abstention `abstained: true` (`26.67 ms`), prompt-injection warnings flagged without obeying |
| Live Streamlit UI Screenshot | Captured against real local Streamlit + ChromaDB + Ollama (`evidence/Streamlit_UI_W8D5.png`) |

---

## 5. Evidence Checklist

- [x] [`evidence/01_w8d5_live_ollama_smoke.txt`](evidence/01_w8d5_live_ollama_smoke.txt) & [`data/processed/w8d5_smoke_report.json`](data/processed/w8d5_smoke_report.json)
- [x] [`evidence/02_lint_and_pytest.txt`](evidence/02_lint_and_pytest.txt) — `ruff` `0` errors + `8/8` pytest pass
- [x] [`evidence/Streamlit_UI_W8D5.png`](evidence/Streamlit_UI_W8D5.png) — live Streamlit UI capture
- [x] [`evidence/W8D5_CIA_review_records.md`](evidence/W8D5_CIA_review_records.md) + rendered `CIA_review_W8D5*.png`
- [x] Four VS Code visual evidence PNGs (`Generated evidence view — based on recorded project artifacts`)
- [ ] External live CIA portal submission & native desktop capture (Pending user portal session)
