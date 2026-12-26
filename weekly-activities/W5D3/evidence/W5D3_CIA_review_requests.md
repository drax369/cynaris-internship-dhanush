# W5D3 — CIA Full Stack Mentor Mode Review Requests

> **Status:** Genuine CIA portal interactions **Pending**. Do not mark complete until two genuine portal interactions occur.

## Interaction 1 — Persistent ChromaDB Design & PDF Ingestion Architecture
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please review `weekly-activities/W5D3/src/vector_store.py` and `src/pdf_ingestion.py`:
> 1. Is configuring `Chroma` with `collection_metadata={"hnsw:space": "cosine"}` and consistent `OllamaNomicEmbeddings(model="nomic-embed-text")` embeddings appropriate across CRUD and PDF ingestion?
> 2. Does SHA-256 `content_hash` deduplication alongside explicit `upsert_document` and `delete_documents` cleanly protect the index from accidental duplicates?

## Interaction 2 — PDF Verification, Windows Handle Hygiene & Test Coverage
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please review `weekly-activities/W5D3/tests/test_w5d3.py` and `evidence/02_pdf_top3_rag.txt`:
> 1. Are malformed/zero-byte/oversized PDF guards (`PDFIngestionError`), exact 1-indexed `page_number` provenance, and Windows Rust `SharedSystemClient` cleanup (`close()`) handled robustly?
> 2. Does top-3 retrieval over `cynaris_rag_handbook.pdf` accurately verify chunk size, overlap, and cosine distance facts against actual PDF text?
