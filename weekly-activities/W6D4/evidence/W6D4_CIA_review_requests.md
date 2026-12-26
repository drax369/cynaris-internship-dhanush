# W6D4 - CIA Full Stack Mentor Mode Review Requests

> **Status:** Genuine CIA portal interactions **Pending**. Do not mark complete until two genuine portal interactions occur.

## Interaction 1 - Persistent ChromaDB, Cosine Configuration & PDF Chunking
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please review `weekly-activities/W6D4/src/rag_store.py` and `src/main.py`:
> 1. Does configuring `Chroma(..., collection_metadata={"hnsw:space": "cosine"})` with `OllamaEmbeddings(model="nomic-embed-text")` and SHA-256 content-hash deduplication prevent length distortion and duplicate uploads cleanly?
> 2. Is keeping the runtime ChromaDB directory reproducible rather than committed cleanly documented in `W6D4/README.md`?

## Interaction 2 - Retrieval Filtering, Top-3 PDF Grounding & Testing
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please review `weekly-activities/W6D4/tests/test_w6d4.py` and `evidence/01_chromadb_20docs_and_filters.txt`–`02_pdf_top3_rag_verification.txt`:
> 1. Do metadata filtering (`where`), similarity thresholds, and top-3 PDF RAG grounding verify retrieved answers accurately against actual PDF page text?
> 2. Are corrupted/empty/oversized PDF edge cases safely guarded before splitting?
