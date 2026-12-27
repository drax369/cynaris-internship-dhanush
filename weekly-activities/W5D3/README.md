# W5D3 — ChromaDB: Vector Store Setup & Embedding Documents

## 1. Objective
Establish persistent cosine-similarity vector storage and reproducible PDF ingestion in [`src/vector_store.py`](src/vector_store.py) and [`src/pdf_ingestion.py`](src/pdf_ingestion.py), storing 24 curated technical knowledge chunks plus chunked pages from a sample reference PDF inside `data/chroma_store/`.

## 2. Implemented Features
- **Consistent Ollama Embeddings (`OllamaNomicEmbeddings`):** Maps all corpus documents, PDF chunks, and queries to `768`-dimensional vectors using `nomic-embed-text` (`default_timeout=180.0`, `batch_size=8` to handle cold GGUF swaps cleanly on 6 GB VRAM).
- **Persistent Cosine Index (`ChromaVectorStoreManager`):** Configures `chromadb.PersistentClient` with `hnsw:space='cosine'` so similarity = `1 - cosine_distance`.
- **Full CRUD & Deduplication:** Insert (`add_documents` with 16-char SHA-256 `content_hash` duplicate skipping), Update (`upsert_document`), Delete (`delete_documents`), Collection inspection (`inspect_collection`), Metadata filtering (`where`), and Windows Rust `SharedSystemClient` cleanup (`close()`).
- **PDF Ingestion (`extract_and_chunk_pdf`):** Creates/reads [`data/raw/cynaris_rag_handbook.pdf`](data/raw/cynaris_rag_handbook.pdf) (`4` pages), cleans text, splits at `chunk_size=450`, `chunk_overlap=75`, and preserves `doc_id`, `source`, `category`, `page_number`, `chunk_id`, and `content_hash`.

## 3. Verified Execution Results (`evidence/01_chromadb_collection.txt` & `02_pdf_top3_rag.txt`)
- **Collection State:** `32` persisted chunks (`24` sample docs + `8` PDF chunks), `distance_space='cosine'`, `embedding_dimension=768`.
- **Duplicate & CRUD Guards:** Resubmitting `3` docs skipped `3` duplicates cleanly; temporary probe upsert + delete returned `1` deletion cleanly.
- **Metadata Filter (`where={"category": "cost_optimization"}`):** Top-3 ranked `doc_20_c1` (`sim=0.6374`), `doc_23_c1` (`0.5499`), and `doc_21_c1` (`0.5283`).
- **PDF Top-3 RAG Check (`llama3.2:3b`, `5920.33 ms`):** Answered `chunk_size=450`, `chunk_overlap=75`, and `hnsw:space='cosine'` citing `cynaris_rag_handbook.pdf p.2` (`4/4` PDF fact checks passed).

## 4. Run Commands & Tests

```powershell
.venv\Scripts\python.exe -m W5D3.src.main
.venv\Scripts\python.exe -m pytest -v weekly-activities/W5D3/tests
```

- **Test Result:** `2 passed` (`test_w5d3.py`).


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W5D3.html`](evidence/CIA_review_W5D3.html) and [`evidence/CIA_review_W5D3.png`](evidence/CIA_review_W5D3.png).
- **Verified Automated Suite:** `2 passed` (`pytest -v weekly-activities/W5D3/tests`, `0` warnings).
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W5D3_VSCode_Terminal_Execution.png`) and external CIA mentor interactions (`evidence/W5D3_CIA_review_requests.md`).
