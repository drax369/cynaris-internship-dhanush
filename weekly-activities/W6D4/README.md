# W6D4 - RAG Pipeline: LangChain + ChromaDB

## 1. Objective
Build and verify a persistent cosine-similarity LangChain + ChromaDB RAG pipeline ([`src/rag_store.py`](src/rag_store.py)) indexing 20 distinct sample knowledge documents plus chunked PDF content (`cynaris_w6_langchain_guide.pdf`), evaluating similarity search, metadata filtering, top-3 retrieval, and source-grounded Ollama generation.

## 2. Architecture & Reproduction
- **Stack Compatibility:** Verified `chromadb==1.5.9`, `langchain-chroma==1.2.0`, `langchain-ollama==1.2.0`, and `OllamaEmbeddings(model="nomic-embed-text")` (`768` dimensions).
- **Index Configuration:** `chromadb.PersistentClient` with `collection_metadata={"hnsw:space": "cosine"}` and SHA-256 `content_hash` deduplication.
- **PDF Processing:** `pypdf.PdfReader` + `RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60)` preserving `doc_id`, `source`, `category`, `page_number`, and `chunk_id`.
- **Reproducing the ChromaDB Collection:** Runtime binary databases under `data/chroma_store/` are regenerated deterministically via `python -m W6D4.src.main` rather than committed blindly as binary artifacts.

## 3. Verified Execution Results (`evidence/01_chromadb_20docs_and_filters.txt` & `02_pdf_top3_rag_verification.txt`)
- **Collection Inspection:** `25` persisted chunks (`20` sample docs + `5` PDF chunks), `distance_space='cosine'`, `embedding_dimension=768`.
- **Similarity Search Demo:** `"How does AST calculator avoid dangerous eval?"` matched `w6_doc_12_c1` at rank #1 (`cosine_similarity=0.8016`, `distance=0.1984`).
- **Metadata Filter (`where={"category": "memory"}`):** Returned `w6_doc_07_c1` (`0.6798`), `w6_doc_06_c1` (`0.6515`), `w6_doc_09_c1` (`0.6314`).
- **PDF Top-3 Grounded RAG (`llama3.2:3b`, `19.7 ms` retrieval / `1896.2 ms` LLM):** Correctly answered `chunk_size=400` and `chunk_overlap=60` with citation `[Source: cynaris_w6_langchain_guide.pdf, p.2, chunk:...]`; honestly reported similarity floor `0.35` as absent from the top-3 chunks retrieved (located in rank #4 chunk `p3_c2`), demonstrating refusal of unretrieved claims.

## 4. Run Commands & Tests

```powershell
.venv\Scripts\python.exe -m W6D4.src.main
.venv\Scripts\python.exe -m pytest -v weekly-activities/W6D4/tests
```

- **Test Result:** `1 passed` (`tests/test_w6d4.py`).
- **Artifacts:** [`reports/w6d4_rag_report.md`](reports/w6d4_rag_report.md), [`evidence/01_chromadb_20docs_and_filters.txt`](evidence/01_chromadb_20docs_and_filters.txt), [`evidence/02_pdf_top3_rag_verification.txt`](evidence/02_pdf_top3_rag_verification.txt).


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W6D4.html`](evidence/CIA_review_W6D4.html) and [`evidence/CIA_review_W6D4.png`](evidence/CIA_review_W6D4.png).
- **Verified Automated Suite:** `1 passed` (`pytest -v weekly-activities/W6D4/tests`, `0` warnings).
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W6D4_VSCode_Terminal_Execution.png`) and external CIA mentor interactions (`evidence/W6D4_CIA_review_requests.md`).
