# W7D5 - Multi-Document RAG Capstone

## 1. Objective
Deliver the integrated Week 7 Capstone unifying **Haystack BM25 (`InMemoryBM25Retriever`)**, **persistent ChromaDB cosine storage (`nomic-embed-text`)**, **Reciprocal Rank Fusion (`rrf_k=60`)**, **LlamaIndex `ChromaVectorStore` interoperability**, **LangGraph (`StateGraph`) conditional abstention routing**, **MLflow (`3.19.0`) SQLite experiment tracking**, **Ragas (`0.4.4`) evaluation**, and a **polished Streamlit UI** ([`src/app.py`](src/app.py)).

## 2. Implemented Architecture
- **Core Engine ([`src/capstone_engine.py`](src/capstone_engine.py)):**
  - Supports multi-file `.pdf`, `.txt`, and `.md` ingestion (`extract_chunks_from_bytes`) with SHA-256 `chunk_hash` duplicate protection.
  - Supports `hybrid` (`BM25 + Chroma RRF`), `dense`, and `bm25` retrieval modes plus conversational follow-up query expansion (`_expand_followup_query`).
  - Orchestrates `retrieve -> evidence_gate -> generate | abstain` cleanly via `langgraph.graph.StateGraph`. (`crewai==1.15.54` is excluded per dependency compatibility audit because it conflicts with `haystack-ai==3.6.0` on `openai<3,>=2.30.0` vs `openai>=3.26.0`.)
- **MLOps & Evaluation ([`src/mlops_eval.py`](src/mlops_eval.py)):**
  - Logs parameters, groundedness diagnostics, and Ragas metrics to a local SQLite MLflow backend (`data/mlruns/mlflow.db`).
  - Evaluates live answers with `ragas.evaluate` (`Faithfulness`, `AnswerRelevancy`) wrapped over `ChatOllama` and `OllamaEmbeddings`, reporting partial/JSON-parse outcomes honestly without fabricated numbers.
- **Streamlit UI ([`src/app.py`](src/app.py)):**
  - Hero header, live Ollama status badge, model & retrieval selector, multi-file uploader + one-click shared 5-PDF loader, chunk/file/turn metrics, clear-memory & reset-index controls, empty-state guidance, citation accordions, and explicit abstention warnings.

## 3. Verified Live Execution Results (`evidence/01_capstone_live_qa_and_mlops.txt`)
- **Ingestion & Deduplication:** `5` PDFs -> `20` chunks indexed in `609.07 ms`; duplicate resubmission added `0` chunks and skipped all `20`.
- **LlamaIndex Interop:** Verified `ChromaVectorStore` connected to `w7d5_capstone_docs` (`persisted_vectors=20`).
- **4-Turn Conversational RAG (`llama3.2:3b`):**
  - Turn 1: Accurately retrieved `chunk_size=450`, `chunk_overlap=75`, `ef_construction=200` (`ret=19.09 ms`, `gen=2309.03 ms`).
  - Turn 2 (Follow-up *"that guide"*): Expanded context automatically and returned `[Source: 01_rag_chunking_and_indexing.pdf, p.2, chunk:...]` with all 4 metadata keys (`ret=18.03 ms`, `gen=1185.39 ms`).
  - Turn 3 (Cross-doc comparison): `llama3.2:3b` observed Guide 04 omits VRAM numbers and returned grounded abstention (`abstained=True`).
  - Turn 4 (Tokyo electricity bill): Explicit grounded refusal `Insufficient evidence in retrieved context.` (`abstained=True`).
- **MLOps Telemetry (`MLflow Run ID: 7f3e178f20f84a30837e12a61d6a2071`):**
  - Groundedness Diagnostics: `citation_rate=1.0`, `abstention_rate=0.5`, `mean_retrieval_ms=21.53`, `mean_generation_ms=1582.46`.
  - Ragas (`llama3.2:3b` judge): `status='completed'`, `faithfulness=0.6667`, `answer_relevancy=None` (3B judge experienced JSON `OutputParserException` & async timeout on sub-jobs — documented transparently as a local 3B evaluator limitation).

## 4. Run Commands & Tests
```powershell
# From repository root:
..\cynaris-internship-dhanush\.venv\Scripts\python.exe -m pytest -v weekly-activities/W7D5/tests

# Live capstone pipeline + MLflow/Ragas run (from weekly-activities/):
cd weekly-activities
..\..\cynaris-internship-dhanush\.venv\Scripts\python.exe -m W7D5.src.main

# Launch polished Streamlit UI:
..\cynaris-internship-dhanush\.venv\Scripts\python.exe -m streamlit run weekly-activities/W7D5/src/app.py
```

- **Note on Runtime Stores:** `data/chroma_store/` and `data/mlruns/` are generated runtime databases intentionally excluded from Git commits.
- **Test Result (`evidence/02_w7d5_pytest.txt`):** `2 passed` (engine integration + Streamlit `AppTest`).
- **Artifacts:** [`src/capstone_engine.py`](src/capstone_engine.py), [`src/mlops_eval.py`](src/mlops_eval.py), [`src/app.py`](src/app.py), [`reports/w7d5_capstone_report.md`](reports/w7d5_capstone_report.md), [`data/processed/w7d5_capstone_results.json`](data/processed/w7d5_capstone_results.json).


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W7D5.html`](evidence/CIA_review_W7D5.html) and [`evidence/CIA_review_W7D5.png`](evidence/CIA_review_W7D5.png).
- **Verified Automated Suite:** `2 passed` (`W7 10/10` total across Week 7, includes Streamlit `AppTest`).
- **Pending Manual Evidence:** VS Code & Streamlit UI screenshots (`evidence/`) and external CIA mentor interactions (`evidence/W7D5_CIA_review_requests.md`).
