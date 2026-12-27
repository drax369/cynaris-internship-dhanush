# W5D5 - Local Q&A Bot: Ollama + ChromaDB

## 1. Objective
Unify W5D1 (`OllamaClient`), W5D2 (untrusted boundary prompts), W5D3 (PDF ingestion & cosine ChromaDB persistence), and W5D4 (`SemanticSearchService`) into an end-to-end local Document Q&A Bot ([`src/rag_pipeline.py`](src/rag_pipeline.py)) paired with a Streamlit interactive interface ([`src/qa_app.py`](src/qa_app.py)).

## 2. Implemented Features
- **Multi-PDF Ingestion & Deduplication:** Ingests [`cynaris_rag_handbook.pdf`](data/raw/cynaris_rag_handbook.pdf) (`4` pages) and [`llm_cost_optimization_guide.pdf`](data/raw/llm_cost_optimization_guide.pdf) (`3` pages) (`12` unique chunks persisted across restarts; duplicate pass skips `12`).
- **Source-Grounded Inference & Failure Hygiene:** Wraps retrieved chunks in `<untrusted_context>`, cites `[Source: <filename>, p.<page>, chunk:<chunk_id>]`, enforces explicit insufficient-context refusal when evidence is absent or below `min_similarity`, validates corrupted/empty PDFs, guards empty queries, keeps chat history strictly subordinate to context grounding, and gracefully reports offline Ollama errors.
- **Streamlit UI (`src/qa_app.py`):** Provides multi-PDF upload, sample PDF ingestion button, Ollama health indicator, live collection inspector, top-k / cosine threshold / temperature sliders, expandable chunk source viewers, and session chat history. Verified cleanly via `streamlit.testing.v1.AppTest`.

## 3. Evaluation Results (`llama3.2:3b`, `evidence/02_rag_qa_evaluation.txt`)

| Query ID | Type | Refusal Expected / Actual | Citations | Keywords | Latency (ms) |
|---|---|---|---|---|---:|
| `QA1_present_single_chunk` | Present fact | False / False | `True` | `2/2` (`nomic-embed-text`, `768`) | `1351.15` |
| `QA2_synthesis_multi_pdf` | Multi-doc synthesis | False / True *(conservative 3B refusal)* | `None` | `1/2` | `899.70` |
| `QA3_absent_out_of_scope` | Absent fact | True / True | `None` | `1/1` (`insufficient`) | `849.21` |
| `QA4_ambiguous_query` | Ambiguous prompt | False / True *(refused speculation)* | `None` | `N/A` | `1341.45` |

## 4. Run Commands & Tests

```powershell
# Run end-to-end RAG evaluation pipeline
.venv\Scripts\python.exe -m W5D5.src.main

# Run Streamlit interactive Q&A app
.venv\Scripts\python.exe -m streamlit run weekly-activities/W5D5/src/qa_app.py

# Run W5D5 unit/integration tests
.venv\Scripts\python.exe -m pytest -v weekly-activities/W5D5/tests
```

- **Test Result:** `2 passed` (`test_w5d5.py`).
- **Artifacts:** [`reports/rag_qa_evaluation.md`](reports/rag_qa_evaluation.md), [`evidence/01_ingestion_and_persistence.txt`](evidence/01_ingestion_and_persistence.txt), [`evidence/02_rag_qa_evaluation.txt`](evidence/02_rag_qa_evaluation.txt).


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W5D5.html`](evidence/CIA_review_W5D5.html) and [`evidence/CIA_review_W5D5.png`](evidence/CIA_review_W5D5.png).
- **Verified Automated Suite:** `2 passed` (`pytest -v weekly-activities/W5D5/tests`, `0` warnings).
- **Pending Manual Evidence:** VS Code & Streamlit screenshots (`evidence/`) and external CIA mentor interactions (`evidence/W5D5_CIA_review_requests.md`).
