# Week 7 - Haystack + LlamaIndex + Ollama + Multi-Document RAG

## 1. Overview
Complete modular implementation, verification, and audit for Cynaris Solutions AI/ML Internship **Week 7 (`W7D1`–`W7D5`)** on branch `feat/aiml-W7-dhanush` (`Python 3.11.9`, existing `.venv`, `NVIDIA GeForce RTX 4050 Laptop GPU`).

- **Dependency & Environment Audit:** [`W7_shared/DEPENDENCY_COMPATIBILITY_REPORT.md`](W7_shared/DEPENDENCY_COMPATIBILITY_REPORT.md)
- **Master Audit:** [`W7_FINAL_AUDIT.md`](W7_FINAL_AUDIT.md)
- **Shared Modules:** [`W7_shared/ollama_client.py`](W7_shared/ollama_client.py), [`W7_shared/corpus.py`](W7_shared/corpus.py), [`W7_shared/metrics.py`](W7_shared/metrics.py), [`W7_shared/chroma_helpers.py`](W7_shared/chroma_helpers.py)

## 2. Daily Modules & Verified Benchmarks

| Day | Focus | Primary Code | Verified Live Results | Automated Tests | Report / Review |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **W7D1** | Haystack Pipeline Architecture | [`W7D1/src/haystack_pipeline.py`](W7D1/src/haystack_pipeline.py) | 5 PDFs (`18` chunks, `27.96 ms`), 10 QA (`MRR=1.0`, BM25 `0.51 ms`, `llama3.2:3b`) | `1 passed` ([`W7D1/evidence/02_w7d1_pytest.txt`](W7D1/evidence/02_w7d1_pytest.txt)) | [`W7D1/README.md`](W7D1/README.md) |
| **W7D2** | Haystack BM25 vs Dense | [`W7D2/src/retrieval_comparison.py`](W7D2/src/retrieval_comparison.py) | BM25 (`P@1=1.0`, `MRR=1.0`, `0.33 ms`) vs Dense `nomic-embed-text` (`P@1=1.0`, `P@3=0.4`, `MRR=1.0`, `47.1 ms`) + chart PNG | `1 passed` ([`W7D2/evidence/02_w7d2_pytest.txt`](W7D2/evidence/02_w7d2_pytest.txt)) | [`W7D2/README.md`](W7D2/README.md) |
| **W7D3** | LlamaIndex + ChromaDB | [`W7D3/src/llamaindex_pipeline.py`](W7D3/src/llamaindex_pipeline.py) | In-Memory (`10/10` cited, `5040.22 ms` cold idx, `4447.53 ms` query) vs ChromaDB (`6` persisted/reloaded vectors, `17.62 ms` reload, `10/10` cited) | `1 passed` ([`W7D3/evidence/02_w7d3_pytest.txt`](W7D3/evidence/02_w7d3_pytest.txt)) | [`W7D3/README.md`](W7D3/README.md) |
| **W7D4** | Ollama Inference & Models | [`W7D4/src/ollama_benchmark.py`](W7D4/src/ollama_benchmark.py) | 5 prompts + sequential `llama3.2:3b` (`cold=4597.77 ms`, `warm=1319.29 ms`) vs `qwen2.5:3b` (`cold=4530.39 ms`, `warm=594.57 ms`, `rubric=5.0/5`) | `1 passed` ([`W7D4/evidence/02_w7d4_pytest.txt`](W7D4/evidence/02_w7d4_pytest.txt)) | [`W7D4/README.md`](W7D4/README.md) |
| **W7D5** | Multi-Doc RAG Capstone + MLOps | [`W7D5/src/capstone_engine.py`](W7D5/src/capstone_engine.py), [`W7D5/src/app.py`](W7D5/src/app.py) | Dual BM25+Chroma RRF, SHA-256 dup skip (`20/20`), LangGraph `StateGraph`, SQLite MLflow (`7f3e178f20f84a30837e12a61d6a2071`), Ragas partial eval + Streamlit UI | `2 passed` ([`W7D5/evidence/02_w7d5_pytest.txt`](W7D5/evidence/02_w7d5_pytest.txt)) | [`W7D5/README.md`](W7D5/README.md) |

## 3. Running Unified Week 7 Tests & Capstone UI

```powershell
# Run complete Week 7 test suite (10/10 passing):
..\cynaris-internship-dhanush\.venv\Scripts\python.exe -m pytest -v `
  weekly-activities/W7_shared/tests `
  weekly-activities/W7D1/tests `
  weekly-activities/W7D2/tests `
  weekly-activities/W7D3/tests `
  weekly-activities/W7D4/tests `
  weekly-activities/W7D5/tests

# Launch W7D5 Multi-Document RAG Capstone UI:
..\cynaris-internship-dhanush\.venv\Scripts\python.exe -m streamlit run weekly-activities/W7D5/src/app.py
```

## 4. Git Publication Status, Excluded Runtime Stores & Pending Manual Evidence
- **Git Branch & Local Commits (`feat/aiml-W7-dhanush`):** `W7_shared` and `W7D1`–`W7D5` have been individually committed locally on `feat/aiml-W7-dhanush`.
- **Remote Push & Workflow:** No GitHub push has been performed yet. Direct branch publication is used; pull requests are not used in the Cynaris workflow.
- **Runtime Stores (Excluded from Git Commits):** `W7D3/data/chroma_store/`, `W7D5/data/chroma_store/`, and `W7D5/data/mlruns/` are generated reproducibly at runtime and excluded from Git commits.
- **Pending Manual Evidence:**
  - `5` VS Code terminal screenshots (`W7D1`–`W7D5`) + `1` live Streamlit UI screenshot (`W7D5`) — Pending manual capture.
  - `10` genuine CIA mentor interactions (`2` per day in `W7D{1..5}/evidence/W7D*_CIA_review_requests.md`) — Pending portal execution.
