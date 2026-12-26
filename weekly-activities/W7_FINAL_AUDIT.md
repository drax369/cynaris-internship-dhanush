# Week 7 Final Technical & Publication Audit

## 1. Repository, Branch, and Git Scope Audit
- **Repository Root:** `C:\Users\Dhanush\CYNARIS_INTERNSHIP\cynaris-internship-main`
- **Active Branch:** `feat/aiml-W7-dhanush` (branched from `feat/aiml-W6-dhanush` at `a62af33`)
- **Modified Prior Files (`W1`–`W6`):** `None`
- **Git Publication Status:**
  - `W7_shared` and `W7D1`–`W7D5` are individually committed locally on `feat/aiml-W7-dhanush`.
  - No GitHub push has been performed yet.
  - Direct branch publication is used; pull requests are not used in the Cynaris workflow.
- **Excluded Runtime Stores (Not For Commit):**
  - `weekly-activities/W7D3/data/chroma_store/`
  - `weekly-activities/W7D5/data/chroma_store/`
  - `weekly-activities/W7D5/data/mlruns/`
  - `weekly-activities/W7_shared/.runtime_home/` (if present during restricted sandbox execution)
  - All `__pycache__/` and `.pytest_cache/` directories

---

## 2. Environment & Dependency Compatibility Audit (`pip check` Clean)
- **Virtual Environment:** `C:\Users\Dhanush\CYNARIS_INTERNSHIP\cynaris-internship-dhanush\.venv\Scripts\python.exe` (`Python 3.11.9`)
- **GPU Hardware:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6141 MiB` total VRAM)
- **Verified Local Ollama Models:** `llama3.2:3b`, `qwen2.5:3b`, `nomic-embed-text:latest`
- **Installed Week 7 Packages:** `haystack-ai==3.6.0`, `ollama-haystack==7.2.5`, `llama-index-core==0.14.26`, `llama-index-llms-ollama==0.12.0`, `llama-index-embeddings-ollama==0.11.0`, `llama-index-vector-stores-chroma==0.7.0`, `mlflow==3.19.0`, `ragas==0.4.4`, paired cleanly with installed `langgraph==1.3.6`, `chromadb==1.5.9`, `langchain==1.7.1`, `streamlit==1.69.0`.
- **Excluded Conflicting Package:** `crewai==1.15.54` (`ResolutionImpossible`: `crewai 1.15.54` pins `openai<3 and >=2.30.0`, conflicting directly with `haystack-ai 3.6.0` which requires `openai>=3.26.0`). Replaced cleanly with installed `langgraph==1.3.6` (`StateGraph`) in W7D5.
- **Post-Install Integrity:** `pip check` -> `No broken requirements found.`
- **Full Audit Report:** [`W7_shared/DEPENDENCY_COMPATIBILITY_REPORT.md`](W7_shared/DEPENDENCY_COMPATIBILITY_REPORT.md)

---

## 3. Daily Implementation & Live Execution Summary

| Day | Scope & Modules | Live Results Summary | Evidence Files Verified |
| :--- | :--- | :--- | :--- |
| **W7D1** | Modern Haystack `PyPDFToDocument -> DocumentSplitter -> InMemoryDocumentStore -> InMemoryBM25Retriever -> ChatPromptBuilder + OllamaChatGenerator` | `5` PDFs (`18` chunks in `27.96 ms`), 10/10 Top-1 hits (`MRR=1.0`, BM25 `0.51 ms`), cold `Q01=6535.26 ms`, warm `559.59-1465.16 ms` | [`W7D1/evidence/01_haystack_indexing_and_10qa.txt`](W7D1/evidence/01_haystack_indexing_and_10qa.txt), [`W7D1/evidence/02_w7d1_pytest.txt`](W7D1/evidence/02_w7d1_pytest.txt), [`W7D1/reports/w7d1_pipeline_report.md`](W7D1/reports/w7d1_pipeline_report.md) |
| **W7D2** | Fair Haystack BM25 vs Dense (`nomic-embed-text`) comparison on exact W7D1 corpus | BM25 (`P@1=1.0`, `P@3=0.3666`, `MRR=1.0`, `0.33 ms`) vs Dense (`P@1=1.0`, `P@3=0.4`, `MRR=1.0`, `47.1 ms`); chart PNG + 4 contrast probes | [`W7D2/evidence/01_bm25_vs_dense_eval.txt`](W7D2/evidence/01_bm25_vs_dense_eval.txt), [`W7D2/evidence/02_w7d2_pytest.txt`](W7D2/evidence/02_w7d2_pytest.txt), [`W7D2/reports/w7d2_bm25_vs_dense_chart.png`](W7D2/reports/w7d2_bm25_vs_dense_chart.png) |
| **W7D3** | LlamaIndex `SimpleDirectoryReader`, `VectorStoreIndex`, `OllamaEmbedding`, and disk-reloaded `ChromaVectorStore` | `10/10` citation hits on both In-Memory (`5040.22 ms` cold idx, `4447.53 ms` query) and ChromaDB (`6` vectors, `17.62 ms` disk reload, `4551.74 ms` query) | [`W7D3/evidence/01_llamaindex_inmemory_vs_chroma.txt`](W7D3/evidence/01_llamaindex_inmemory_vs_chroma.txt), [`W7D3/evidence/02_w7d3_pytest.txt`](W7D3/evidence/02_w7d3_pytest.txt), [`W7D3/reports/w7d3_llamaindex_report.md`](W7D3/reports/w7d3_llamaindex_report.md) |
| **W7D4** | Reusable `OllamaAPIClient`, 5-prompt suite, sequential `llama3.2:3b` vs `qwen2.5:3b` (`keep_alive=0`) | `P1-P5` executed (`P3` non-JSON format discrepancy reported honestly); `llama3.2:3b` `cold=4597.77 ms`/`warm=1319.29 ms` vs `qwen2.5:3b` `cold=4530.39 ms`/`warm=594.57 ms` (both `5.0/5` rubric) | [`W7D4/evidence/01_ollama_5prompts_and_model_comparison.txt`](W7D4/evidence/01_ollama_5prompts_and_model_comparison.txt), [`W7D4/evidence/02_w7d4_pytest.txt`](W7D4/evidence/02_w7d4_pytest.txt), [`W7D4/reports/w7d4_ollama_comparison_report.md`](W7D4/reports/w7d4_ollama_comparison_report.md) |
| **W7D5** | Multi-Doc RAG Capstone + Streamlit UI + LangGraph + MLflow SQLite + Ragas | `20` chunks (`20/20` dup skip), LlamaIndex Chroma interop verified, Turn 1-4 conversational + abstention flow, MLflow run `7f3e178f20f84a30837e12a61d6a2071`, Ragas `faithfulness=0.6667`, `answer_relevancy=None` | [`W7D5/evidence/01_capstone_live_qa_and_mlops.txt`](W7D5/evidence/01_capstone_live_qa_and_mlops.txt), [`W7D5/evidence/02_w7d5_pytest.txt`](W7D5/evidence/02_w7d5_pytest.txt), [`W7D5/evidence/03_final_week7_pytest.txt`](W7D5/evidence/03_final_week7_pytest.txt) |

---

## 4. Verified Pytest & Regression Audit (`82 Passed, 0 Failed`)

| Suite Scope | Result | Notes |
| :--- | :--- | :--- |
| **Week 7 Unified Suite (`W7_shared` + `W7D1`–`W7D5`)** | **`10 passed` (`27.32 s`)** | Includes mocked Haystack, LlamaIndex `MockLLM` + Chroma reload, Ollama error/eviction suite, MLflow SQLite logging, and Streamlit `AppTest`. 1 upstream `langchain-community` deprecation warning inside `llama-index-core`. |
| **Week 5 + Week 6 Suites (`W5D1`–`W5D6`, `W6D1`–`W6D5`)** | **`30 passed` (`14.38 s`)** | Executed offline from repository root; zero regressions. |
| **Week 4 Days 5–6 (`W4D5`, `W4D6`)** | **`5 passed` + `6 passed`** | Executed inside each day's folder cleanly (`W4D6` emits 3 upstream `shap` colormap warnings). |
| **Week 2 Day 1 (`W2D1`)** | **`31 passed` (`13.69 s`)** | Executed inside `W2D1/` (`44` upstream `seaborn`/`matplotlib` `vert` deprecation warnings). |

---

## 5. Pending Manual Evidence Checklist
The following items require manual user execution outside automated headless runs and remain **Pending**:
- [ ] Genuine VS Code Terminal screenshots (`5` total: `W7D1`–`W7D5` `evidence/`).
- [ ] Genuine live Streamlit UI screenshot for `W7D5/evidence/`.
- [ ] `10` genuine CIA Full Stack Mentor Mode interactions (`2` per day using prepared templates in `W7D{1..5}/evidence/W7D*_CIA_review_requests.md`).
