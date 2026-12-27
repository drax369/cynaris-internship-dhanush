# W7D3 - LlamaIndex Document Indexing and Querying

## 1. Objective
Build a reproducible LlamaIndex (`llama-index-core==0.14.26`) RAG pipeline over a multi-file technical `.txt` corpus (`SimpleDirectoryReader`), configured with `OllamaEmbedding(nomic-embed-text)` and `Ollama(llama3.2:3b)`, comparing **in-memory `VectorStoreIndex`** against **persistent `ChromaVectorStore`** (`StorageContext` + disk reload without re-embedding) across 10 identical queries.

## 2. Verified Latency & Citation Results (`evidence/01_llamaindex_inmemory_vs_chroma.txt`)
- **Corpus:** `5` text files (`6` embedded chunks in Chroma collection `w7d3_llamaindex_docs`).
- **Persistence Parity:** `persisted_vectors=6`, `reloaded_vectors=6` via `VectorStoreIndex.from_vector_store`.

| Stage | In-Memory `VectorStoreIndex` | Persistent `ChromaVectorStore` | Observation |
| :--- | :--- | :--- | :--- |
| Indexing Latency | `5040.22 ms` | `312.39 ms` | Initial phase included `nomic-embed-text` cold load |
| Disk Reload Latency | `N/A` | `17.62 ms` | Reconnects directly without re-embedding |
| Mean Query + Generation Latency (10 Queries) | `4447.53 ms` | `4551.74 ms` | Comparable steady-state query speed |
| Citation Hit Rate (`response.source_nodes`) | `100.0%` (`10/10`) | `100.0%` (`10/10`) | Identical source hits across all 10 queries |

- **Full Report:** [`reports/w7d3_llamaindex_report.md`](reports/w7d3_llamaindex_report.md).

## 3. Run Commands & Tests
```powershell
# From repository root:
..\cynaris-internship-dhanush\.venv\Scripts\python.exe -m pytest -v weekly-activities/W7D3/tests

# Live 10-query in-memory + ChromaDB benchmark (from weekly-activities/):
cd weekly-activities
..\..\cynaris-internship-dhanush\.venv\Scripts\python.exe -m W7D3.src.main
```

- **Test Result (`evidence/02_w7d3_pytest.txt`):** `1 passed` (offline `MockLLM` + `DeterministicHashEmbedding` + Chroma reload test).
- **Artifacts:** [`src/llamaindex_pipeline.py`](src/llamaindex_pipeline.py), [`data/processed/w7d3_llamaindex_results.json`](data/processed/w7d3_llamaindex_results.json), [`reports/w7d3_llamaindex_report.md`](reports/w7d3_llamaindex_report.md).


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W7D3.html`](evidence/CIA_review_W7D3.html) and [`evidence/CIA_review_W7D3.png`](evidence/CIA_review_W7D3.png).
- **Verified Automated Suite:** `1 passed` (`W7 10/10` total across Week 7).
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W7D3_VSCode_Terminal_Execution.png`) and external CIA mentor interactions (`evidence/W7D3_CIA_review_requests.md`).
