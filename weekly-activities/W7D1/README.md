# W7D1 - Haystack Pipeline Architecture

## 1. Objective
Implement and verify a modern Haystack 3.x (`haystack-ai==3.6.0`, `ollama-haystack==7.2.5`) indexing and BM25 + generative reader pipeline over a deterministic 5-PDF technical corpus (`18` chunks) and 10 predefined QA queries.

## 2. Conceptual-to-Modern Haystack Mapping
| Conceptual Role | Modern Haystack API Component | Purpose |
| :--- | :--- | :--- |
| `FileConverter` | `PyPDFToDocument` + `DocumentSplitter` | Extracts text per PDF and splits into 55-word overlapping chunks (`overlap=12`). |
| `DocumentStore` | `InMemoryDocumentStore` + `DocumentWriter` | Stores chunked `Document` objects and normalized `source_name` metadata. |
| `BM25Retriever` | `InMemoryBM25Retriever` | Executes Okapi BM25 sparse lexical retrieval (`mean=0.51 ms`). |
| `Reader` | `ChatPromptBuilder` + `OllamaChatGenerator` | Replaces legacy Haystack 1.x `FARMReader` with local grounded `llama3.2:3b` generation. |

## 3. Verified Execution Summary (`evidence/01_haystack_indexing_and_10qa.txt`)
- **Corpus Indexed:** `5` PDFs (`01_rag_chunking_and_indexing.pdf` through `05_mlops_rag_evaluation_security.pdf`), `18` chunks, `27.96 ms` indexing latency.
- **Retrieval Accuracy (10 Benchmark Questions):** `Top-1 Hit Rate = 100.0%` (`MRR = 1.0`, `Mean BM25 Latency = 0.51 ms`).
- **Generation Latency (`llama3.2:3b`):** Cold-start `Q01 = 6535.26 ms`; warm `Q02-Q10 = 559.59 ms - 1465.16 ms`.
- **Full Audit Report:** [`reports/w7d1_pipeline_report.md`](reports/w7d1_pipeline_report.md).

## 4. Run Commands & Tests
```powershell
# From repository root:
..\cynaris-internship-dhanush\.venv\Scripts\python.exe -m pytest -v weekly-activities/W7D1/tests

# Live pipeline execution against local Ollama (from weekly-activities/):
cd weekly-activities
..\..\cynaris-internship-dhanush\.venv\Scripts\python.exe -m W7D1.src.main
```

- **Test Result (`evidence/02_w7d1_pytest.txt`):** Verified passing offline unit test (`FakeChatReader`).
- **Artifacts:** [`src/haystack_pipeline.py`](src/haystack_pipeline.py), [`src/main.py`](src/main.py), [`data/processed/w7d1_bm25_results.json`](data/processed/w7d1_bm25_results.json), [`reports/w7d1_pipeline_report.md`](reports/w7d1_pipeline_report.md).


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W7D1.html`](evidence/CIA_review_W7D1.html) and [`evidence/CIA_review_W7D1.png`](evidence/CIA_review_W7D1.png).
- **Verified Automated Suite:** `1 passed` (`W7 10/10` total across Week 7).
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W7D1_VSCode_Terminal_Execution.png`) and external CIA mentor interactions (`evidence/W7D1_CIA_review_requests.md`).
