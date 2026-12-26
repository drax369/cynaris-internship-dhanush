# W7D2 - Haystack BM25 vs Dense Retrieval

## 1. Objective
Conduct a fair side-by-side comparison of sparse Okapi **BM25** (`InMemoryBM25Retriever`) versus dense semantic retrieval (**`nomic-embed-text` + `InMemoryEmbeddingRetriever`**) on the exact same 5-PDF corpus (`18` chunks) and 10 benchmark questions from W7D1.

## 2. Verified Comparison Results (`evidence/01_bm25_vs_dense_eval.txt`)
- **Indexing Latency:** BM25 = `0.53 ms` | Dense (`nomic-embed-text`) = `653.93 ms`
- **Core 10-QA Metrics:**

| Metric | BM25 (Sparse) | Dense (`nomic-embed-text`) | Observation |
| :--- | :--- | :--- | :--- |
| Mean Precision@1 | `1.0` | `1.0` | Identical 10/10 top-1 relevant source accuracy |
| Mean Precision@3 | `0.3666` | `0.4` | Dense ranks same-document sibling chunks higher |
| Mean Precision@5 | `0.3583` | `0.4` | Higher semantic purity in lower cutoffs |
| Mean Recall@5 | `1.0` | `1.0` | Complete source recall by rank 5 |
| MRR | `1.0` | `1.0` | First hit consistently at rank 1 |
| Mean Query Latency | `0.33 ms` | `47.1 ms` | BM25 is >140x faster (dense first-query warm-up = `301.23 ms`, steady = `15.97-27.35 ms`) |

- **Chart & Full Report:** [`reports/w7d2_bm25_vs_dense_chart.png`](reports/w7d2_bm25_vs_dense_chart.png), [`reports/w7d2_retrieval_comparison_report.md`](reports/w7d2_retrieval_comparison_report.md).

## 3. Run Commands & Tests
```powershell
# From repository root:
..\cynaris-internship-dhanush\.venv\Scripts\python.exe -m pytest -v weekly-activities/W7D2/tests

# Live BM25 vs Dense benchmark against Ollama:
cd weekly-activities
..\..\cynaris-internship-dhanush\.venv\Scripts\python.exe -m W7D2.src.main
```

- **Test Result (`evidence/02_w7d2_pytest.txt`):** `1 passed` (`FakeDocEmbedder` + `FakeTextEmbedder` offline suite).
- **Artifacts:** [`src/retrieval_comparison.py`](src/retrieval_comparison.py), [`data/processed/w7d2_per_query_metrics.csv`](data/processed/w7d2_per_query_metrics.csv), [`data/processed/w7d2_comparison_results.json`](data/processed/w7d2_comparison_results.json).


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W7D2.html`](evidence/CIA_review_W7D2.html) and [`evidence/CIA_review_W7D2.png`](evidence/CIA_review_W7D2.png).
- **Verified Automated Suite:** `1 passed` (`W7 10/10` total across Week 7).
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W7D2_VSCode_Terminal_Execution.png`) and external CIA mentor interactions (`evidence/W7D2_CIA_review_requests.md`).
