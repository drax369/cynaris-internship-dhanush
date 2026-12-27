# W5D4 - Semantic Search with ChromaDB

## 1. Objective
Extend W5D3's persistent vector store without duplication into a measurable semantic search layer ([`src/semantic_search.py`](src/semantic_search.py)) supporting similarity cutoffs, metadata filters, paraphrased non-keyword retrieval, and quantitative ranking evaluation (`Precision@K`, `Recall@K`, `MRR`).

## 2. Implemented Features
- **`SemanticSearchService`:** Reuses `W5D3.src.vector_store.ChromaVectorStoreManager`, converting cosine distances (`1 - dist`), filtering candidates below `min_similarity`, and tracking query latency.
- **Evaluation Benchmark ([`data/raw/retrieval_eval_dataset.json`](data/raw/retrieval_eval_dataset.json)):** Six labeled queries covering `5` paraphrased technical queries lacking exact keyword overlap plus `1` out-of-domain irrelevant query (`sourdough brioche`).

## 3. Retrieval Evaluation Results (`top_k=3`, `min_similarity=0.45`)

| Retrieval Mode | Mean Precision@3 | Mean Recall@3 | Mean MRR |
|---|---:|---:|---:|
| Unfiltered Cosine Search | `0.6000` | `0.8000` | `0.8000` |
| Metadata-Filtered (`where={"category": ...}`) | `0.4000` | `0.6000` | **`0.9000`** |

- **Empirical Interpretation:** Applying `category` filtering pushed the primary target to rank #1 (`MRR` rose `0.80 -> 0.90`), while cross-category multi-document recall dropped (`0.80 -> 0.60`) because matching handbook chunks carried category `pdf_handbook`.
- **Irrelevant Query Threshold Guard:** `"Baking chocolate souffles..."` at `min_similarity=0.55` returned `0` chunks (`0` of `3` candidates passed).
- **Documented Dense Retrieval Limitations:** Bi-encoder embeddings (`768-D`) compress long passages and can blur exact numeric constants (`450`, `0.92`) or suffer from hard metadata-filter exclusion across related categories.

## 4. Run Commands & Tests

```powershell
.venv\Scripts\python.exe -m W5D4.src.main
.venv\Scripts\python.exe -m pytest -v weekly-activities/W5D4/tests
```

- **Test Result:** `2 passed` (`test_w5d4.py`).
- **Artifacts:** [`reports/retrieval_evaluation_report.md`](reports/retrieval_evaluation_report.md), [`data/processed/w5d4_retrieval_metrics.json`](data/processed/w5d4_retrieval_metrics.json), [`evidence/01_retrieval_metrics.txt`](evidence/01_retrieval_metrics.txt), [`evidence/02_search_examples.txt`](evidence/02_search_examples.txt).


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W5D4.html`](evidence/CIA_review_W5D4.html) and [`evidence/CIA_review_W5D4.png`](evidence/CIA_review_W5D4.png).
- **Verified Automated Suite:** `2 passed` (`pytest -v weekly-activities/W5D4/tests`, `0` warnings).
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W5D4_VSCode_Terminal_Execution.png`) and external CIA mentor interactions (`evidence/W5D4_CIA_review_requests.md`).
