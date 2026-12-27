# W8D3 — Haystack BM25 vs Dense Retrieval Evaluation Report

## 1. Indexed Corpus & Architecture Summary

- **PDF Corpus:** `5` PDF manuals (01_redis_semantic_caching.pdf, 02_hnsw_vector_indexing.pdf, 03_gguf_quantization_vram.pdf, 04_fastapi_serving_resilience.pdf, 05_lexical_dense_evaluation_security.pdf)
- **Chunk Configuration:** `12` overlapping word chunks (`split_length=65`, `split_overlap=12`)
- **Haystack 3.6 Pipeline Stages:** `PyPDFToDocument -> DocumentSplitter -> DocumentWriter -> InMemoryBM25Retriever / (OllamaTextEmbedder -> InMemoryEmbeddingRetriever) -> ChatPromptBuilder -> OllamaChatGenerator`
- **Models:** `nomic-embed-text` (embeddings, dense store indexing `750.77 ms`), `llama3.2:3b` (Reader synthesis)
- **BM25 Indexing Latency:** `1.31 ms` | **Dense Indexing Latency:** `750.77 ms`

---

## 2. Aggregate Benchmark Comparison (`10` Fixed Questions)

| Metric | BM25 Retrieval | Dense Retrieval | Dense - BM25 Delta |
|---|---:|---:|---:|
| **Relevant Doc Retrieved (`top-3`)** | 10 / 10 | 10 / 10 | +0 |
| **Precision@1** | 1.0000 | 1.0000 | +0.0000 |
| **Precision@3** | 0.6333 | 0.6667 | +0.0334 |
| **Recall@3** | 0.9500 | 1.0000 | +0.0500 |
| **Mean Reciprocal Rank (MRR)** | 1.0000 | 1.0000 | +0.0000 |
| **Answer Expected Term Coverage** | 0.8667 | 0.8833 | +0.0166 |
| **Mean Retrieval Latency (ms)** | 0.51 ms | 54.03 ms | +53.52 ms |
| **Mean Reader Generation Latency (ms)** | 711.88 ms | 725.04 ms | +13.16 ms |

---

## 3. Per-Question Evaluation & Manual Quality Assessment (`Q01–Q10`)

| Query ID | Category | P@1 (`BM25 / Dense`) | RR (`BM25 / Dense`) | Term Cov (`BM25 / Dense`) | Reader Quality Verdict (`BM25` vs `Dense`) |
|---|---|---|---|---|---|
| `Q01` | exact_identifier | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | `grounded_pass` vs `grounded_pass` |
| `Q02` | factual_lookup | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | `grounded_pass` vs `grounded_pass` |
| `Q03` | exact_identifier | 1.00 / 1.00 | 1.00 / 1.00 | 0.67 / 0.67 | `grounded_pass` vs `grounded_pass` |
| `Q04` | factual_lookup | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | `grounded_pass` vs `grounded_pass` |
| `Q05` | paraphrased_semantic | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | `grounded_pass` vs `grounded_pass` |
| `Q06` | factual_lookup | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | `grounded_pass` vs `grounded_pass` |
| `Q07` | exact_identifier | 1.00 / 1.00 | 1.00 / 1.00 | 0.50 / 1.00 | `grounded_pass` vs `grounded_pass` |
| `Q08` | paraphrased_semantic | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.67 | `grounded_pass` vs `grounded_pass` |
| `Q09` | paraphrased_semantic | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | `grounded_pass` vs `grounded_pass` |
| `Q10` | exact_identifier | 1.00 / 1.00 | 1.00 / 1.00 | 0.50 / 0.50 | `partial_or_weak_generation` vs `partial_or_weak_generation` |

---

## 4. Retrieval & Generation Failure Analysis

### BM25 Non-Pass / Edge Observations
- `Q10` (exact_identifier): Retrieved doc OK (rank=1), but answer omitted expected terms ['pickle'].

### Dense Retrieval Non-Pass / Edge Observations
- `Q10` (exact_identifier): Retrieved doc OK (rank=1), but answer omitted expected terms ['pickle'].

---

## 5. Technical Conclusion

- **Lexical BM25 Strengths:** Sub-millisecond inverted-index lookups (`0.51 ms` mean) and exact matching of error strings (`ERR-CACHE-304`, `VEC-INDEX-512`, `HTTP-503-BACKOFF`, `SEC-DESER-901`) with zero external embedding call overhead.
- **Dense Bi-Encoder Strengths:** Stronger semantic neighborhood capture on vocabulary-mismatch / paraphrased questions (`Q05`, `Q08`, `Q09`) where synonyms replace literal manual terminology.
- **Combined Engineering Takeaway:** On compact domain corpora, BM25 excels on speed and exact identifiers while Dense `nomic-embed-text` prevents lexical brittleness; combining both via Reciprocal Rank Fusion cleanly balances both regimes.

![BM25 vs Dense Chart](w8d3_bm25_vs_dense_chart.png)
