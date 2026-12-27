# W7D2 - Haystack BM25 vs Dense Retrieval Evaluation Report

## 1. Fair Benchmark Protocol
- **Corpus:** Exact same `5` Week 7 PDFs split identically (`18` chunks, `split_length=55`, `split_overlap=12`).
- **BM25 Baseline:** `InMemoryBM25Retriever` (`bm25_index_ms=0.53 ms`).
- **Dense Retriever:** `InMemoryEmbeddingRetriever` + `OllamaDocumentEmbedder`/`OllamaTextEmbedder` (`nomic-embed-text`, `dense_index_ms=653.93 ms`).
- **Metrics:** Unique-document `Precision@1`, `Precision@3`, `Precision@5`, `Recall@5`, `MRR`, and retrieval latency (ms).

## 2. Aggregate Metrics Comparison

| Metric | BM25 (Sparse) | Dense (`nomic-embed-text`) | Delta (Dense - BM25) |
| :--- | :--- | :--- | :--- |
| Mean Precision@1 | `1.0` | `1.0` | `0.0` |
| Mean Precision@3 | `0.3666` | `0.4` | `0.0334` |
| Mean Precision@5 | `0.3583` | `0.4` | `0.0417` |
| Mean Recall@5 | `1.0` | `1.0` | `0.0` |
| MRR | `1.0` | `1.0` | `0.0` |
| Mean Query Latency (ms) | `0.33` | `47.1` | `46.77` |

![BM25 vs Dense Retrieval Comparison](w7d2_bm25_vs_dense_chart.png)

## 3. Per-Question Rankings & Winner Analysis

| QID | Category | Relevant PDF | BM25 Top-1 | Dense Top-1 | BM25 RR | Dense RR | Winner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Q01 | `factual_exact` | `01_rag_chunking_and_indexing.pdf` | `01_rag_chunking_and_indexing.pdf` | `01_rag_chunking_and_indexing.pdf` | `1.0` | `1.0` | **tie** |
| Q02 | `lexical_identifier` | `02_hybrid_retrieval_bm25_dense.pdf` | `02_hybrid_retrieval_bm25_dense.pdf` | `02_hybrid_retrieval_bm25_dense.pdf` | `1.0` | `1.0` | **tie** |
| Q03 | `semantic_paraphrase` | `01_rag_chunking_and_indexing.pdf` | `01_rag_chunking_and_indexing.pdf` | `01_rag_chunking_and_indexing.pdf` | `1.0` | `1.0` | **tie** |
| Q04 | `factual_exact` | `02_hybrid_retrieval_bm25_dense.pdf` | `02_hybrid_retrieval_bm25_dense.pdf` | `02_hybrid_retrieval_bm25_dense.pdf` | `1.0` | `1.0` | **tie** |
| Q05 | `hardware_constraint` | `03_local_llm_quantization_vram.pdf` | `03_local_llm_quantization_vram.pdf` | `03_local_llm_quantization_vram.pdf` | `1.0` | `1.0` | **tie** |
| Q06 | `semantic_paraphrase` | `03_local_llm_quantization_vram.pdf` | `03_local_llm_quantization_vram.pdf` | `03_local_llm_quantization_vram.pdf` | `1.0` | `1.0` | **tie** |
| Q07 | `api_architecture` | `04_llamaindex_chroma_architecture.pdf` | `04_llamaindex_chroma_architecture.pdf` | `04_llamaindex_chroma_architecture.pdf` | `1.0` | `1.0` | **tie** |
| Q08 | `factual_exact` | `05_mlops_rag_evaluation_security.pdf` | `05_mlops_rag_evaluation_security.pdf` | `05_mlops_rag_evaluation_security.pdf` | `1.0` | `1.0` | **tie** |
| Q09 | `semantic_paraphrase` | `05_mlops_rag_evaluation_security.pdf` | `05_mlops_rag_evaluation_security.pdf` | `05_mlops_rag_evaluation_security.pdf` | `1.0` | `1.0` | **tie** |
| Q10 | `conceptual_benchmarking` | `04_llamaindex_chroma_architecture.pdf` | `04_llamaindex_chroma_architecture.pdf` | `04_llamaindex_chroma_architecture.pdf` | `1.0` | `1.0` | **tie** |

## 4. Analytical Interpretation (Where BM25 vs Dense Excels)
- **Outcome Tally:** Dense wins=[], BM25 wins=[], Ties=['Q01', 'Q02', 'Q03', 'Q04', 'Q05', 'Q06', 'Q07', 'Q08', 'Q09', 'Q10'].
- **Lexical Strength (BM25):** Queries containing exact symbols, alphanumeric error strings (`ERR-CHROMA-409`, `VEC-DIM-768`), or API class names match verbatim bag-of-words tokens at sub-millisecond latency without an embedding RPC.
- **Semantic Strength (Dense):** Paraphrased questions that avoid document keywords rely on continuous `nomic-embed-text` semantic neighborhoods to retrieve the right section cleanly.
- **Engineering Recommendation:** Production RAG stacks benefit from combining both (`Reciprocal Rank Fusion`, `rrf_k=60`) rather than relying exclusively on sparse or dense scoring.

## 5. Supplemental Lexical vs Semantic Contrast Probes

| Probe ID | Query | Expected PDF | BM25 Top-1 (RR) | Dense Top-1 (RR) | Observation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `P01_ZERO_OVERLAP_SEMANTIC` | Why does transferring neural weights out of host memory stall the opening reply? | `03_local_llm_quantization_vram.pdf` | `03_local_llm_quantization_vram.pdf` (1.0) | `03_local_llm_quantization_vram.pdf` (1.0) | Vocabulary-mismatch paraphrase with minimal exact token overlap against Document 03. |
| `P02_SYNONYM_PARAPHRASE` | How do cosine neighborhoods overcome vocabulary gaps for everyday phrasing? | `02_hybrid_retrieval_bm25_dense.pdf` | `02_hybrid_retrieval_bm25_dense.pdf` (1.0) | `02_hybrid_retrieval_bm25_dense.pdf` (1.0) | Tests semantic comprehension of dense embedding manifolds. |
| `P03_EXACT_CODE` | ERR-CHROMA-409 | `02_hybrid_retrieval_bm25_dense.pdf` | `02_hybrid_retrieval_bm25_dense.pdf` (1.0) | `02_hybrid_retrieval_bm25_dense.pdf` (1.0) | Pure alphanumeric identifier lookup highlighting exact BM25 token matching. |
| `P04_ABSTENTION_REFORMULATION` | Which safeguards block untrusted deserialized files from hijacking pipelines? | `05_mlops_rag_evaluation_security.pdf` | `05_mlops_rag_evaluation_security.pdf` (1.0) | `05_mlops_rag_evaluation_security.pdf` (1.0) | Tests cross-phrase recall of pickle/joblib and injection security rules. |
