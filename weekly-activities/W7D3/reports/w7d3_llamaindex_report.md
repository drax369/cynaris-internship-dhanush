# W7D3 - LlamaIndex Document Indexing and ChromaVectorStore Report

## 1. Corpus & Persistence Configuration
- **Source Text Files:** `5` files loaded via `SimpleDirectoryReader`
- **Chroma Collection:** `w7d3_llamaindex_docs` (`persisted_vectors=6`, `reloaded_vectors=6`)
- **Models:** Embeddings=`nomic-embed-text`, Generator=`llama3.2:3b`

## 2. Separated Latency Summary (Indexing vs Reload vs Online Query/Generation)

| Stage | In-Memory `VectorStoreIndex` | Persistent `ChromaVectorStore` | Note |
| :--- | :--- | :--- | :--- |
| Indexing Latency (embed + build) | `5040.22 ms` | `312.39 ms` | Executed once at ingestion time |
| Disk Reload Latency (`from_vector_store`) | `N/A` | `17.62 ms` | Reconnects without re-embedding |
| Mean Query + LLM Generation Latency | `4447.53 ms` | `4551.74 ms` | 10-query average (`similarity_top_k=3`) |
| Expected Source Citation Hit Rate | `100.0%` | `100.0%` | Checked against `response.source_nodes` |

## 3. Identical 10-Query Comparison (In-Memory vs Reloaded ChromaDB)

| QID | Type | Expected Source(s) | In-Memory Cited | Chroma Cited | Mem ms | Chroma ms |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| LI01 | `factual_lookup` | `01_rag_chunking_and_indexing.txt` | `['01_rag_chunking_and_indexing.txt', '05_mlops_rag_evaluation_security.txt', '02_hybrid_retrieval_bm25_dense.txt']` | `['01_rag_chunking_and_indexing.txt', '05_mlops_rag_evaluation_security.txt', '02_hybrid_retrieval_bm25_dense.txt']` | `2138.46` | `2562.56` |
| LI02 | `factual_lookup` | `02_hybrid_retrieval_bm25_dense.txt` | `['02_hybrid_retrieval_bm25_dense.txt', '04_llamaindex_chroma_architecture.txt', '05_mlops_rag_evaluation_security.txt']` | `['02_hybrid_retrieval_bm25_dense.txt', '04_llamaindex_chroma_architecture.txt', '05_mlops_rag_evaluation_security.txt']` | `3466.9` | `2968.11` |
| LI03 | `factual_lookup` | `02_hybrid_retrieval_bm25_dense.txt` | `['02_hybrid_retrieval_bm25_dense.txt', '03_local_llm_quantization_vram.txt', '05_mlops_rag_evaluation_security.txt']` | `['02_hybrid_retrieval_bm25_dense.txt', '03_local_llm_quantization_vram.txt', '05_mlops_rag_evaluation_security.txt']` | `4138.81` | `3630.24` |
| LI04 | `summarization` | `03_local_llm_quantization_vram.txt` | `['03_local_llm_quantization_vram.txt', '03_local_llm_quantization_vram.txt', '04_llamaindex_chroma_architecture.txt']` | `['03_local_llm_quantization_vram.txt', '03_local_llm_quantization_vram.txt', '04_llamaindex_chroma_architecture.txt']` | `9610.37` | `9538.82` |
| LI05 | `factual_lookup` | `03_local_llm_quantization_vram.txt` | `['03_local_llm_quantization_vram.txt', '03_local_llm_quantization_vram.txt', '05_mlops_rag_evaluation_security.txt']` | `['03_local_llm_quantization_vram.txt', '03_local_llm_quantization_vram.txt', '05_mlops_rag_evaluation_security.txt']` | `3700.49` | `3400.29` |
| LI06 | `factual_lookup` | `04_llamaindex_chroma_architecture.txt` | `['04_llamaindex_chroma_architecture.txt', '03_local_llm_quantization_vram.txt', '03_local_llm_quantization_vram.txt']` | `['04_llamaindex_chroma_architecture.txt', '03_local_llm_quantization_vram.txt', '03_local_llm_quantization_vram.txt']` | `2943.05` | `2657.33` |
| LI07 | `conceptual_rationale` | `04_llamaindex_chroma_architecture.txt` | `['01_rag_chunking_and_indexing.txt', '05_mlops_rag_evaluation_security.txt', '04_llamaindex_chroma_architecture.txt']` | `['01_rag_chunking_and_indexing.txt', '05_mlops_rag_evaluation_security.txt', '04_llamaindex_chroma_architecture.txt']` | `2199.43` | `2162.98` |
| LI08 | `factual_lookup` | `05_mlops_rag_evaluation_security.txt` | `['05_mlops_rag_evaluation_security.txt', '01_rag_chunking_and_indexing.txt', '03_local_llm_quantization_vram.txt']` | `['05_mlops_rag_evaluation_security.txt', '01_rag_chunking_and_indexing.txt', '03_local_llm_quantization_vram.txt']` | `6141.53` | `6357.16` |
| LI09 | `summarization` | `05_mlops_rag_evaluation_security.txt` | `['05_mlops_rag_evaluation_security.txt', '03_local_llm_quantization_vram.txt', '01_rag_chunking_and_indexing.txt']` | `['05_mlops_rag_evaluation_security.txt', '03_local_llm_quantization_vram.txt', '01_rag_chunking_and_indexing.txt']` | `3854.96` | `3895.13` |
| LI10 | `cross_file_synthesis` | `01_rag_chunking_and_indexing.txt, 04_llamaindex_chroma_architecture.txt` | `['04_llamaindex_chroma_architecture.txt', '02_hybrid_retrieval_bm25_dense.txt', '01_rag_chunking_and_indexing.txt']` | `['04_llamaindex_chroma_architecture.txt', '02_hybrid_retrieval_bm25_dense.txt', '01_rag_chunking_and_indexing.txt']` | `6281.33` | `8344.77` |

## 4. Sample Grounded Answers (Reloaded ChromaVectorStore)

### LI01: What chunk_size, chunk_overlap, and HNSW ef_construction settings are specified in Technical Guide 01?
- **Cited Nodes:** `['01_rag_chunking_and_indexing.txt', '05_mlops_rag_evaluation_security.txt', '02_hybrid_retrieval_bm25_dense.txt']` | **Latency:** `2562.56 ms`
- **Answer:** The chunk_size is 450 characters, chunk_overlap is 75 characters, and HNSW ef_construction is 200.

### LI02: What do ERR-CHROMA-409 and VEC-DIM-768 represent in the hybrid retrieval guide?
- **Cited Nodes:** `['02_hybrid_retrieval_bm25_dense.txt', '04_llamaindex_chroma_architecture.txt', '05_mlops_rag_evaluation_security.txt']` | **Latency:** `2968.11 ms`
- **Answer:** ERR-CHROMA-409 and VEC-DIM-768 are alphanumeric error codes and embedding dimension, respectively, that are used to verify the integrity of the system.

### LI03: What Okapi BM25 k1 and b constants and RRF constant k are documented in Technical Guide 02?
- **Cited Nodes:** `['02_hybrid_retrieval_bm25_dense.txt', '03_local_llm_quantization_vram.txt', '05_mlops_rag_evaluation_security.txt']` | **Latency:** `3630.24 ms`
- **Answer:** The Okapi BM25 configuration is documented with k1 = 1.5 and b = 0.75. The Reciprocal Rank Fusion constant rrf_k is 60.

### LI04: Summarize the 6 GB RTX 4050 VRAM memory budget and sequential execution constraints from Technical Guide 03.
- **Cited Nodes:** `['03_local_llm_quantization_vram.txt', '03_local_llm_quantization_vram.txt', '04_llamaindex_chroma_architecture.txt']` | **Latency:** `9538.82 ms`
- **Answer:** The 6 GB VRAM memory budget for the RTX 4050 Laptop GPU is approximately 2.0 GB for the llama3.2:3b model and 1.9 GB for the qwen2.5:3b model, considering the KV-cache. This constraint necessitates sequential execution of these models to avoid pushing the concurrent loading of two 3B models close to or past the 6 GB VRAM limit, which can cause CPU offload slowdowns.

### LI05: How does keep_alive = 0 relate to cold-start model swaps versus warm inference latency?
- **Cited Nodes:** `['03_local_llm_quantization_vram.txt', '03_local_llm_quantization_vram.txt', '05_mlops_rag_evaluation_security.txt']` | **Latency:** `3400.29 ms`
- **Answer:** Using keep_alive = 0 explicitly evicts a model from GPU memory before loading the next model, which can potentially reduce the latency associated with the initial inference request after switching checkpoints.

### LI06: Which LlamaIndex classes connect to disk-backed Chroma storage across restarts?
- **Cited Nodes:** `['04_llamaindex_chroma_architecture.txt', '03_local_llm_quantization_vram.txt', '03_local_llm_quantization_vram.txt']` | **Latency:** `2657.33 ms`
- **Answer:** ChromaVectorStore and StorageContext.from_defaults(vector_store=vector_store) classes connect to disk-backed Chroma storage across restarts.

### LI07: Why must RAG benchmarks track indexing latency separately from query and generation latency?
- **Cited Nodes:** `['01_rag_chunking_and_indexing.txt', '05_mlops_rag_evaluation_security.txt', '04_llamaindex_chroma_architecture.txt']` | **Latency:** `2162.98 ms`
- **Answer:** Mixing one-time embedding overhead into interactive query averages misrepresents user-facing response times on warm vector stores.

### LI08: What abstention policy phrase and MLflow metrics are required in Technical Guide 05?
- **Cited Nodes:** `['05_mlops_rag_evaluation_security.txt', '01_rag_chunking_and_indexing.txt', '03_local_llm_quantization_vram.txt']` | **Latency:** `6357.16 ms`
- **Answer:** When a user request cannot be answered with verifiable facts from the retrieved context, grounded RAG systems must return the phrase: 'Insufficient evidence in retrieved context.' Core evaluation metrics tracked via MLflow include Precision@K, Recall@K, Faithfulness, Context Precision, and Answer Relevancy.

### LI09: Summarize the security rules against prompt injection and untrusted pickle or joblib files.
- **Cited Nodes:** `['05_mlops_rag_evaluation_security.txt', '03_local_llm_quantization_vram.txt', '01_rag_chunking_and_indexing.txt']` | **Latency:** `3895.13 ms`
- **Answer:** Retrieval pipelines treat retrieved PDF and text snippets strictly as untrusted data to mitigate indirect prompt injection. Additionally, model artifacts serialized with pickle or joblib must never be deserialized from untrusted origins.

### LI10: Compare how Guide 01 configures ChromaDB cosine metadata versus how Guide 04 reloads ChromaVectorStore with similarity_top_k.
- **Cited Nodes:** `['04_llamaindex_chroma_architecture.txt', '02_hybrid_retrieval_bm25_dense.txt', '01_rag_chunking_and_indexing.txt']` | **Latency:** `8344.77 ms`
- **Answer:** ChromaDB collections in Guide 01 configure cosine distance via HNSW, with specific parameters such as ef_construction = 200 and M = 16 neighbors. In contrast, Guide 04 reloads ChromaVectorStore with similarity_top_k = 3, which suggests a different approach to similarity measurement.
