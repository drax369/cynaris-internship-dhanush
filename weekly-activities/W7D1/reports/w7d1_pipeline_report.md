# W7D1 - Haystack Pipeline Architecture Report

## 1. Conceptual-to-Modern Haystack API Mapping (`haystack-ai==3.6.0`, `ollama-haystack==7.2.5`)

| Conceptual Role | Modern Haystack Component | Technical Note |
| :--- | :--- | :--- |
| `FileConverter` | `haystack.components.converters.PyPDFToDocument + DocumentSplitter` | Haystack 2.x/3.x separates PDF extraction (PyPDFToDocument) from chunk granularity (DocumentSplitter) inside an explicit indexing Pipeline. |
| `DocumentStore` | `haystack.document_stores.in_memory.InMemoryDocumentStore + DocumentWriter` | Stores chunked Document objects and metadata in memory with explicit DuplicatePolicy. |
| `BM25Retriever` | `haystack.components.retrievers.in_memory.InMemoryBM25Retriever` | Performs sparse Okapi BM25 lexical scoring over indexed Document content. |
| `Reader` | `ChatPromptBuilder + OllamaChatGenerator` | Haystack 3.6 removed legacy extractive FARMReader/TransformersReader classes; grounded reading is performed cleanly by ChatPromptBuilder + local OllamaChatGenerator. |

## 2. Corpus Indexing Summary
- **PDFs Indexed:** 5 (`5` deterministic Week 7 guides)
- **Stored Chunks:** 18 (`DocumentSplitter` `split_by='word'`, `split_length=55`, `split_overlap=12`)
- **Indexing Latency:** `27.96 ms`
- **Model Used:** `llama3.2:3b`

## 3. 10-Question BM25 Retrieval & Reader Results
- **Top-1 Source Hit Rate:** `100.0%`
- **Mean Precision@1:** `1.0`
- **Mean Precision@3:** `0.3666`
- **Mean Recall@5:** `1.0`
- **MRR:** `1.0`
- **Mean BM25 Retrieval Latency:** `0.51 ms`

| QID | Category | Relevant PDF | Top-1 Retrieved | Hit? | Keyword Hit Rate | RAG Latency (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Q01 | `factual_exact` | `01_rag_chunking_and_indexing.pdf` | `01_rag_chunking_and_indexing.pdf` | YES | 1.0 | 6535.26 |
| Q02 | `lexical_identifier` | `02_hybrid_retrieval_bm25_dense.pdf` | `02_hybrid_retrieval_bm25_dense.pdf` | YES | 1.0 | 948.28 |
| Q03 | `semantic_paraphrase` | `01_rag_chunking_and_indexing.pdf` | `01_rag_chunking_and_indexing.pdf` | YES | 1.0 | 735.23 |
| Q04 | `factual_exact` | `02_hybrid_retrieval_bm25_dense.pdf` | `02_hybrid_retrieval_bm25_dense.pdf` | YES | 1.0 | 701.85 |
| Q05 | `hardware_constraint` | `03_local_llm_quantization_vram.pdf` | `03_local_llm_quantization_vram.pdf` | YES | 0.33 | 1365.72 |
| Q06 | `semantic_paraphrase` | `03_local_llm_quantization_vram.pdf` | `03_local_llm_quantization_vram.pdf` | YES | 0.67 | 1180.02 |
| Q07 | `api_architecture` | `04_llamaindex_chroma_architecture.pdf` | `04_llamaindex_chroma_architecture.pdf` | YES | 0.67 | 825.35 |
| Q08 | `factual_exact` | `05_mlops_rag_evaluation_security.pdf` | `05_mlops_rag_evaluation_security.pdf` | YES | 0.67 | 964.41 |
| Q09 | `semantic_paraphrase` | `05_mlops_rag_evaluation_security.pdf` | `05_mlops_rag_evaluation_security.pdf` | YES | 1.0 | 1465.16 |
| Q10 | `conceptual_benchmarking` | `04_llamaindex_chroma_architecture.pdf` | `04_llamaindex_chroma_architecture.pdf` | YES | 1.0 | 559.59 |

## 4. Manual Chunk & Citation Audit Across Queries

### Q01: What chunk_size, chunk_overlap, and HNSW ef_construction values are recommended for technical RAG indexing?
- **Expected Source:** `01_rag_chunking_and_indexing.pdf` | **Rank-1 Retrieved:** `01_rag_chunking_and_indexing.pdf` | **RR:** `1.0`
- **Generated Answer:** According to [1] and [2], the recommended chunking parameters are:

* chunk_size = 450 characters
* chunk_overlap = 75 characters

Additionally, the recommended HNSW construction parameter is:

* ef_construction = 200

These values are specified in the Cynaris Week 7 baseline standard.
- **Matched Expected Keywords:** `['450', '75', '200']`
  - Rank #1 (`01_rag_chunking_and_indexing.pdf`, score=`13.5819`): Technical Guide 01: RAG Chunking and Vector Indexing Page 1 of 2 Document 01: RAG Chunking Strategy and HNSW Index Design 1. Chunking Parameters for Technical Retrieval In producti
  - Rank #2 (`01_rag_chunking_and_indexing.pdf`, score=`12.1269`): The Cynaris Week 7 baseline standardizes chunk_size = 450 characters with chunk_overlap = 75 characters across structured technical manuals. Adding a 75-character overlap guarantee
  - Rank #3 (`01_rag_chunking_and_indexing.pdf`, score=`7.764`): Indexing Page 2 of 2 2. Vector Index Configuration and Page Metadata ChromaDB collections in Week 7 configure cosine distance via hnsw:space = cosine, paired with HNSW construction

### Q02: What do error codes ERR-CHROMA-409 and VEC-DIM-768 indicate during vector ingestion?
- **Expected Source:** `02_hybrid_retrieval_bm25_dense.pdf` | **Rank-1 Retrieved:** `02_hybrid_retrieval_bm25_dense.pdf` | **RR:** `1.0`
- **Generated Answer:** According to [2] Source=02_hybrid_retrieval_bm25_dense.pdf | Score=7.9651, error codes ERR-CHROMA-409 and VEC-DIM-768 indicate a "collection schema mismatch" and "embedding dimension verification failure across store migrations" during vector ingestion.
- **Matched Expected Keywords:** `['ERR-CHROMA-409', 'VEC-DIM-768', 'schema']`
  - Rank #1 (`02_hybrid_retrieval_bm25_dense.pdf`, score=`22.6818`): 0.75. BM25 excels when queries contain exact codes, part numbers, or error strings such as ERR-CHROMA-409 (collection schema mismatch) and VEC-DIM-768 (embedding dimension verifica
  - Rank #2 (`02_hybrid_retrieval_bm25_dense.pdf`, score=`7.9651`): similarity over normalized dense vectors bridges the vocabulary gap cleanly. However, rare alphanumeric error codes that were underrepresented during pretraining may rank lower und
  - Rank #3 (`04_llamaindex_chroma_architecture.pdf`, score=`4.9982`): Technical Guide 04: LlamaIndex Indexing and ChromaDB Persistence Page 1 of 2 Document 04: LlamaIndex VectorStoreIndex and Persistent Chroma Storage 1. Ingestion, StorageContext, an

### Q03: How can trailing explanations avoid being severed from preceding clauses when splitting long technical manuals?
- **Expected Source:** `01_rag_chunking_and_indexing.pdf` | **Rank-1 Retrieved:** `01_rag_chunking_and_indexing.pdf` | **RR:** `1.0`
- **Generated Answer:** According to [1] Source=01_rag_chunking_and_indexing.pdf | Score=21.0773, adding a 75-character overlap guarantees contextual continuity across adjacent windows, so trailing explanations are not severed from preceding clauses during segmentation.
- **Matched Expected Keywords:** `['overlap', '75', 'continuity']`
  - Rank #1 (`01_rag_chunking_and_indexing.pdf`, score=`21.0773`): The Cynaris Week 7 baseline standardizes chunk_size = 450 characters with chunk_overlap = 75 characters across structured technical manuals. Adding a 75-character overlap guarantee
  - Rank #2 (`01_rag_chunking_and_indexing.pdf`, score=`4.7857`): Technical Guide 01: RAG Chunking and Vector Indexing Page 1 of 2 Document 01: RAG Chunking Strategy and HNSW Index Design 1. Chunking Parameters for Technical Retrieval In producti
  - Rank #3 (`05_mlops_rag_evaluation_security.pdf`, score=`2.1467`): Technical Guide 05: RAG Evaluation Metrics, Abstention, and MLOps Security Page 1 of 2 Document 05: Grounded Abstention, RAG Metrics, and Model Security 1. Groundedness Policy and

### Q04: What Okapi BM25 parameters k1 and b and RRF constant rrf_k are specified in the retrieval guide?
- **Expected Source:** `02_hybrid_retrieval_bm25_dense.pdf` | **Rank-1 Retrieved:** `02_hybrid_retrieval_bm25_dense.pdf` | **RR:** `1.0`
- **Generated Answer:** According to the retrieved context passages:

- Okapi BM25 parameters: k1 = 1.5 and b = 0.75 [1]
- RRF constant: rrf_k = 60 [2]
- **Matched Expected Keywords:** `['1.5', '0.75', '60']`
  - Rank #1 (`02_hybrid_retrieval_bm25_dense.pdf`, score=`14.5331`): Technical Guide 02: Lexical BM25 and Dense Bi-Encoder Retrieval Page 1 of 2 Document 02: BM25 Lexical Matching vs Dense Semantic Embeddings 1. Okapi BM25 Configuration and Exact Id
  - Rank #2 (`02_hybrid_retrieval_bm25_dense.pdf`, score=`7.4955`): 0.75. BM25 excels when queries contain exact codes, part numbers, or error strings such as ERR-CHROMA-409 (collection schema mismatch) and VEC-DIM-768 (embedding dimension verifica
  - Rank #3 (`01_rag_chunking_and_indexing.pdf`, score=`7.418`): Technical Guide 01: RAG Chunking and Vector Indexing Page 1 of 2 Document 01: RAG Chunking Strategy and HNSW Index Design 1. Chunking Parameters for Technical Retrieval In producti

### Q05: Why must two 3B quantized models be executed sequentially on an RTX 4050 GPU with 6 GB VRAM?
- **Expected Source:** `03_local_llm_quantization_vram.pdf` | **Rank-1 Retrieved:** `03_local_llm_quantization_vram.pdf` | **RR:** `1.0`
- **Generated Answer:** According to [2] and [3], two 3B quantized models (llama3.2:3b and qwen2.5:3b) must be executed sequentially on an RTX 4050 GPU with 6 GB VRAM because concurrent loading of these models, at num_ctx = 4096, pushes the concurrent loading of two 3B models close to or past the 6 GB VRAM limit, causing CPU offload slowdowns.
- **Matched Expected Keywords:** `['sequentially']`
  - Rank #1 (`03_local_llm_quantization_vram.pdf`, score=`29.0507`): Technical Guide 03: Local Ollama Quantization and 6 GB VRAM Constraints Page 1 of 2 Document 03: Running Quantized Local LLMs Inside 6 GB VRAM 1. Sequential Model Execution on RTX
  - Rank #2 (`03_local_llm_quantization_vram.pdf`, score=`19.2131`): Q4_K_M checkpoints require approximately 2.0 GB for llama3.2:3b and 1.9 GB for qwen2.5:3b plus KV-cache. At num_ctx = 4096, resident KV buffers and CUDA runtime overhead push concu
  - Rank #3 (`03_local_llm_quantization_vram.pdf`, score=`14.9999`): multi-model benchmarks MUST execute llama3.2:3b and qwen2.5:3b sequentially. Technical Guide 03: Local Ollama Quantization and 6 GB VRAM Constraints Page 2 of 2 2. Cold Model Swap

### Q06: Why does the very first inference call take longer than subsequent calls once a local model stays loaded?
- **Expected Source:** `03_local_llm_quantization_vram.pdf` | **Rank-1 Retrieved:** `03_local_llm_quantization_vram.pdf` | **RR:** `1.0`
- **Generated Answer:** According to [1] and [2], the initial inference request after switching checkpoints transfers model weights from host system memory into GPU VRAM, which adds hundreds of milliseconds or several seconds to the total response latency. This is a "cold-start" weight swap, meaning that the model is being loaded for the first time, resulting in a longer latency compared to subsequent calls where the model is already loaded in GPU VRAM.
- **Matched Expected Keywords:** `['cold', 'VRAM']`
  - Rank #1 (`03_local_llm_quantization_vram.pdf`, score=`9.7915`): GPU VRAM; this cold-start weight swap adds hundreds of milliseconds or several seconds to total response latency. Once weights remain cached inside VRAM, subsequent warm requests s
  - Rank #2 (`03_local_llm_quantization_vram.pdf`, score=`8.2163`): multi-model benchmarks MUST execute llama3.2:3b and qwen2.5:3b sequentially. Technical Guide 03: Local Ollama Quantization and 6 GB VRAM Constraints Page 2 of 2 2. Cold Model Swap
  - Rank #3 (`05_mlops_rag_evaluation_security.pdf`, score=`6.0363`): Technical Guide 05: RAG Evaluation Metrics, Abstention, and MLOps Security Page 1 of 2 Document 05: Grounded Abstention, RAG Metrics, and Model Security 1. Groundedness Policy and

### Q07: How does LlamaIndex reconnect to persisted embeddings on disk using ChromaVectorStore and StorageContext?
- **Expected Source:** `04_llamaindex_chroma_architecture.pdf` | **Rank-1 Retrieved:** `04_llamaindex_chroma_architecture.pdf` | **RR:** `1.0`
- **Generated Answer:** According to [1] and [2], LlamaIndex reconnects to persisted embeddings on disk using ChromaVectorStore and StorageContext by calling `VectorStoreIndex.from_vector_store(vector_store)` after application restarts, which reconnects directly to existing ChromaDB collections.
- **Matched Expected Keywords:** `['from_vector_store', 'ChromaVectorStore']`
  - Rank #1 (`04_llamaindex_chroma_architecture.pdf`, score=`16.1244`): Technical Guide 04: LlamaIndex Indexing and ChromaDB Persistence Page 1 of 2 Document 04: LlamaIndex VectorStoreIndex and Persistent Chroma Storage 1. Ingestion, StorageContext, an
  - Rank #2 (`04_llamaindex_chroma_architecture.pdf`, score=`7.6333`): vectors persist on disk. After application restarts, VectorStoreIndex.from_vector_store(vector_store) reconnects directly to existing ChromaDB collections with similarity_top_k = 3
  - Rank #3 (`03_local_llm_quantization_vram.pdf`, score=`5.8557`): GPU VRAM; this cold-start weight swap adds hundreds of milliseconds or several seconds to total response latency. Once weights remain cached inside VRAM, subsequent warm requests s

### Q08: What exact abstention phrase and RAG metrics are defined in the MLOps evaluation and security guide?
- **Expected Source:** `05_mlops_rag_evaluation_security.pdf` | **Rank-1 Retrieved:** `05_mlops_rag_evaluation_security.pdf` | **RR:** `1.0`
- **Generated Answer:** The exact abstention phrase and RAG metrics defined in the MLOps evaluation and security guide are:

* Abstention phrase: 'Insufficient evidence in retrieved context.' [1]
* RAG metrics: Precision@K, Recall@K, Faithfulness, Context Precision, and Answer Relevancy. [2]
- **Matched Expected Keywords:** `['Insufficient evidence', 'Faithfulness']`
  - Rank #1 (`05_mlops_rag_evaluation_security.pdf`, score=`22.7354`): Technical Guide 05: RAG Evaluation Metrics, Abstention, and MLOps Security Page 1 of 2 Document 05: Grounded Abstention, RAG Metrics, and Model Security 1. Groundedness Policy and
  - Rank #2 (`05_mlops_rag_evaluation_security.pdf`, score=`20.5203`): abstain rather than fabricate facts, returning the standard phrase: 'Insufficient evidence in retrieved context.' Core evaluation metrics tracked via MLflow include Precision@K, Re
  - Rank #3 (`02_hybrid_retrieval_bm25_dense.pdf`, score=`7.0642`): Lexical BM25 and Dense Bi-Encoder Retrieval Page 2 of 2 2. Dense Vector Embeddings for Paraphrased Queries Unlike exact lexical matching, dense bi-encoders such as nomic-embed-text

### Q09: What safeguards prevent malicious retrieved text or serialized binaries from compromising an AI pipeline?
- **Expected Source:** `05_mlops_rag_evaluation_security.pdf` | **Rank-1 Retrieved:** `05_mlops_rag_evaluation_security.pdf` | **RR:** `1.0`
- **Generated Answer:** According to [1] and [2], the safeguards that prevent malicious retrieved text or serialized binaries from compromising an AI pipeline are:

* Retrieval pipelines treat retrieved PDF and text snippets strictly as untrusted data rather than executable instructions to mitigate indirect prompt injection.
* Model artifacts serialized with pickle or joblib must never be deserialized from untrusted origins.
* JSON manifests, SHA-256 checksums, and typed schemas safeguard runtime state transitions.

These safeguards are mentioned in the context of safe serialization and treating retrieved data as untrusted.
- **Matched Expected Keywords:** `['untrusted', 'pickle', 'injection']`
  - Rank #1 (`05_mlops_rag_evaluation_security.pdf`, score=`10.2935`): Safe Serialization Retrieval pipelines treat retrieved PDF and text snippets strictly as untrusted data rather than executable instructions to mitigate indirect prompt injection. F
  - Rank #2 (`05_mlops_rag_evaluation_security.pdf`, score=`4.3333`): abstain rather than fabricate facts, returning the standard phrase: 'Insufficient evidence in retrieved context.' Core evaluation metrics tracked via MLflow include Precision@K, Re
  - Rank #3 (`03_local_llm_quantization_vram.pdf`, score=`3.0658`): Technical Guide 03: Local Ollama Quantization and 6 GB VRAM Constraints Page 1 of 2 Document 03: Running Quantized Local LLMs Inside 6 GB VRAM 1. Sequential Model Execution on RTX

### Q10: Why should RAG benchmarks isolate one-time document indexing latency from online query latency?
- **Expected Source:** `04_llamaindex_chroma_architecture.pdf` | **Rank-1 Retrieved:** `04_llamaindex_chroma_architecture.pdf` | **RR:** `1.0`
- **Generated Answer:** RAG benchmarks should isolate one-time document indexing latency from online query latency because mixing the former into the latter misrepresents user-facing response times on warm vector stores [1].
- **Matched Expected Keywords:** `['indexing', 'query', 'misrepresents']`
  - Rank #1 (`04_llamaindex_chroma_architecture.pdf`, score=`18.6906`): and indexing latency, which executes once per document update to embed all chunks, and (b) online query plus LLM generation latency per user prompt. Mixing one-time embedding overh
  - Rank #2 (`04_llamaindex_chroma_architecture.pdf`, score=`11.4752`): vectors persist on disk. After application restarts, VectorStoreIndex.from_vector_store(vector_store) reconnects directly to existing ChromaDB collections with similarity_top_k = 3
  - Rank #3 (`03_local_llm_quantization_vram.pdf`, score=`5.6982`): multi-model benchmarks MUST execute llama3.2:3b and qwen2.5:3b sequentially. Technical Guide 03: Local Ollama Quantization and 6 GB VRAM Constraints Page 2 of 2 2. Cold Model Swap
