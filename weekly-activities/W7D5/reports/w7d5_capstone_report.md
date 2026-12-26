# W7D5 - Multi-Document RAG Capstone Architecture & Evaluation Report

## 1. Integrated Architecture & Technology Decisions
- **Document Ingestion & Deduplication:** `pypdf` + `RecursiveCharacterTextSplitter` (`chunk_size=450`, `chunk_overlap=75`) + SHA-256 `chunk_hash` deduplication.
- **Dual Retrieval + RRF:** Haystack `InMemoryBM25Retriever` synced from persistent ChromaDB (`hnsw:space='cosine'`, `nomic-embed-text`), fused via Reciprocal Rank Fusion (`rrf_k=60`).
- **Cross-Framework Interop:** Verified `LlamaIndex ChromaVectorStore` connection to the exact same ChromaDB collection (`w7d5_capstone_docs`).
- **Orchestration Choice (`langgraph==1.3.6` vs excluded `crewai==1.15.54`):** Uses installed `langgraph.StateGraph` for conditional evidence routing (`retrieve -> evidence_gate -> generate|abstain`). `crewai==1.15.54` was excluded per the dependency compatibility audit due to an unresolvable `openai` conflict with `haystack-ai==3.6.0` (`openai<3,>=2.30.0` vs `openai>=3.26.0`).

## 2. Ingestion, Deduplication & Persistence Verification
- **First Ingestion:** `5` PDFs -> `20` added chunks (`0` skipped) in `609.07 ms`.
- **Duplicate Resubmission Guard:** `0` added chunks, `20` duplicates skipped (`total_stored_chunks=20`).
- **LlamaIndex Chroma Interop:** `{'collection_name': 'w7d5_capstone_docs', 'persisted_vectors': 20, 'vector_store_class': 'ChromaVectorStore'}`.

## 3. Four-Turn Conversational RAG & Abstention Traces (`llama3.2:3b`)

| Turn | Question | Effective Query | Abstained? | Ret (ms) | Gen (ms) | Citations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | What chunk_size, chunk_overlap, and ef_construction parameters are defined in Document 01? | What chunk_size, chunk_overlap, and ef_construction parameters are defined in Document 01? | `False` | `19.09` | `2309.03` | `01_rag_chunking_and_indexing.pdf#p1, 01_rag_chunking_and_indexing.pdf#p1, 01_rag_chunking_and_indexing.pdf#p2` |
| 2 | Which metadata keys does that guide require alongside those parameters? | What chunk_size, chunk_overlap, and ef_construction parameters are defined in Document 01? Which metadata keys does that guide require alongside those parameters? | `False` | `18.03` | `1185.39` | `01_rag_chunking_and_indexing.pdf#p1, 01_rag_chunking_and_indexing.pdf#p2, 01_rag_chunking_and_indexing.pdf#p1` |
| 3 | Compare sequential VRAM safety in Guide 03 with LlamaIndex disk reload persistence in Guide 04. | Compare sequential VRAM safety in Guide 03 with LlamaIndex disk reload persistence in Guide 04. | `True` | `17.6` | `2533.01` | `03_local_llm_quantization_vram.pdf#p1, 04_llamaindex_chroma_architecture.pdf#p1, 04_llamaindex_chroma_architecture.pdf#p2` |
| 4 | What was the Q3 server electricity bill in Tokyo? | What was the Q3 server electricity bill in Tokyo? | `True` | `31.38` | `302.42` | `03_local_llm_quantization_vram.pdf#p1, 01_rag_chunking_and_indexing.pdf#p1, 03_local_llm_quantization_vram.pdf#p1` |

### Turn 1: What chunk_size, chunk_overlap, and ef_construction parameters are defined in Document 01?
- **Abstained:** `False` (``)
- **Answer:** According to the retrieved context, the following parameters are defined in Document 01:

1. chunk_size: 450 characters
2. chunk_overlap: 75 characters
3. ef_construction: 200

### Turn 2: Which metadata keys does that guide require alongside those parameters?
- **Abstained:** `False` (``)
- **Answer:** According to the retrieved context, Document 01 requires the following metadata keys alongside the chunk_size and chunk_overlap parameters:

1. doc_id
2. source
3. page_number
4. topic

These metadata keys are mentioned in [Source: 01_rag_chunking_and_indexing.pdf, p.2, chunk:64118f22b4fb_p2_c1_d814916e].

### Turn 3: Compare sequential VRAM safety in Guide 03 with LlamaIndex disk reload persistence in Guide 04.
- **Abstained:** `True` (`LLM grounded abstention.`)
- **Answer:** According to the retrieved context, Guide 03 (Local LLM Quantization and 6 GB VRAM Constraints) and Guide 04 (LlamaIndex Indexing and ChromaDB Persistence) have different VRAM requirements for sequential model execution.

In Guide 03, the NVIDIA RTX 4050 Laptop GPU provides 6141 MiB total VRAM, and quantized Q4_K_M checkpoints require approximately 2.0 GB for llama3.2:3b and 1.9 GB for qwen2.5:3b plus KV-cache.

In contrast, Guide 04 does not explicitly mention VRAM requirements for sequential model execution. However, it does mention ChromaVectorStore and PersistentClient, which are used for storing and reloading data. The retrieved context does not provide information on the VRAM requirements for these components.

Therefore, the answer is: Insufficient evidence in retrieved context.

### Turn 4: What was the Q3 server electricity bill in Tokyo?
- **Abstained:** `True` (`LLM grounded abstention.`)
- **Answer:** Insufficient evidence in retrieved context.

## 4. MLOps Tracking (`MLflow`) & `Ragas` Evaluation
- **Groundedness Diagnostics:** `{'total_queries': 4.0, 'answered_count': 2.0, 'abstained_count': 2.0, 'citation_rate': 1.0, 'abstention_rate': 0.5, 'mean_retrieval_ms': 21.53, 'mean_generation_ms': 1582.46}`
- **Ragas (`ragas==0.4.4` on local Ollama):** `{'status': 'completed', 'rows_evaluated': 2, 'scores': {'faithfulness': 0.6667, 'answer_relevancy': None}}`
- **MLflow Run ID:** `7f3e178f20f84a30837e12a61d6a2071` (local store under `W7D5/data/mlruns`, excluded from Git publication).
