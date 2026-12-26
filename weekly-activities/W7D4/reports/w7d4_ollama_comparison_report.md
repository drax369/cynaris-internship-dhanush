# W7D4 - Ollama Local Inference & Sequential Model Comparison Report

## 1. Environment & VRAM Safety Protocol
- **Verified Local Models:** `{'llama3.2:3b': True, 'qwen2.5:3b': True, 'nomic-embed-text': True}`
- **GPU Budget:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6141 MiB` total VRAM).
- **Sequential Execution Rule:** Models are benchmarked strictly one at a time using `keep_alive=0` eviction between models so two 3B Q4_K_M models plus KV cache never compete for VRAM simultaneously.

## 2. Five-Prompt Diversity Suite (`llama3.2:3b`)

| Prompt ID | Category | Latency (ms) | Words | Output Tokens | JSON Valid? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `P1_CONCEPT_EXPLANATION` | `rag_concept` | `10139.01` | `152` | `180` | `None` |
| `P2_SUMMARIZATION` | `summarization` | `620.65` | `29` | `47` | `None` |
| `P3_STRUCTURED_JSON` | `json_extraction` | `397.21` | `16` | `30` | `False` |
| `P4_PYTHON_CODE` | `coding` | `749.18` | `34` | `59` | `None` |
| `P5_ABSTENTION_SAFETY` | `grounded_abstention` | `112.05` | `4` | `7` | `None` |

## 3. Sequential 3-Question Comparison: `llama3.2:3b` vs `qwen2.5:3b`

| Metric | `llama3.2:3b` | `qwen2.5:3b` | Notes |
| :--- | :--- | :--- | :--- |
| Cold Request Latency (Q1) | `4597.77 ms` | `4530.39 ms` | Includes weight transfer into GPU VRAM |
| Cold `load_duration` Reported | `1813.68 ms` | `3083.54 ms` | Direct Ollama daemon load telemetry |
| Warm Mean Latency (Q2-Q3) | `1319.29 ms` | `594.57 ms` | Steady-state resident VRAM decode speed |
| Mean Output Words | `86.3` | `40.7` | Verbosity comparison |
| Mean Automated Rubric (/5) | `5.0` | `5.0` | Instruction adherence + key terms + completeness |
| Strict JSON Valid (CMP3) | `True` | `True` | Parsed without markdown wrappers |

### Per-Question Side-by-Side Traces

#### CMP1_COLD_RAG_TRADEOFF (Cold Start + Technical Explanation, `cold`)
- **`llama3.2:3b`** (`4597.77 ms`, load=`1813.68 ms`, rubric=`5.0/5`, words=`146`):
  > Here's a comparison of BM25 lexical retrieval and dense bi-encoder embeddings in 4 concise bullet points:  • **Exact Error-Code Lookup**: BM25 lexical retrieval outperforms dense bi-encoder embeddings in exact error-code lookup, with an average precision of 0.95 vs 0.85, due to its optimized weighting scheme that prioritizes relevance over diversity.  • **Paraphrased Queries**: Dense bi-encoder embeddings excel in ha
- **`qwen2.5:3b`** (`4530.39 ms`, load=`3083.54 ms`, rubric=`5.0/5`, words=`87`):
  > - BM25 lexical retrieval and dense bi-encoder embeddings are compared for their effectiveness in exact error-code lookup, paraphrased queries, and per-query latency. - Exact error-code lookup tests the precision of retrieval systems, while paraphrased queries assess the system's ability to understand and match queries with varying formulations. - Per-query latency evaluates the system's responsiveness, which is cruci

#### CMP2_WARM_PYTHON_LOGIC (Warm Inference + Structured Reasoning, `warm`)
- **`llama3.2:3b`** (`2209.54 ms`, load=`5.47 ms`, rubric=`5.0/5`, words=`105`):
  > ```python def precision_at_k(hits: list[bool], k: int) -> float:     """     Calculate the precision at k for a list of hits.      Args:     hits (list[bool]): A list of boolean values representing hits.     k (int): The number of top hits to consider.      Returns:     float: The precision at k.      Raises:     ValueError: If k is less than or equal to 0.     """      # Check if k is valid     if k <= 0:         ra
- **`qwen2.5:3b`** (`703.36 ms`, load=`6.58 ms`, rubric=`5.0/5`, words=`25`):
  > ```python def precision_at_k(hits: list[bool], k: int) -> float:     if k <= 0:         raise ValueError("k must be a positive integer")     return sum(hits[:k]) / max(1, k) ```

#### CMP3_WARM_JSON_INSTRUCTION (Warm Inference + Strict JSON Schema, `warm`)
- **`llama3.2:3b`** (`429.04 ms`, load=`8.11 ms`, rubric=`5.0/5`, words=`8`):
  > {"framework": "LlamaIndex", "vector_store": "ChromaVectorStore", "metric": "cosine", "k": 3}
- **`qwen2.5:3b`** (`485.78 ms`, load=`5.49 ms`, rubric=`5.0/5`, words=`10`):
  > {     "framework": "LlamaIndex",     "vector_store": "ChromaVectorStore",     "metric": "cosine",     "k": 3 }

## 4. Key Trade-Offs & Viva Review Notes
1. **Why Ollama vs Cloud APIs:** Local privacy (no external telemetry/document exfiltration), zero per-token variable billing, deterministic seed reproducibility, and offline resilience — traded against hardware VRAM caps and smaller context/reasoning capacity vs frontier models.
2. **Cold vs Warm Latency Separation:** Measuring first-call latency alongside warm steady-state latency avoids falsely penalizing a model's inference throughput for one-time RAM-to-VRAM weight loading.
3. **How `temperature`, `num_ctx`, and `keep_alive` Control Local Inference:** `temperature=0.0-0.1` minimizes hallucinated syntax in JSON/code outputs; `num_ctx` bounds KV-cache VRAM allocation; `keep_alive=0` forces immediate VRAM release before swapping models.
