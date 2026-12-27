# Hybrid Retrieval and Reranking

## 1. Dense Bi-Encoders vs Sparse Lexical Search
Dense bi-encoders such as nomic-embed-text encode passages into 768-dimensional unit-norm embeddings suited for paraphrased semantic questions. Sparse Okapi BM25 scores term overlap using saturation parameter k1 = 1.5 and length normalization constant b = 0.75, making BM25 strong on rare error strings like ERR-VEC-409 and ERR-IDX-768.

## 2. Retrieval-k Signal-to-Noise Trade-offs
Setting retrieval top_k too high, such as k = 5 or k = 6 on a focused manual set, drags distractor passages into the prompt context and suppresses Context Precision even when the target passage sits at rank 1. Conversely, retrieving too few tiny chunks risks missing multi-sentence evidence and depressing Context Recall. Balancing compact chunks with top_k = 2 or top_k = 3 concentrates relevant facts near rank 1 while giving generators clean focused evidence.

## 3. Reciprocal Rank Fusion and Cross-Encoder Budget
When combining sparse and dense rankings, Reciprocal Rank Fusion aggregates reciprocal rank scores with smoothing constant rrf_k = 60. While cross-encoder rerankers improve top-2 precision on ambiguous corpora, running heavy transformer rerankers concurrently inside 6 GB VRAM increases tail latency unless scheduled sequentially.
