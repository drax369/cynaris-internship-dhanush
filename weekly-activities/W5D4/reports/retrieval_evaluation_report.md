# W5D4 — Semantic Search Retrieval Evaluation Report

Evaluated `6` benchmark queries (`top_k=3`, `min_similarity=0.45`) against persisted W5D3 ChromaDB (`32` chunks).

## Unfiltered vs Metadata-Filtered Macro Retrieval Metrics (Positive Queries n=5)

| Retrieval Mode | Mean Precision@3 | Mean Recall@3 | Mean MRR |
|---|---:|---:|---:|
| Unfiltered Cosine | 0.6 | 0.8 | 0.8 |
| Metadata-Filtered (`where=category`) | 0.4 | 0.6 | 0.9 |

## Out-of-Domain Irrelevant Query Check
- Query: `Baking chocolate souffles...` (`min_similarity=0.55`) -> Returned `0` chunks (out of `3` raw top-k candidates).

## Documented Limitations of Embedding Retrieval
- Bi-encoder dense vectors (`nomic-embed-text`) compress passages into single 768-D vectors, which can blur exact numeric constants (`450`, `0.92`, exact IDs) or rank topically adjacent background docs ahead of narrow constraints unless filtered or paired with lexical matching.
- Very short queries lack disambiguating signal, requiring a calibrated similarity floor (`min_similarity`) so out-of-domain queries do not pull irrelevant filler into prompts.
