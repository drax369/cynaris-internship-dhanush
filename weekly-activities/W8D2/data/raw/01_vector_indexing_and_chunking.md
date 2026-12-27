# Vector Indexing and Chunking Design

## 1. Recursive Splitting and Overlap Mechanics
Production RAG ingestion splits long manuals using RecursiveCharacterTextSplitter with separator priority ordered from double newlines to single newlines, sentence spaces, and character fallbacks. When chunk_size is overly coarse, such as 1400 characters with a minimal 50-character overlap, single chunks merge unrelated sections together, diluting cosine similarity contrast and lowering retrieval precision. Moderate focused windows between 400 and 550 characters with 80 characters of overlap keep individual facts compact while preserving clause continuity across adjacent chunk boundaries.

## 2. ChromaDB HNSW Cosine Index Parameters
All W8D2 Chroma collections specify hnsw:space = cosine so normalized dense vectors rank strictly by angular orientation rather than Euclidean magnitude. Collection construction sets ef_construction = 200 and M = 16 bi-directional links, while query lookup runs with ef_search = 100. Storing source, doc_id, and chunk_index metadata on every document enables deterministic provenance auditing during both calibration sweeps and final Ragas evaluation.

## 3. Duplicate Suppression During Re-Indexing
Before adding text spans into ChromaDB, the ingestion pipeline hashes normalized chunk text using SHA-256 and assigns deterministic chunk identifiers combining doc_id, chunk_index, and the first 12 hexadecimal hash characters. Deduplicating identical spans prevents repeated manual revisions from flooding top_k candidate slots.
