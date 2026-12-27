# Local Knowledge Persistence and Deduplication

## SHA-256 Document Fingerprinting
Before computing local embeddings, the ingestion layer streams documents in 64 KB blocks
to derive a deterministic SHA-256 digest. Re-uploading an unmodified document hits
kb_manifest.json and skips duplicate vectorization with duplicate_skipped = true.

## Restart Survival and Document Deletion
Vector embeddings persist in ChromaDB (PersistentClient) alongside bm25_index.json on disk.
Removing a document deletes its chunks atomically from both ChromaDB and BM25 using doc_id.
