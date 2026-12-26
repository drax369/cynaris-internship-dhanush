"""W5D3 Main execution: 24-doc ChromaDB embedding suite, CRUD, metadata filter, and PDF RAG verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from langchain_core.documents import Document

from W5D1.src.ollama_client import OllamaClient
from W5D2.src.prompt_templates import format_untrusted_context, render_prompt
from W5D3.src.pdf_ingestion import create_sample_handbook_pdf, extract_and_chunk_pdf
from W5D3.src.vector_store import ChromaVectorStoreManager, OllamaNomicEmbeddings

TWENTY_FOUR_SAMPLE_DOCS: List[Dict[str, Any]] = [
    {"doc_id": "doc_01", "source": "ollama_notes.md", "category": "ollama_runtime", "page_number": 1, "text": "Ollama runs quantized GGUF language models locally on port 11434 without internet connectivity."},
    {"doc_id": "doc_02", "source": "ollama_notes.md", "category": "ollama_runtime", "page_number": 2, "text": "Llama 3.2 3B uses Q4_K_M quantization to stay around 2.0 GB on disk while retaining 131,072 context length."},
    {"doc_id": "doc_03", "source": "ollama_notes.md", "category": "ollama_runtime", "page_number": 3, "text": "Qwen 2.5 3B offers strong structured JSON formatting and instruction adherence within tight 6 GB GPU limits."},
    {"doc_id": "doc_04", "source": "ollama_notes.md", "category": "ollama_runtime", "page_number": 4, "text": "Setting temperature near 0.1 reduces sampling variance for factual document Question Answering."},
    {"doc_id": "doc_05", "source": "ollama_notes.md", "category": "ollama_runtime", "page_number": 5, "text": "The nomic-embed-text model maps sentences into 768-dimensional semantic vectors suitable for dense retrieval."},
    {"doc_id": "doc_06", "source": "ollama_notes.md", "category": "ollama_runtime", "page_number": 6, "text": "Loading multiple 7B models concurrently on a 6 GB RTX 4050 causes VRAM overflow and CPU offloading slowdown."},
    {"doc_id": "doc_07", "source": "chroma_guide.md", "category": "chromadb_vectors", "page_number": 1, "text": "ChromaDB stores vector embeddings in HNSW graphs backed by SQLite metadata tables for fast persistence."},
    {"doc_id": "doc_08", "source": "chroma_guide.md", "category": "chromadb_vectors", "page_number": 2, "text": "Configuring hnsw:space as cosine ensures ChromaDB ranks results using angular similarity rather than L2 norm."},
    {"doc_id": "doc_09", "source": "chroma_guide.md", "category": "chromadb_vectors", "page_number": 3, "text": "Metadata filters via the where parameter constrain retrieval cleanly by source, category, or page number."},
    {"doc_id": "doc_10", "source": "chroma_guide.md", "category": "chromadb_vectors", "page_number": 4, "text": "Content-hash deduplication prevents identical PDF chunks from inflating top-k search results with duplicates."},
    {"doc_id": "doc_11", "source": "chroma_guide.md", "category": "chromadb_vectors", "page_number": 5, "text": "PersistentClient writes vectors to disk so document collections survive Python process restarts cleanly."},
    {"doc_id": "doc_12", "source": "chroma_guide.md", "category": "chromadb_vectors", "page_number": 6, "text": "Using the same embedding model during indexing and querying is essential to keep vector spaces aligned."},
    {"doc_id": "doc_13", "source": "rag_patterns.md", "category": "rag_engineering", "page_number": 1, "text": "Retrieval-Augmented Generation grounds responses in external documents instead of relying on stale weights."},
    {"doc_id": "doc_14", "source": "rag_patterns.md", "category": "rag_engineering", "page_number": 2, "text": "RecursiveCharacterTextSplitter preserves paragraph boundaries better than naive fixed-stride string slicing."},
    {"doc_id": "doc_15", "source": "rag_patterns.md", "category": "rag_engineering", "page_number": 3, "text": "Chunk overlap around 15 percent preserves sentences straddling split points without excessive storage growth."},
    {"doc_id": "doc_16", "source": "rag_patterns.md", "category": "rag_engineering", "page_number": 4, "text": "Citations mapping every factual claim to source filename and page number enable quick human verification."},
    {"doc_id": "doc_17", "source": "rag_patterns.md", "category": "rag_engineering", "page_number": 5, "text": "Wrapping retrieved text inside untrusted XML tags blocks uploaded documents from overriding system rules."},
    {"doc_id": "doc_18", "source": "rag_patterns.md", "category": "rag_engineering", "page_number": 6, "text": "Explicit refusal prompts instruct the LLM to state insufficiency when retrieved scores fall below threshold."},
    {"doc_id": "doc_19", "source": "cost_playbook.md", "category": "cost_optimization", "page_number": 1, "text": "Tokenization with tiktoken cl100k_base or o200k_base provides accurate commercial API cost projections."},
    {"doc_id": "doc_20", "source": "cost_playbook.md", "category": "cost_optimization", "page_number": 2, "text": "Semantic caching reuses verified answers when query embedding cosine similarity reaches 0.92 or higher."},
    {"doc_id": "doc_21", "source": "cost_playbook.md", "category": "cost_optimization", "page_number": 3, "text": "Redis key expiration TTL removes stale cached Q&A entries automatically after a configurable lifetime."},
    {"doc_id": "doc_22", "source": "cost_playbook.md", "category": "cost_optimization", "page_number": 4, "text": "Prompt compression removes low-information filler tokens to lower prompt token count on long documents."},
    {"doc_id": "doc_23", "source": "cost_playbook.md", "category": "cost_optimization", "page_number": 5, "text": "Rule-based model routing sends simple queries to cache or small 3B local models while avoiding paid API bills."},
    {"doc_id": "doc_24", "source": "cost_playbook.md", "category": "cost_optimization", "page_number": 6, "text": "Confidential compliance documents should never leave the local machine unless an explicit approved API is enabled."},
]


def run_w5d3(base_dir: Path | None = None) -> Dict[str, Any]:
    """Build persistent Week 5 ChromaDB collection, run 24-doc CRUD + PDF top-3 RAG verification."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    chroma_dir = root / "data" / "chroma_store"
    evidence_dir = root / "evidence"
    for d in (raw_dir, processed_dir, chroma_dir, evidence_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Fresh reproducible run of sample 24 docs + PDF ingestion
    pdf_path = create_sample_handbook_pdf(raw_dir / "cynaris_rag_handbook.pdf")
    pdf_chunks = extract_and_chunk_pdf(pdf_path, doc_id="handbook_v1", category="pdf_handbook", chunk_size=450, chunk_overlap=75)

    sample_docs = [
        Document(
            page_content=item["text"],
            metadata={
                "doc_id": item["doc_id"],
                "source": item["source"],
                "category": item["category"],
                "page_number": item["page_number"],
                "chunk_id": f"{item['doc_id']}_c1",
            },
        )
        for item in TWENTY_FOUR_SAMPLE_DOCS
    ]

    emb = OllamaNomicEmbeddings(model="nomic-embed-text")
    store = ChromaVectorStoreManager(persist_dir=chroma_dir, collection_name="cynaris_w5_docs", embedding_function=emb)
    try:
        # Reset only if re-running fresh clean count, or demonstrate idempotency:
        existing_ids = store.vectorstore._collection.get(include=[]).get("ids") or []
        if existing_ids:
            store.delete_documents(existing_ids)

        add_24 = store.add_documents(sample_docs, skip_duplicates=True)
        dup_attempt = store.add_documents(sample_docs[:3], skip_duplicates=True)

        # Upsert & delete CRUD demonstration using one temporary item
        store.upsert_document(
            "temp_crud_probe",
            "Temporary CRUD test record inserted and updated via ChromaVectorStoreManager.",
            {"doc_id": "temp_crud", "source": "crud.md", "category": "rag_engineering", "page_number": 1},
        )
        deleted_count = store.delete_documents(["temp_crud_probe"])

        add_pdf = store.add_documents(pdf_chunks, skip_duplicates=True)
        collection_info = store.inspect_collection()

        filter_hits = store.similarity_search(
            "How does semantic caching avoid repeated LLM calls?",
            top_k=3,
            where={"category": "cost_optimization"},
        )

        pdf_question = "Which chunk_size, chunk_overlap, and hnsw:space setting does the handbook specify?"
        pdf_top3 = store.similarity_search(
            pdf_question,
            top_k=3,
            where={"category": "pdf_handbook"},
        )

        ctx_blocks = [
            {
                "chunk_id": h["metadata"].get("chunk_id"),
                "source": h["metadata"].get("source"),
                "page_number": h["metadata"].get("page_number"),
                "text": h["text"],
            }
            for h in pdf_top3
        ]
        ctx_str, _ = format_untrusted_context(ctx_blocks)
        sys_p, usr_p = render_prompt("rag_qa_assistant", {"context": ctx_str, "question": pdf_question})
        ollama = OllamaClient()
        rag_answer = ollama.generate(prompt=usr_p, model="llama3.2:3b", system_prompt=sys_p, temperature=0.1, max_tokens=180)

        verified_facts = {
            "mentions_450": "450" in rag_answer.content,
            "mentions_75": "75" in rag_answer.content,
            "mentions_cosine": "cosine" in rag_answer.content.lower(),
            "cites_handbook": "cynaris_rag_handbook.pdf" in rag_answer.content or "handbook_v1" in rag_answer.content,
        }

        summary = {
            "collection_info": collection_info,
            "sample_docs_added": add_24["added"],
            "duplicate_docs_skipped": dup_attempt["skipped_duplicates"],
            "crud_temp_deleted": deleted_count,
            "pdf_chunks_added": add_pdf["added"],
            "metadata_filter_top3": filter_hits,
            "pdf_top3": pdf_top3,
            "pdf_rag_answer": rag_answer.to_dict(),
            "pdf_fact_verification": verified_facts,
        }
        (processed_dir / "w5d3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        (evidence_dir / "01_chromadb_collection.txt").write_text(
            "W5D3 PERSISTENT CHROMADB COLLECTION & CRUD VERIFICATION\n"
            + "=" * 64
            + f"\nCollection Summary:\n{json.dumps(collection_info, indent=2)}\n"
            + f"\nSample Docs Added: {add_24['added']} | Duplicate Resubmission Skipped: {dup_attempt['skipped_duplicates']}\n"
            + f"Temporary CRUD Deleted: {deleted_count} | PDF Chunks Added: {add_pdf['added']}\n"
            + f"\nMetadata Filter Demo (where category='cost_optimization'):\n{json.dumps(filter_hits, indent=2)}\n",
            encoding="utf-8",
        )
        (evidence_dir / "02_pdf_top3_rag.txt").write_text(
            "W5D3 PDF INGESTION, TOP-3 COSINE RETRIEVAL & OLLAMA VERIFICATION\n"
            + "=" * 64
            + f"\nQuestion: {pdf_question}\n\nTop-3 Retrieved Chunks:\n{json.dumps(pdf_top3, indent=2)}\n"
            + f"\nOllama Answer ({rag_answer.model}, {rag_answer.latency_ms}ms):\n{rag_answer.content}\n"
            + f"\nVerified Against Actual PDF Text: {json.dumps(verified_facts)}\n",
            encoding="utf-8",
        )
        return summary
    finally:
        store.close()


def main() -> None:
    res = run_w5d3()
    print("W5D3 ChromaDB + PDF Ingestion Completed.")
    print("Total chunks persisted:", res["collection_info"]["count"], "| Dim:", res["collection_info"]["embedding_dimension"])
    print("PDF Fact Verification:", res["pdf_fact_verification"])


if __name__ == "__main__":
    main()
