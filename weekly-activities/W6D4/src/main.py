"""W6D4 Main execution: 20-doc ChromaDB + PDF ingestion, metadata filter, top-3 retrieval & Ollama RAG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from langchain_core.documents import Document

from W6D1.src.llm_config import build_chat_ollama, build_ollama_embeddings, is_ollama_online
from W6D4.src.rag_store import (
    TWENTY_SAMPLE_DOCS,
    LangChainChromaRAG,
    create_w6_sample_pdf,
    parse_and_chunk_pdf,
)


def run_w6d4(base_dir: Path | None = None, model: str | None = None) -> Dict[str, Any]:
    """Execute all 13 W6D4 ChromaDB + LangChain + Ollama requirements cleanly."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    chroma_dir = root / "data" / "chroma_store"
    reports_dir = root / "reports"
    evidence_dir = root / "evidence"
    for d in (raw_dir, proc_dir, chroma_dir, reports_dir, evidence_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not is_ollama_online():
        raise RuntimeError("Local Ollama daemon unreachable at configured base_url.")

    pdf_path = create_w6_sample_pdf(raw_dir / "cynaris_w6_langchain_guide.pdf")
    pdf_chunks = parse_and_chunk_pdf(pdf_path, category="w6_pdf_guide", chunk_size=400, chunk_overlap=60)
    sample_20 = [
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
        for item in TWENTY_SAMPLE_DOCS
    ]

    rag = LangChainChromaRAG(
        persist_dir=chroma_dir,
        collection_name="cynaris_w6d4_docs",
        embedding_function=build_ollama_embeddings(),
    )
    try:
        rag.reset_collection()
        add_20 = rag.add_documents_dedup(sample_20)
        add_pdf = rag.add_documents_dedup(pdf_chunks)
        inspection = rag.inspect()

        sim_demo = rag.similarity_search("How does AST calculator avoid dangerous eval?", top_k=3)
        filter_demo = rag.similarity_search(
            "How are conversation turns kept isolated by session?",
            top_k=3,
            where={"category": "memory"},
        )

        pdf_question = "Which chunk_size, chunk_overlap, and similarity floor are documented in the Week 6 guide?"
        llm = build_chat_ollama(model=model, temperature=0.1, num_predict=220)
        rag_answer = rag.answer_question(
            question=pdf_question,
            llm=llm,
            top_k=3,
            where={"category": "w6_pdf_guide"},
            min_similarity=0.35,
        )

        ans_low = rag_answer["answer"].lower()
        verified_facts = {
            "mentions_400": "400" in ans_low,
            "mentions_60": "60" in ans_low,
            "mentions_0.35": "0.35" in ans_low,
            "cites_pdf": "cynaris_w6_langchain_guide.pdf" in ans_low,
        }

        payload = {
            "inspection": inspection,
            "sample_20_added": add_20,
            "pdf_chunks_added": add_pdf,
            "similarity_search_demo": sim_demo,
            "metadata_filter_demo": filter_demo,
            "pdf_rag_answer": rag_answer,
            "verified_facts": verified_facts,
        }
        (proc_dir / "w6d4_execution.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        (reports_dir / "w6d4_rag_report.md").write_text(
            "\n".join(
                [
                    "# W6D4 Report - LangChain + ChromaDB RAG Pipeline",
                    "",
                    f"- **Collection:** `{inspection['collection_name']}` (`{inspection['count']}` chunks: `20` corpus docs + `{add_pdf['added']}` PDF chunks)",
                    f"- **Distance Space:** `{inspection['distance_space']}` | **Embedding Dim:** `{inspection['embedding_dimension']}` (`nomic-embed-text`)",
                    f"- **PDF Top-3 Fact Verification:** `{verified_facts}`",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        (evidence_dir / "01_chromadb_20docs_and_filters.txt").write_text(
            "W6D4 PERSISTENT CHROMADB (20 SAMPLE DOCS + SIMILARITY + METADATA FILTER)\n"
            + "=" * 68
            + f"\nCollection Inspection:\n{json.dumps(inspection, indent=2)}\n"
            + f"\nSimilarity Search Demo:\n{json.dumps(sim_demo, indent=2)}\n"
            + f"\nMetadata Filter Demo (category='memory'):\n{json.dumps(filter_demo, indent=2)}\n",
            encoding="utf-8",
        )
        (evidence_dir / "02_pdf_top3_rag_verification.txt").write_text(
            "W6D4 PDF INGESTION, TOP-3 CHUNKS & GROUNDED OLLAMA RAG VERIFICATION\n"
            + "=" * 68
            + f"\nQuestion: {pdf_question}\n\nAnswer ({llm.model}):\n{rag_answer['answer']}\n"
            + f"\nCitations:\n{json.dumps(rag_answer['citations'], indent=2)}\n"
            + f"\nTop-3 Retrieved Chunks:\n{json.dumps(rag_answer['retrieved_chunks'], indent=2)}\n"
            + f"\nVerified Against Actual PDF: {json.dumps(verified_facts)}\n",
            encoding="utf-8",
        )
        return payload
    finally:
        rag.close()


def main() -> None:
    res = run_w6d4()
    print(
        f"W6D4 Completed -> count={res['inspection']['count']}, dim={res['inspection']['embedding_dimension']}, "
        f"verified={res['verified_facts']}"
    )


if __name__ == "__main__":
    main()
