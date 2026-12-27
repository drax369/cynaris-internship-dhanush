"""Automated tests for W7D1 Haystack indexing and BM25 RAG pipeline."""

from __future__ import annotations

from pathlib import Path

from haystack import component
from haystack.dataclasses import ChatMessage

from W7_shared.corpus import BENCHMARK_QUESTIONS
from W7D1.src.haystack_pipeline import API_CONCEPT_MAPPING, prepare_and_index_w7d1, run_benchmark_evaluation


@component
class FakeChatReader:
    """Deterministic Haystack-compatible mock chat generator for offline unit testing."""

    @component.output_types(replies=list[ChatMessage])
    def run(self, messages: list[ChatMessage]) -> dict[str, list[ChatMessage]]:
        prompt_text = "\n".join(m.text or "" for m in messages)
        if "ERR-CHROMA-409" in prompt_text:
            reply = "ERR-CHROMA-409 indicates collection schema mismatch and VEC-DIM-768 indicates embedding dimension failure [02_hybrid_retrieval_bm25_dense.pdf]."
        elif "450" in prompt_text and "75" in prompt_text:
            reply = "Recommended chunk_size=450, chunk_overlap=75, and ef_construction=200 [01_rag_chunking_and_indexing.pdf]."
        else:
            reply = "Grounded summary from retrieved passage."
        return {"replies": [ChatMessage.from_assistant(reply)]}


def test_w7d1_haystack_indexing_and_bm25_10qa_offline(tmp_path: Path) -> None:
    assert set(API_CONCEPT_MAPPING) == {"FileConverter", "DocumentStore", "BM25Retriever", "Reader"}

    system, idx_stats = prepare_and_index_w7d1(pdf_dir=tmp_path / "pdfs", generator=FakeChatReader())
    assert idx_stats["files_indexed"] == 5
    assert idx_stats["stored_chunks"] >= 10

    eval_out = run_benchmark_evaluation(system, questions=BENCHMARK_QUESTIONS)
    assert len(eval_out["records"]) == 10
    assert eval_out["summary"]["mrr"] > 0.5
    q01 = eval_out["records"][0]
    assert q01["question_id"] == "Q01"
    assert "01_rag_chunking_and_indexing.pdf" in q01["top_5_sources"]
    assert len(q01["top_3_chunks"]) <= 3
