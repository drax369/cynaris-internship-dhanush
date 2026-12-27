"""Automated tests for W7D2 Haystack BM25 vs Dense retrieval comparison."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path

from haystack import Document, component

from W7_shared.corpus import BENCHMARK_QUESTIONS, ensure_shared_pdf_corpus
from W7D2.src.retrieval_comparison import HybridComparisonBenchmark, save_comparison_chart


def _deterministic_vec(text: str, dim: int = 32) -> list[float]:
    vec = [0.0] * dim
    for token in text.lower().split():
        idx = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = sum(v * v for v in vec) ** 0.5 or 1.0
    return [v / norm for v in vec]


@component
class FakeDocEmbedder:
    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        embedded = [replace(doc, embedding=_deterministic_vec(doc.content)) for doc in documents]
        return {"documents": embedded}


@component
class FakeTextEmbedder:
    @component.output_types(embedding=list[float])
    def run(self, text: str) -> dict[str, list[float]]:
        return {"embedding": _deterministic_vec(text)}


def test_w7d2_bm25_vs_dense_comparison_offline(tmp_path: Path) -> None:
    pdfs = ensure_shared_pdf_corpus(tmp_path / "pdfs")
    bench = HybridComparisonBenchmark(doc_embedder=FakeDocEmbedder(), text_embedder=FakeTextEmbedder())
    idx = bench.index_both(pdfs)
    assert idx["files_indexed"] == 5
    assert idx["chunk_count"] >= 10

    eval_data = bench.evaluate(questions=BENCHMARK_QUESTIONS)
    assert len(eval_data["per_query"]) == 10
    assert eval_data["bm25_summary"]["mrr"] > 0.0
    assert eval_data["dense_summary"]["mrr"] > 0.0

    chart = save_comparison_chart(eval_data, tmp_path / "chart.png")
    assert chart.exists() and chart.stat().st_size > 5000
