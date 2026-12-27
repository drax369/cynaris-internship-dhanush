"""End-to-end W8D3 CLI entrypoint: generate 5 PDFs -> index -> benchmark BM25 vs Dense -> save reports."""

from __future__ import annotations

import json

from W8D3.src.config import (
    DEFAULT_PDF_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_REPORTS_DIR,
    W8D3Settings,
)
from W8D3.src.corpus import BENCHMARK_10_QUESTIONS, ensure_w8d3_pdf_corpus
from W8D3.src.evaluation import (
    generate_comparison_chart,
    run_benchmark_comparison,
    write_w8d3_report,
)
from W8D3.src.haystack_rag import HaystackRetrievalService


def run_w8d3_pipeline() -> dict[str, object]:
    """Run complete PDF ingestion, BM25 vs Dense 10-question benchmark, and report export."""
    settings = W8D3Settings()
    pdf_paths = ensure_w8d3_pdf_corpus(DEFAULT_PDF_DIR, DEFAULT_PROCESSED_DIR)
    service = HaystackRetrievalService(settings=settings)
    service.index_pdfs(pdf_paths)

    comparison = run_benchmark_comparison(service, questions=BENCHMARK_10_QUESTIONS)

    DEFAULT_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    (DEFAULT_PROCESSED_DIR / "w8d3_bm25_eval.json").write_text(
        json.dumps(comparison["bm25"], indent=2), encoding="utf-8"
    )
    (DEFAULT_PROCESSED_DIR / "w8d3_dense_eval.json").write_text(
        json.dumps(comparison["dense"], indent=2), encoding="utf-8"
    )
    (DEFAULT_PROCESSED_DIR / "w8d3_comparison_summary.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )

    chart_path = generate_comparison_chart(comparison, DEFAULT_REPORTS_DIR / "w8d3_bm25_vs_dense_chart.png")
    report_path = write_w8d3_report(comparison, DEFAULT_REPORTS_DIR / "w8d3_evaluation_report.md")

    return {
        "index_status": comparison["index_status"],
        "bm25_summary": {k: comparison["bm25"][k] for k in ("precision_at_1", "precision_at_3", "recall_at_3", "mrr", "mean_answer_term_coverage", "mean_retrieval_ms", "mean_generation_ms")},
        "dense_summary": {k: comparison["dense"][k] for k in ("precision_at_1", "precision_at_3", "recall_at_3", "mrr", "mean_answer_term_coverage", "mean_retrieval_ms", "mean_generation_ms")},
        "deltas_dense_minus_bm25": comparison["deltas_dense_minus_bm25"],
        "chart_path": str(chart_path),
        "report_path": str(report_path),
    }


if __name__ == "__main__":
    summary = run_w8d3_pipeline()
    print(json.dumps(summary, indent=2))
