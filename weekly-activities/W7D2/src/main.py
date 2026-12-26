"""Executable CLI runner for W7D2 Haystack BM25 vs Dense Retrieval comparison."""

from __future__ import annotations

import json
from pathlib import Path

from W7_shared.corpus import ensure_shared_pdf_corpus
from W7_shared.ollama_client import DEFAULT_EMBED_MODEL, OllamaAPIClient
from W7D2.src.retrieval_comparison import (
    HybridComparisonBenchmark,
    save_comparison_chart,
    write_per_query_csv,
)


DAY_DIR = Path(__file__).resolve().parents[1]
JSON_PATH = DAY_DIR / "data" / "processed" / "w7d2_comparison_results.json"
CSV_PATH = DAY_DIR / "data" / "processed" / "w7d2_per_query_metrics.csv"
CHART_PATH = DAY_DIR / "reports" / "w7d2_bm25_vs_dense_chart.png"
REPORT_PATH = DAY_DIR / "reports" / "w7d2_retrieval_comparison_report.md"
EVIDENCE_PATH = DAY_DIR / "evidence" / "01_bm25_vs_dense_eval.txt"


def format_comparison_report(idx_stats: dict, eval_data: dict) -> str:
    b = eval_data["bm25_summary"]
    d = eval_data["dense_summary"]
    rows = eval_data["per_query"]

    lines = [
        "# W7D2 - Haystack BM25 vs Dense Retrieval Evaluation Report",
        "",
        "## 1. Fair Benchmark Protocol",
        f"- **Corpus:** Exact same `{idx_stats['files_indexed']}` Week 7 PDFs split identically (`{idx_stats['chunk_count']}` chunks, `split_length=55`, `split_overlap=12`).",
        f"- **BM25 Baseline:** `InMemoryBM25Retriever` (`bm25_index_ms={idx_stats['bm25_index_ms']} ms`).",
        f"- **Dense Retriever:** `InMemoryEmbeddingRetriever` + `OllamaDocumentEmbedder`/`OllamaTextEmbedder` (`{DEFAULT_EMBED_MODEL}`, `dense_index_ms={idx_stats['dense_index_ms']} ms`).",
        "- **Metrics:** Unique-document `Precision@1`, `Precision@3`, `Precision@5`, `Recall@5`, `MRR`, and retrieval latency (ms).",
        "",
        "## 2. Aggregate Metrics Comparison",
        "",
        "| Metric | BM25 (Sparse) | Dense (`nomic-embed-text`) | Delta (Dense - BM25) |",
        "| :--- | :--- | :--- | :--- |",
        f"| Mean Precision@1 | `{b['mean_precision_at_1']}` | `{d['mean_precision_at_1']}` | `{round(d['mean_precision_at_1'] - b['mean_precision_at_1'], 4)}` |",
        f"| Mean Precision@3 | `{b['mean_precision_at_3']}` | `{d['mean_precision_at_3']}` | `{round(d['mean_precision_at_3'] - b['mean_precision_at_3'], 4)}` |",
        f"| Mean Precision@5 | `{b['mean_precision_at_5']}` | `{d['mean_precision_at_5']}` | `{round(d['mean_precision_at_5'] - b['mean_precision_at_5'], 4)}` |",
        f"| Mean Recall@5 | `{b['mean_recall_at_5']}` | `{d['mean_recall_at_5']}` | `{round(d['mean_recall_at_5'] - b['mean_recall_at_5'], 4)}` |",
        f"| MRR | `{b['mrr']}` | `{d['mrr']}` | `{round(d['mrr'] - b['mrr'], 4)}` |",
        f"| Mean Query Latency (ms) | `{b['mean_latency_ms']}` | `{d['mean_latency_ms']}` | `{round(d['mean_latency_ms'] - b['mean_latency_ms'], 2)}` |",
        "",
        "![BM25 vs Dense Retrieval Comparison](w7d2_bm25_vs_dense_chart.png)",
        "",
        "## 3. Per-Question Rankings & Winner Analysis",
        "",
        "| QID | Category | Relevant PDF | BM25 Top-1 | Dense Top-1 | BM25 RR | Dense RR | Winner |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['question_id']} | `{r['category']}` | `{r['relevant_source']}` | `{r['bm25_top1']}` | `{r['dense_top1']}` | `{r['bm25_rr']}` | `{r['dense_rr']}` | **{r['winner']}** |"
        )

    bm25_wins = [r["question_id"] for r in rows if r["winner"] == "bm25"]
    dense_wins = [r["question_id"] for r in rows if r["winner"] == "dense"]
    ties = [r["question_id"] for r in rows if r["winner"] == "tie"]
    lines.extend(
        [
            "",
            "## 4. Analytical Interpretation (Where BM25 vs Dense Excels)",
            f"- **Outcome Tally:** Dense wins={dense_wins}, BM25 wins={bm25_wins}, Ties={ties}.",
            "- **Lexical Strength (BM25):** Queries containing exact symbols, alphanumeric error strings (`ERR-CHROMA-409`, `VEC-DIM-768`), or API class names match verbatim bag-of-words tokens at sub-millisecond latency without an embedding RPC.",
            "- **Semantic Strength (Dense):** Paraphrased questions that avoid document keywords rely on continuous `nomic-embed-text` semantic neighborhoods to retrieve the right section cleanly.",
            "- **Engineering Recommendation:** Production RAG stacks benefit from combining both (`Reciprocal Rank Fusion`, `rrf_k=60`) rather than relying exclusively on sparse or dense scoring.",
            "",
            "## 5. Supplemental Lexical vs Semantic Contrast Probes",
            "",
            "| Probe ID | Query | Expected PDF | BM25 Top-1 (RR) | Dense Top-1 (RR) | Observation |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for p in eval_data.get("contrast_probes", []):
        lines.append(
            f"| `{p['probe_id']}` | {p['question']} | `{p['relevant_source']}` | `{p['bm25_top1']}` ({p['bm25_rr']}) | `{p['dense_top1']}` ({p['dense_rr']}) | {p['note']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    client = OllamaAPIClient()
    client.ensure_model(DEFAULT_EMBED_MODEL)

    pdfs = ensure_shared_pdf_corpus()
    bench = HybridComparisonBenchmark()
    idx_stats = bench.index_both(pdfs)
    eval_data = bench.evaluate()

    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps({"indexing": idx_stats, "evaluation": eval_data}, indent=2), encoding="utf-8")
    write_per_query_csv(eval_data["per_query"], CSV_PATH)
    save_comparison_chart(eval_data, CHART_PATH)

    report_md = format_comparison_report(idx_stats, eval_data)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_md, encoding="utf-8")

    b = eval_data["bm25_summary"]
    d = eval_data["dense_summary"]
    ev_lines = [
        "=== W7D2 LIVE BM25 vs DENSE RETRIEVAL COMPARISON ===",
        f"Indexed Chunks: {idx_stats['chunk_count']} | BM25 Index: {idx_stats['bm25_index_ms']} ms | Dense Index (nomic-embed-text): {idx_stats['dense_index_ms']} ms",
        f"BM25  -> P@1={b['mean_precision_at_1']} | P@3={b['mean_precision_at_3']} | P@5={b['mean_precision_at_5']} | R@5={b['mean_recall_at_5']} | MRR={b['mrr']} | Latency={b['mean_latency_ms']} ms",
        f"Dense -> P@1={d['mean_precision_at_1']} | P@3={d['mean_precision_at_3']} | P@5={d['mean_precision_at_5']} | R@5={d['mean_recall_at_5']} | MRR={d['mrr']} | Latency={d['mean_latency_ms']} ms",
        "",
    ]
    for r in eval_data["per_query"]:
        ev_lines.append(
            f"[{r['question_id']}] rel={r['relevant_source']} | bm25_top1={r['bm25_top1']} (RR={r['bm25_rr']}, {r['bm25_latency_ms']} ms) | dense_top1={r['dense_top1']} (RR={r['dense_rr']}, {r['dense_latency_ms']} ms) -> winner={r['winner']}"
        )
    ev_lines.append("")
    ev_lines.append("=== SUPPLEMENTAL CONTRAST PROBES ===")
    for p in eval_data.get("contrast_probes", []):
        ev_lines.append(
            f"[{p['probe_id']}] rel={p['relevant_source']} | bm25={p['bm25_top1']} (RR={p['bm25_rr']}) | dense={p['dense_top1']} (RR={p['dense_rr']})"
        )
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text("\n".join(ev_lines) + "\n", encoding="utf-8")
    print("\n".join(ev_lines))


if __name__ == "__main__":
    main()
