"""Executable CLI runner for W7D1 Haystack Pipeline Architecture."""

from __future__ import annotations

import json
from pathlib import Path

from W7_shared.ollama_client import DEFAULT_CHAT_MODEL, OllamaAPIClient
from W7D1.src.haystack_pipeline import prepare_and_index_w7d1, run_benchmark_evaluation


DAY_DIR = Path(__file__).resolve().parents[1]
PROCESSED_PATH = DAY_DIR / "data" / "processed" / "w7d1_bm25_results.json"
REPORT_PATH = DAY_DIR / "reports" / "w7d1_pipeline_report.md"
EVIDENCE_PATH = DAY_DIR / "evidence" / "01_haystack_indexing_and_10qa.txt"


def format_report(payload: dict) -> str:
    """Format detailed markdown evaluation & manual inspection report for W7D1."""
    idx_stats = payload["indexing"]
    summary = payload["evaluation"]["summary"]
    records = payload["evaluation"]["records"]
    lines = [
        "# W7D1 - Haystack Pipeline Architecture Report",
        "",
        "## 1. Conceptual-to-Modern Haystack API Mapping (`haystack-ai==3.6.0`, `ollama-haystack==7.2.5`)",
        "",
        "| Conceptual Role | Modern Haystack Component | Technical Note |",
        "| :--- | :--- | :--- |",
    ]
    for role, detail in payload["evaluation"]["api_mapping"].items():
        lines.append(f"| `{role}` | `{detail['modern_haystack_component']}` | {detail['rationale']} |")

    lines.extend(
        [
            "",
            "## 2. Corpus Indexing Summary",
            f"- **PDFs Indexed:** {idx_stats['files_indexed']} (`5` deterministic Week 7 guides)",
            f"- **Stored Chunks:** {idx_stats['stored_chunks']} (`DocumentSplitter` `split_by='word'`, `split_length=55`, `split_overlap=12`)",
            f"- **Indexing Latency:** `{idx_stats['indexing_latency_ms']} ms`",
            f"- **Model Used:** `{DEFAULT_CHAT_MODEL}`",
            "",
            "## 3. 10-Question BM25 Retrieval & Reader Results",
            f"- **Top-1 Source Hit Rate:** `{payload['evaluation']['top1_accuracy'] * 100:.1f}%`",
            f"- **Mean Precision@1:** `{summary['mean_precision_at_1']}`",
            f"- **Mean Precision@3:** `{summary['mean_precision_at_3']}`",
            f"- **Mean Recall@5:** `{summary['mean_recall_at_5']}`",
            f"- **MRR:** `{summary['mrr']}`",
            f"- **Mean BM25 Retrieval Latency:** `{summary['mean_latency_ms']} ms`",
            "",
            "| QID | Category | Relevant PDF | Top-1 Retrieved | Hit? | Keyword Hit Rate | RAG Latency (ms) |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for row in records:
        top1 = row["top_5_sources"][0] if row["top_5_sources"] else "none"
        hit = "YES" if row["top1_relevant_hit"] else "NO"
        lines.append(
            f"| {row['question_id']} | `{row['category']}` | `{row['relevant_filenames'][0]}` | `{top1}` | {hit} | {row['keyword_hit_rate']} | {row['rag_total_latency_ms']} |"
        )

    lines.extend(["", "## 4. Manual Chunk & Citation Audit Across Queries", ""])
    for row in records:
        lines.append(f"### {row['question_id']}: {row['question']}")
        lines.append(f"- **Expected Source:** `{row['relevant_filenames'][0]}` | **Rank-1 Retrieved:** `{row['top_5_sources'][0]}` | **RR:** `{row['reciprocal_rank']}`")
        lines.append(f"- **Generated Answer:** {row['answer']}")
        lines.append(f"- **Matched Expected Keywords:** `{row['matched_keywords']}`")
        for chunk in row["top_3_chunks"]:
            lines.append(
                f"  - Rank #{chunk['rank']} (`{chunk['source_name']}`, score=`{chunk['score']}`): {chunk['snippet']}"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    client = OllamaAPIClient()
    client.ensure_model(DEFAULT_CHAT_MODEL)

    system, idx_stats = prepare_and_index_w7d1()
    evaluation = run_benchmark_evaluation(system)
    payload = {"indexing": idx_stats, "evaluation": evaluation}

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_md = format_report(payload)
    REPORT_PATH.write_text(report_md, encoding="utf-8")

    evidence_lines = [
        "=== W7D1 LIVE HAYSTACK PIPELINE EXECUTION ===",
        f"Indexed PDFs: {idx_stats['files_indexed']} | Stored Chunks: {idx_stats['stored_chunks']} | Indexing Latency: {idx_stats['indexing_latency_ms']} ms",
        f"Top-1 Hit Rate: {evaluation['top1_accuracy']} | MRR: {evaluation['summary']['mrr']} | Mean BM25 Latency: {evaluation['summary']['mean_latency_ms']} ms",
        "",
    ]
    for row in evaluation["records"]:
        top1 = row["top_5_sources"][0] if row["top_5_sources"] else "none"
        evidence_lines.append(
            f"[{row['question_id']}] top1={top1} (expected={row['relevant_filenames'][0]}) | RR={row['reciprocal_rank']} | RAG={row['rag_total_latency_ms']} ms | kw_hits={row['matched_keywords']}"
        )
        evidence_lines.append(f"  Answer: {row['answer']}")
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text("\n".join(evidence_lines) + "\n", encoding="utf-8")

    print("\n".join(evidence_lines))


if __name__ == "__main__":
    main()
