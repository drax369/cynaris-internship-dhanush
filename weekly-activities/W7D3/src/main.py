"""Executable CLI runner for W7D3 LlamaIndex + ChromaDB indexing and 10-query benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from W7_shared.ollama_client import DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL, OllamaAPIClient
from W7D3.src.llamaindex_pipeline import LlamaIndexBenchmarkRunner


DAY_DIR = Path(__file__).resolve().parents[1]
JSON_PATH = DAY_DIR / "data" / "processed" / "w7d3_llamaindex_results.json"
REPORT_PATH = DAY_DIR / "reports" / "w7d3_llamaindex_report.md"
EVIDENCE_PATH = DAY_DIR / "evidence" / "01_llamaindex_inmemory_vs_chroma.txt"


def format_w7d3_report(payload: dict) -> str:
    corp = payload["corpus"]
    lat = payload["latency_summary"]
    cit = payload["citation_summary"]
    lines = [
        "# W7D3 - LlamaIndex Document Indexing and ChromaVectorStore Report",
        "",
        "## 1. Corpus & Persistence Configuration",
        f"- **Source Text Files:** `{corp['text_files']}` files loaded via `SimpleDirectoryReader`",
        f"- **Chroma Collection:** `{corp['chroma_collection']}` (`persisted_vectors={corp['persisted_vectors']}`, `reloaded_vectors={corp['reloaded_vectors']}`)",
        f"- **Models:** Embeddings=`{DEFAULT_EMBED_MODEL}`, Generator=`{DEFAULT_CHAT_MODEL}`",
        "",
        "## 2. Separated Latency Summary (Indexing vs Reload vs Online Query/Generation)",
        "",
        "| Stage | In-Memory `VectorStoreIndex` | Persistent `ChromaVectorStore` | Note |",
        "| :--- | :--- | :--- | :--- |",
        f"| Indexing Latency (embed + build) | `{lat['in_memory_indexing_ms']} ms` | `{lat['chroma_indexing_ms']} ms` | Executed once at ingestion time |",
        f"| Disk Reload Latency (`from_vector_store`) | `N/A` | `{lat['chroma_disk_reload_ms']} ms` | Reconnects without re-embedding |",
        f"| Mean Query + LLM Generation Latency | `{lat['in_memory_mean_query_ms']} ms` | `{lat['chroma_mean_query_ms']} ms` | 10-query average (`similarity_top_k=3`) |",
        f"| Expected Source Citation Hit Rate | `{cit['in_memory_source_hit_rate'] * 100:.1f}%` | `{cit['chroma_source_hit_rate'] * 100:.1f}%` | Checked against `response.source_nodes` |",
        "",
        "## 3. Identical 10-Query Comparison (In-Memory vs Reloaded ChromaDB)",
        "",
        "| QID | Type | Expected Source(s) | In-Memory Cited | Chroma Cited | Mem ms | Chroma ms |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for mem_r, chr_r in zip(payload["in_memory_results"], payload["chroma_results"]):
        lines.append(
            f"| {mem_r['query_id']} | `{mem_r['type']}` | `{', '.join(mem_r['expected_sources'])}` | `{mem_r['cited_files']}` | `{chr_r['cited_files']}` | `{mem_r['query_generation_latency_ms']}` | `{chr_r['query_generation_latency_ms']}` |"
        )
    lines.extend(["", "## 4. Sample Grounded Answers (Reloaded ChromaVectorStore)", ""])
    for chr_r in payload["chroma_results"]:
        lines.append(f"### {chr_r['query_id']}: {chr_r['query']}")
        lines.append(f"- **Cited Nodes:** `{chr_r['cited_files']}` | **Latency:** `{chr_r['query_generation_latency_ms']} ms`")
        lines.append(f"- **Answer:** {chr_r['answer']}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    client = OllamaAPIClient()
    client.ensure_model(DEFAULT_EMBED_MODEL)
    client.ensure_model(DEFAULT_CHAT_MODEL)

    runner = LlamaIndexBenchmarkRunner()
    payload = runner.run_all()

    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(format_w7d3_report(payload), encoding="utf-8")

    lat = payload["latency_summary"]
    corp = payload["corpus"]
    cit = payload["citation_summary"]
    ev_lines = [
        "=== W7D3 LIVE LLAMAINDEX IN-MEMORY vs PERSISTENT CHROMA EXECUTION ===",
        f"Files: {corp['text_files']} | Persisted Vectors: {corp['persisted_vectors']} | Reloaded Vectors: {corp['reloaded_vectors']}",
        f"Indexing Latency -> In-Memory: {lat['in_memory_indexing_ms']} ms | ChromaDB: {lat['chroma_indexing_ms']} ms | Disk Reload: {lat['chroma_disk_reload_ms']} ms",
        f"Mean Query+Gen   -> In-Memory: {lat['in_memory_mean_query_ms']} ms (hit={cit['in_memory_source_hit_rate']}) | ChromaDB: {lat['chroma_mean_query_ms']} ms (hit={cit['chroma_source_hit_rate']})",
        "",
    ]
    for mem_r, chr_r in zip(payload["in_memory_results"], payload["chroma_results"]):
        ev_lines.append(
            f"[{mem_r['query_id']}] mem_hit={mem_r['source_hit']} ({mem_r['query_generation_latency_ms']} ms, cited={mem_r['cited_files']}) | chroma_hit={chr_r['source_hit']} ({chr_r['query_generation_latency_ms']} ms, cited={chr_r['cited_files']})"
        )
        ev_lines.append(f"  Chroma Answer: {chr_r['answer']}")
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text("\n".join(ev_lines) + "\n", encoding="utf-8")
    print("\n".join(ev_lines))


if __name__ == "__main__":
    main()
