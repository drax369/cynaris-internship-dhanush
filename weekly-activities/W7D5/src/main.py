"""Executable CLI runner for W7D5 Multi-Document RAG Capstone + MLflow/Ragas evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from W7_shared.ollama_client import DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL, OllamaAPIClient
from W7D5.src.capstone_engine import CapstoneRAGService
from W7D5.src.mlops_eval import (
    compute_groundedness_diagnostics,
    evaluate_with_ragas_ollama,
    log_capstone_run_to_mlflow,
)


DAY_DIR = Path(__file__).resolve().parents[1]
JSON_PATH = DAY_DIR / "data" / "processed" / "w7d5_capstone_results.json"
REPORT_PATH = DAY_DIR / "reports" / "w7d5_capstone_report.md"
EVIDENCE_PATH = DAY_DIR / "evidence" / "01_capstone_live_qa_and_mlops.txt"
MLRUNS_DIR = DAY_DIR / "data" / "mlruns"


def format_w7d5_report(payload: dict) -> str:
    ing = payload["first_ingestion"]
    dup = payload["duplicate_ingestion"]
    diag = payload["diagnostics"]
    ragas_out = payload["ragas_evaluation"]
    li_summary = payload["llamaindex_interop"]
    lines = [
        "# W7D5 - Multi-Document RAG Capstone Architecture & Evaluation Report",
        "",
        "## 1. Integrated Architecture & Technology Decisions",
        "- **Document Ingestion & Deduplication:** `pypdf` + `RecursiveCharacterTextSplitter` (`chunk_size=450`, `chunk_overlap=75`) + SHA-256 `chunk_hash` deduplication.",
        "- **Dual Retrieval + RRF:** Haystack `InMemoryBM25Retriever` synced from persistent ChromaDB (`hnsw:space='cosine'`, `nomic-embed-text`), fused via Reciprocal Rank Fusion (`rrf_k=60`).",
        "- **Cross-Framework Interop:** Verified `LlamaIndex ChromaVectorStore` connection to the exact same ChromaDB collection (`w7d5_capstone_docs`).",
        "- **Orchestration Choice (`langgraph==1.3.6` vs excluded `crewai==1.15.54`):** Uses installed `langgraph.StateGraph` for conditional evidence routing (`retrieve -> evidence_gate -> generate|abstain`). `crewai==1.15.54` was excluded per the dependency compatibility audit due to an unresolvable `openai` conflict with `haystack-ai==3.6.0` (`openai<3,>=2.30.0` vs `openai>=3.26.0`).",
        "",
        "## 2. Ingestion, Deduplication & Persistence Verification",
        f"- **First Ingestion:** `{ing['files_submitted']}` PDFs -> `{ing['added_chunks']}` added chunks (`{ing['skipped_duplicates']}` skipped) in `{ing['ingestion_ms']} ms`.",
        f"- **Duplicate Resubmission Guard:** `{dup['added_chunks']}` added chunks, `{dup['skipped_duplicates']}` duplicates skipped (`total_stored_chunks={dup['total_stored_chunks']}`).",
        f"- **LlamaIndex Chroma Interop:** `{li_summary}`.",
        "",
        "## 3. Four-Turn Conversational RAG & Abstention Traces (`llama3.2:3b`)",
        "",
        "| Turn | Question | Effective Query | Abstained? | Ret (ms) | Gen (ms) | Citations |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for idx, row in enumerate(payload["turns"], start=1):
        cites = ", ".join(f"{c['source']}#p{c['page_number']}" for c in row["citations"])
        lines.append(
            f"| {idx} | {row['question']} | {row['effective_query']} | `{row['abstained']}` | `{row['retrieval_ms']}` | `{row['generation_ms']}` | `{cites}` |"
        )
    lines.append("")
    for idx, row in enumerate(payload["turns"], start=1):
        lines.append(f"### Turn {idx}: {row['question']}")
        lines.append(f"- **Abstained:** `{row['abstained']}` (`{row['abstain_reason']}`)")
        lines.append(f"- **Answer:** {row['answer']}")
        lines.append("")

    lines.extend(
        [
            "## 4. MLOps Tracking (`MLflow`) & `Ragas` Evaluation",
            f"- **Groundedness Diagnostics:** `{diag}`",
            f"- **Ragas (`ragas==0.4.4` on local Ollama):** `{ragas_out}`",
            f"- **MLflow Run ID:** `{payload['mlflow_run_id']}` (local store under `W7D5/data/mlruns`, excluded from Git publication).",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    client = OllamaAPIClient()
    client.ensure_model(DEFAULT_CHAT_MODEL)
    client.ensure_model(DEFAULT_EMBED_MODEL)

    service = CapstoneRAGService()
    try:
        service.clear_index()
        first_ing = service.ingest_shared_w7_pdfs()
        dup_ing = service.ingest_shared_w7_pdfs()
        li_summary = service.llamaindex_chroma_summary()

        turn_questions = [
            "What chunk_size, chunk_overlap, and ef_construction parameters are defined in Document 01?",
            "Which metadata keys does that guide require alongside those parameters?",
            "Compare sequential VRAM safety in Guide 03 with LlamaIndex disk reload persistence in Guide 04.",
            "What was the Q3 server electricity bill in Tokyo?",
        ]
        turns = [service.ask(q, retrieval_mode="hybrid", top_k=3) for q in turn_questions]
        diagnostics = compute_groundedness_diagnostics(turns)
        ragas_out = evaluate_with_ragas_ollama(turns[:2], chat_model=DEFAULT_CHAT_MODEL, embed_model=DEFAULT_EMBED_MODEL)

        mlflow_metrics = dict(diagnostics)
        for k, v in (ragas_out.get("scores") or {}).items():
            if isinstance(v, (int, float)):
                mlflow_metrics[f"ragas_{k}"] = float(v)

        payload = {
            "first_ingestion": first_ing,
            "duplicate_ingestion": dup_ing,
            "llamaindex_interop": li_summary,
            "turns": turns,
            "diagnostics": diagnostics,
            "ragas_evaluation": ragas_out,
            "mlflow_run_id": "",
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(format_w7d5_report(payload), encoding="utf-8")

        run_id = log_capstone_run_to_mlflow(
            run_name="w7d5_hybrid_rag_live",
            params={
                "chat_model": DEFAULT_CHAT_MODEL,
                "embed_model": DEFAULT_EMBED_MODEL,
                "retrieval_mode": "hybrid_bm25_chroma_rrf",
                "top_k": 3,
                "chunk_size": 450,
                "chunk_overlap": 75,
                "orchestrator": "langgraph_1.3.6",
            },
            metrics=mlflow_metrics,
            tracking_dir=MLRUNS_DIR,
            artifact_paths=[REPORT_PATH],
        )
        payload["mlflow_run_id"] = run_id

        JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        REPORT_PATH.write_text(format_w7d5_report(payload), encoding="utf-8")

        ev_lines = [
            "=== W7D5 LIVE MULTI-DOCUMENT RAG CAPSTONE EXECUTION ===",
            f"Ingestion #1: added={first_ing['added_chunks']}, skipped={first_ing['skipped_duplicates']}, total={first_ing['total_stored_chunks']}, time={first_ing['ingestion_ms']} ms",
            f"Ingestion #2 (Dup Guard): added={dup_ing['added_chunks']}, skipped={dup_ing['skipped_duplicates']}",
            f"LlamaIndex Chroma Interop: {li_summary}",
            f"Diagnostics: {diagnostics}",
            f"Ragas Evaluation: {ragas_out}",
            f"MLflow Run ID: {run_id}",
            "",
        ]
        for idx, row in enumerate(turns, start=1):
            ev_lines.append(
                f"[Turn {idx}] abstained={row['abstained']} | ret={row['retrieval_ms']}ms | gen={row['generation_ms']}ms | Q={row['question']}"
            )
            ev_lines.append(f"  Effective Query: {row['effective_query']}")
            ev_lines.append(f"  Answer: {row['answer']}")
        EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
        EVIDENCE_PATH.write_text("\n".join(ev_lines) + "\n", encoding="utf-8")
        print("\n".join(ev_lines))
    finally:
        service.close()


if __name__ == "__main__":
    main()
