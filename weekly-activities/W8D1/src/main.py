"""Executable live verification script for W8D1 Production RAG API & Monitoring telemetry."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from W8D1.src.api import create_app

DAY_DIR = Path(__file__).resolve().parents[1]
JSON_PATH = DAY_DIR / "data" / "processed" / "w8d1_monitoring_report.json"
EVIDENCE_PATH = DAY_DIR / "evidence" / "01_api_and_monitoring_execution.txt"


def main() -> None:
    app = create_app()
    client = TestClient(app)

    health_initial = client.get("/health").json()
    ingest_res = client.post(
        "/ingest",
        json={
            "documents": [
                {
                    "source": "w8d1_retraining_playbook.txt",
                    "content": (
                        "Retraining triggers fire automatically when 5xx error rates cross 5 percent, "
                        "p95 latency stays above 2500 ms across rolling windows, or mean similarity drifts below 0.35."
                    ),
                }
            ]
        },
    ).json()

    sample_queries = [
        "What p95 latency threshold and similarity drift threshold trigger re-indexing?",
        "How does the W8D1 CI/CD pipeline authenticate to GitHub Container Registry?",
        "What retraining triggers exist in the retraining playbook?",
        "What was the quarterly office coffee expenditure in Osaka?",
    ]
    query_outputs = [client.post("/query", json={"question": q, "top_k": 2}).json() for q in sample_queries]
    metrics_snap = client.get("/metrics").json()

    payload = {
        "health": health_initial,
        "ingest": ingest_res,
        "queries": query_outputs,
        "metrics": metrics_snap,
    }
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "=== W8D1 PRODUCTION RAG API & MONITORING EXECUTION ===",
        f"Health: status={health_initial['status']} | indexed_chunks={health_initial['indexed_chunks']} | ollama_reachable={health_initial['ollama_reachable']}",
        f"Ingest: added_chunks={ingest_res['added_chunks']} | skipped={ingest_res['skipped_duplicates']} | backend={ingest_res['embedding_backend']}",
        f"Metrics: requests={metrics_snap['requests_total']} | p50={metrics_snap['p50_latency_ms']}ms | p95={metrics_snap['p95_latency_ms']}ms | abstention_rate={metrics_snap['abstention_rate']} | alerts={len(metrics_snap['alerts'])}",
        "",
    ]
    for idx, q_out in enumerate(query_outputs, start=1):
        lines.append(
            f"[Q{idx}] abstained={q_out['abstained']} | score={q_out['top_similarity']} | backend={q_out['backend']} | {q_out['latency_ms']}ms"
        )
        lines.append(f"  Q: {q_out['question']}")
        lines.append(f"  A: {q_out['answer']}")
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
