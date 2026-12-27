"""Automated unit and API tests for W8D1 Production RAG API, monitoring alerts, and deduplication."""

from __future__ import annotations

from fastapi.testclient import TestClient

from W8D1.src.api import create_app
from W8D1.src.monitoring import MonitoringRegistry, MonitoringThresholds
from W8D1.src.rag_engine import ABSTENTION_TEXT, ContainerRAGEngine


def test_w8d1_api_health_ingest_dedup_query_and_metrics_offline() -> None:
    engine = ContainerRAGEngine(enable_ollama=False, min_similarity=0.25)
    monitor = MonitoringRegistry()
    app = create_app(engine=engine, monitoring=monitor, seed_default_docs=True)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["status"] == "healthy"
    assert h_json["indexed_chunks"] >= 2
    assert h_json["ollama_enabled"] is False

    doc_payload = {
        "documents": [
            {
                "source": "w8d1_slo_test.txt",
                "content": "Retraining triggers activate when mean cosine similarity drifts below 0.35 or p95 exceeds 2500 ms.",
            }
        ],
        "chunk_size": 300,
        "chunk_overlap": 50,
    }
    ing1 = client.post("/ingest", json=doc_payload)
    assert ing1.status_code == 200
    assert ing1.json()["added_chunks"] == 1
    assert ing1.json()["skipped_duplicates"] == 0

    ing2 = client.post("/ingest", json=doc_payload)
    assert ing2.status_code == 200
    assert ing2.json()["added_chunks"] == 0
    assert ing2.json()["skipped_duplicates"] == 1

    bad_ing = client.post(
        "/ingest",
        json={"documents": [{"source": "bad.txt", "content": "abc"}], "chunk_size": 100, "chunk_overlap": 150},
    )
    assert bad_ing.status_code == 422

    q_hit = client.post("/query", json={"question": "What p95 latency threshold triggers alerts?", "top_k": 2})
    assert q_hit.status_code == 200
    hit_json = q_hit.json()
    assert hit_json["abstained"] is False
    assert "2500" in hit_json["answer"]
    assert len(hit_json["citations"]) >= 1

    q_miss = client.post("/query", json={"question": "What was the Q4 coffee invoice in Helsinki?", "top_k": 2})
    assert q_miss.status_code == 200
    assert q_miss.json()["abstained"] is True
    assert q_miss.json()["answer"] == ABSTENTION_TEXT

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    m_json = metrics.json()
    assert m_json["requests_total"] >= 5
    assert m_json["queries_total"] == 2
    assert m_json["abstentions_total"] == 1


def test_w8d1_monitoring_alert_thresholds_and_retraining_triggers() -> None:
    reg = MonitoringRegistry(
        thresholds=MonitoringThresholds(
            max_p95_latency_ms=100.0,
            max_5xx_error_rate=0.05,
            max_abstention_rate=0.35,
            min_mean_similarity=0.40,
            min_eval_samples_for_rate_alerts=5,
        )
    )
    for idx in range(5):
        reg.record_http_request(latency_ms=150.0 if idx == 4 else 25.0, status_code=500 if idx == 4 else 200)
        reg.record_rag_outcome(abstained=(idx < 3), top_score=0.20)

    snap = reg.snapshot()
    alert_codes = {a["code"] for a in snap["alerts"]}
    assert "API_HIGH_5XX_RATE" in alert_codes
    assert "RAG_LATENCY_SLO_BREACH" in alert_codes
    assert "RAG_ABSTENTION_SPIKE" in alert_codes
    assert "RETRIEVAL_SIMILARITY_DRIFT" in alert_codes
    assert snap["retraining_triggers"]["reindex_recommended"] is True
    assert len(snap["retraining_triggers"]["reasons"]) == 2
