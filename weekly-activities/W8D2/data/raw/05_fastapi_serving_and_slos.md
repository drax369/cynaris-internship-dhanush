# FastAPI Serving Architecture and SLO Thresholds

## 1. HTTP Contract and Request Validation
The production RAG API exposes GET /health, GET /metrics, POST /ingest, and POST /query through FastAPI with Pydantic v2 validation. Ingest requests enforce chunk_size between 100 and 2000 characters, chunk_overlap between 0 and 500 characters with chunk_size strictly exceeding chunk_overlap, and document batches capped at 50 documents per request.

## 2. Operational SLOs and Linear-Interpolated Percentiles
Service-level telemetry tracks a bounded sliding window of the most recent 500 HTTP requests and retrieval outcomes. Alert thresholds trigger warnings when p95 latency exceeds 2500.0 ms, HTTP 5xx error rate exceeds 5 percent, abstention rate exceeds 35 percent (evaluated once at least 5 RAG queries exist), or mean top cosine similarity drops below 0.35.

## 3. Non-Root Container Hardening
Docker builds start from python:3.11-slim, copy dependencies from a dedicated requirements-docker.txt manifest, create an unprivileged appuser account, and configure a 30-second HTTP HEALTHCHECK probe on port 8000.
