# W8D1 - CIA Full Stack Mentor Mode Review Requests

Status: **Pending** (Genuine mentor portal submission and responses have not yet been executed; prompts below are prepared from actual verified W8D1 code and test/container telemetry.)

---

## Interaction 1 Prompt - Production RAG API, Docker Security, CI/CD & Monitoring Audit

```text
Please perform a strict Full Stack Mentor Mode technical review of my Cynaris Week 8 Day 1 (W8D1) implementation:

Scope & files:
- weekly-activities/W8D1/src/api.py (FastAPI create_app factory, /health, /metrics, /ingest, /query, telemetry middleware)
- weekly-activities/W8D1/src/rag_engine.py (ContainerRAGEngine, sliding-window chunking, SHA-256 deduplication, Ollama /api/embed + /api/chat, offline deterministic hash fallback)
- weekly-activities/W8D1/src/monitoring.py (MonitoringRegistry, linear-interpolated p50/p95 latencies, 4 SLO alert thresholds, retraining/re-indexing triggers)
- weekly-activities/W8D1/Dockerfile & weekly-activities/W8D1/requirements-docker.txt (python:3.11-slim, non-root appuser, HEALTHCHECK)
- .github/workflows/w8d1-ml-api.yml (Ruff lint -> Pytest -> local container /health probe -> GHCR push using GITHUB_TOKEN with contents: read and packages: write)
- weekly-activities/W8D1/tests/test_w8d1.py (2 offline unit/API tests covering /health, /ingest deduplication, 422 validation, abstention, and all 4 SLO alerts)

Observed verification telemetry before review:
- Ruff check (`weekly-activities/W8D1/pyproject.toml`): All checks passed!
- Pytest (`tests/test_w8d1.py`): 2 passed in 2.14s.
- Local Docker (`cynaris-w8d1-rag:latest`): 12/12 build stages succeeded, container Up (healthy) on port 8000, GET /health returned HTTP 200 with ollama_reachable=true (`http://host.docker.internal:11434`), POST /ingest added 2 chunks (`nomic-embed-text`), grounded POST /query scored 0.6694 (`llama3.2:3b`), and unsupported revenue query abstained cleanly (`Insufficient evidence in retrieved context.`).
- Note observed nuance in `01_api_and_monitoring_execution.txt`: with top_k=2 locally, Q2 (GHCR auth) was conservatively abstained by `llama3.2:3b` despite retrieval score 0.6379, whereas Q1 and Q3 answered accurately.

Please evaluate:
1. API design, validation, thread safety (`Lock` usage in MonitoringRegistry and ContainerRAGEngine), and error-handling middleware (`# noqa: BLE001`).
2. Whether blending cosine + token overlap inside `ContainerRAGEngine.query()` or changing vector dimensions during Ollama-to-fallback transitions introduces edge cases.
3. Dockerfile security and image-slimming practices.
4. GitHub Actions CI/CD workflow correctness (`packages: write`, `GITHUB_TOKEN`, non-PR push guard, and `--config weekly-activities/W8D1/pyproject.toml`).
5. Suitability of monitoring alert thresholds and retraining triggers (`min_eval_samples_for_rate_alerts=5`), plus concrete prioritized fixes before Day 2.
```

### Actual Interaction 1 Response
*(Pending - paste genuine CIA mentor feedback here after portal submission.)*

---

## Interaction 2 Prompt - Follow-Up Verification & Readiness Check

```text
Follow-up review for Cynaris W8D1 after addressing Interaction 1 mentor feedback:

Files updated / verified:
- weekly-activities/W8D1/src/api.py
- weekly-activities/W8D1/src/rag_engine.py
- weekly-activities/W8D1/src/monitoring.py
- weekly-activities/W8D1/Dockerfile & .github/workflows/w8d1-ml-api.yml
- weekly-activities/W8D1/tests/test_w8d1.py
- weekly-activities/W8D1/README.md, SELF_REVIEW.md, and reports/w8d1_production_rag_report.md

Updated verification outputs:
- Re-ran Ruff static check, pytest (`tests/test_w8d1.py`), live FastAPI + Ollama smoke script (`W8D1.src.main`), and Docker container `/health` + `/metrics` checks (`evidence/03_docker_build_and_run.txt`).

Please confirm:
1. Whether each Interaction 1 defect or edge case has been completely resolved cleanly without over-engineering.
2. Whether documentation (`README.md`, `SELF_REVIEW.md`, `reports/w8d1_production_rag_report.md`) accurately reflects real measured results and remaining manual steps (VS Code screenshot `04_w8d1_docker_verification.png` and GHCR remote workflow execution upon push).
3. Final mentor readiness assessment for W8D1.
```

### Actual Interaction 2 Response
*(Pending - paste genuine CIA mentor follow-up response here after portal submission.)*
