# W8D1 - Production RAG API, Containerisation, CI/CD & Monitoring Report

## 1. Architecture Summary
The W8D1 microservice ([`src/api.py`](../src/api.py), [`src/rag_engine.py`](../src/rag_engine.py), [`src/monitoring.py`](../src/monitoring.py)) provides a standalone, stateless-compatible FastAPI RAG service engineered for containerised deployment and CI/CD automation:
- **Endpoints:**
  - `GET /health`: Reports API liveness/status, indexed chunk count, configured Ollama base URL, live Ollama reachability, and active SLO alerts.
  - `GET /metrics`: Exposes rolling HTTP latency percentiles (`p50`, `p95`, `mean`), request/error counts (`4xx`, `5xx`), RAG abstention rate, mean top retrieval similarity, active alert events, and automated retraining/re-indexing triggers.
  - `POST /ingest`: Chunks documents (`chunk_size=450`, `chunk_overlap=75` defaults, `422` validation when `chunk_size <= chunk_overlap`), deduplicates via SHA-256 `(source, content)` hashes, and embeds with `nomic-embed-text` (or deterministic hash-cosine fallback when Ollama is disabled/unreachable).
  - `POST /query`: Retrieves top-k passages and runs grounded synthesis using local Ollama (`llama3.2:3b`), returning strict citations or abstaining (`Insufficient evidence in retrieved context.`) below similarity floor `0.25`.

---

## 2. Monitoring Metrics, Alert Thresholds & Retraining Triggers

| Metric | SLO / Drift Threshold | Alert Code & Severity | Retraining / Re-Indexing Trigger & Operational Action |
| :--- | :--- | :--- | :--- |
| **HTTP `p95` Latency** | `<= 2500.0 ms` | `RAG_LATENCY_SLO_BREACH` (`WARNING`) | Check cold Ollama VRAM swaps vs GPU offload; tune `num_predict`, `top_k`, or keep-alive window. |
| **HTTP `5xx` Error Rate** | `<= 5.0%` (min 5 reqs) | `API_HIGH_5XX_RATE` (`CRITICAL`) | Inspect unhandled exceptions, Ollama daemon reachability, and memory headroom. |
| **RAG Abstention Rate** | `<= 35.0%` (min 5 queries) | `RAG_ABSTENTION_SPIKE` (`WARNING`) | **Triggers `reindex_recommended=True`**: indicates corpus coverage gap; ingest new domain docs & audit splitter settings. |
| **Mean Top Similarity** | `>= 0.35` (min 5 queries) | `RETRIEVAL_SIMILARITY_DRIFT` (`WARNING`) | **Triggers `reindex_recommended=True`**: indicates query distribution shift or stale embeddings; schedule embedding/chunking refresh. |

---

## 3. Containerisation & CI/CD Security Controls
- **Docker Image ([`Dockerfile`](../Dockerfile)):**
  - Base `python:3.11-slim`, minimal runtime dependencies ([`requirements-docker.txt`](../requirements-docker.txt)), non-root runtime user `appuser`, configurable `OLLAMA_BASE_URL` / `W8D1_ENABLE_OLLAMA` env vars, and native Python `HEALTHCHECK` probing `/health`.
- **GitHub Actions ([`.github/workflows/w8d1-ml-api.yml`](../../../.github/workflows/w8d1-ml-api.yml)):**
  - Pipeline stages: `lint-and-test` (`ruff check` -> `pytest`) -> `build-and-push` (`docker/build-push-action` local load + live container `/health` probe -> `docker/login-action` to `ghcr.io` -> `build-and-push`).
  - **Secrets & Least Privilege:** Scoped exclusively to `contents: read` and `packages: write`, authenticating via ephemeral `${{ secrets.GITHUB_TOKEN }}` with zero hardcoded credentials.

---

## 4. Verified Local API & Monitoring Execution (`evidence/01_api_and_monitoring_execution.txt`)
Executed live against local Ollama (`nomic-embed-text` + `llama3.2:3b`):
- **`GET /health`:** `status='healthy'`, `indexed_chunks=2`, `ollama_reachable=True`.
- **`POST /ingest`:** Added `1` new chunk from `w8d1_retraining_playbook.txt` (`skipped=0`, `backend=ollama:nomic-embed-text`).
- **Four Queries Executed (`top_k=2`, warm Ollama):**
  - `Q1` (`p95`/`similarity` thresholds): Grounded hit (`score=0.7969`, `1013.23 ms`).
  - `Q2` (`GITHUB_TOKEN` auth): Grounded abstention (`abstained=True`, `score=0.6379`, `314.42 ms`, `top_k=2` omitted target text or model abstained safely).
  - `Q3` (`retraining triggers`): Grounded hit listing all 3 triggers (`score=0.6874`, `956.75 ms`).
  - `Q4` (out-of-domain Osaka coffee invoice): Grounded abstention (`abstained=True`, `score=0.4158`, `267.01 ms`).
- **`GET /metrics`:** `requests_total=6`, `p50_latency_ms=291.76`, `p95_latency_ms=1000.69`, `abstention_rate=0.5`, `alerts=0` (rate-based alerts require `min_eval_samples_for_rate_alerts=5`, verified independently in unit test `test_w8d1_monitoring_alert_thresholds_and_retraining_triggers`).

---

## 5. Docker Local Verification Status (`evidence/03_docker_build_and_run.txt`)
Local container build and runtime verification passed under Docker `29.4.3`:
- **Image Build:** `docker build -f weekly-activities/W8D1/Dockerfile -t cynaris-w8d1-rag:latest weekly-activities/W8D1` (`12/12` build stages finished cleanly on `python:3.11-slim`).
- **Container Health & Ollama Connectivity:** Container `cynaris-w8d1-rag` running `Up (healthy)` mapped to `8000:8000`; `GET /health` returned HTTP `200` (`status='healthy'`, `ollama_reachable=True`, `ollama_url='http://host.docker.internal:11434'`).
- **End-to-End Container API Verification (`03_docker_build_and_run.txt` + live probe):**
  - `POST /ingest` (`1` document -> `2` added chunks via `ollama:nomic-embed-text`, `total_chunks=4`, `1687.85 ms`).
  - Grounded `POST /query` answered monitoring metrics and p95 SLO threshold (`abstained=False`, `top_similarity=0.6694`, `citations=3`, `4521.77 ms`).
  - Unsupported revenue `POST /query` returned `Insufficient evidence in retrieved context.` (`abstained=True`, `top_similarity=0.4966`).
  - Live `/metrics` audit probe after `24` minutes container uptime: `requests_total=55`, `errors_4xx=0`, `errors_5xx=0`, `p50_latency_ms=52.88`, `p95_latency_ms=279.67`, `alerts=[]`.
- **Registry Push Status:** Local Docker verification does **not** push to `ghcr.io`; GitHub Actions GHCR publication executes remotely only when pushed to GitHub.

---

## 6. Final W8D1 Technical Audit Summary

### Completed & Verified
- Modular FastAPI ML/RAG service (`src/api.py`, `src/rag_engine.py`, `src/monitoring.py`, `src/main.py`).
- Static lint (`ruff==0.17.8` with `pyproject.toml`): `All checks passed!`.
- Automated unit & API suite (`tests/test_w8d1.py`): `2 passed` (`0` errors; 1 global `pytest-asyncio` fixture-scope deprecation warning).
- Non-root Dockerfile + `.dockerignore` + `requirements-docker.txt` + live healthy local container verification.
- GHCR CI/CD workflow (`.github/workflows/w8d1-ml-api.yml`) with least-privilege `GITHUB_TOKEN` permissions.

### Remaining Limitations, Nuances & Pending Manual Evidence
1. **Retrieval Ranking / Compact-Model Conservative Abstention:** In `evidence/01_api_and_monitoring_execution.txt` (`top_k=2`), `Q2` (GHCR auth) had `score=0.6379` yet `llama3.2:3b` conservatively returned abstention, showing sensitivity to `top_k=2` on small multi-doc stores.
2. **Minimum Rate-Alert Sample Gate:** Rate-based SLO alerts (`API_HIGH_5XX_RATE`, `RAG_ABSTENTION_SPIKE`, `RETRIEVAL_SIMILARITY_DRIFT`) intentionally require `min_eval_samples_for_rate_alerts=5` to prevent noisy cold-start false positives (observed `0` alerts after 2 container queries vs all `4` alerts verified in `test_w8d1.py`).
3. **VS Code Terminal Screenshot (`evidence/04_w8d1_docker_verification.png`) — Pending Manual Capture:** Desktop GUI / VS Code window automation is unavailable in this agent environment; no genuine screenshot existed locally, and none was fabricated.
4. **CIA Full Stack Mentor Mode Interactions (`x2`) — Pending Portal Execution:** Detailed submission prompts are preserved in [`evidence/W8D1_CIA_review_requests.md`](../evidence/W8D1_CIA_review_requests.md); actual portal responses remain pending.
5. **GHCR Cloud Push — Pending GitHub Publication:** No Git push has been performed.
