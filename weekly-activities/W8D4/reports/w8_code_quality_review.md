# W8D4 — Week 8 Code Quality, Testing & Technical Review Report

## 1. Audit Scope & Immutability Policy

- **Inspected Days:** `W8D1` (FastAPI + Docker + GHCR + Monitoring), `W8D2` (LangChain + ChromaDB + Ragas 0.4.4 Evaluation), `W8D3` (Haystack 3.6 BM25 vs Dense + Railway API).
- **Preservation Policy:** `W8D1` and `W8D2` source code, datasets, models, evaluation JSONs, and evidence files were **audited strictly read-only** without modification. Justified quality improvements were applied cleanly inside **`W8D3`** and automated in **`W8D4`**.

---

## 2. Genuine Review Findings Across W8D1–W8D3

| Day | File / Area | Finding & Classification | Disposition / Action Taken |
|---|---|---|---|
| **W8D1** | `src/monitoring.py` | Process-local `deque(maxlen=500)` resets telemetry on container restart | Read-only preserved; appropriate for single-container deployment (Prometheus noted for horizontal replicas). |
| **W8D1** | `.github/workflows/w8d1-ml-api.yml` | Runner health probe disables Ollama (`W8D1_ENABLE_OLLAMA=false`) | Read-only preserved; runner validates fallback mode cleanly while local container evidence verifies Ollama. |
| **W8D2** | `src/optimizer.py` | Dev sweep weighted source `Doc Precision@k` (0.55) without minimum span floor, causing `k=2` abstentions (`Faithfulness -0.0583`) | Read-only preserved intentionally (prevents post-hoc test leakage; thoroughly documented in `W8D2` report). |
| **W8D2** | `src/ragas_evaluator.py` | Uses `ragas.metrics` wrappers (9 `DeprecationWarning` notices in Ragas `0.4.4`) | Read-only preserved cleanly without hiding warnings. |
| **W8D3** | `src/haystack_rag.py` | Reusing component instances across ad-hoc `Pipeline()` calls threw `PipelineError` during repeated queries | **Fixed:** Single-owner persistent pipelines initialized in `HaystackRetrievalService.__post_init__()`. |
| **W8D3** | `src/api.py` (`POST /index`) | Unconstrained `pdf_dir` permitted host directory traversal | **Fixed:** Enforced `Path.resolve().is_relative_to(allowed_root)` -> HTTP `400`, covered by pytest. |
| **W8D3** | `src/api.py` (`/health`, `/query`) | Dict returns lacked explicit Pydantic `response_model` OpenAPI schemas (unlike `W8D1`) | **Fixed during W8D4 pass:** Added `HealthResponse`, `QueryResponse`, and `RetrievedPassage` Pydantic schemas cleanly. |

---

## 3. Verification Matrix (`W8D1–W8D4`)

- **Ruff Lint (`W8D1`, `W8D2`, `W8D3`, `W8D4`):** All `4` days checked with each day's `pyproject.toml` -> **`All checks passed!` (`0` errors)**.
- **Full Week 8 Pytest Regression Run (`W8D1 + W8D2 + W8D3 + W8D4`):**
  - `W8D1`: `2 passed`
  - `W8D2`: `5 passed` (`9` upstream Ragas deprecation warnings preserved)
  - `W8D3`: `4 passed` (including `POST /index` traversal protection & updated schema checks)
  - `W8D4`: `5 passed` (imports, zero-leakage & NaN invariants, docs, secret scan, end-to-end audit)
- **Live Cloud/Desktop Items Not Executed in Offline QA:** Remote GitHub Actions GHCR push (`W8D1`) and remote Railway `up` (`W8D3`) remain pending external credentials.
