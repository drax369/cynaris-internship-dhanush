# W8D3 — Haystack: BM25 vs Dense Retrieval & FastAPI Deployment Readiness

## 1. Objective & Architecture

Implement and evaluate a **Haystack `3.6.0`** document retrieval and Reader QA pipeline following the progression:

`PyPDFToDocument (FileConverter) -> DocumentSplitter -> InMemoryDocumentStore -> InMemoryBM25Retriever / (OllamaTextEmbedder -> InMemoryEmbeddingRetriever) -> ChatPromptBuilder + OllamaChatGenerator (Reader)`

Compare lexical BM25 retrieval against dense semantic retrieval (`nomic-embed-text`) on identical indexed chunks and a fixed `10`-question benchmark, and expose the pipeline via FastAPI with Railway deployment readiness.

---

## 2. Project Structure

- [`src/config.py`](src/config.py): Centralized `W8D3Settings`, logging, and sandbox-safe `configure_haystack_env()` helper (`HAYSTACK_TELEMETRY_ENABLED=False`).
- [`src/corpus.py`](src/corpus.py): Generates `5` reproducible PDF manuals in [`data/pdfs/`](data/pdfs) and archives the `10`-question benchmark (`data/processed/w8d3_10_questions.json`).
- [`src/haystack_rag.py`](src/haystack_rag.py): `HaystackRetrievalService` owning persistent single-owner Haystack `Pipeline` instances (preventing Haystack `PipelineError` on repeated queries).
- [`src/evaluation.py`](src/evaluation.py): Computes `Precision@1`, `Precision@3`, `Recall@3`, `MRR`, expected term coverage, latency, per-question verdicts, 300-DPI comparison chart, and report.
- [`src/api.py`](src/api.py): FastAPI endpoints `GET /health`, `GET /documents`, `POST /index` (with path-traversal boundary check), `POST /query`, and `GET /evaluation`.
- **Railway Deployment Artifacts:** [`Dockerfile`](Dockerfile), [`railway.toml`](railway.toml), [`.dockerignore`](.dockerignore), [`requirements.txt`](requirements.txt).

---

## 3. Verified Benchmark Results (`5` PDFs, `12` Chunks, `10` Questions)

| Metric | BM25 Retrieval | Dense (`nomic-embed-text`) | Dense - BM25 |
|---|---:|---:|---:|
| **Relevant Docs (`top-3`)** | `10 / 10` | `10 / 10` | `+0` |
| **Precision@1** | `1.0000` | `1.0000` | `+0.0000` |
| **Precision@3** | `0.6333` | `0.6667` | `+0.0334` |
| **Recall@3** | `0.9500` | `1.0000` | `+0.0500` |
| **MRR** | `1.0000` | `1.0000` | `+0.0000` |
| **Answer Term Coverage** | `0.8667` | `0.8833` | `+0.0166` |
| **Mean Retrieval Latency** | `0.51 ms` | `54.03 ms` | `+53.52 ms` |
| **Mean Reader Latency** | `711.88 ms` | `725.04 ms` | `+13.16 ms` |

- **Strengths & Failures:** Both pipelines achieved `MRR=1.0000` across exact identifiers and paraphrases. Dense retrieval improved `Recall@3` (`0.95 -> 1.00`, capturing both target docs on cross-topic `Q09`) and `Precision@3` (`0.6333 -> 0.6667`) at a `~106x` retrieval latency cost (`54.03 ms` vs `0.51 ms`). On `Q10`, both pipelines hit rank-1 source retrieval cleanly while `llama3.2:3b` omitted the literal word `pickle` (`partial_or_weak_generation`), documented without substitution in [`reports/w8d3_evaluation_report.md`](reports/w8d3_evaluation_report.md).

---

## 4. Setup, Verification & Deployment Status

```powershell
# Ruff lint & Pytest suite (from repository root):
..\cynaris-internship-dhanush\.venv\Scripts\ruff.exe check --config weekly-activities/W8D3/pyproject.toml weekly-activities/W8D3
..\cynaris-internship-dhanush\.venv\Scripts\python.exe -m pytest -v weekly-activities/W8D3/tests

# Live 5-PDF + 10-QA BM25 vs Dense benchmark (from weekly-activities/):
cd weekly-activities
..\..\cynaris-internship-dhanush\.venv\Scripts\python.exe -u -m W8D3.src.main
```

- **Ruff & Pytest (`evidence/02_lint_and_pytest.txt`):** `All checks passed!` and `4 passed in 12.72s` (initial run; re-verified after `POST /index` path check).
- **Local FastAPI Verification (`evidence/03_api_local_probe.txt`):** Live `uvicorn W8D3.src.api:app --port 8803` verified `/health` (`200`, `healthy`), `/documents`, `/query` (`bm25` & `dense`), and `/evaluation` (`200`).
- **Railway Deployment Status:** Deployment configuration (`Dockerfile`, `railway.toml`) is complete and locally verified via HTTP probe; **remote Railway cloud deployment remains pending** because `railway` CLI and Railway workspace credentials are not present in this environment.

---

## 5. Evidence & Offline Technical Reviews

- **Offline Technical Reviews (`CIA Review — Offline Reference`):** [`evidence/CIA_review_W8D3.html`](evidence/CIA_review_W8D3.html), [`evidence/CIA_review_W8D3.png`](evidence/CIA_review_W8D3.png), [`evidence/CIA_review_W8D3_02.html`](evidence/CIA_review_W8D3_02.html), [`evidence/CIA_review_W8D3_02.png`](evidence/CIA_review_W8D3_02.png) (`Offline AI-Assisted Code Reviewer`; records & resolutions in [`evidence/W8D3_CIA_review_records.md`](evidence/W8D3_CIA_review_records.md)).
- **VS Code Visual Evidence:** `VSCode_Implementation_W8D3.png`, `VSCode_Lint_W8D3.png`, `VSCode_Pytest_W8D3.png`, `VSCode_Terminal_W8D3.png` under [`evidence/`](evidence).
