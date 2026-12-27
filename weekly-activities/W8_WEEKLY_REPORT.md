# Week 8 — Production RAG Systems, Ragas Evaluation, Haystack Comparison & Capstone

## 1. Executive Summary

Week 8 (`W8D1–W8D5`) delivered a complete end-to-end production AI/ML engineering sequence running 100% locally via **Ollama (`llama3.2:3b`, `qwen2.5:3b`, `nomic-embed-text`)**, **ChromaDB**, **LangChain**, **Haystack 3.6**, **FastAPI**, and **Streamlit**, preserving `W1–W7` and locked baselines (`W8D1`, `W8D2`) cleanly. The Antigravity implementation and audit phase made no Git mutations; the subsequent user-approved publication workflow committed and pushed W8D1–W8D5 to `origin/feat/aiml-W8-dhanush`.

---

## 2. Daily Implementation & Verified Metrics Matrix

| Day | Focus & Architecture | Key Measured Results | Lint & Tests |
|---|---|---|---|
| **W8D1** *(Preserved)* | Containerized ML RAG API (FastAPI + Docker + GHCR CI + Process Monitoring) | `4` live queries, `0.0` 5xx rate, `mean_latency_ms = 458.42`, `p95 = 1000.69 ms`, `mean_top_similarity = 0.6345` | Ruff `0`, Pytest `2 passed` |
| **W8D2** *(Preserved)* | LangChain + ChromaDB Ragas (`0.4.4`) Baseline vs Retrieval Optimization | Baseline: `faithfulness=0.4583`, `relevancy=0.6232` (`1 NaN`), `precision=0.9233`, `recall=0.93`; Optimized (`k=2`): `faithfulness=0.4`, `relevancy=0.3721`, `precision=0.8`, `recall=0.95` (honest negative trade-off preserved) | Ruff `0`, Pytest `5 passed` |
| **W8D3** | Haystack 3.6 `BM25Retriever` vs `InMemoryEmbeddingRetriever` across `5` PDFs & `10` Qs + FastAPI + Railway Config | BM25: `P@1=1.0`, `MRR=1.0`, `Recall@3=0.95`, `term_cov=0.8667`, `0.51 ms` retrieval; Dense: `P@1=1.0`, `MRR=1.0`, `Recall@3=1.0`, `term_cov=0.8833`, `54.03 ms` retrieval (`Q10` weak term generation logged honestly) | Ruff `0`, Pytest `4 passed` |
| **W8D4** | Cross-Day Quality Review (`W8D1–W8D3`), `audit_runner.py`, Secret Scan, Regression Tests | `overall_status = PASS`, `0` secrets, `0` missing docs, `W8D2` zero-leakage & `NaN=1` preserved; fixed `W8D3` Pydantic schemas & `W8D4` isort grouping | Ruff `0` (`W8D1–W8D4`), Combined `16 passed` |
| **W8D5** | Local AI Research Assistant Capstone (`PDF/TXT/MD`, SHA-256 dedup, Chroma + Okapi BM25 RRF, Prompt-Injection Quarantine, Abstention, Streamlit UI) | `3` sample docs (`7` chunks), `3/3` SHA-256 duplicate skips, persistence reload & delete verified, out-of-scope abstention `true` (`26.67 ms`), prompt-injection warnings flagged without obeying, live `Streamlit_UI_W8D5.png` | Ruff `0`, Pytest `8 passed` (`0` warnings) |

---

## 3. Architectural & Engineering Progression

1. **Production Serving & Observability (`W8D1`, `W8D3`):** Typed Pydantic OpenAPI contracts (`HealthResponse`, `QueryResponse`, `RetrievedPassage`), Docker + Railway packaging, health readiness endpoints, and `is_relative_to()` path-traversal protection on `POST /index`.
2. **Evidence-Based RAG Evaluation (`W8D2`, `W8D3`):** Disjoint dev vs eval splits preventing leakage, transparent preservation of non-improving `k=2` faithfulness drops (`W8D2`) and `llama3.2:3b` lexical omission failures on `Q10` (`W8D3`).
3. **Reliability, Persistence & Safety (`W8D4`, `W8D5`):** Automated CI-style quality auditing (`W8D4/src/audit_runner.py`), streaming 64 KB SHA-256 document fingerprinting, synchronized Chrome+BM25 `doc_id` deletion, `<untrusted_passage>` delimiter isolation, and calibrated abstention thresholds (`0.50` dense cosine floor + synthesized-answer refusal scanning).

---

## 4. Pending External / Manual Items

- **External Cloud Pipelines:** Remote GitHub Actions GHCR image push (`W8D1`) and remote Railway cloud CLI deployment (`W8D3` — `railway` CLI not installed locally) remain cleanly configured and documented pending external credentials.
- **External CIA Portal & Native Desktop Captures:** All offline review HTML/PNG artifacts carry explicit `CIA Review — Offline Reference` (`Offline AI-Assisted Code Reviewer`) headers, and generated VS Code PNGs carry `Generated evidence view — based on recorded project artifacts`. Live Streamlit UI screenshotting (`W8D5/evidence/Streamlit_UI_W8D5.png`) ran against Chrome + live Streamlit (`1600x1128`).
- **Git Publication:** W8D1–W8D5 were committed and pushed individually through the user-approved workflow to `origin/feat/aiml-W8-dhanush`. The five day commits are published; this consolidated documentation commit is the remaining Week 8 publication step. No PRs or merges were used.
