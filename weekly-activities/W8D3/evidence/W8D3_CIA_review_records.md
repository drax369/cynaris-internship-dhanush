# W8D3 — Offline CIA Full Stack Mentor Review Records (Interactions 1 & 2)

> **Disclaimer:** External Cynaris CIA/Grok portal access is unavailable in this environment. Both interactions below are genuine **Offline AI-Assisted Code Reviewer** assessments (*CIA Review — Offline Reference*) grounded directly in `W8D3` source files, pytest results, and live execution logs.

---

## Interaction 1 — Architecture, Haystack Pipeline Ownership & API Security (`CIA_review_W8D3.{html,png}`)

- **Review Scope:** `W8D3/src/{config,corpus,haystack_rag,evaluation,api,main}.py`, `Dockerfile`, `railway.toml`, `tests/test_w8d3.py`.
- **Key Findings Identified:**
  1. **[High — Security] Unconstrained `pdf_dir` in `POST /index` (`src/api.py` lines 84-89):** Accepting raw `IndexRequest.pdf_dir` strings without verifying containment under `W8D3/data/` risked exposing host filesystem paths via `/index`.
  2. **[Medium — Architecture / Fixed during build] Single-owner Haystack `Pipeline` rule:** Creating fresh `Pipeline()` objects inside `retrieve()` caused `PipelineError` on repeated calls when sharing embedders; refactored to persistent pipelines in `HaystackRetrievalService.__post_init__()`.
  3. **[Low — Empirical Analysis] Reader omission on `Q10`:** Both BM25 and Dense hit rank-1 source retrieval (`1.00`) while `llama3.2:3b` omitted the literal string `pickle` (`term_cov=0.50`), documented honestly in `reports/w8d3_evaluation_report.md`.
- **Verdict 1:** **Conditional — Apply `POST /index` path containment fix and add regression assertion.**

---

## Interaction 2 — Follow-Up Verification & Readiness Confirmation (`CIA_review_W8D3_02.{html,png}`)

- **Verification Performed After Resolution:**
  1. Inspected updated `POST /index` inside `src/api.py`: now resolves `Path(payload.pdf_dir).resolve()` and verifies `.is_relative_to(DEFAULT_PDF_DIR.resolve().parent)`, returning HTTP `400` on out-of-bounds paths.
  2. Verified matching regression test inside `tests/test_w8d3.py` probing `{"pdf_dir": "C:/Windows/System32"} -> 400`.
  3. Re-verified `ruff check` (`All checks passed!`), `pytest -v weekly-activities/W8D3/tests` (`4 passed`), live 10-question BM25 vs Dense run, live `uvicorn` HTTP probe, and honest Railway pending status (`railway` CLI absent).
- **Verdict 2:** **Assessment: Suitable based on offline follow-up inspection; official mentor approval not provided.**
