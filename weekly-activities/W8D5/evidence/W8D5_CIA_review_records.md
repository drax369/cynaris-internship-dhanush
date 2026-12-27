# W8D5 Technical Code Review Records (CIA Review — Offline Reference)

> **Disclosure:** These two structured review interactions are **Offline AI-Assisted Code Reviewer** technical reviews grounded directly in W8D5 source modules, live Ollama smoke runs, Streamlit `AppTest`, and `pytest`/`ruff` outputs (`Static Technical Review` — not an external CIA portal submission or official mentor approval).

---

## Interaction 1 — Initial Capstone Architecture & Live Abstention Calibration Audit

### Prompt Context
Audited `W8D5/src/{config,ingestion,bm25_retriever,vector_store,hybrid_retriever,security,generator,assistant_service,ui_app}.py`, initial `6`-test suite, and initial live Ollama run (`task-5156` / `task-5171`).

### Findings Identified
1. **High / Fixed — Empirical Dense Abstention Calibration (`W8D5/src/config.py`):** Initial `min_dense_similarity=0.34` fell below real `nomic-embed-text` baseline similarity on unrelated prose (`0.4553`), allowing unrelated queries through to generation instead of gating early (`26.67 ms` vs `541.24 ms`). Calibrated `min_dense_similarity = 0.50` based on measured in-scope (`0.7156–0.7527`) vs out-of-scope (`0.4553`) scores.
2. **High / Fixed — Abstention Marker Scope Bug (`W8D5/src/generator.py`):** Initially scanning the entire answer text caused a valid cited response quoting `"Insufficient evidence in retrieved context."` inside **Evidence Quotes** (`security_abstention_doc_query`) to flip `abstained=True` and wipe citations. Fixed by scanning only the synthesized section (`lowered.split("evidence quotes:", 1)[0]`) plus explicit `"evidence quotes:\nnone"`.
3. **Medium / Fixed — Broad `Exception` Handlers (`ruff` `BLE001`/`S110`):** Replaced bare `except Exception` catches in `vector_store.py`, `assistant_service.py`, and `ui_app.py` with typed exceptions and `contextlib.suppress(...)`.

### Verdict (Interaction 1)
**CONDITIONAL — Calibration & Generator Abstention Scope Fixes Required Before Final Capstone Sign-Off**

---

## Interaction 2 — Post-Fix Live Ollama, UI, and 8-Test Suite Verification

### Prompt Context
Re-ran `ruff check`, full `pytest -v W8D5/tests`, live local Ollama smoke suite (`python -u -m W8D5.src.main`), and live Streamlit capture (`Streamlit_UI_W8D5.png`).

### Verified Results
- `ruff check --config W8D5/pyproject.toml W8D5`: `All checks passed!` (`0` errors).
- `pytest -v W8D5/tests`: `8 passed in 14.34s` (`0` warnings), including new `test_semantic_llm_abstention_clears_citations`, `test_abstention_quote_in_grounded_answer_stays_cited`, and headless Streamlit `AppTest`.
- Live Ollama Smoke (`llama3.2:3b` + `nomic-embed-text`):
  - `3/3` docs persisted across client reload (`7` chunks Chroma = `7` chunks BM25); `3/3` duplicate uploads skipped via SHA-256.
  - `grounded_pdf_query` (`0.7156`) & `grounded_md_query` (`0.7527`): accurately cited `[Source: ...]`.
  - `security_abstention_doc_query`: stayed `abstained: false`, cited cleanly, AND emitted prompt-injection quarantine warning.
  - `out_of_scope_abstention_query` (`0.4553 < 0.50`): `abstained: true`, `citations: []` (`26.67 ms`).
  - `adversarial_doc_warning_check`: answered grounded fact cleanly while quarantining injection payload, then removed temp adversarial doc cleanly.

### Verdict (Interaction 2)
**Technical Assessment: Suitable based on supplementary review; official mentor approval not provided**
