# Week 8 Consolidated Self-Review (`W8D1–W8D5`)

## 1. Key Engineering Growth Across Week 8

- **Honesty Over Cosmetic Metrics:** Throughout `W8D2`, `W8D3`, and `W8D5`, failing or regressive empirical behaviors (the `W8D2` `k=2` faithfulness drop, the `W8D3` Q10 literal `"pickle"` omission, and the initial `W8D5` `0.34` out-of-scope similarity spillover) were measured directly and documented rather than concealed.
- **Iterative Empirical Calibration (`W8D4` & `W8D5`):** Running automated multi-day audits (`W8D4`) and real live Ollama smoke suites (`W8D5`) uncovered cross-CWD Ruff import sorting differences and `nomic-embed-text` cosine similarity floors (`0.4553`), resulting in cleaner `pyproject.toml` isolation (`W8D4`) and scoped abstention handling (`W8D5`).
- **Privacy & Dependency Restraint:** Reused `.venv` cleanly (`haystack-ai`, `ollama-haystack`, `chromadb`, `streamlit`, `pypdf`, `ruff`, `pytest`) and built deterministic zero-extra-dependency Okapi BM25 + RRF persistence cleanly inside `W8D5`.

## 2. Week 8 Completion Status

- [x] `W8D1` — Production RAG API, Docker, GHCR CI workflow, Monitoring (`10` evidence artifacts)
- [x] `W8D2` — LangChain + ChromaDB Ragas `0.4.4` Evaluation & Honest Optimization Analysis (`10` evidence artifacts)
- [x] `W8D3` — Haystack `BM25Retriever` vs `InMemoryEmbeddingRetriever` + FastAPI & Railway Config (`12` evidence artifacts)
- [x] `W8D4` — Multi-Day Quality Review, Automated Auditor & Combined Regression (`11` evidence artifacts)
- [x] `W8D5` — Local AI Research Assistant Capstone + Live Ollama Smoke & Streamlit UI (`12` evidence artifacts)
- [x] Master Inventory & Audit Reports (`W8_EVIDENCE_INVENTORY.json`, `W8_WEEKLY_REPORT.md`, `W8_SELF_REVIEW.md`, `W8_FINAL_AUDIT.md`)
- [x] W8D1–W8D5 implementation/evidence commits published to `origin/feat/aiml-W8-dhanush` through the user-approved workflow.
- [ ] External live CIA portal submission and remote GHCR/Railway deployment (pending external access/credentials).
- [ ] Consolidated Week 8 documentation commit and push (pending final review and user approval).
