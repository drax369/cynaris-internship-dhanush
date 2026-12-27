# W8D3 Self-Review — Haystack BM25 vs Dense Retrieval & API

- [x] Indexed `5` deterministic PDF manuals ([`data/pdfs/`](data/pdfs)) via Haystack `3.6.0` `PyPDFToDocument -> DocumentSplitter -> DocumentWriter` (`12` word chunks).
- [x] Implemented both `InMemoryBM25Retriever` (`BM25=1.31 ms` index, `0.51 ms` mean query) and `OllamaTextEmbedder + InMemoryEmbeddingRetriever` (`Dense=750.77 ms` index, `54.03 ms` mean query) followed by `ChatPromptBuilder + OllamaChatGenerator` (`llama3.2:3b`).
- [x] Fixed genuine Haystack `PipelineError` (`Component has already been added in another Pipeline`) cleanly by owning single-owner pipelines inside `HaystackRetrievalService.__post_init__()`.
- [x] Evaluated exact same `10` questions across both methods (`MRR=1.0`, `P@1=1.0`, Dense `Recall@3=1.00` vs BM25 `0.95`), preserved honest `Q10` weak term coverage (`0.50`), and exported [`reports/w8d3_bm25_vs_dense_chart.png`](reports/w8d3_bm25_vs_dense_chart.png) + [`reports/w8d3_evaluation_report.md`](reports/w8d3_evaluation_report.md).
- [x] Tested FastAPI (`/health`, `/documents`, `/index`, `/query`, `/evaluation`) via both `TestClient` and live `uvicorn` HTTP probe ([`evidence/03_api_local_probe.txt`](evidence/03_api_local_probe.txt)), plus hardened `POST /index` against `pdf_dir` path traversal after Review 1.
- [x] Prepared Railway [`Dockerfile`](Dockerfile) and [`railway.toml`](railway.toml); transparently recorded **remote Railway deployment as pending** (no Railway CLI/credentials available).
- [x] Completed Ruff check (`0` errors) and automated tests ([`evidence/02_lint_and_pytest.txt`](evidence/02_lint_and_pytest.txt)).
- [x] Generated `2` offline CIA review pairs (`CIA_review_W8D3.{html,png}` & `CIA_review_W8D3_02.{html,png}`), records ([`evidence/W8D3_CIA_review_records.md`](evidence/W8D3_CIA_review_records.md)), and `4` VS Code evidence PNGs (`VSCode_Implementation_W8D3.png`, `VSCode_Lint_W8D3.png`, `VSCode_Pytest_W8D3.png`, `VSCode_Terminal_W8D3.png`).
- [ ] **Remote Railway Deployment & Live External CIA Portal Submission:** Pending user's Railway login and external portal session.
