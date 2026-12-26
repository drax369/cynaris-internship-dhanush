# W5D1 — Running LLMs Locally with Ollama

## 1. Objective
Verify the local Ollama installation (`0.40.25`) on Windows (`NVIDIA GeForce RTX 4050 Laptop GPU`, `6,141 MiB VRAM`), install and inspect `llama3.2:3b`, `qwen2.5:3b`, and `nomic-embed-text:latest`, build a reusable Python HTTP client ([`src/ollama_client.py`](src/ollama_client.py)), run a 5-prompt functional benchmark on `llama3.2:3b`, and evaluate `llama3.2:3b` vs. `qwen2.5:3b` across three identical questions.

## 2. Installed Model Manifest & Hardware Envelope

| Model Tag | Family | Parameter Size | Quantization | Context Length | Disk Size |
|---|---|---:|---|---:|---:|
| `llama3.2:3b` | `llama` | `3.2B` | `Q4_K_M` | `131,072` | `1.88 GB` |
| `qwen2.5:3b` | `qwen2` | `3.1B` | `Q4_K_M` | `32,768` | `1.80 GB` |
| `nomic-embed-text:latest` | `nomic-bert` | `137M` | `F16` | `2,048` | `0.26 GB` |

- Executing one 3B `Q4_K_M` model at a time alongside `nomic-embed-text` fits well within `6,141 MiB` VRAM without host CPU RAM thrashing.

## 3. Architecture & Implemented Features (`src/ollama_client.py`)
- Reusable `OllamaClient` wrapping local endpoints `/api/tags`, `/api/show`, `/api/chat`, and `/api/embed`.
- Supports configurable `model`, explicit `system_prompt`, `prompt`, `temperature`, `max_tokens` (`num_predict`), `timeout`, structured `OllamaResponse` telemetry (`latency_ms`, `prompt_tokens`, `completion_tokens`, `tokens_per_second`, `done_reason`), and typed error exceptions (`OllamaConnectionError`, `OllamaTimeoutError`, `OllamaModelNotFoundError`, `OllamaAPIError`).

## 4. Benchmark & Model Comparison Results (`data/processed/w5d1_model_comparison.csv`)
- **Five-Prompt Suite (`llama3.2:3b`):** Executed P1 General Knowledge, P2 Technical Explanation, P3 Summarisation, P4 Structured JSON, and P5 Document-Grounded Arithmetic; logs saved in [`evidence/02_five_prompt_tests.txt`](evidence/02_five_prompt_tests.txt).
- **Three-Question Comparison Averages (`llama3.2:3b` vs. `qwen2.5:3b`, `temperature=0.1`):**
  - `llama3.2:3b`: Avg Latency `1,957.52 ms`, Avg Generation Speed `82.28 tok/s`, Avg Keyword Coverage `0.42`, Avg Words `104.33`.
  - `qwen2.5:3b`: Avg Latency `10,542.75 ms` (includes `28.54 s` cold model swap on Q1; warm latency `2,682.87 ms` / `402.82 ms`), Avg Generation Speed `84.34 tok/s`, Avg Keyword Coverage `0.42`, Avg Words `110.67`.
  - **Measured Observations:** Both 3B models complied strictly on JSON syntax (`Q3`, `365 ms` vs `403 ms`), with `qwen2.5:3b` stating the mathematically broader cosine range `[-1, 1]`. Without retrieval context (`Q1`), `llama3.2:3b` expanded `RAG` erroneously as *"Risk Assessment and Review"*, whereas `qwen2.5:3b` argued against low temperatures—empirically motivating retrieval grounding in W5D2–W5D5 rather than relying on standalone 3B parametric knowledge.

## 5. Run Commands & Tests

```powershell
# Execute W5D1 live benchmark & model comparison
.venv\Scripts\python.exe -m W5D1.src.main

# Run mocked unit tests (API availability, errors, timeout, validation)
.venv\Scripts\python.exe -m pytest -v weekly-activities/W5D1/tests
```

- **Test Result:** `5 passed` (`test_w5d1.py`).
- **Artifacts:** [`reports/model_comparison_report.md`](reports/model_comparison_report.md), [`evidence/01_ollama_environment.txt`](evidence/01_ollama_environment.txt), [`evidence/02_five_prompt_tests.txt`](evidence/02_five_prompt_tests.txt), [`evidence/03_model_comparison.txt`](evidence/03_model_comparison.txt).

## 6. Viva Preparation
- **Why Q4_K_M quantization?** Compresses 3B weights to ~1.8–2.0 GB so KV cache and embedding models co-exist cleanly inside 6 GB VRAM.
- **Why check HTTP timeouts and 404 status?** Production wrappers must convert model-missing or stalled generations into actionable errors rather than hanging UI threads.


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W5D1.html`](evidence/CIA_review_W5D1.html) and [`evidence/CIA_review_W5D1.png`](evidence/CIA_review_W5D1.png).
- **Verified Automated Suite:** `5 passed` (`pytest -v weekly-activities/W5D1/tests`, `0` warnings).
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W5D1_VSCode_Terminal_Execution.png`) and external CIA mentor interactions (`evidence/W5D1_CIA_review_requests.md`).
