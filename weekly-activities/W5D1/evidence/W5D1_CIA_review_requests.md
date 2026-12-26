# W5D1 — CIA Full Stack Mentor Mode Review Requests

> **Status:** Genuine CIA portal interactions **Pending**. Exact live outputs and model comparison numbers should be attached from `evidence/01_ollama_environment.txt`–`03_model_comparison.txt` when submitting in the portal. Do not mark complete until two genuine interactions occur.

## Interaction 1 — Architecture, Client Reliability & Resource Management
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please review my W5D1 implementation (`weekly-activities/W5D1/src/ollama_client.py` and `src/main.py`) for local LLM inference using Ollama:
> 1. Is wrapping Ollama's HTTP endpoints (`/api/tags`, `/api/show`, `/api/chat`, `/api/embed`) with custom typed exception classes (`OllamaConnectionError`, `OllamaTimeoutError`, `OllamaModelNotFoundError`, `OllamaAPIError`) cleanly structured for downstream W5D2–W5D6 reuse?
> 2. Does sequential execution of `llama3.2:3b` and `qwen2.5:3b` (`Q4_K_M`) respect my 6 GB RTX 4050 VRAM constraint cleanly, and are system/user message roles separated properly?

## Interaction 2 — Benchmark Design, Edge-Case Testing & Comparison Methodology
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please review `weekly-activities/W5D1/tests/test_w5d1.py`, the 5-prompt suite, and the 3-question `llama3.2:3b` vs `qwen2.5:3b` comparison:
> 1. Do my mocked unit tests adequately validate 404 model-not-found, timeouts, unreachable daemon (`is_available() == False`), and invalid temperature/token parameters?
> 2. Is my evaluation rubric (factual keyword coverage, JSON syntax adherence, output length, latency, and tokens/second) objective without making unsupported claims?
