# W5D6 - CIA Full Stack Mentor Mode Review Requests

> **Status:** Genuine CIA portal interactions **Pending**. Do not mark complete until two genuine portal interactions occur.

## Interaction 1 - Cost Architecture, Cache Correctness & Routing Rules
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please review `W5D6/src/token_economics.py`, `src/semantic_cache.py`, `src/cost_tracker.py`, and `src/router.py`:
> 1. Does `SemanticCache` implement Redis cleanly as the primary backend (tested via TTL/mocked Redis) while transparently falling back and flagging unavailability when no Redis daemon is active locally?
> 2. Does the material entity/number guard prevent false-positive cache hits on semantically similar questions with altered thresholds or model names, and does `QueryRouter` enforce local-first privacy?

## Interaction 2 - Compression Transparency, Pricing Provenance & Dashboard Tests
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please review `W5D6/src/prompt_compression.py`, `src/dashboard_app.py`, `tests/test_w5d6.py`, and `reports/token_cost_audit.xlsx`:
> 1. Is documenting `llmlingua==0.2.2`'s `.venv` `tokenizers` conflict + 6 GB VRAM rationale and running an explicitly labelled `rate=0.4` extractive fallback honest and empirically measured without claiming LLMLingua authorship?
> 2. Are `o200k_base` token counts, official vendor pricing citations (`2026-12-26`), and FBIL/RBI INR conversions clearly distinguished from zero-fee local Ollama execution?
