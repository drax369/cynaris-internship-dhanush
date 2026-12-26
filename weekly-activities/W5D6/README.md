# W5D6 - LLM Cost Optimisation: Token Economics & Caching

## 1. Objective
Add full token-economics auditing (`tiktoken o200k_base`), prompt compression experiments, Redis/fallback semantic caching (`24` seeded Q&A pairs, `threshold=0.92`), request-level USD/INR cost tracking, rule-based routing, and a Streamlit Cost Optimisation Dashboard.

## 2. Implemented Deliverables & Verified Benchmarks

### A. Token Economics & Verified Commercial Equivalence ([`src/token_economics.py`](src/token_economics.py))
- **Pricing Provenance (Verified `2026-12-26`):** `GPT-4o` (`$2.50/$10.00` per 1M, `openai.com/api/pricing`), `GPT-4o mini` (`$0.15/$0.60`), `Claude Sonnet 4` (`$3.00/$15.00`, `anthropic.com/pricing`), `Gemini 2.0 Flash` (`$0.10/$0.40` standard text tier, `ai.google.dev/gemini-api/docs/pricing`).
- **USD -> INR Exchange Rate:** **`INR 92.8311`** per `1 USD` (FBIL/RBI Reference Rate published `2026-12-24`, accessed `2026-12-26`). All local Ollama calls cost **$0.00 actual billed USD**; commercial USD/INR metrics are strictly hypothetical comparison estimates.
- **Excel Deliverable:** 4-sheet formatted workbook [`reports/token_cost_audit.xlsx`](reports/token_cost_audit.xlsx).

### B. Prompt Compression (`rate=0.4`) ([`src/prompt_compression.py`](src/prompt_compression.py))
- **LLMLingua Investigation:** `pip install --dry-run llmlingua` showed `llmlingua==0.2.2` forces `torch==2.16.0`, `transformers==5.27.1`, and downgrades `tokenizers==1.0.1` (used by `chromadb==1.5.9`) to `0.23.3`, plus downloads external compressor weights incompatible with our simultaneous 6 GB VRAM constraint.
- **Explicitly Labelled Fallback Result ([`reports/compression_experiment.md`](reports/compression_experiment.md)):** `ExtractiveSentencePrunerFallback` compressed `1,937` tokens -> **`775` tokens** (`ratio=0.4001`, **`59.99%` reduction**), cutting live `llama3.2:3b` latency from `1,882.39 ms` -> `1,322.85 ms` (`-559.54 ms`) while keeping identical `4/5 (0.80)` fact retention.

### C. Semantic Cache ([`src/semantic_cache.py`](src/semantic_cache.py))
- **Live Redis Primary Execution:** Connected cleanly to live local `redis` on port `6379` (`Backend Active: redis`), seeded with **24 Q&A pairs** (`TTL=3600s`, `threshold=0.92`). Exact (`1.0`, `68.96 ms`) and paraphrase (`0.9211`, `61.37 ms`) queries hit cleanly; threshold/guard misses (`0.7410`, `0.7214`, `0.4944`) safely routed to generation. Includes explicit `InMemorySemanticCache` fallback + material entity/number guard + unit tests via `InMemoryFakeRedis`.
- **Notebook:** [`notebooks/semantic_cache_experiment.ipynb`](notebooks/semantic_cache_experiment.ipynb) (`3/3` code cells executed cleanly, `0` errors).

### D-F. Cost Tracker, Privacy-First Router & Dashboard
- **Cost Tracker (`7` logged calls):** `2,861` input + `331` output tokens, `28.57%` cache hit rate, `$0.010462` USD (`INR 0.9712`) hypothetical equivalent vs `$0.015075` unoptimised baseline (`$0.004613` hypothetical savings; `$0.00` actual local API bill).
- **Routing Strategy ([`reports/routing_strategy.md`](reports/routing_strategy.md)):** External paid APIs disabled (`is_external_api_configured() == False`); sensitive/short/multi-doc queries routed strictly across `semantic_cache`, `local:llama3.2:3b`, and `local:qwen2.5:3b`.
- **Plots:** [`cost_optimization_dashboard.png`](evidence/plots/cost_optimization_dashboard.png), [`semantic_cache_and_compression.png`](evidence/plots/semantic_cache_and_compression.png).

## 3. Run Commands & Tests

```powershell
.venv\Scripts\python.exe -m W5D6.src.main
.venv\Scripts\python.exe -m streamlit run weekly-activities/W5D6/src/dashboard_app.py
.venv\Scripts\python.exe -m pytest -v weekly-activities/W5D6/tests
```

- **Test Result:** `5 passed` (`test_w5d6.py`) + Streamlit `AppTest` verified cleanly (`5` metrics rendered, `0` exceptions).


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W5D6.html`](evidence/CIA_review_W5D6.html) and [`evidence/CIA_review_W5D6.png`](evidence/CIA_review_W5D6.png).
- **Verified Automated Suite:** `5 passed` (`pytest -v weekly-activities/W5D6/tests`, `0` warnings).
- **Execution Logs:** `evidence/01_token_economics.txt` through `evidence/05_final_week5_pytest.txt`.
- **Pending Manual Evidence:** VS Code & Streamlit screenshots (`evidence/`) and external CIA mentor interactions (`evidence/W5D6_CIA_review_requests.md`).
