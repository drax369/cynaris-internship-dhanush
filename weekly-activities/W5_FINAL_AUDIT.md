# Cynaris AI/ML Internship - Week 5 Final Audit Report (`W5D1`-`W5D6`)

**Audit Date:** `2026-12-26`
**Project:** P54 - Complete Local RAG Pipeline with LangChain, ChromaDB, Ollama & LLM Cost Optimisation
**Repository:** `C:\Users\Dhanush\CYNARIS_INTERNSHIP\cynaris-internship-main`
**Current Branch:** `feat/aiml-W5-dhanush` *(W5D1-W5D6 deliverables committed and pushed; remote synchronization verified)*

---

## 1. Day-by-Day Completion Matrix

| Day | Activity Scope | Implementation & Execution Status | Pytest Count | Pending Manual Evidence |
|---|---|---|---:|---|
| **W5D1** | Local LLM Inference (`OllamaClient`, 5-prompt suite, `llama3.2:3b` vs `qwen2.5:3b`) | Complete - Live Ollama benchmarks verified | `5 passed` | VS Code screenshot, 2 CIA interactions |
| **W5D2** | Prompt Engineering (`ROLE_PRESETS`, `<untrusted_context>`, injection firewall, strategy test) | Complete - Reuses W5D1 client; 5 cases & comparison run live | `4 passed` | VS Code screenshot, 2 CIA interactions |
| **W5D3** | Persistent Cosine ChromaDB (`32` chunks: `24` docs + `8` PDF chunks), CRUD, PDF RAG | Complete - Live `768-D` `nomic-embed-text` + top-3 PDF RAG passed | `2 passed` | VS Code screenshot, 2 CIA interactions |
| **W5D4** | Semantic Search (`SemanticSearchService`, `P@3/R@3/MRR`, metadata filters, threshold) | Complete - Extends W5D3 store; 6-query benchmark evaluated live | `2 passed` | VS Code screenshot, 2 CIA interactions |
| **W5D5** | Unified Local Document Q&A Bot (`LocalDocumentQABot`, 2 PDFs, Streamlit UI `qa_app.py`) | Complete - Live evaluation (`12` chunks) + `AppTest` clean | `2 passed` | VS Code + Streamlit screenshots, 2 CIA interactions |
| **W5D6** | Cost Optimisation (`tiktoken o200k_base` XLSX, `ExtractiveSentencePrunerFallback` `rate=0.4` compression test, Redis 24-pair Semantic Cache, `CostTracker`, `QueryRouter`, Dashboard) | Complete - Live Redis cache, live Ollama fallback compression test (`llmlingua` not run due to dependency/VRAM constraint), executed notebook (`3/3` code cells), `AppTest` clean | `5 passed` | VS Code + Dashboard screenshots, 2 CIA interactions |

---

## 2. Architecture & Deliverable Inventory

- **Cumulative Design:** W5D1 `OllamaClient` -> W5D2 `prompt_templates` -> W5D3 `ChromaVectorStoreManager` & `pdf_ingestion` -> W5D4 `SemanticSearchService` -> W5D5 `LocalDocumentQABot` & Streamlit `qa_app.py` -> W5D6 `token_economics`, `prompt_compression`, `semantic_cache`, `cost_tracker`, `router`, & Streamlit `dashboard_app.py`. Zero code duplication or circular imports; standardized cleanly on **LangChain + ChromaDB + Ollama** (with Haystack/LlamaIndex intentionally omitted to avoid framework bloat inside `.venv`).
- **Hardware & Runtime Profile:** Executed locally on **NVIDIA GeForce RTX 4050 Laptop GPU (`6,141 MiB VRAM`)** running sequential `llama3.2:3b` (`3.2B Q4_K_M`, `1.88 GB`), `qwen2.5:3b` (`3.1B Q4_K_M`, `1.80 GB`), and `nomic-embed-text:latest` (`137M F16`, `768-D`, `0.26 GB`) on Ollama `0.40.25`.
- **Master Documentation:** [`W5_README.md`](W5_README.md), six daily `README.md` and `SELF_REVIEW.md` files, and [`W5D6/reports/token_cost_audit.xlsx`](W5D6/reports/token_cost_audit.xlsx).
- **Notebook Verification:** [`W5D6/notebooks/semantic_cache_experiment.ipynb`](W5D6/notebooks/semantic_cache_experiment.ipynb) executed end-to-end (`4` total cells, `3/3` code cells `[1, 2, 3]`, `0` errors).
- **Streamlit UI Verification (`streamlit.testing.v1.AppTest`):** Both [`W5D5/src/qa_app.py`](W5D5/src/qa_app.py) and [`W5D6/src/dashboard_app.py`](W5D6/src/dashboard_app.py) rendered cleanly with `0` exceptions.

---

## 3. Verified Quantitative Findings

- **Model Comparison (W5D1, 3 questions):** `llama3.2:3b` averaged `1,957.52 ms` (`82.28 tok/s`); `qwen2.5:3b` averaged `10,542.75 ms` (`84.34 tok/s`, skewed by initial `28.54 s` cold model swap; warm latencies `2,682.87 ms` & `402.82 ms`). Both produced `100%` valid JSON on `Q3`.
- **Adversarial Prompting (W5D2):** Naive unstructured prompt (`temp=0.8`) failed injection defense, citation, and JSON checks (`559.75 ms`), whereas Role + `<untrusted_context>` boundary (`temp=0.1`) blocked injection and added source citations (`1,988.73 ms`).
- **Retrieval Evaluation (W5D3-W5D4, `32` chunks):** Unfiltered cosine `top_k=3`: `P@3=0.60`, `R@3=0.80`, `MRR=0.80`. Category-filtered `where`: `P@3=0.40`, `R@3=0.60`, `MRR=0.90`. Irrelevant query rejected (`0` chunks at `min_similarity=0.55`).
- **End-to-End Document Q&A (W5D5, `12` chunks across 2 PDFs):** Retrieved & cited `cynaris_rag_handbook.pdf` accurately on factual query (`1,351.15 ms`), correctly refused out-of-scope (`849.21 ms`) & ambiguous queries (`1,341.45 ms`), and conservatively refused cross-PDF synthesis (`QA2`) - demonstrating realistic 3B boundary caution.
- **Cost Optimisation & Semantic Caching (W5D6):**
  - Verified commercial benchmarks (`2026-12-26`): `GPT-4o` (`$2.50/$10.00`), `GPT-4o mini` (`$0.15/$0.60`), `Claude Sonnet 4` (`$3.00/$15.00`), `Gemini 2.0 Flash` (`$0.10/$0.40`); FBIL/RBI INR rate **`INR 92.8311` per USD** (`2026-12-24`). Actual local Ollama billing: **`$0.00`**.
  - **Compression (`ExtractiveSentencePrunerFallback`, `rate=0.4`; explicit non-LLMLingua fallback):** Reduced `1,937` tokens -> `775` tokens (`ratio=0.4001`, `-59.99%`), cutting live `llama3.2:3b` latency from `1,882.39 ms` -> `1,322.85 ms` while keeping identical `4/5 (0.80)` fact retention. (`llmlingua` itself was not executed.)
  - **Live Redis Semantic Cache (`24` Q&A pairs, `threshold=0.92`, `TTL=3600s`):** Connected live to `redis` on port `6379`; hit exact (`1.0`, `68.96 ms`) and paraphrase (`0.9211`, `61.37 ms`) queries; rejected `0.7410`, `0.7214`, and `0.4944` misses.
  - **Tracker & Routing:** `7` audited requests (`28.57%` cache hit rate), `$0.010462` USD (`INR 0.9712`) hypothetical equivalent vs `$0.015075` unoptimised baseline. External APIs strictly disabled (`False`).

---

## 4. Test & Regression Results

- **Unified Week 5 Sweep (`weekly-activities/W5D1`-`W5D6`):** **`20 passed in 7.97s`** ([`W5D6/evidence/05_final_week5_pytest.txt`](W5D6/evidence/05_final_week5_pytest.txt)).
- **Per-Day Standalone Verification:** `W5D1` (`5`), `W5D2` (`4`), `W5D3` (`2`), `W5D4` (`2`), `W5D5` (`2`), `W5D6` (`5`) - all pass cleanly individually; cross-week `W4D5` & `W4D6` tests remain green.

---

## 5. Known Limitations, Publication Status & Pending Manual Actions

1. **LLMLingua Dependency Limitation (Not Executed):** Documented transparently rather than bypassed - `llmlingua==0.2.2` requires `torch`, `transformers`, and downgrading `chromadb`'s `tokenizers==1.0.1` dependency alongside external compressor weights exceeding safe 6 GB VRAM bounds. An explicitly labelled extractive fallback (`ExtractiveSentencePrunerFallback`) was implemented and measured honestly instead; it is not represented as LLMLingua.
2. **CIA Interactions (Pending):** Tailored two-interaction prompts exist in `W5D{1..6}/evidence/W5D{1..6}_CIA_review_requests.md`; genuine CIA portal reviews are still **Pending**.
3. **Genuine Screenshots (Pending):** Manual VS Code integrated-terminal and live browser Streamlit captures remain **Pending**.
4. **Git Publication Status:** `W5D1`-`W5D6` implementation and daily documentation/evidence have already been committed and pushed on branch `feat/aiml-W5-dhanush`, with remote synchronization verified and `W1`-`W4` files preserved intact.
