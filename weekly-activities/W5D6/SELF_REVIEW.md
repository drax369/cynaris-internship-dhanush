# W5D6 Self-Review - LLM Cost Optimisation

- [x] Verified GPT-4o (`$2.50/$10.00`), GPT-4o mini (`$0.15/$0.60`), Claude Sonnet 4 (`$3.00/$15.00`), Gemini 2.0 Flash (`$0.10/$0.40`), and FBIL/RBI USD-INR (`INR 92.8311`) with dates & URLs cleanly distinguished from `$0.00` local Ollama inference.
- [x] Generated [`reports/token_cost_audit.xlsx`](reports/token_cost_audit.xlsx), [`reports/compression_experiment.md`](reports/compression_experiment.md), and [`reports/routing_strategy.md`](reports/routing_strategy.md).
- [x] Investigated `llmlingua` dependency conflict and ran explicitly labelled `rate=0.4` extractive fallback (`1,937 -> 775` tokens, `0.4001` ratio, identical `4/5` factual retention before/after).
- [x] Populated live Redis semantic cache (`24` Q&A pairs, `threshold=0.92`, `TTL=3600s`) and executed [`notebooks/semantic_cache_experiment.ipynb`](notebooks/semantic_cache_experiment.ipynb) (`3/3` code cells, `0` errors).
- [x] Verified Streamlit Dashboard (`dashboard_app.py`) via `AppTest` and `5/5` pytest cases cleanly.
- [x] **Offline Technical Review Reference (`CIA Review — Offline Reference`):** Generated [`evidence/CIA_review_W5D6.html`](evidence/CIA_review_W5D6.html) and [`evidence/CIA_review_W5D6.png`](evidence/CIA_review_W5D6.png) (`Offline AI-Assisted Code Reviewer`; not external portal output); `5/5` pytest passing (`0` warnings) + `evidence/01..05.txt` committed cleanly.
- [ ] **Genuine Screenshots (VS Code Terminal & Streamlit Dashboard):** Pending manual capture in `W5D6/evidence/`.
- [ ] **External CIA Mentor Interactions (x2):** Requests prepared in [`evidence/W5D6_CIA_review_requests.md`](evidence/W5D6_CIA_review_requests.md); portal execution pending.
- [x] **Git Publication (`feat/aiml-W5-dhanush`):** Implementation, execution logs, and offline review evidence committed and published.
