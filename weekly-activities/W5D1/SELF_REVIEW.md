# W5D1 Self-Review — Running LLMs Locally with Ollama

- [x] Verified live Ollama (`0.40.25`) API availability, `llama3.2:3b` (`3.2B Q4_K_M`), `qwen2.5:3b` (`3.1B Q4_K_M`), and `nomic-embed-text:latest` (`137M`).
- [x] Implemented reusable [`src/ollama_client.py`](src/ollama_client.py) with typed errors, timeouts, system prompts, and token/latency telemetry.
- [x] Executed live 5-prompt suite and 3-question `llama3.2:3b` vs. `qwen2.5:3b` benchmark with honest limitations documented in [`reports/model_comparison_report.md`](reports/model_comparison_report.md).
- [x] Verified `5/5` pytest unit tests cleanly.
- [x] **Offline Technical Review Reference (`CIA Review — Offline Reference`):** Generated [`evidence/CIA_review_W5D1.html`](evidence/CIA_review_W5D1.html) and [`evidence/CIA_review_W5D1.png`](evidence/CIA_review_W5D1.png) (`Offline AI-Assisted Code Reviewer`; not external portal output); `5/5` pytest passing (`0` warnings).
- [ ] **Genuine VS Code Terminal Screenshot:** Pending manual capture (`W5D1_VSCode_Terminal_Execution.png` in `W5D1/evidence/`).
- [ ] **External CIA Mentor Interactions (x2):** Requests prepared in [`evidence/W5D1_CIA_review_requests.md`](evidence/W5D1_CIA_review_requests.md); portal execution pending.
- [x] **Git Publication (`feat/aiml-W5-dhanush`):** Implementation and offline review evidence committed and published.
