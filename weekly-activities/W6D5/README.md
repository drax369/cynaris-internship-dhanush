# W6D5 - Integrated Document Chatbot (`LangChain + ChromaDB + Ollama`)

## 1. Objective
Unify W6D1 (configurable `ChatOllama`, LCEL chains, AST/stub tools), W6D2 (`ConversationBufferMemory` & follow-up retention), W6D3 (ReAct agent traces), and W6D4 (persistent cosine ChromaDB & PDF ingestion) into a complete, polished **Document Chatbot** application ([`src/chatbot.py`](src/chatbot.py) + [`src/app.py`](src/app.py)).

## 2. Architecture & Implemented Features
- **Document Chatbot Service (`src/chatbot.py`):**
  - Multi-PDF ingestion (`parse_and_chunk_pdf`), SHA-256 deduplication, and persistent ChromaDB storage (`data/chroma_store/`).
  - Grounded QA chain (`PromptTemplate | ChatOllama | StrOutputParser`) requiring `[Source: <filename>, p.<page>, chunk:<chunk_id>]` citations and refusing absent answers explicitly (`Insufficient information in the supplied documents.`).
  - Session-keyed `ConversationBufferMemory` enabling follow-up queries with contextual retrieval clarification.
  - Integrated two-tool LangChain 1.7 agent mode (`calculator` + `web_search_stub`).
- **Polished Streamlit UI (`src/app.py`):**
  - Hero banner header with Ollama online/offline badge, configurable local model selector (`llama3.2:3b` / `qwen2.5:3b`), RAG vs. Two-Tool Agent mode toggle, multi-PDF upload + one-click reference loader, chunk/memory metrics, clear-memory button, empty-state guidance card, expandable citation accordions, loading spinners, and graceful error/refusal callouts.
- **Shared Lesson Coverage:** Reuses W6D1 `run_five_chain_inputs`, W6D2 `MultiSessionMemoryEvaluator`, and W6D3 `run_w6d3_react_suite` cleanly without duplicating code.

## 3. Verified Execution Results (`llama3.2:3b`, `evidence/01_chatbot_rag_followup_qa.txt`)
- **Ingestion & Persistence:** `5` chunks indexed from `cynaris_w6_langchain_guide.pdf`; duplicate submission skipped all `5`.
- **Conversational Document Q&A:**
  - **Turn 1:** Answered `nomic-embed-text`, `768` dimensions, `hnsw:space='cosine'` with `3` source citations (`1432.5 ms`).
  - **Turn 2 (Follow-Up *"that guide"*):** Retrieved chunk `p2_c2` (`cosine_similarity=0.7100`) and answered `chunk_size=400`, `chunk_overlap=60` with `3` citations (`1225.9 ms`).
  - **Turn 3 (Absent Tokyo bill):** Returned explicit grounded refusal (`Insufficient information in the supplied documents.`).
- **Shared Checks (`evidence/02_shared_chains_memory_agent_check.txt`):** `5` chains + `5`-turn memory (`recall=1.0`) + `3` ReAct agent tasks (`calculator`, `web_search_stub`, hybrid).

## 4. Run Commands & Tests

```powershell
# Run end-to-end W6D5 live evaluation pipeline
.venv\Scripts\python.exe -m W6D5.src.main

# Launch polished Streamlit Document Chatbot UI
.venv\Scripts\python.exe -m streamlit run weekly-activities/W6D5/src/app.py

# Run W6D5 tests (including Streamlit AppTest)
.venv\Scripts\python.exe -m pytest -v weekly-activities/W6D5/tests
```

- **Test Result:** `2 passed` (`0` warnings, `tests/test_w6d5.py`, including Streamlit `AppTest`).
- **Artifacts:** [`reports/w6d5_chatbot_report.md`](reports/w6d5_chatbot_report.md), [`evidence/01_chatbot_rag_followup_qa.txt`](evidence/01_chatbot_rag_followup_qa.txt), [`evidence/02_shared_chains_memory_agent_check.txt`](evidence/02_shared_chains_memory_agent_check.txt), [`evidence/03_final_week6_pytest.txt`](evidence/03_final_week6_pytest.txt).


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W6D5.html`](evidence/CIA_review_W6D5.html) and [`evidence/CIA_review_W6D5.png`](evidence/CIA_review_W6D5.png).
- **Verified Automated Suite:** `2 passed` (`pytest -v weekly-activities/W6D5/tests`, `0` warnings, includes `AppTest`).
- **Pending Manual Evidence:** VS Code & Streamlit UI screenshots (`evidence/`) and external CIA mentor interactions (`evidence/W6D5_CIA_review_requests.md`).
