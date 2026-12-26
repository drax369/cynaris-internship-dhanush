# W6D1 - LangChain Fundamentals: Chains & Prompts

## 1. Objective
Establish the modular Week 6 LangChain 1.x foundation: `PromptTemplate -> ChatOllama -> OutputParser` chains, deprecation-free `ConversationBufferMemory` backed by `HumanMessage`/`AIMessage` session lists, AST-safe `calculator` + simulated `web_search_stub` tools, and a LangChain `create_agent` loop.

## 2. Shared Implementation (`src/`)
- [`src/llm_config.py`](src/llm_config.py): Environment-configurable Ollama factory (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_EMBED_MODEL`), health check, and structured logger reused across W6D2-W6D5.
- [`src/chains.py`](src/chains.py): LCEL `PromptTemplate | ChatOllama | OutputParser` helpers tested on 5 distinct inputs (`C1_rag_concept` through `C5_memory_tradeoff`) plus JSON parsing.
- [`src/memory.py`](src/memory.py): Deprecation-free `ConversationBufferMemory` & `ConversationalMemoryChain` (`MessagesPlaceholder`) verified across 5 sequential turns.
- [`src/tools.py`](src/tools.py) & [`src/agent_runner.py`](src/agent_runner.py): AST-allowlisted `calculator` tool, explicitly labelled offline `web_search_stub`, invocation logger, and LangChain 1.7 `create_agent` trace extractor tested on 3 tasks.

## 3. Verified Execution Results (`llama3.2:3b`)
- **Five Chain Inputs (`evidence/01_chain_outputs.txt`):** All 5 inputs completed cleanly (`4713 ms` cold start first call, `844-1130 ms` warm).
- **Five-Turn Memory (`evidence/02_memory_five_turns.txt`):** `5` turns (`10` buffered messages); Turn 5 recalled user `Dhanush`, `RTX 4050`, and `chunk_size 450` / `overlap 75`.
- **Two-Tool Agent (`evidence/03_agent_tool_execution.txt`):**
  - `T1_calculator_budget`: invoked `calculator` (`(6141 - 2048) * 2 -> 8186`, `765.38 ms`).
  - `T2_web_stub_lookup`: invoked `web_search_stub` (`859.43 ms`).
  - `T3_multi_tool_synthesis`: invoked BOTH `calculator` (`450 * 0.15 -> 67.5`) and `web_search_stub` (`RTX 4050 VRAM`) in `1032.07 ms`.

## 4. Run Commands & Tests

```powershell
.venv\Scripts\python.exe -m W6D1.src.main
.venv\Scripts\python.exe -m pytest -v weekly-activities/W6D1/tests
```

- **Test Result:** `4 passed` (`0` warnings, `tests/test_w6d1.py`).
- **Artifacts:** [`reports/w6d1_execution_report.md`](reports/w6d1_execution_report.md), [`evidence/01_chain_outputs.txt`](evidence/01_chain_outputs.txt), [`evidence/02_memory_five_turns.txt`](evidence/02_memory_five_turns.txt), [`evidence/03_agent_tool_execution.txt`](evidence/03_agent_tool_execution.txt).


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W6D1.html`](evidence/CIA_review_W6D1.html) and [`evidence/CIA_review_W6D1.png`](evidence/CIA_review_W6D1.png).
- **Verified Automated Suite:** `4 passed` (`pytest -v weekly-activities/W6D1/tests`, `0` warnings).
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W6D1_VSCode_Terminal_Execution.png`) and external CIA mentor interactions (`evidence/W6D1_CIA_review_requests.md`).
