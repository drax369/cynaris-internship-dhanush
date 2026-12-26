# W6D3 - LangChain Tools & Agents

## 1. Objective
Extend W6D1's AST-safe `calculator` and explicit `web_search_stub` inside [`src/react_agent.py`](src/react_agent.py) with ReAct Thought/Action -> Observation trace formatting, graceful tool error recovery probes, 3 live agent tasks, and day-level 5-chain/5-turn checks.

## 2. Tool Design & Safety
- **`calculator` (AST allowlisted):** Evaluates safe arithmetic without `eval()`; catches division by zero and arbitrary Python injection expressions cleanly without crashing the agent.
- **`web_search_stub` (Simulated Fixture):** Clearly outputs `[SIMULATED WEB STUB]` markers and explicitly states that live internet calls are not performed.

## 3. Verified Live Execution Results (`llama3.2:3b`)
- **ReAct Agent Tasks (`evidence/01_react_agent_traces.txt`):**
  - `A1_arithmetic_token_cost`: invoked `calculator` (`(1937 - 775) * 2.50 / 1000000 -> 0.002905`, `2681.4 ms`).
  - `A2_web_stub_ollama_facts`: invoked `web_search_stub` (`2116.5 ms`).
  - `A3_hybrid_rag_tool_reasoning`: invoked both `calculator` (`(1 - 0.3101) * 100 -> 68.99`) and `web_search_stub` (`885.0 ms`).
- **Error Probes (`evidence/02_tool_error_handling_and_logs.txt`):** Verified 4 error-handling probes (`divide_by_zero`, `unsafe_code_injection`, `empty_web_query`, `unmatched_web_query`).
- **Shared Day Verification:** `5` chains + `5`-turn memory (`recall=1.0`).

## 4. Run Commands & Tests

```powershell
.venv\Scripts\python.exe -m W6D3.src.main
.venv\Scripts\python.exe -m pytest -v weekly-activities/W6D3/tests
```

- **Test Result:** `2 passed` (`tests/test_w6d3.py`).
- **Artifacts:** [`reports/w6d3_agent_report.md`](reports/w6d3_agent_report.md), [`evidence/01_react_agent_traces.txt`](evidence/01_react_agent_traces.txt), [`evidence/02_tool_error_handling_and_logs.txt`](evidence/02_tool_error_handling_and_logs.txt).


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W6D3.html`](evidence/CIA_review_W6D3.html) and [`evidence/CIA_review_W6D3.png`](evidence/CIA_review_W6D3.png).
- **Verified Automated Suite:** `2 passed` (`pytest -v weekly-activities/W6D3/tests`, `0` warnings).
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W6D3_VSCode_Terminal_Execution.png`) and external CIA mentor interactions (`evidence/W6D3_CIA_review_requests.md`).
