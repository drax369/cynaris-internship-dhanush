# W6D1 Execution Report - LangChain Fundamentals

- **Model:** `llama3.2:3b` via `langchain-ollama` (`ChatOllama`)
- **LCEL Chain Inputs Tested:** `5`
- **ConversationBufferMemory Turns Verified:** `5` (`5` stored turns)
- **Two-Tool Agent Tasks Executed:** `3` (`calculator`, `web_search_stub`)

## Agent Tool Usage Summary

| Task ID | Tools Invoked | Latency (ms) |
|---|---|---:|
| `T1_calculator_budget` | `calculator` | 765.38 |
| `T2_web_stub_lookup` | `web_search_stub` | 859.43 |
| `T3_multi_tool_synthesis` | `calculator, web_search_stub` | 1032.07 |
