# W6D1 - CIA Full Stack Mentor Mode Review Requests

> **Status:** Genuine CIA portal interactions **Pending**. Do not mark complete until two genuine portal interactions occur.

## Interaction 1 - Architecture, LCEL Chains & LangChain 1.x Memory Compatibility
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please review `weekly-activities/W6D1/src/` (`llm_config.py`, `chains.py`, `memory.py`, `agent_runner.py`):
> 1. Is composing `PromptTemplate | ChatOllama | OutputParser` via modern LCEL and backing `ConversationBufferMemory` with `InMemoryChatMessageHistory` + `RunnableWithMessageHistory` an appropriate deprecation-free design for LangChain 1.x?
> 2. Are environment-based model defaults (`OLLAMA_MODEL`, `OLLAMA_BASE_URL`), structured logging, and input validations cleanly reusable by W6D2-W6D5?

## Interaction 2 - Tool Safety, Testing & Evidence Completeness
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please review `weekly-activities/W6D1/src/tools.py`, `tests/test_w6d1.py`, and `evidence/`:
> 1. Does replacing Python `eval()` with AST node allow-listing in `safe_calculate` safely block arbitrary code execution and division by zero?
> 2. Are all five chain inputs, five conversation turns, and three agent tasks with simulated web-search disclosures sufficiently verified by unit tests and live execution logs?
