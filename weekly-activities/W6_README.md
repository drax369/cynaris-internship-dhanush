# Cynaris AI/ML Internship - Week 6 Master Project
## LangChain Fundamentals, Memory, Tools, ChromaDB RAG & Document Chatbot (`W6D1`-`W6D5`)

Week 6 builds a unified, deprecation-free **LangChain 1.x + ChromaDB + Ollama** Document Chatbot architecture executed locally on an NVIDIA RTX 4050 Laptop GPU (`6,141 MiB VRAM`, `llama3.2:3b` + `nomic-embed-text`).

---

## 1. Shared Architecture & Technology Choices

- **Cumulative Shared Modules (Zero Code Duplication):**
  - [`W6D1/`](W6D1/): Central environment-driven `llm_config.py` (`OLLAMA_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_EMBED_MODEL`), LCEL `chains.py` (`PromptTemplate | ChatOllama | OutputParser`), deprecation-free `memory.py` (`ConversationBufferMemory` over typed `HumanMessage`/`AIMessage` session lists), safe AST-validated `calculator` & explicitly simulated `web_search_stub` (`tools.py`), and LangChain `create_agent` orchestration (`agent_runner.py`).
  - [`W6D2/`](W6D2/): Extends W6D1 memory cleanly with `MultiSessionMemoryEvaluator` for 5-turn pronoun follow-ups and strict session isolation.
  - [`W6D3/`](W6D3/): Extends W6D1 tools and agent with ReAct Thought/Action -> Observation formatting and 4 error-recovery probes.
  - [`W6D4/`](W6D4/): Persistent `chromadb.PersistentClient` (`hnsw:space='cosine'`) with LangChain `Chroma`, `OllamaEmbeddings(model="nomic-embed-text")`, SHA-256 content deduplication, 20-doc corpus, metadata filtering, PDF ingestion (`pypdf` + `RecursiveCharacterTextSplitter`), and top-3 grounded RAG.
  - [`W6D5/`](W6D5/): `DocumentChatbotService` integrating all prior days plus a polished Streamlit Document Chatbot UI (`W6D5/src/app.py`).
- **Dependency Update:** Added `langchain==1.7.1` (bringing `langgraph==1.3.6` for LangChain 1.x `create_agent`) into `.venv` cleanly with zero downgrades or conflicts across Week 1-5 packages. Avoided deprecated `langchain.chains` / `langchain.memory` tutorials cleanly.

---

## 2. Day-by-Day Deliverables (`W6D1`-`W6D5`)

| Day | Scope | Verified Live Outputs & Unit Tests | Pending Evidence |
|---|---|---|---|
| [**W6D1**](W6D1/) | Chains, `ConversationBufferMemory`, 2-tool Agent | `5` chains, `5` turns, `3` agent tasks; `4 passed` (`0` warnings) | VS Code screenshot, 2 CIA reviews |
| [**W6D2**](W6D2/) | Memory Retention & Cross-Session Isolation | `mean_followup_recall=1.0`, `cross_session_leak=False`, `5` chains + `3` agents; `1 passed` | VS Code screenshot, 2 CIA reviews |
| [**W6D3**](W6D3/) | AST Tools, Stub Search & ReAct Agents | `3` ReAct tasks (`calculator`, `web_search_stub`, hybrid), `4` error probes; `2 passed` | VS Code screenshot, 2 CIA reviews |
| [**W6D4**](W6D4/) | Persistent Cosine ChromaDB & PDF RAG | `25` chunks (`20` docs + `5` PDF), `768-D`, metadata filter, top-3 PDF RAG; `1 passed` | VS Code screenshot, 2 CIA reviews |
| [**W6D5**](W6D5/) | Integrated Document Chatbot + Polished UI | Follow-up RAG, absent refusal, duplicate skip, Streamlit `AppTest` clean; `2 passed` | VS Code + UI screenshots, 2 CIA reviews |

---

## 3. Execution Instructions

```powershell
# Run full Week 6 regression suite (reproducible, zero warnings)
.venv\Scripts\python.exe -m pytest -v weekly-activities/W6D1/tests weekly-activities/W6D2/tests weekly-activities/W6D3/tests weekly-activities/W6D4/tests weekly-activities/W6D5/tests

# Launch W6D5 Integrated Document Chatbot UI (requires local Ollama)
.venv\Scripts\python.exe -m streamlit run weekly-activities/W6D5/src/app.py
```

---

## 4. Limitations, CIA & Screenshot Status

- **Simulated Search Scope:** `web_search_stub` returns explicit `[SIMULATED WEB STUB]` static reference entries rather than live web searches.
- **Reproducible Runtime DBs:** ChromaDB files under `W6D4/data/chroma_store/` and `W6D5/data/chroma_store/` are regenerated deterministically via `python -m W6D4.src.main` / `python -m W6D5.src.main` and are intentionally excluded from publication.
- **Git Publication Status:** `W6D1`-`W6D5` have each been published to `origin/feat/aiml-W6-dhanush` with two commits per day (`documentation/evidence` and `implementation/tests/data`), and local and remote branches are synchronized.
- **Pending Manual Actions:** All `10` genuine CIA Full Stack Mentor Mode interactions (`2` per day in `W6D{1..5}/evidence/W6D{1..5}_CIA_review_requests.md`) and `6` genuine screenshots (`5` VS Code terminal screenshots for `W6D1`-`W6D5` and `1` live Streamlit UI screenshot for `W6D5`) remain explicitly **Pending**.
