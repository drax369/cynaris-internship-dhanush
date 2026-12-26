# Week 7 Dependency Compatibility Assessment

## 1. Baseline Environment (Audited Before Installations)

- **Repository:** `C:\Users\Dhanush\CYNARIS_INTERNSHIP\cynaris-internship-main`
- **Target Git Branch:** `feat/aiml-W7-dhanush` (branched cleanly from `feat/aiml-W6-dhanush` at `a62af33`)
- **Virtual Environment:** `C:\Users\Dhanush\CYNARIS_INTERNSHIP\cynaris-internship-dhanush\.venv\Scripts\python.exe`
- **Python Version:** `3.11.9`
- **GPU Hardware:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6141 MiB` total VRAM, `5913 MiB` free before workloads)
- **Verified Local Ollama Models (`ollama list`):**
  - `llama3.2:3b` (`2.0 GB`)
  - `qwen2.5:3b` (`1.9 GB`)
  - `nomic-embed-text:latest` (`274 MB`)
  - Additional pre-existing models: `llama3:latest`, `llama3.2:latest`, `qwen2.5:latest`

### Core Baseline Packages Preserved
- `chromadb==1.5.9`
- `langchain==1.7.1`, `langchain-core==1.9.6`, `langchain-ollama==1.2.0`, `langchain-chroma==1.2.0`, `langchain-text-splitters==1.2.0`
- `langgraph==1.3.6` (already installed and compatible for stateful graph orchestration)
- `ollama==0.6.5`, `pydantic==2.14.4`, `pypdf==7.4.2`, `reportlab==5.2.0`, `streamlit==1.69.0`, `pytest==9.2.0`

---

## 2. Dry-Run Compatibility Results (`pip install --dry-run`)

All candidate Week 7 stacks were tested with `pip install --dry-run` before modifying `.venv`:

| Candidate Stack | Result | Version Changes / Notes | Decision |
| :--- | :--- | :--- | :--- |
| `haystack-ai==3.6.0` + `ollama-haystack==7.2.5` | Compatible | Zero downgrades to core packages; adds `openai==3.76.1`, `lazy-imports==1.2.0`, `posthog==8.20.1` | **Installed** |
| `llama-index-core==0.14.26` + `llama-index-llms-ollama==0.12.0` + `llama-index-embeddings-ollama==0.11.0` + `llama-index-vector-stores-chroma==0.7.0` | Compatible | Reuses `chromadb==1.5.9` and `pydantic==2.14.4`; updates `setuptools` `65.5.0 -> 84.2.1` and adds `aiosqlite==0.22.1`, `sqlalchemy==2.1.10`, `nltk==3.10.4` | **Installed** |
| `mlflow==3.19.0` | Compatible | Requires `python-dateutil<3,>=2.7.0` (`4.0.0 -> 2.9.0.post0`); verified compatible with `pandas==3.1.1` (`pip check` clean) | **Installed** |
| `ragas==0.4.4` | Compatible (with caveats) | Installs cleanly with `haystack-ai==3.6.0` (`openai==3.76.1`) and `langchain==1.7.1`; requires configured LLM/embeddings wrapper (cannot auto-run without OpenAI key unless wrapped cleanly with local Ollama) | **Installed** |
| `crewai==1.15.54` | **CONFLICT** | `ResolutionImpossible`: `crewai 1.15.54` requires `openai<3 and >=2.30.0` (and `aiosqlite~=0.21.0`), directly conflicting with `haystack-ai 3.6.0` (`openai>=3.26.0`) | **Excluded** (replaced cleanly in W7D5 with already-installed `langgraph==1.3.6`) |

### Exact Verbatim Conflict Observed
```text
ERROR: Cannot install crewai==1.15.54 and haystack-ai==3.6.0 because these package versions have conflicting dependencies.

The conflict is caused by:
    haystack-ai 3.6.0 depends on openai>=3.26.0
    crewai 1.15.54 depends on openai<3 and >=2.30.0
```

---

## 3. Post-Installation Verification & Runtime Findings

1. **`pip check`:** `No broken requirements found.`
2. **Haystack 3.6.0 / `ollama-haystack 7.2.5` API Notes:**
   - `OllamaGenerator` was removed in `ollama-haystack==7.2.5`; the supported text/chat generation component is `OllamaChatGenerator` paired with `ChatPromptBuilder` (`haystack.dataclasses.ChatMessage`).
   - `haystack.components.readers` (`ExtractiveReader`) is not bundled in `haystack-ai==3.6.0`; generative reading uses `ChatPromptBuilder` + `OllamaChatGenerator`.
   - Importing `haystack` triggers `haystack.telemetry._telemetry.Telemetry()` which creates `~/.haystack/config.yaml`. Inside restricted/sandboxed environments where `USERPROFILE`/`HOME` is read-only, `W7_shared.ollama_client.configure_haystack_runtime()` disables telemetry (`HAYSTACK_TELEMETRY_ENABLED=False`) and provides a safe writable fallback home directory when needed.
3. **Architecture Choice for W7D5 Orchestration:**
   - Instead of forcing `crewai` and breaking `haystack-ai` or downgrading shared `.venv` packages, W7D5 uses installed `langgraph==1.3.6` (`StateGraph`) for multi-step RAG + abstention + evaluation routing alongside `mlflow==3.19.0` (local file tracking URI) and `ragas==0.4.4` (wrapped with `ChatOllama` + `OllamaEmbeddings`, plus deterministic groundedness fallback telemetry if offline).
