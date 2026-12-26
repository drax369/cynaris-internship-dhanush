# Cynaris AI/ML Internship - Week 5 Master Project (`P54`)
## Complete Local RAG Pipeline with LangChain, ChromaDB, Ollama & Cost Optimisation (`W5D1`-`W5D6`)

This Week 5 project delivers a cumulative, locally executable, privacy-preserving Document Question-Answering system built on **Ollama + ChromaDB + LangChain** inside a 6 GB VRAM hardware envelope (`NVIDIA GeForce RTX 4050 Laptop GPU`), accompanied by verifiable cost, caching, compression, routing, and testing layers.

---

## 1. Cumulative Architecture & Data Flow

```mermaid
flowchart LR
    U[User / PDF Upload] --> P[W5D3: PDF Extract & Chunk<br/>pypdf + RecursiveCharacterTextSplitter]
    P --> E[W5D3: Ollama Embeddings<br/>nomic-embed-text 768-D]
    E --> V[(W5D3: Persistent ChromaDB<br/>hnsw:space='cosine')]
    Q[User Question] --> R[W5D6: QueryRouter<br/>Privacy & Cost Rules]
    R -->|Hit >= 0.92| SC[(W5D6: Semantic Cache<br/>Redis + Fallback)]
    R -->|Cache Miss| S[W5D4: SemanticSearchService<br/>top-k + similarity floor + where]
    V --> S
    S --> T[W5D2: Untrusted Boundary Prompt<br/>& Injection Escaping]
    T -->|Optional Compression| C[W5D6: Prompt Compression<br/>ExtractiveSentencePrunerFallback rate=0.4]
    C --> L[W5D1: OllamaClient<br/>llama3.2:3b / qwen2.5:3b]
    T --> L
    L --> UI[W5D5: Cited Answer & Streamlit UI]
    L --> CT[W5D6: CostTracker & Audit XLSX/Dashboard]
```

### Framework Selection Rationale (`LangChain + ChromaDB + Ollama` vs. Haystack / LlamaIndex)
- Standardized cleanly on **LangChain (`langchain-core`, `langchain-chroma`, `langchain-text-splitters`) + ChromaDB (`chromadb`) + Ollama (`llama3.2:3b`, `qwen2.5:3b`, `nomic-embed-text`)** because all packages are verified natively inside `.venv` without dependency bloat.
- Haystack and LlamaIndex were evaluated and intentionally excluded to prevent installing redundant multi-framework abstractions or duplicating identical RAG pipelines.

---

## 2. Daily Milestones (`W5D1`-`W5D6`)

| Day | Module Location | Primary Deliverable | Publication Scope |
|---|---|---|---|
| **W5D1** | [`W5D1/`](W5D1/) | Reusable `OllamaClient`, 5-prompt suite, `llama3.2:3b` vs `qwen2.5:3b` 3-question comparison | `feat: ollama setup - local llm inference` |
| **W5D2** | [`W5D2/`](W5D2/) | 4 role templates, input validation, `<untrusted_context>` injection firewall, strategy comparison | Cumulative W5 prompt module (`W5D2/`) |
| **W5D3** | [`W5D3/`](W5D3/) | Persistent cosine ChromaDB, 24-doc corpus, CRUD/dedup, PDF ingestion & top-3 RAG verification | `feat: chromadb - vector store setup and retrieval` |
| **W5D4** | [`W5D4/`](W5D4/) | `SemanticSearchService`, similarity thresholding, Precision@3/Recall@3/MRR evaluation | Cumulative W5 retrieval module (`W5D4/`) |
| **W5D5** | [`W5D5/`](W5D5/) | End-to-end `LocalDocumentQABot`, multi-PDF evaluation, polished Streamlit Q&A UI | `feat: build local document Q&A bot with Ollama and ChromaDB` |
| **W5D6** | [`W5D6/`](W5D6/) | Token audit XLSX (`o200k_base`), `rate=0.4` fallback compression test, 24-pair Semantic Cache, `CostTracker`, Router & Streamlit Dashboard | `feat: cost optimisation - token audit, semantic cache, and routing` |

---

## 3. Running & Testing

```powershell
# Unified automated unit test suite across W5D1-W5D6 (repo root)
.venv\Scripts\python.exe -m pytest -v weekly-activities/W5D1/tests weekly-activities/W5D2/tests weekly-activities/W5D3/tests weekly-activities/W5D4/tests weekly-activities/W5D5/tests weekly-activities/W5D6/tests

# Launch W5D5 Local Document Q&A UI
.venv\Scripts\python.exe -m streamlit run weekly-activities/W5D5/src/qa_app.py

# Launch W5D6 Cost Optimisation Dashboard
.venv\Scripts\python.exe -m streamlit run weekly-activities/W5D6/src/dashboard_app.py
```
