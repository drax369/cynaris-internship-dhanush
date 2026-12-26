# W4D3 — Model Serialisation, Evaluation Metrics & RAG Project

**Assigned RAG Project Title:** *Choose the Right Metrics — RAG Pipeline with LangChain & ChromaDB*

## 1. Model Serialization (`src/serialization_demo.py`)

- **Inspected Source Artifact (`W4D2/models/tuned_model.pkl`):** `2,001,131` bytes, verified magic header `0x80 0x04 0x95...` (**pickle protocol 4** written by uncompressed `joblib.dump`).
- **Comparison (`joblib` vs `pickle` on `179`-row holdout test set):**
  - `joblib (compress=0)`: `2,001,563` bytes (`preds_identical=True`, `max_prob_abs_diff=0.0e+00`)
  - `joblib (compress=3)`: `~520–525 KB` (`~73.8%–74.0%` smaller, `preds_identical=True`, `max_prob_abs_diff=0.0e+00`)
  - `stdlib pickle (HIGHEST_PROTOCOL)`: `1,955,629` bytes (`preds_identical=True`, `max_prob_abs_diff=0.0e+00`)
- **Security Note:** Never deserialize untrusted `.pkl` or `.joblib` files—both execute Python pickle opcodes (`__reduce__`) at load time.

## 2. Holdout Model Evaluation (`src/model_evaluation.py`)

Evaluated `W4D2/models/tuned_model.pkl` (`RandomForestClassifier` inside end-to-end raw-DataFrame `Pipeline`) strictly on the untouched `179`-row holdout partition (`712` train rows never refitted):
- **Accuracy:** `0.7821` | **Precision:** `0.7679` | **Recall:** `0.6232` | **F1:** `0.6880` | **ROC-AUC:** `0.8300`
- **Confusion Matrix (`docs/confusion_matrix.png`):** `TN=97`, `FP=13`, `FN=26`, `TP=43`
- **Full Interpretation:** [`docs/model_performance.md`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D3/docs/model_performance.md)

## 3. Baseline RAG Pipeline (`src/rag_pipeline.py`)

- **Approved Stack Selected:** **LangChain** (`langchain-core`, `langchain-text-splitters`, `langchain-chroma`, `langchain-ollama`), **ChromaDB** (`cosine` persistent store), and local **Ollama** (`llama3.2:latest`)—avoiding redundant framework duplication (`haystack-ai`, `llama-index` omitted intentionally).
- **W4D4 Scope Boundary:** Implements standard single-query dense retrieval (`top_k=3`) and grounded generation only; W4D4 metadata filtering and multi-query retrieval are intentionally deferred.
- **Ingestion & Persistence:** Ingests `3` Markdown evaluation/reference documents (`docs/rag_metrics_reference.md`, `docs/model_performance.md`, `W4D2/models/model_card.md`) → splits into `40` chunks (`chunk_size=450, chunk_overlap=75`) → embeds with deterministic 384-d L2 hashed projections (`LocalDeterministicEmbeddings`) → persists and reloads cleanly from `data/processed/chroma_db` (`40/40` chunks verified).
- **Generation & Offline Limitations:** Uses local `ChatOllama(model="llama3.2:latest")` when Ollama (`127.0.0.1:11434`) is reachable (`ollama_live:llama3.2:latest` verified in notebook execution), and transparently falls back to an extractive chunk-grounded summary inside network-isolated test sandboxes (`extractive_offline_fallback`). No dedicated Ollama embedding model is required offline.

## 4. Verification Commands

```powershell
..\..\.venv\Scripts\python.exe -m src.main
..\..\.venv\Scripts\python.exe -m src.data_validation --execute-notebook
..\..\.venv\Scripts\python.exe -m pytest -v
```


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W4D3.html`](evidence/CIA_review_W4D3.html) and [`evidence/CIA_review_W4D3.png`](evidence/CIA_review_W4D3.png).
- **Verified Automated Suite:** `3 passed` (`pytest -v weekly-activities/W4D3/tests`); `5/5` data validation checks pass.
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W4D3_VSCode_Terminal_Execution.png`) and external CIA portal mentor review interactions.
