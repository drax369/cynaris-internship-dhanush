# W8D2 — RAG Evaluation with Ragas 0.4.4

## 1. Objective

Implement a modular, leakage-safe **LangChain + ChromaDB + local Ollama** RAG evaluation pipeline evaluated across **Faithfulness**, **Answer Relevancy**, **Context Precision**, and **Context Recall** using **Ragas `0.4.4`**, identify the lowest-scoring baseline metric, optimize chunking/retrieval without peeking at the evaluation questions, and compare Baseline vs Optimized results quantitatively.

---

## 2. Project Architecture

- [`src/corpus_builder.py`](src/corpus_builder.py): Generates `8` deterministic engineering reference manuals ([`data/raw/`](data/raw)) plus two strictly disjoint datasets:
  - [`data/eval/dev_calibration_qa.json`](data/eval/dev_calibration_qa.json): `5` calibration questions (`DEV01–DEV05`) used exclusively during candidate retrieval tuning.
  - [`data/eval/ragas_eval_10qa.json`](data/eval/ragas_eval_10qa.json): `10` held-out Ragas evaluation questions (`EVAL01–EVAL10`) kept untouched until Baseline and Optimized evaluation runs.
- [`src/rag_pipeline.py`](src/rag_pipeline.py): `ChromaRAGRunner` using `RecursiveCharacterTextSplitter`, SHA-256 chunk deduplication, Chroma cosine vector indexing (`hnsw:space=cosine`, `nomic-embed-text`), `ChatOllama(llama3.2:3b)` sequential generation, and explicit `unload_ollama_model()` VRAM cleanup between stages.
- [`src/ragas_evaluator.py`](src/ragas_evaluator.py): Ragas `0.4.4` wrapper using `LangchainLLMWrapper(ChatOllama(..., model='qwen2.5:3b', format='json', temperature=0.0, num_ctx=4096))`, `LangchainEmbeddingsWrapper(OllamaEmbeddings('nomic-embed-text'))`, `RunConfig(max_workers=1, timeout=180, max_retries=4)`, `raise_exceptions=False`, and honest `NaN`/warning tracking.
- [`src/optimizer.py`](src/optimizer.py): Sweeps `(chunk_size, chunk_overlap, top_k)` strictly on `dev_calibration_qa.json` (`eval_split_touched=False`).
- [`src/reporting.py`](src/reporting.py): Builds [`data/processed/w8d2_comparison_summary.json`](data/processed/w8d2_comparison_summary.json), 300-DPI charts under [`reports/`](reports), and [`reports/w8d2_ragas_evaluation_report.md`](reports/w8d2_ragas_evaluation_report.md).
- [`src/main.py`](src/main.py): End-to-end experiment entrypoint preserving immutable Baseline JSON prior to dev tuning and Optimized re-evaluation.

---

## 3. Verified Live Experiment Results (`Ragas 0.4.4`)

| Metric | Baseline (`c=1400, k=5`, `10` chunks) | Optimized (`c=450, k=2`, `44` chunks) | Change |
|---|---:|---:|---:|
| **Faithfulness (Lowest Baseline)** | `0.4583` | `0.4000` | `-0.0583` |
| **Answer Relevancy** | `0.6232` (`1 NaN`) | `0.3721` (`0 NaNs`) | `-0.2511` |
| **Context Precision** | `0.9233` | `0.8000` | `-0.1233` |
| **Context Recall** | `0.9300` | `0.9500` | `+0.0200` |
| **Doc Precision@k (Deterministic)** | `0.2600` | `0.7500` | `+0.4900` |
| **MRR (Deterministic)** | `0.8700` | `1.0000` | `+0.1300` |
| **Mean Context Chars / Query** | `4952.7` | `597.9` | `-87.9%` |
| **QA / Ragas Runtime** | `11.21 s` / `418.31 s` | `6.15 s` / `277.12 s` | `-45%` / `-34%` |

### Key Analytical Findings
- **Parser & API Notes:** Ragas `0.4.4` emits deprecation notices for `ragas.metrics` vs `ragas.metrics.collections` (`llm_factory`). Passing `format="json"` and `max_workers=1` kept 39/40 Baseline cells and 40/40 Optimized cells non-NaN; `1` Baseline cell (`EVAL06` Answer Relevancy) logged `Job[21]: OutputParserException` (`StringIO` missing `text`), recorded honestly without substitution.
- **Why Gains & Regressions Occurred Together:** Shrinking `chunk_size` to `450` and `top_k` to `2` tripled deterministic source precision (`0.26 -> 0.75`), raised `Context Recall` (`0.93 -> 0.95`), and cut QA latency by `45%`, **but** trimming mean context to `597.9` chars severed multi-part facts on `EVAL04` & `EVAL05`, triggering conservative `llama3.2:3b` refusals (`0.0` faithfulness/relevancy). Because peeking back at `EVAL01–EVAL10` to alter the dev heuristic would leak held-out feedback, both runs are preserved honestly in [`reports/w8d2_ragas_evaluation_report.md`](reports/w8d2_ragas_evaluation_report.md).

---

## 4. Verification & Run Commands

```powershell
# Lint & offline unit tests (from repository root):
..\cynaris-internship-dhanush\.venv\Scripts\ruff.exe check --config weekly-activities/W8D2/pyproject.toml weekly-activities/W8D2
..\cynaris-internship-dhanush\.venv\Scripts\python.exe -m pytest -v weekly-activities/W8D2/tests

# Live Baseline -> Dev Sweep -> Optimized Ragas run (from weekly-activities/):
cd weekly-activities
..\..\cynaris-internship-dhanush\.venv\Scripts\python.exe -u -m W8D2.src.main
```

- **Ruff Lint (`evidence/02_lint_and_pytest.txt`):** `0` errors.
- **Pytest (`evidence/02_lint_and_pytest.txt`):** `5 passed, 9 warnings in 6.29s` (upstream `ragas.metrics` / `langchain-community` deprecation warnings).

---

## 5. Offline Technical Review & Pending Manual Evidence

- **Offline AI-Assisted Technical Review (`CIA Review — Offline Reference`):** [`evidence/CIA_review_W8D2.html`](evidence/CIA_review_W8D2.html) and [`evidence/CIA_review_W8D2.png`](evidence/CIA_review_W8D2.png) (`Offline AI-Assisted Code Reviewer`; not an external CIA/Grok portal response).
- **VS Code Terminal Screenshot:** Pending manual capture by user (`evidence/W8D2_VSCode_Terminal_Execution.png`).
- **External CIA Mentor Interactions (`x2`):** Prompts staged in [`evidence/W8D2_CIA_review_requests.md`](evidence/W8D2_CIA_review_requests.md); portal submission pending.
