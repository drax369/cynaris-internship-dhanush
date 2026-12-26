# W8D2 — RAG Evaluation with Ragas 0.4.4 Technical Report

## 1. Executive Summary

This experiment evaluates a **LangChain + ChromaDB + local Ollama** RAG pipeline on **8 engineering reference manuals** (`data/raw/*.md`) using **10 held-out question-answer pairs** (`data/eval/ragas_eval_10qa.json`) evaluated sequentially with **Ragas `0.4.4`**.

- **Immutable Baseline Configuration:** `chunk_size=1400`, `chunk_overlap=50`, `top_k=5` (`10` indexed chunks).
- **Lowest Baseline Metric Identified:** `faithfulness` = **`0.4583`**.
- **Leak-Free Optimization Split:** Candidate configurations were screened strictly on **`dev_calibration_qa.json`** (`5` disjoint questions) — the 10 held-out Ragas questions were never inspected during candidate selection (`eval_split_touched=False`).
- **Optimized Configuration:** `chunk_size=450`, `chunk_overlap=80`, `top_k=2` (`44` indexed chunks).
- **Measured Impact on Targeted Lowest Metric (`faithfulness`):** `0.4583` -> **`0.4`** (changed by `-0.0583` (exposing a genuine small-chunk abstention trade-off)).

---

## 2. Models, Environment & Ragas 0.4.4 API Handling

- **Embedding Model:** `nomic-embed-text` (`768-D`, Chroma cosine space `hnsw:space=cosine`)
- **Generation Model:** `llama3.2:3b` (`num_ctx=4096`, `temperature=0.0`, `keep_alive='5m'` inside batch + explicit `unload_ollama_model()` before judge swap)
- **Ragas Judge LLM:** `qwen2.5:3b` wrapped via `LangchainLLMWrapper(ChatOllama(..., format='json', temperature=0.0, num_ctx=4096, keep_alive='5m'))`
- **Sequential Control:** `RunConfig(max_workers=1, timeout=180, max_retries=4)` with `raise_exceptions=False` and explicit VRAM unloading between generator and judge stages.
- **API & Parser Investigation:** In Ragas `0.4.4`, `from ragas.metrics import ...` emits deprecation warnings favoring `ragas.metrics.collections` (`llm_factory`), while `ragas.evaluate()` runs `Faithfulness`, `AnswerRelevancy`, `ContextPrecision`, and `ContextRecall` cleanly with `LangchainLLMWrapper(..., format='json')`. Baseline judging logged `1` genuine Pydantic parser error (`Job[21]: OutputParserException` on `StringIO` missing `text`), recorded transparently as `1` `NaN` in `baseline_nan_counts={'faithfulness': 0, 'answer_relevancy': 1, 'context_precision': 0, 'context_recall': 0}` (`optimized_nan_counts={'faithfulness': 0, 'answer_relevancy': 0, 'context_precision': 0, 'context_recall': 0}`) without score fabrication.

---

## 3. Baseline vs Optimized Metrics (Exact 10 Held-Out Questions)

| Metric | Baseline (`c=1400, k=5`) | Optimized (`c=450, k=2`) | Absolute Change |
|---|---:|---:|---:|
| **Faithfulness** | 0.4583 | 0.4 | -0.0583 |
| **Answer Relevancy** | 0.6232 | 0.3721 | -0.2511 |
| **Context Precision** | 0.9233 | 0.8 | -0.1233 |
| **Context Recall** | 0.93 | 0.95 | +0.0200 |
| **Doc Precision@k (Det.)** | 0.2600 | 0.7500 | +0.4900 |
| **Doc Recall@k (Det.)** | 1.0000 | 1.0000 | +0.0000 |
| **MRR (Det.)** | 0.8700 | 1.0000 | +0.1300 |
| **Mean Context Chars / Query** | 4952.7 | 597.9 | -4354.8 |

---

## 4. Leak-Free Development Calibration Sweep (`dev_calibration_qa.json`)

To eliminate test-set leakage during optimization, all candidate `(chunk_size, chunk_overlap, top_k)` configurations were benchmarked strictly against the `5` disjoint calibration questions (`DEV01–DEV05`):

| Candidate | chunk_size | chunk_overlap | top_k | Chunks | Doc Prec@k | Keyword Recall | MRR | Mean Ctx Chars | Objective |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cand_coarse_1400_k5` | 1400 | 50 | 5 | 10 | 0.2400 | 1.0000 | 0.8400 | 4549.4 | 0.5580 |
| `cand_medium_750_k4` | 750 | 80 | 4 | 19 | 0.4500 | 1.0000 | 1.0000 | 2103.8 | 0.6975 |
| `cand_focused_520_k3` | 520 | 80 | 3 | 29 | 0.6000 | 1.0000 | 1.0000 | 1115.2 | 0.7800 |
| `cand_compact_450_k2` | 450 | 80 | 2 | 44 | 0.8000 | 1.0000 | 1.0000 | 532.0 | 0.8900 |

**Selected Winner:** `cand_compact_450_k2` (`chunk_size=450`, `chunk_overlap=80`, `top_k=2`).

---

## 5. Timing, Root-Cause Analysis & Honest Limitations

- **Execution Timings:**
  - Baseline: indexing `474.73 ms`, QA generation `11.21 s`, Ragas judging `418.31 s`.
  - Optimized: indexing `384.88 ms`, QA generation `6.15 s`, Ragas judging `277.12 s`.
- **Why Optimization Helped on Retrieval Focus & Latency:** Moving from coarse `1400`-char / `k=5` to `450`-char / `k=2` boosted `Context Recall` (`0.93 -> 0.95`), tripled deterministic `Doc Precision@k` (`0.2600 -> 0.7500`), lifted `MRR` (`0.8700 -> 1.0000`), trimmed context payload by `87.9%` (`4952.7 -> 597.9` chars), cut QA latency by `45%`, and improved clean single-fact Faithfulness on items such as `EVAL01`, `EVAL02`, and `EVAL08`.
- **Why Mean Faithfulness & Answer Relevancy Regressed (`-0.0583` / `-0.2511`):** Shrinking retrieval to `k=2` compact `450`-char chunks severed multi-clause explanations across chunk boundaries (`EVAL04`, `EVAL05`), causing `llama3.2:3b` to emit conservative `"Insufficient evidence in retrieved context."` refusals (`0.0` Faithfulness & `0.0` Answer Relevancy). Moreover, because the dev calibration objective weighted source-level `Doc Precision@k` (`0.55`) without a minimum context-span penalty, it favored ultra-compact `k=2` (`532` dev chars) over `chunk_size=750, k=4` or `chunk_size=520, k=3`. Per experimental hygiene rules, the baseline and held-out outcome were preserved without post-hoc test peeking.
- **Limitations:** Synthetic `8`-manual scope amplifies chunk-boundary splits on multi-part questions; a `3B` generator + `3B` JSON judge prioritizes 6 GB VRAM repeatability over larger 7B+ NLI consistency.

---

## 6. Visualization Artifacts

- [`baseline_vs_optimized_comparison.png`](baseline_vs_optimized_comparison.png)
- [`ragas_per_question_heatmap.png`](ragas_per_question_heatmap.png)
