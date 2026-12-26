# W4D3 — CIA Review Request Prompts (Full Stack Mentor Mode)

> Prepared prompts for manual submission in the Cynaris Intelligent Assistant (CIA) portal. Do not fabricate responses or mark interactions completed until genuine mentor sessions occur.

## Interaction 1 — Initial Code & RAG Architecture Review Prompt

```text
Switch to Full Stack Mentor Mode. Please review my Week 4 Day 3 (W4D3) submission in `weekly-activities/W4D3/` before committing:

1. Serialization (`src/serialization_demo.py`):
   - Verified `W4D2/models/tuned_model.pkl` binary header (`pickle protocol 4`, `2,001,131` bytes written by uncompressed `joblib.dump`).
   - Compared `joblib (compress=0)`, `joblib (compress=3, ~74% smaller)`, and stdlib `pickle` (`0.0e+00` max probability diff across all 179 test rows) and documented pickle deserialization security risks.
2. Evaluation (`src/model_evaluation.py`, `docs/model_performance.md`, `docs/confusion_matrix.png`):
   - Untouched 179-row holdout metrics: Accuracy `0.7821`, Precision `0.7679`, Recall `0.6232`, F1 `0.6880`, ROC-AUC `0.8300` (`TN=97, FP=13, FN=26, TP=43`), honestly comparing CV (`0.8835`) vs holdout (`0.8300` vs W3D4 `0.8465`).
3. Baseline RAG Pipeline (`src/rag_pipeline.py`):
   - Uses LangChain + ChromaDB (`cosine`) + Ollama (`llama3.2:latest`) without framework duplication or premature W4D4 metadata-filtering/multi-query features.
   - Ingests 3 metric/model Markdown docs (`40` chunks), persists & reloads from `data/processed/chroma_db`, and verifies both live Ollama generation (`ollama_live:llama3.2:latest` in notebook) and deterministic offline fallback in sandboxed tests.
4. Verification:
   - `pytest`: 3/3 passed (`0` warnings); `src.data_validation --execute-notebook`: 5/5 passed; notebook: 4 cells (`3` code cells, `0` errors).

Please critically review serialization security/tradeoffs, evaluation interpretation, LangChain/ChromaDB persistence hygiene, and test coverage before commit.
```

## Interaction 2 — Follow-Up Verification Prompt (Use After Addressing Interaction 1 Feedback)

```text
Follow-up review of `weekly-activities/W4D3/` after addressing Interaction 1 feedback. Re-check `src/serialization_demo.py`, `src/model_evaluation.py`, `src/rag_pipeline.py`, `docs/model_performance.md`, `tests/test_w4d3.py`, and `README.md`, and provide a final commit-readiness verdict.
```
