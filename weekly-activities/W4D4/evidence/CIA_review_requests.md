# W4D4 — CIA Review Request Prompts (Full Stack Mentor Mode)

> Prepared prompts for manual submission in the Cynaris Intelligent Assistant (CIA) portal. Do not fabricate responses or mark interactions completed until genuine portal sessions occur.

## Interaction 1 — Initial Code & Enhancement Skeleton Review Prompt

```text
Switch to Full Stack Mentor Mode. Please review my Week 4 Day 4 (W4D4) Day 1 Enhancement submission in `weekly-activities/W4D4/` before committing:

1. `Enhancement` Skeleton Interface (`src/enhancement.py`):
   - Preserves `__init__(model_path='models/tuned_model.pkl')`, `preprocess(data)`, `run(input_data)`, and `evaluate()`.
   - Reuses `W4D2/models/tuned_model.pkl` (`Pipeline` with `RandomForestClassifier`) and `W4D3/src/rag_pipeline.py` (via isolated `importlib` loading, avoiding any `src` package collision or duplication).
2. Day 1 Foundation vs Pending TODOs (`docs/day1_architecture.md`):
   - Implements Subtask 1 structured metadata ingestion (`week_id`, `module_name`, `doc_type`, `section_header`, `file_path`; `69` chunks), Subtask 2a metadata predicate validation + empty-filter fallback, and 3-variant multi-query generation (live `ChatOllama` + deterministic offline fallback).
   - Explicitly marks Subtask 2b (weighted RRF + citation verifier) and Subtask 3 (20-question golden Q&A ablation) as pending `TODO` items.
3. Verification & Hygiene:
   - Smoke test loads `Pipeline (RandomForestClassifier)`, confirms 5-record W4D2 tabular compatibility and W4D3 baseline RAG compatibility (`6/6` chunks) inside clean `TemporaryDirectory(ignore_cleanup_errors=True)` stores (zero temp DBs committed).
   - `pytest`: 5/5 passed (`0` warnings); `src.data_validation`: 4/4 passed; notebook `enhancement_day1_skeleton.ipynb`: 3 cells (`2` code cells, `0` errors).

Please critically review skeleton boundaries, fallback safety, metadata schema validation, and test coverage before commit.
```

## Interaction 2 — Follow-Up Verification Prompt (Use After Addressing Interaction 1 Feedback)

```text
Follow-up review of `weekly-activities/W4D4/` after addressing Interaction 1 feedback. Re-check `src/enhancement.py`, `src/main.py`, `tests/test_w4d4.py`, `docs/day1_architecture.md`, and `README.md`, and provide a final commit-readiness verdict.
```
