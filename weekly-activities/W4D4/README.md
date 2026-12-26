# W4D4 — Enhancement Day 1: Metadata Filtering & Multi-Query RAG Skeleton

## Objective & Scope Boundary

Implements the Day 1 `Enhancement` skeleton aligned with [`W3D5/docs/enhancement_plan.md`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W3D5/docs/enhancement_plan.md), establishing the **Subtask 1** structured metadata schema and **Subtask 2a** metadata-filtering + multi-query retrieval interfaces while leaving full **Reciprocal Rank Fusion (RRF) / citation grounding** (`Subtask 2b`) and the **20-question golden Q&A evaluation ablation** (`Subtask 3`) as explicit `TODO` placeholders.

## Preserved `Enhancement` Interface ([`src/enhancement.py`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D4/src/enhancement.py))

- `__init__(model_path='models/tuned_model.pkl')`: Loads [`W4D2/models/tuned_model.pkl`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D2/models/tuned_model.pkl) (`Pipeline` wrapping `RandomForestClassifier`) via `joblib` while preserving `FileNotFoundError` for invalid custom paths.
- `preprocess(data)`: Validates raw Titanic `DataFrame` predictors compatible with W4D2 (`survived` stripped safely).
- `run(input_data, metadata_filter=None, top_k=3)`: Dispatches cleanly between W4D2 tabular survival inference (`pd.DataFrame`) and Day 1 metadata-filtered multi-query retrieval (`str`, ChromaDB `where` filtering + `ChatOllama(llama3.2:latest)` or deterministic offline fallback + empty-filter safety fallback).
- `evaluate()`: Reports model load readiness, chunk count, implemented Day 1 components, and pending `TODO` items.

## Smoke Test & Compatibility Outputs (`n = 69` Indexed Chunks)

- **Model Load & Tabular Check:** Loaded `Pipeline (RandomForestClassifier)`; `5` raw Titanic rows predicted `[0, 1, 0, 1, 0]`.
- **Metadata Filtering (`week_id='W4D2'`):** Returned `['model_card.md', 'model_card.md', 'model_card.md']` with `retrieved_week_ids=['W4D2', 'W4D2', 'W4D2']`.
- **Multi-Query Generation:** Verified live `ollama_live:llama3.2:latest` 3-query expansion inside [`notebooks/enhancement_day1_skeleton.ipynb`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D4/notebooks/enhancement_day1_skeleton.ipynb) (`3` cells, `2` code cells, `0` errors) and `deterministic_offline_fallback` inside sandboxed CLI/pytest runs.
- **Empty-Filter Fallback & W4D3 Compatibility:** Verified automatic unfiltered fallback on non-existent filter `week_id='NONEXISTENT_WEEK'`, and verified untouched W4D3 baseline RAG reloads cleanly (`6/6` chunks in temp store).
- **Temp DB Hygiene:** All ChromaDB smoke-test stores run inside `TemporaryDirectory(ignore_cleanup_errors=True)` / `tmp_path`, leaving zero temporary databases in the repository.

## Verification Commands

```powershell
..\..\.venv\Scripts\python.exe -m src.main
..\..\.venv\Scripts\python.exe -m src.data_validation --execute-notebook
..\..\.venv\Scripts\python.exe -m pytest -v
```


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W4D4.html`](evidence/CIA_review_W4D4.html) and [`evidence/CIA_review_W4D4.png`](evidence/CIA_review_W4D4.png).
- **Verified Automated Suite:** `5 passed` (`pytest -v weekly-activities/W4D4/tests`); `4/4` data validation checks pass.
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W4D4_VSCode_Terminal_Execution.png`) and external CIA portal mentor review interactions.
