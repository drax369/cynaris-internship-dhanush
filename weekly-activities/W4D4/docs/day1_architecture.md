# W4D4 — Enhancement Day 1 Architecture & Subtask Tracking

## 1. Alignment with `W3D5/docs/enhancement_plan.md`

| Plan Subtask | Day 1 Status | Details |
|---|---|---|
| **Subtask 1:** Chunking + Structured Metadata Ingestion (`week_id`, `module_name`, `doc_type`, `section_header`, `file_path`) | **Implemented (Foundation)** | [`build_metadata_chunks`](file:///C:/Users/Dhanush/CYNARIS_INTERNSHIP/cynaris-internship-main/weekly-activities/W4D4/src/enhancement.py) and `Enhancement.initialize_rag_index()` ingest repository Markdown docs into ChromaDB (`cosine`) with validated metadata fields. |
| **Subtask 2a:** Metadata Filter Predicate & Multi-Query Generation Interface | **Implemented (Day 1 Skeleton)** | `Enhancement.validate_metadata_filter()` builds Chroma `where` predicates cleanly with empty-result fallback; `Enhancement.generate_multi_queries()` generates 3 variants via `ChatOllama(llama3.2:latest)` or deterministic offline fallback. |
| **Subtask 2b:** Reciprocal Rank Fusion (RRF) & Citation Grounding Verifier | **TODO (Pending)** | Day 1 merges unique chunks by cosine distance only; weighted RRF ranking (`1/(k+rank)`) and strict claim-citation verification are deferred intentionally. |
| **Subtask 3:** 20-Question Golden Q&A Set & Ablation Benchmark (`Recall@5`, `MRR`) | **TODO (Pending)** | Deferred to next enhancement phase; no synthetic ablation numbers are fabricated here. |

## 2. Preserved `Enhancement` Interface

- `__init__(model_path: str = 'models/tuned_model.pkl')`: Loads `W4D2/models/tuned_model.pkl` via `joblib` while preserving explicit `FileNotFoundError` for invalid custom paths.
- `preprocess(data)`: Validates raw Titanic `DataFrame` predictors compatible with W4D2's `['feature_engineering', 'preprocessor', 'classifier']` pipeline.
- `run(input_data, metadata_filter=None, top_k=3)`: Dispatches seamlessly between W4D2 tabular inference (`pd.DataFrame`) and Day 1 metadata-filtered multi-query retrieval (`str`).
- `evaluate()`: Reports model load status, indexed chunk counts, and explicit implemented vs `todos_pending` status.
