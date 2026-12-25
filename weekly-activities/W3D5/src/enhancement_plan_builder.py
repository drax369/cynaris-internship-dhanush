"""W3D5 Project Task: Generate docs/enhancement_plan.md grounded in results.csv and repo audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd


def build_enhancement_plan(base_dir: Path, results_csv_path: Path) -> Dict[str, Any]:
    """Read verified best score from models/results.csv and generate docs/enhancement_plan.md."""
    results_df = pd.read_csv(results_csv_path)
    roc_rows = results_df[results_df["metric_name"] == "roc_auc"].sort_values("score", ascending=False)
    acc_rows = results_df[results_df["metric_name"] == "accuracy"].sort_values("score", ascending=False)

    best_model = str(roc_rows.iloc[0]["model_name"])
    best_roc_auc = float(roc_rows.iloc[0]["score"])
    best_acc = float(acc_rows.loc[acc_rows["model_name"] == best_model, "score"].iloc[0])

    # Also read W3D4 prior baseline explicitly for clear reference
    baseline_roc = float(
        results_df.loc[
            (results_df["model_name"] == "LogisticRegression_Baseline") & (results_df["metric_name"] == "roc_auc"),
            "score",
        ].iloc[0]
    )

    docs_dir = base_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    plan_path = docs_dir / "enhancement_plan.md"

    plan_md = f"""# Week 4 Enhancement Plan — Metadata-Filtered & Multi-Query RAG Accuracy Upgrade

**Status:** Proposed for Mentor Approval Prior to Week 4 Implementation  
**Audit Note (Repository Ground Truth):** As verified in the Week 3 repository audit, **no RAG functionality currently exists** in this repository (`projects/project-01/` implements PyTorch ResNet50 DAGM 2007 defect detection; `weekly-activities/` W1–W3 cover tabular NumPy/Pandas/Scikit-learn pipelines). This document defines a clean, modular Week 4 architecture blueprint without altering completed Week 1–3 code.

---

## 1. Specific Improvement Goal

Design and implement an accurate, auditable Retrieval-Augmented Generation (RAG) module featuring **metadata filtering** and **multi-query retrieval** to improve retrieval recall and grounded answer accuracy over technical/internship documentation corpora compared to an initial single-query unfiltered dense baseline.

---

## 2. Proposed Technique & Architecture

```text
User Question
   │
   ├─► Multi-Query Generator (3–4 deterministic paraphrases / sub-queries)
   │
   ├─► Metadata Filter Extractor (topic, week_id, source_type, date_range)
   │
   ▼
Hybrid Vector Store + Lexical Retriever (filtered strictly by metadata before top-k)
   │
   ▼
Reciprocal Rank Fusion (RRF) & Deduplication
   │
   ▼
Grounded Synthesis Prompt + Citation Verifier ─► Cited Answer Output
```

- **Metadata Filtering:** Attach structured metadata (`week_id`, `module_name`, `doc_type`, `section_header`, `file_path`) to every document chunk during ingestion so retrieval narrows the search candidate space before cosine scoring.
- **Multi-Query Retrieval:** Generate controlled query reformulations and fuse retrieved chunk IDs with Reciprocal Rank Fusion (RRF) to reduce vocabulary mismatch.
- **Answer Accuracy Guardrail:** Enforce context-only synthesis with inline file-path citations and explicit abstention when retrieved context lacks support.

---

## 3. Observed Baseline Reference (`models/results.csv`)

- **Current Verified Week 3 Best Model Score (`models/results.csv`):**
  - Top Compatible Classifier (`roc_auc`): **`{best_model}`** (`roc_auc = {best_roc_auc:.4f}`, `accuracy = {best_acc:.4f}`) on the `179`-row Titanic holdout split.
  - Prior W3D4 `LogisticRegression_Baseline`: `roc_auc = {baseline_roc:.4f}`.
- **Week 4 RAG Baseline:** Not yet present in the repository (`N/A`); Subtask 3 establishes a reproducible single-query, unfiltered dense retrieval baseline on an offline golden Q&A benchmark before measuring Week 4 improvements.

---

## 4. Target Improvement (Clearly Labeled Estimate)

- **Estimated Retrieval Target *(Estimate, not measured)*:** `+10%` to `+15%` improvement in `Recall@5` and `+0.08` to `+0.12` gain in Mean Reciprocal Rank (`MRR`) over the single-query unfiltered dense baseline on multi-topic technical queries.
- **Estimated Answer Groundedness *(Estimate, not measured)*:** Reduce unsupported statements to `<5%` on the golden benchmark via strict metadata scoping + abstention checks.

---

## 5. Three Implementation Subtasks (< 2 Hours Each)

1. **Subtask 1 — Chunking & Metadata Ingestion Pipeline (~1.5 hours)**
   - Parse repository Markdown/technical docs into overlapping `400`-token chunks with structured metadata (`week_id`, `file_path`, `section`).
   - Persist vector embeddings + metadata index locally without mutating Week 1–3 directories.
2. **Subtask 2 — Metadata-Filtered & Multi-Query Retriever (~1.5 hours)**
   - Implement explicit metadata predicate filtering + 3-variant query expansion with deterministic RRF deduplication (`top_k=5`).
3. **Subtask 3 — Golden Evaluation Set & Automated Ablation (~1.5 hours)**
   - Build a `20`-question benchmark pairing questions with expected source file + section ground truth; run baseline vs metadata-filtered vs multi-query ablations and export JSON/CSV metrics.

---

## 6. New Dependencies & Data Sources

- **Candidate Dependencies (pinned only when Week 4 starts):** `sentence-transformers`, `chromadb` (or `faiss-cpu`), `rank-bm25`, `pydantic`. Keep local CPU execution compatible with the existing Python `3.11.9` `.venv`.
- **Data Sources:** Internal internship technical documentation (`README.md`, `model_card.md`, Week 1–3 notes) plus a newly authored `20`-pair golden Q&A evaluation JSON kept inside Week 4's `data/` folder.

---

## 7. Files Expected to Change (Week 4 Scope Only)

- **New Directory Only:** `weekly-activities/W4D1/` (or dedicated `src/rag/` modules inside Week 4):
  - `src/ingest.py` (chunking + metadata attachment)
  - `src/retriever.py` (metadata filter + multi-query + RRF)
  - `src/rag_pipeline.py` (answer formatting + citation guard)
  - `src/evaluate_rag.py` & `tests/test_rag.py`
- **No modifications** to `W1D1`–`W1D5`, `W2D1`–`W2D5`, `W3D1`–`W3D5`, or `projects/project-01/`.

---

## 8. Evaluation Methodology

- **Retrieval Metrics:** `Recall@5`, `MRR@5`, and `Metadata Filter Precision` computed deterministically on the `20`-question golden evaluation set (`ablation`: Baseline Dense -> +Metadata Filter -> +Multi-Query RRF).
- **Generation / Grounding Metrics:** Exact citation match against source chunk paths + unsupported-claim audit check.

---

## 9. Risks & Fallback Approach

- **Risk 1 — Query Expansion Drift:** Rewritten sub-queries may broaden intent onto wrong modules. **Fallback:** Intersect with inferred `week_id` metadata filter and fall back cleanly to the original normalized query + `BM25` lexical scores if multi-query scores drop below baseline in ablation.
- **Risk 2 — Offline / Rate-Limit Constraints:** External LLM APIs may be throttled or unavailable. **Fallback:** Design the retriever and extractive/local template synthesizer cleanly behind an interface so offline retrieval evaluation (`Recall@5` / `MRR`) runs deterministically without external network calls.
"""
    plan_path.write_text(plan_md, encoding="utf-8")
    return {
        "best_model_observed": best_model,
        "best_roc_auc_observed": best_roc_auc,
        "best_accuracy_observed": best_acc,
        "plan_path": str(plan_path),
    }
