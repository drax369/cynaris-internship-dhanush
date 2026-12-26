"""Leakage-free development calibration sweep for retrieval hyperparameter optimization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

from W8D2.src.corpus_builder import verify_dev_eval_disjointness
from W8D2.src.rag_pipeline import ChromaRAGRunner, RAGConfig
from W8D2.src.ragas_evaluator import compute_deterministic_retrieval_diagnostics

CANDIDATE_RETRIEVAL_GRID: tuple[tuple[str, int, int, int], ...] = (
    ("cand_coarse_1400_k5", 1400, 50, 5),
    ("cand_medium_750_k4", 750, 80, 4),
    ("cand_focused_520_k3", 520, 80, 3),
    ("cand_compact_450_k2", 450, 80, 2),
)


def compute_keyword_recall(records: list[dict[str, Any]], dev_items: list[dict[str, Any]]) -> float:
    """Measure what fraction of expected reference keywords are present in retrieved contexts."""
    if not records:
        return 0.0
    by_id = {item["question_id"]: item for item in dev_items}
    scores: list[float] = []
    for rec in records:
        meta = by_id.get(rec["question_id"], {})
        keywords = [str(k).lower() for k in meta.get("expected_keywords", [])]
        if not keywords:
            continue
        joined = " ".join(rec.get("retrieved_contexts", [])).lower()
        hits = sum(1 for kw in keywords if kw in joined)
        scores.append(hits / len(keywords))
    return round(sum(scores) / max(1, len(scores)), 4)


def run_dev_calibration_sweep(
    raw_dir: Path,
    dev_items: list[dict[str, Any]],
    eval_items: list[dict[str, Any]],
    embed_model: str,
    ollama_url: str,
    embeddings: Embeddings | None = None,
    candidates: tuple[tuple[str, int, int, int], ...] = CANDIDATE_RETRIEVAL_GRID,
) -> dict[str, Any]:
    """Sweep candidate (chunk_size, chunk_overlap, top_k) strictly on dev_items without seeing eval_items.

    Selection score balances source-level Precision@k (55%), Reference Keyword Recall@k (30%),
    and MRR (15%) with deterministic EphemeralClient isolation per candidate.
    """
    disjoint_info = verify_dev_eval_disjointness(dev_items, eval_items)
    sweep_rows: list[dict[str, Any]] = []

    for label, chunk_size, chunk_overlap, top_k in candidates:
        cfg = RAGConfig(
            name=label,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=top_k,
            embed_model=embed_model,
            ollama_url=ollama_url,
        )
        runner = ChromaRAGRunner(
            config=cfg,
            raw_dir=raw_dir,
            persist_dir=None,
            collection_name=f"w8d2_dev_{label}",
            embeddings=embeddings,
        )
        try:
            index_stats = runner.build_index()
            dev_records: list[dict[str, Any]] = []
            for item in dev_items:
                retrieved, retrieval_ms = runner.retrieve(item["question"], top_k=top_k)
                dev_records.append(
                    {
                        "question_id": item["question_id"],
                        "target_doc": item["target_doc"],
                        "retrieved_contexts": [r["content"] for r in retrieved],
                        "retrieved_sources": [r["source"] for r in retrieved],
                        "retrieval_ms": retrieval_ms,
                    }
                )
            det = compute_deterministic_retrieval_diagnostics(dev_records)
            kw_recall = compute_keyword_recall(dev_records, dev_items)
            mean_ret_ms = round(
                sum(float(r["retrieval_ms"]) for r in dev_records) / max(1, len(dev_records)), 2
            )
            objective_score = round(
                0.55 * det["doc_precision_at_k"] + 0.30 * kw_recall + 0.15 * det["mrr"],
                4,
            )
            sweep_rows.append(
                {
                    "candidate": label,
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    "top_k": top_k,
                    "chunk_count": index_stats["chunk_count"],
                    "doc_precision_at_k": det["doc_precision_at_k"],
                    "doc_recall_at_k": det["doc_recall_at_k"],
                    "keyword_recall": kw_recall,
                    "mrr": det["mrr"],
                    "mean_context_chars": det["mean_context_chars"],
                    "mean_retrieval_ms": mean_ret_ms,
                    "objective_score": objective_score,
                }
            )
        finally:
            runner.close()

    winner = max(
        sweep_rows,
        key=lambda r: (r["objective_score"], r["keyword_recall"], r["doc_precision_at_k"], -r["mean_context_chars"]),
    )
    return {
        "disjoint_check": disjoint_info,
        "tuning_split_used": "dev_calibration_qa.json (5 held-out dev questions only)",
        "eval_split_touched": False,
        "candidates": sweep_rows,
        "selected_config": winner,
    }
