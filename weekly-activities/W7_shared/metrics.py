"""Shared IR evaluation metrics (Precision@K, Recall@K, RR) and validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean


@dataclass(frozen=True)
class QueryEvalMetrics:
    """Single-query retrieval evaluation metrics at standard cutoffs."""

    question_id: str
    relevant_sources: list[str]
    retrieved_sources: list[str]
    precision_at_1: float
    precision_at_3: float
    precision_at_5: float
    recall_at_5: float
    reciprocal_rank: float
    latency_ms: float


def deduplicate_ranked_sources(sources: list[str]) -> list[str]:
    """Preserve ranked document order while counting unique source documents once."""
    seen: set[str] = set()
    ordered: list[str] = []
    for src in sources:
        if src not in seen:
            seen.add(src)
            ordered.append(src)
    return ordered


def precision_at_k(retrieved_sources: list[str], relevant_sources: set[str], k: int) -> float:
    """Compute unique-document Precision@K over top-k unique retrieved sources."""
    if k <= 0:
        raise ValueError("k must be positive.")
    ranked = deduplicate_ranked_sources(retrieved_sources)[:k]
    if not ranked:
        return 0.0
    hits = sum(1 for src in ranked if src in relevant_sources)
    return hits / float(len(ranked))


def recall_at_k(retrieved_sources: list[str], relevant_sources: set[str], k: int) -> float:
    """Compute Recall@K over unique retrieved sources in top-k."""
    if k <= 0:
        raise ValueError("k must be positive.")
    if not relevant_sources:
        return 0.0
    ranked = set(deduplicate_ranked_sources(retrieved_sources)[:k])
    hits = len(ranked.intersection(relevant_sources))
    return hits / float(len(relevant_sources))


def reciprocal_rank(retrieved_sources: list[str], relevant_sources: set[str]) -> float:
    """Compute Reciprocal Rank (1/rank of first relevant unique document)."""
    for idx, src in enumerate(deduplicate_ranked_sources(retrieved_sources), start=1):
        if src in relevant_sources:
            return 1.0 / float(idx)
    return 0.0


def evaluate_query_ranking(
    question_id: str,
    retrieved_sources: list[str],
    relevant_sources: list[str],
    latency_ms: float,
) -> QueryEvalMetrics:
    """Compute all Week 7 retrieval metrics for one benchmark query."""
    rel_set = set(relevant_sources)
    return QueryEvalMetrics(
        question_id=question_id,
        relevant_sources=list(relevant_sources),
        retrieved_sources=list(retrieved_sources),
        precision_at_1=round(precision_at_k(retrieved_sources, rel_set, 1), 4),
        precision_at_3=round(precision_at_k(retrieved_sources, rel_set, 3), 4),
        precision_at_5=round(precision_at_k(retrieved_sources, rel_set, 5), 4),
        recall_at_5=round(recall_at_k(retrieved_sources, rel_set, 5), 4),
        reciprocal_rank=round(reciprocal_rank(retrieved_sources, rel_set), 4),
        latency_ms=round(float(latency_ms), 2),
    )


def summarize_metrics(rows: list[QueryEvalMetrics]) -> dict[str, float]:
    """Compute aggregate macro averages across evaluated queries."""
    if not rows:
        return {
            "count": 0.0,
            "mean_precision_at_1": 0.0,
            "mean_precision_at_3": 0.0,
            "mean_precision_at_5": 0.0,
            "mean_recall_at_5": 0.0,
            "mrr": 0.0,
            "mean_latency_ms": 0.0,
        }
    return {
        "count": float(len(rows)),
        "mean_precision_at_1": round(mean(r.precision_at_1 for r in rows), 4),
        "mean_precision_at_3": round(mean(r.precision_at_3 for r in rows), 4),
        "mean_precision_at_5": round(mean(r.precision_at_5 for r in rows), 4),
        "mean_recall_at_5": round(mean(r.recall_at_5 for r in rows), 4),
        "mrr": round(mean(r.reciprocal_rank for r in rows), 4),
        "mean_latency_ms": round(mean(r.latency_ms for r in rows), 2),
    }
