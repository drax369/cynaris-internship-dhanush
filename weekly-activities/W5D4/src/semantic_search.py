"""Measurable semantic search wrapper over W5D3 ChromaVectorStoreManager with P@K, R@K, and MRR."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional

from W5D3.src.vector_store import ChromaVectorStoreManager


@dataclass(frozen=True)
class RetrievalEvalCase:
    """Single labeled query benchmark item verifying semantic match and metadata filtering."""

    query_id: str
    query: str
    expected_doc_ids: List[str]
    category_filter: Optional[str] = None
    query_type: str = "paraphrase_no_exact_keywords"


class SemanticSearchService:
    """Reusable semantic search engine applying cosine similarity thresholds and metadata filters."""

    def __init__(self, store_manager: ChromaVectorStoreManager, default_threshold: float = 0.25) -> None:
        self.store = store_manager
        self.default_threshold = float(default_threshold)

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_similarity: Optional[float] = None,
        where: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run semantic search, apply similarity cutoff, and return formatted ranked payload."""
        threshold = self.default_threshold if min_similarity is None else float(min_similarity)
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"min_similarity must be in [0.0, 1.0], got {threshold}")

        t0 = time.perf_counter()
        raw_hits = self.store.similarity_search(query=query, top_k=top_k, where=where)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        filtered_hits = [h for h in raw_hits if h["cosine_similarity"] >= threshold]
        for idx, hit in enumerate(filtered_hits, start=1):
            hit["rank"] = idx

        return {
            "query": query,
            "top_k": int(top_k),
            "min_similarity": threshold,
            "where_filter": where,
            "latency_ms": latency_ms,
            "raw_candidate_count": len(raw_hits),
            "returned_count": len(filtered_hits),
            "results": filtered_hits,
        }


def compute_precision_recall_mrr(
    retrieved_doc_ids: List[str],
    expected_doc_ids: List[str],
    k: int,
) -> Dict[str, float]:
    """Compute Precision@K, Recall@K, and Reciprocal Rank on ordered unique retrieved document IDs."""
    dedup_retrieved: List[str] = []
    for doc_id in retrieved_doc_ids:
        if doc_id not in dedup_retrieved:
            dedup_retrieved.append(doc_id)
    top_k_docs = dedup_retrieved[:k]
    expected_set = set(expected_doc_ids)

    if not expected_set:
        # Irrelevant query case: true negative succeeds when nothing passes threshold.
        clean_pass = 1.0 if len(top_k_docs) == 0 else 0.0
        return {"precision_at_k": clean_pass, "recall_at_k": clean_pass, "reciprocal_rank": clean_pass}

    hits = sum(1 for doc_id in top_k_docs if doc_id in expected_set)
    precision = hits / max(len(top_k_docs), 1) if top_k_docs else 0.0
    recall = hits / len(expected_set)
    rr = 0.0
    for rank, doc_id in enumerate(top_k_docs, start=1):
        if doc_id in expected_set:
            rr = 1.0 / rank
            break
    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "reciprocal_rank": round(rr, 4),
    }


def evaluate_retrieval_suite(
    service: SemanticSearchService,
    eval_cases: List[RetrievalEvalCase],
    k: int = 3,
    min_similarity: float = 0.35,
) -> Dict[str, Any]:
    """Compare unfiltered vs metadata-filtered retrieval metrics across labeled semantic benchmark queries."""
    per_query_rows: List[Dict[str, Any]] = []

    for case in eval_cases:
        unfiltered = service.search(case.query, top_k=k, min_similarity=min_similarity, where=None)
        unfiltered_ids = [str(h["metadata"].get("doc_id")) for h in unfiltered["results"]]
        m_unfiltered = compute_precision_recall_mrr(unfiltered_ids, case.expected_doc_ids, k=k)

        where = {"category": case.category_filter} if case.category_filter else None
        filtered = service.search(case.query, top_k=k, min_similarity=min_similarity, where=where)
        filtered_ids = [str(h["metadata"].get("doc_id")) for h in filtered["results"]]
        m_filtered = compute_precision_recall_mrr(filtered_ids, case.expected_doc_ids, k=k)

        per_query_rows.append(
            {
                "query_id": case.query_id,
                "query_type": case.query_type,
                "query": case.query,
                "expected_doc_ids": case.expected_doc_ids,
                "category_filter": case.category_filter,
                "unfiltered_doc_ids": unfiltered_ids,
                "unfiltered_top_similarity": unfiltered["results"][0]["cosine_similarity"] if unfiltered["results"] else 0.0,
                "unfiltered_p_at_k": m_unfiltered["precision_at_k"],
                "unfiltered_r_at_k": m_unfiltered["recall_at_k"],
                "unfiltered_rr": m_unfiltered["reciprocal_rank"],
                "filtered_doc_ids": filtered_ids,
                "filtered_top_similarity": filtered["results"][0]["cosine_similarity"] if filtered["results"] else 0.0,
                "filtered_p_at_k": m_filtered["precision_at_k"],
                "filtered_r_at_k": m_filtered["recall_at_k"],
                "filtered_rr": m_filtered["reciprocal_rank"],
                "latency_ms": filtered["latency_ms"],
            }
        )

    valid_rows = [r for r in per_query_rows if r["expected_doc_ids"]]
    n_valid = max(len(valid_rows), 1)
    summary = {
        "k": k,
        "min_similarity": min_similarity,
        "evaluated_queries": len(per_query_rows),
        "positive_queries": len(valid_rows),
        "unfiltered_macro": {
            "precision_at_k": round(sum(r["unfiltered_p_at_k"] for r in valid_rows) / n_valid, 4),
            "recall_at_k": round(sum(r["unfiltered_r_at_k"] for r in valid_rows) / n_valid, 4),
            "mrr": round(sum(r["unfiltered_rr"] for r in valid_rows) / n_valid, 4),
        },
        "filtered_macro": {
            "precision_at_k": round(sum(r["filtered_p_at_k"] for r in valid_rows) / n_valid, 4),
            "recall_at_k": round(sum(r["filtered_r_at_k"] for r in valid_rows) / n_valid, 4),
            "mrr": round(sum(r["filtered_rr"] for r in valid_rows) / n_valid, 4),
        },
        "per_query": per_query_rows,
    }
    return summary
