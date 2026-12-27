"""Hybrid Dense + BM25 Reciprocal Rank Fusion (RRF) retriever with deduplication."""

from __future__ import annotations

from typing import Any

from W8D5.src.bm25_retriever import PersistentBM25Index
from W8D5.src.config import W8D5Settings
from W8D5.src.vector_store import PersistentKnowledgeStore


class HybridRetriever:
    """Combines Chroma dense cosine search and Okapi BM25 via RRF."""

    def __init__(
        self,
        vector_store: PersistentKnowledgeStore,
        bm25_index: PersistentBM25Index,
        settings: W8D5Settings,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.settings = settings

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        mode: str = "hybrid",
    ) -> list[dict[str, Any]]:
        """Retrieve, deduplicate, and fuse evidence chunks with normalized citation labels."""
        k = top_k or self.settings.top_k
        pool_k = max(k * 2, 6)
        normalized_mode = mode.lower().strip()
        if normalized_mode not in {"hybrid", "dense", "bm25"}:
            raise ValueError(f"Unsupported retrieval mode '{mode}'. Use hybrid, dense, or bm25.")

        dense_hits = (
            self.vector_store.query_dense(question, top_k=pool_k)
            if normalized_mode in {"hybrid", "dense"}
            else []
        )
        bm25_hits = (
            self.bm25_index.query(question, top_k=pool_k)
            if normalized_mode in {"hybrid", "bm25"}
            else []
        )

        merged: dict[str, dict[str, Any]] = {}
        rrf_k = self.settings.rrf_k

        for rank, item in enumerate(dense_hits, start=1):
            key = item["content_hash"] or item["chunk_id"]
            entry = merged.setdefault(
                key,
                {
                    **item,
                    "dense_rank": None,
                    "bm25_rank": None,
                    "dense_similarity": 0.0,
                    "bm25_score": 0.0,
                    "rrf_score": 0.0,
                },
            )
            entry["dense_rank"] = rank
            entry["dense_similarity"] = item["dense_similarity"]
            entry["rrf_score"] += self.settings.dense_weight / (rrf_k + rank)

        for rank, item in enumerate(bm25_hits, start=1):
            key = item["content_hash"] or item["chunk_id"]
            entry = merged.setdefault(
                key,
                {
                    **item,
                    "dense_rank": None,
                    "bm25_rank": None,
                    "dense_similarity": 0.0,
                    "bm25_score": 0.0,
                    "rrf_score": 0.0,
                },
            )
            entry["bm25_rank"] = rank
            entry["bm25_score"] = item["bm25_score"]
            entry["rrf_score"] += self.settings.bm25_weight / (rrf_k + rank)

        ranked = sorted(
            merged.values(),
            key=lambda x: (-x["rrf_score"], -x["dense_similarity"], -x["bm25_score"], x["chunk_id"]),
        )[:k]

        for idx, item in enumerate(ranked, start=1):
            item["rank"] = idx
            item["rrf_score"] = round(float(item["rrf_score"]), 6)
            item["citation"] = f"[Source: {item['source']}, {item['page_or_section']}]"
        return ranked
