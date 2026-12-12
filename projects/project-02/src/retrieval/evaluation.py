"""Deterministic retrieval evaluation metrics and dataset evaluation helpers.

Metrics implemented in this module:
- **Precision@K**: Fraction of the top-``K`` unique retrieved document IDs that
  are relevant, computed as ``|unique(retrieved[:K]) ∩ relevant| / K``.
  Returns ``0.0`` if no retrieved IDs match or ``retrieved_ids`` is empty.
- **Recall@K**: Fraction of all ground-truth relevant document IDs appearing in
  the top-``K`` retrieved results, computed as
  ``|unique(retrieved[:K]) ∩ relevant| / |relevant|``.
  When ``relevant_ids`` is empty, Recall@K safely returns ``0.0`` instead of
  raising a zero-division error.
- **Mean Reciprocal Rank (MRR)**: Mean across queries of ``1 / rank`` where
  ``rank`` (1-indexed) is the position of the first relevant document ID within
  the evaluated results (or ``0.0`` if no relevant document is retrieved or
  ``relevant_ids`` is empty).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document

from src.retrieval.retriever import Retriever


@dataclass(frozen=True)
class LabeledQuery:
    """A natural-language evaluation query paired with ground-truth relevant IDs."""

    query: str
    relevant_ids: list[str]

    def __post_init__(self) -> None:
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("LabeledQuery.query must be a non-empty string.")
        _validate_id_sequence(self.relevant_ids, label="LabeledQuery.relevant_ids")


def _validate_k(k: int) -> int:
    """Validate that cutoff K is a positive integer."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}.")
    return k


def _validate_id_sequence(ids: Any, *, label: str) -> list[str]:
    """Validate that ``ids`` is a non-string sequence of non-empty document ID strings."""
    if ids is None or isinstance(ids, (str, bytes)) or not isinstance(ids, Sequence):
        raise ValueError(f"{label} must be a sequence of non-empty string IDs.")

    validated: list[str] = []
    for idx, item in enumerate(ids):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{label}[{idx}] must be a non-empty string.")
        validated.append(item)
    return validated


def _dedupe_preserve_order(ids: Sequence[str]) -> list[str]:
    """Return unique IDs while preserving first-seen rank order."""
    return list(dict.fromkeys(ids))


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float:
    """Compute Precision@K for a single query's retrieved and relevant document IDs.

    Args:
        retrieved_ids: Ordered sequence of retrieved document IDs.
        relevant_ids: Sequence of ground-truth relevant document IDs (may be empty).
        k: Positive integer cutoff rank.

    Returns:
        Precision@K score in ``[0.0, 1.0]``. Returns ``0.0`` when
        ``retrieved_ids`` or ``relevant_ids`` is empty.
    """
    cutoff = _validate_k(k)
    retrieved = _validate_id_sequence(retrieved_ids, label="retrieved_ids")
    relevant = set(_validate_id_sequence(relevant_ids, label="relevant_ids"))

    if not retrieved or not relevant:
        return 0.0

    top_k = _dedupe_preserve_order(retrieved[:cutoff])
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / cutoff


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float:
    """Compute Recall@K for a single query's retrieved and relevant document IDs.

    When ``relevant_ids`` is empty, returns ``0.0`` safely to avoid division by zero.

    Args:
        retrieved_ids: Ordered sequence of retrieved document IDs.
        relevant_ids: Sequence of ground-truth relevant document IDs (may be empty).
        k: Positive integer cutoff rank.

    Returns:
        Recall@K score in ``[0.0, 1.0]``.
    """
    cutoff = _validate_k(k)
    retrieved = _validate_id_sequence(retrieved_ids, label="retrieved_ids")
    relevant = set(_validate_id_sequence(relevant_ids, label="relevant_ids"))

    if not relevant or not retrieved:
        return 0.0

    top_k = _dedupe_preserve_order(retrieved[:cutoff])
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(relevant)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int | None = None,
) -> float:
    """Compute Reciprocal Rank for a single query, optionally capped at rank ``k``.

    Args:
        retrieved_ids: Ordered sequence of retrieved document IDs.
        relevant_ids: Sequence of ground-truth relevant document IDs (may be empty).
        k: Optional positive integer cutoff rank. When ``None``, evaluates all
            entries in ``retrieved_ids``.

    Returns:
        ``1.0 / rank`` for the first relevant ID found (1-indexed), or ``0.0`` if
        no relevant document appears (including empty inputs).
    """
    cutoff = _validate_k(k) if k is not None else None
    retrieved = _validate_id_sequence(retrieved_ids, label="retrieved_ids")
    relevant = set(_validate_id_sequence(relevant_ids, label="relevant_ids"))

    if not retrieved or not relevant:
        return 0.0

    candidates = _dedupe_preserve_order(retrieved[:cutoff] if cutoff is not None else retrieved)
    for rank, doc_id in enumerate(candidates, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(
    retrieved_lists: Sequence[Sequence[str]],
    relevant_lists: Sequence[Sequence[str]],
    k: int | None = None,
) -> float:
    """Compute Mean Reciprocal Rank (MRR) across multiple queries.

    Args:
        retrieved_lists: Sequence of retrieved document ID lists (one per query).
        relevant_lists: Sequence of relevant document ID lists (one per query).
        k: Optional positive integer cutoff rank.

    Returns:
        Arithmetic mean of per-query reciprocal ranks in ``[0.0, 1.0]``.

    Raises:
        ValueError: If inputs are empty, malformed, or differ in length.
    """
    if k is not None:
        _validate_k(k)
    if (
        isinstance(retrieved_lists, (str, bytes))
        or isinstance(relevant_lists, (str, bytes))
        or not isinstance(retrieved_lists, Sequence)
        or not isinstance(relevant_lists, Sequence)
        or not retrieved_lists
    ):
        raise ValueError("retrieved_lists and relevant_lists must be non-empty sequences.")
    if len(retrieved_lists) != len(relevant_lists):
        raise ValueError(
            "retrieved_lists and relevant_lists must have the same number of queries."
        )

    scores = [
        reciprocal_rank(retrieved, relevant, k=k)
        for retrieved, relevant in zip(retrieved_lists, relevant_lists)
    ]
    return sum(scores) / len(scores)


def default_doc_id_extractor(document: Document) -> str:
    """Extract a document identifier from LangChain ``Document`` metadata."""
    if not isinstance(document, Document):
        raise ValueError("Expected a LangChain Document instance.")
    metadata = document.metadata or {}
    for key in ("doc_id", "id", "source"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value
    raise ValueError(
        "Document metadata must include a non-empty 'doc_id', 'id', or 'source' field."
    )


def evaluate_predictions(
    queries: Sequence[LabeledQuery],
    retrieved_ids_per_query: Sequence[Sequence[str]],
    k: int = 3,
) -> dict[str, Any]:
    """Evaluate precomputed retrieved IDs against a labelled query dataset.

    Args:
        queries: Non-empty sequence of :class:`LabeledQuery` entries.
        retrieved_ids_per_query: Sequence of retrieved document ID lists matching
            ``queries`` in length and order.
        k: Positive integer cutoff rank.

    Returns:
        Dictionary with aggregate ``precision_at_k``, ``recall_at_k``, ``mrr``,
        ``k``, ``num_queries``, and ``per_query`` breakdown.

    Raises:
        ValueError: If ``k`` is invalid or ``queries`` / ``retrieved_ids_per_query``
            are empty, malformed, or mismatched in length.
    """
    cutoff = _validate_k(k)
    if isinstance(queries, (str, bytes)) or not isinstance(queries, Sequence) or not queries:
        raise ValueError("queries must be a non-empty sequence of LabeledQuery items.")
    if (
        isinstance(retrieved_ids_per_query, (str, bytes))
        or not isinstance(retrieved_ids_per_query, Sequence)
        or len(queries) != len(retrieved_ids_per_query)
    ):
        raise ValueError(
            "retrieved_ids_per_query must match queries in length."
        )

    per_query: list[dict[str, Any]] = []
    precisions: list[float] = []
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []

    for idx, (labeled, retrieved) in enumerate(zip(queries, retrieved_ids_per_query)):
        if not isinstance(labeled, LabeledQuery):
            raise ValueError(f"queries[{idx}] must be a LabeledQuery instance.")

        p_score = precision_at_k(retrieved, labeled.relevant_ids, k=cutoff)
        r_score = recall_at_k(retrieved, labeled.relevant_ids, k=cutoff)
        rr_score = reciprocal_rank(retrieved, labeled.relevant_ids, k=cutoff)

        precisions.append(p_score)
        recalls.append(r_score)
        reciprocal_ranks.append(rr_score)
        per_query.append(
            {
                "query": labeled.query,
                "relevant_ids": list(labeled.relevant_ids),
                "retrieved_ids": list(retrieved[:cutoff]),
                "precision_at_k": p_score,
                "recall_at_k": r_score,
                "reciprocal_rank": rr_score,
            }
        )

    count = len(queries)
    return {
        "k": cutoff,
        "num_queries": count,
        "precision_at_k": sum(precisions) / count,
        "recall_at_k": sum(recalls) / count,
        "mrr": sum(reciprocal_ranks) / count,
        "per_query": per_query,
    }


def evaluate_retriever(
    retriever: Retriever,
    queries: Sequence[LabeledQuery],
    k: int = 3,
    id_extractor: Callable[[Document], str] = default_doc_id_extractor,
) -> dict[str, Any]:
    """Run ``retriever.retrieve`` over a labelled dataset and compute IR metrics.

    Args:
        retriever: Initialized :class:`Retriever` instance.
        queries: Non-empty sequence of :class:`LabeledQuery` entries.
        k: Positive integer cutoff rank.
        id_extractor: Callable mapping each retrieved ``Document`` to its string ID.

    Returns:
        Evaluation summary dictionary produced by :func:`evaluate_predictions`.

    Raises:
        ValueError: If ``retriever``, ``queries``, ``k``, or ``id_extractor`` is invalid.
    """
    cutoff = _validate_k(k)
    if retriever is None or not callable(getattr(retriever, "retrieve", None)):
        raise ValueError("retriever must provide a callable retrieve method.")
    if not callable(id_extractor):
        raise ValueError("id_extractor must be callable.")
    if isinstance(queries, (str, bytes)) or not isinstance(queries, Sequence) or not queries:
        raise ValueError("queries must be a non-empty sequence of LabeledQuery items.")

    retrieved_per_query: list[list[str]] = []
    for idx, item in enumerate(queries):
        if not isinstance(item, LabeledQuery):
            raise ValueError(f"queries[{idx}] must be a LabeledQuery instance.")
        docs = retriever.retrieve(item.query, k=cutoff)
        retrieved_per_query.append([id_extractor(doc) for doc in docs])

    return evaluate_predictions(queries, retrieved_per_query, k=cutoff)
