"""Unit tests for src.retrieval.evaluation using clearly labelled synthetic examples."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from langchain_core.documents import Document

from src.retrieval.evaluation import (
    LabeledQuery,
    evaluate_predictions,
    evaluate_retriever,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore


def test_perfect_retrieval_metrics() -> None:
    """Synthetic perfect retrieval yields Precision@K=1.0, Recall@K=1.0, MRR=1.0."""
    dataset = [
        LabeledQuery(
            query="Synthetic query: what is ChromaDB?",
            relevant_ids=["synthetic-doc-1", "synthetic-doc-2"],
        )
    ]
    retrieved = [["synthetic-doc-1", "synthetic-doc-2"]]

    report = evaluate_predictions(dataset, retrieved, k=2)

    assert report["k"] == 2
    assert report["num_queries"] == 1
    assert report["precision_at_k"] == pytest.approx(1.0)
    assert report["recall_at_k"] == pytest.approx(1.0)
    assert report["mrr"] == pytest.approx(1.0)


def test_partial_retrieval_metrics() -> None:
    """Synthetic partial match computes exact Precision@K, Recall@K, and rank-based RR."""
    retrieved = ["synthetic-irrelevant", "synthetic-rel-1", "synthetic-other"]
    relevant = ["synthetic-rel-1", "synthetic-rel-2"]

    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(0.5)
    assert reciprocal_rank(retrieved, relevant, k=3) == pytest.approx(0.5)


def test_no_relevant_results_returns_zero_scores() -> None:
    """Retrieved results with zero relevant overlap return 0.0 across all metrics."""
    retrieved = ["synthetic-a", "synthetic-b", "synthetic-c"]
    relevant = ["synthetic-x", "synthetic-y"]

    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(0.0)
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(0.0)
    assert reciprocal_rank(retrieved, relevant, k=3) == pytest.approx(0.0)


def test_empty_retrieved_and_empty_relevant_lists() -> None:
    """Empty retrieved lists and empty relevant-document lists safely return 0.0."""
    assert precision_at_k([], ["synthetic-doc-1"], k=3) == pytest.approx(0.0)
    assert recall_at_k([], ["synthetic-doc-1"], k=3) == pytest.approx(0.0)
    assert reciprocal_rank([], ["synthetic-doc-1"], k=3) == pytest.approx(0.0)

    # Empty ground-truth relevant_ids avoids division by zero and returns 0.0.
    assert precision_at_k(["synthetic-doc-1"], [], k=3) == pytest.approx(0.0)
    assert recall_at_k(["synthetic-doc-1"], [], k=3) == pytest.approx(0.0)
    assert reciprocal_rank(["synthetic-doc-1"], [], k=3) == pytest.approx(0.0)


def test_multiple_queries_aggregation() -> None:
    """Multi-query synthetic evaluation averages Precision@K, Recall@K, and MRR."""
    dataset = [
        LabeledQuery(query="Synthetic Q1", relevant_ids=["doc-a", "doc-b"]),
        LabeledQuery(query="Synthetic Q2", relevant_ids=["doc-c"]),
        LabeledQuery(query="Synthetic Q3", relevant_ids=["doc-d"]),
    ]
    retrieved_per_query = [
        ["doc-a", "doc-x", "doc-b"],  # P@3 = 2/3, R@3 = 1.0, RR = 1.0
        ["doc-y", "doc-c", "doc-z"],  # P@3 = 1/3, R@3 = 1.0, RR = 0.5
        ["doc-x", "doc-y", "doc-z"],  # P@3 = 0.0, R@3 = 0.0, RR = 0.0
    ]

    report = evaluate_predictions(dataset, retrieved_per_query, k=3)
    mrr = mean_reciprocal_rank(
        retrieved_per_query,
        [q.relevant_ids for q in dataset],
        k=3,
    )

    assert report["num_queries"] == 3
    assert report["precision_at_k"] == pytest.approx((2 / 3 + 1 / 3 + 0.0) / 3)
    assert report["recall_at_k"] == pytest.approx((1.0 + 1.0 + 0.0) / 3)
    assert report["mrr"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert mrr == pytest.approx(report["mrr"])


def test_evaluate_retriever_with_mocked_embeddings_and_temp_chroma(tmp_path: Path) -> None:
    """evaluate_retriever runs end-to-end against Retriever + mocked VectorStore."""

    class _MockEmbedding:
        _TERMS = ("chroma", "splitter", "groq")

        def _vec(self, text: str) -> list[float]:
            lowered = text.lower()
            v = [1.0 if term in lowered else 0.0 for term in self._TERMS]
            v.append(0.1)
            norm = math.sqrt(sum(x * x for x in v))
            return [x / norm for x in v]

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [self._vec(t) for t in texts]

        def embed_query(self, text: str) -> list[float]:
            return self._vec(text)

    store = VectorStore(
        embedding_model=_MockEmbedding(),  # type: ignore[arg-type]
        collection_name="synthetic_eval",
        persist_directory=tmp_path / "chroma_eval",
    )
    store.add_documents(
        [
            Document(
                page_content="Chroma vector storage indexes dense embeddings.",
                metadata={"doc_id": "synthetic-chroma"},
            ),
            Document(
                page_content="Text splitter divides long files into chunks.",
                metadata={"doc_id": "synthetic-splitter"},
            ),
        ]
    )
    retriever = Retriever(store)
    synthetic_queries = [
        LabeledQuery(query="How does Chroma store embeddings?", relevant_ids=["synthetic-chroma"]),
        LabeledQuery(query="How does the text splitter work?", relevant_ids=["synthetic-splitter"]),
    ]

    report = evaluate_retriever(retriever, synthetic_queries, k=1)

    assert report["num_queries"] == 2
    assert report["precision_at_k"] == pytest.approx(1.0)
    assert report["recall_at_k"] == pytest.approx(1.0)
    assert report["mrr"] == pytest.approx(1.0)


@pytest.mark.parametrize("bad_k", [0, -1, -5, True, False, "2", 1.5])
def test_invalid_k_raises_value_error(bad_k: object) -> None:
    """Invalid cutoff K values raise ValueError across metric functions."""
    with pytest.raises(ValueError, match="k"):
        precision_at_k(["doc-1"], ["doc-1"], k=bad_k)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="k"):
        recall_at_k(["doc-1"], ["doc-1"], k=bad_k)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="k"):
        reciprocal_rank(["doc-1"], ["doc-1"], k=bad_k)  # type: ignore[arg-type]


def test_malformed_inputs_raise_value_error() -> None:
    """Malformed queries, ID lists, mismatched lengths, and invalid retrievers raise ValueError."""
    with pytest.raises(ValueError):
        LabeledQuery(query="   ", relevant_ids=["doc-1"])

    with pytest.raises(ValueError):
        LabeledQuery(query="Valid query", relevant_ids="doc-1")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        precision_at_k("doc-1", ["doc-1"], k=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        recall_at_k(["doc-1"], [None], k=1)  # type: ignore[list-item]

    with pytest.raises(ValueError):
        mean_reciprocal_rank([], [])

    with pytest.raises(ValueError):
        mean_reciprocal_rank([["doc-1"]], [["doc-1"], ["doc-2"]])

    with pytest.raises(ValueError):
        evaluate_predictions([], [], k=1)

    with pytest.raises(ValueError):
        evaluate_predictions(
            [LabeledQuery(query="Q1", relevant_ids=["doc-1"])],
            [["doc-1"], ["doc-2"]],
            k=1,
        )

    with pytest.raises(ValueError):
        evaluate_retriever(
            None,  # type: ignore[arg-type]
            [LabeledQuery(query="Q1", relevant_ids=["doc-1"])],
            k=1,
        )
