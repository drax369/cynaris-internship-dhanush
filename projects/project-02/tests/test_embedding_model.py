"""Unit tests for src.ingestion.embedding_model using a mocked SentenceTransformer."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import pytest

import src.ingestion.embedding_model as embedding_module
from src.ingestion.embedding_model import DEFAULT_EMBEDDING_MODEL, EmbeddingModel


class _FakeSentenceTransformer:
    """Lightweight deterministic mock for SentenceTransformer (no network/downloads)."""

    def __init__(self, model_name_or_path: str, device: str | None = None) -> None:
        self.model_name_or_path = model_name_or_path
        self.device = device
        self.dimension = 8
        self.calls: list[dict[str, Any]] = []

    def encode(
        self,
        inputs: list[str],
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = False,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.calls.append(
            {
                "inputs": list(inputs),
                "convert_to_numpy": convert_to_numpy,
                "normalize_embeddings": normalize_embeddings,
                "show_progress_bar": show_progress_bar,
            }
        )
        rows = []
        for text in inputs:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vec = np.array(
                [float(b) + 1.0 for b in digest[: self.dimension]],
                dtype=np.float32,
            )
            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
            rows.append(vec)
        return np.vstack(rows)

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension


@pytest.fixture
def patched_sentence_transformer(monkeypatch: pytest.MonkeyPatch) -> list[_FakeSentenceTransformer]:
    """Patch SentenceTransformer in embedding_model and capture created instances."""
    created: list[_FakeSentenceTransformer] = []

    def _factory(model_name_or_path: str, device: str | None = None) -> _FakeSentenceTransformer:
        instance = _FakeSentenceTransformer(model_name_or_path, device=device)
        created.append(instance)
        return instance

    monkeypatch.setattr(embedding_module, "SentenceTransformer", _factory)
    return created


def test_model_initialization_defaults_and_device_fallback(
    monkeypatch: pytest.MonkeyPatch,
    patched_sentence_transformer: list[_FakeSentenceTransformer],
) -> None:
    """Initializes with default model and selects CUDA when available or CPU fallback."""
    monkeypatch.setattr(embedding_module.torch.cuda, "is_available", lambda: True)
    cuda_model = EmbeddingModel()
    assert cuda_model.model_name == DEFAULT_EMBEDDING_MODEL
    assert cuda_model.device == "cuda"
    assert patched_sentence_transformer[0].model_name_or_path == DEFAULT_EMBEDDING_MODEL
    assert patched_sentence_transformer[0].device == "cuda"

    monkeypatch.setattr(embedding_module.torch.cuda, "is_available", lambda: False)
    cpu_model = EmbeddingModel()
    assert cpu_model.device == "cpu"
    assert patched_sentence_transformer[1].device == "cpu"


def test_embed_documents_returns_list_of_float_lists(
    patched_sentence_transformer: list[_FakeSentenceTransformer],
) -> None:
    """embed_documents returns normalized ordinary Python list[list[float]] outputs."""
    model = EmbeddingModel(device="cpu")
    vectors = model.embed_documents(["First document chunk.", "Second document chunk."])

    assert len(vectors) == 2
    assert type(vectors) is list
    for vec in vectors:
        assert type(vec) is list
        assert len(vec) == model.get_embedding_dimension()
        assert all(type(val) is float for val in vec)
        norm = math.sqrt(sum(val * val for val in vec))
        assert math.isclose(norm, 1.0, rel_tol=1e-5, abs_tol=1e-5)


def test_embed_query_returns_list_of_floats(
    patched_sentence_transformer: list[_FakeSentenceTransformer],
) -> None:
    """embed_query returns a single normalized Python list[float]."""
    model = EmbeddingModel(device="cpu")
    vector = model.embed_query("What is retrieval augmented generation?")

    assert type(vector) is list
    assert len(vector) == model.get_embedding_dimension()
    assert all(type(val) is float for val in vector)
    norm = math.sqrt(sum(val * val for val in vector))
    assert math.isclose(norm, 1.0, rel_tol=1e-5, abs_tol=1e-5)


def test_get_embedding_dimension(
    patched_sentence_transformer: list[_FakeSentenceTransformer],
) -> None:
    """get_embedding_dimension returns the model's positive integer dimension."""
    model = EmbeddingModel(device="cpu")
    dim = model.get_embedding_dimension()
    assert type(dim) is int
    assert dim == 8


def test_query_and_document_embedding_consistency(
    patched_sentence_transformer: list[_FakeSentenceTransformer],
) -> None:
    """Query and document embeddings use the same model and match for identical text."""
    model = EmbeddingModel(device="cpu")
    sample = "ChromaDB stores dense embeddings for semantic retrieval."

    doc_vector = model.embed_documents([sample])[0]
    query_vector = model.embed_query(sample)

    assert len(patched_sentence_transformer) == 1
    assert len(patched_sentence_transformer[0].calls) == 2
    assert query_vector == pytest.approx(doc_vector)


def test_empty_document_list_raises_value_error(
    patched_sentence_transformer: list[_FakeSentenceTransformer],
) -> None:
    """Empty document list raises ValueError."""
    model = EmbeddingModel(device="cpu")
    with pytest.raises(ValueError, match="non-empty list"):
        model.embed_documents([])


@pytest.mark.parametrize("bad_query", ["", "   ", "\n\t"])
def test_empty_query_raises_value_error(
    patched_sentence_transformer: list[_FakeSentenceTransformer],
    bad_query: str,
) -> None:
    """Empty or whitespace-only query raises ValueError."""
    model = EmbeddingModel(device="cpu")
    with pytest.raises(ValueError, match="non-empty string"):
        model.embed_query(bad_query)


def test_invalid_text_inputs_raise_value_error(
    patched_sentence_transformer: list[_FakeSentenceTransformer],
) -> None:
    """Non-string or blank elements in documents/queries raise ValueError."""
    model = EmbeddingModel(device="cpu")

    with pytest.raises(ValueError):
        model.embed_query(None)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        model.embed_query(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        model.embed_documents("not a list")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        model.embed_documents(["valid text", ""])

    with pytest.raises(ValueError):
        model.embed_documents(["valid text", None])  # type: ignore[list-item]

    with pytest.raises(ValueError):
        model.embed_documents(["valid text", 42])  # type: ignore[list-item]


def test_model_loading_error_raises_clear_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model loading failures surface a clear RuntimeError mentioning model_name."""

    def _failing_loader(model_name_or_path: str, device: str | None = None) -> None:
        raise OSError("Simulated offline cache miss")

    monkeypatch.setattr(embedding_module, "SentenceTransformer", _failing_loader)

    with pytest.raises(RuntimeError, match="Failed to load embedding model"):
        EmbeddingModel(model_name="sentence-transformers/all-MiniLM-L6-v2", device="cpu")
