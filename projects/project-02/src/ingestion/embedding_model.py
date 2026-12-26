"""Embedding model wrapper using Sentence Transformers with CUDA/CPU support."""

from __future__ import annotations

import math
from typing import Any

import torch
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _resolve_device(device: str | None = None) -> str:
    """Select an explicit device or auto-detect CUDA with CPU fallback."""
    if device is not None:
        if not isinstance(device, str) or not device.strip():
            raise ValueError(f"device must be a non-empty string or None, got {device!r}.")
        return device.strip()
    return "cuda" if torch.cuda.is_available() else "cpu"


def _validate_text(text: Any, label: str = "text") -> str:
    """Ensure a single input text is a non-empty, non-whitespace string."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{label} must be a non-empty string.")
    return text


def _to_float_list(vector: Any) -> list[float]:
    """Convert an array-like 1D embedding vector into a list of Python floats."""
    raw = vector.tolist() if hasattr(vector, "tolist") else list(vector)
    return [float(value) for value in raw]


class EmbeddingModel:
    """Wrapper around ``SentenceTransformer`` for generating normalized text embeddings.

    Normalized embeddings (L2 unit vectors) are enabled by default so cosine
    similarity and inner-product distance in vector stores such as ChromaDB behave
    consistently across queries and indexed documents.

    The underlying model is loaded lazily on instantiation (never at module import).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        normalize_embeddings: bool = True,
        device: str | None = None,
    ) -> None:
        """Initialize the SentenceTransformer embedding model.

        Args:
            model_name: Hugging Face / Sentence-Transformers model identifier.
                Defaults to ``"sentence-transformers/all-MiniLM-L6-v2"``.
            normalize_embeddings: Whether to L2-normalize returned embeddings so
                dot product equals cosine similarity. Defaults to ``True``.
            device: Target Torch device (e.g., ``"cuda"`` or ``"cpu"``). When
                ``None``, uses ``"cuda"`` if available and falls back to ``"cpu"``.

        Raises:
            ValueError: If ``model_name`` or ``device`` is invalid.
            RuntimeError: If loading the underlying ``SentenceTransformer`` fails.
        """
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError(f"model_name must be a non-empty string, got {model_name!r}.")

        self.model_name = model_name.strip()
        self.normalize_embeddings = bool(normalize_embeddings)
        self.device = _resolve_device(device)

        try:
            self._model = SentenceTransformer(self.model_name, device=self.device)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model '{self.model_name}' on device '{self.device}': {exc}"
            ) from exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a non-empty list of document texts.

        Args:
            texts: Non-empty list of non-empty text strings to embed.

        Returns:
            A list of embeddings, where each embedding is a Python ``list[float]``.

        Raises:
            ValueError: If ``texts`` is empty, not a list, or contains invalid/empty text.
        """
        if not isinstance(texts, list) or not texts:
            raise ValueError("texts must be a non-empty list of non-empty strings.")

        validated_texts = [_validate_text(item, label=f"texts[{idx}]") for idx, item in enumerate(texts)]

        encoded = self._model.encode(
            validated_texts,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return [_to_float_list(row) for row in encoded]

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding vector for a single search query.

        Uses the same underlying model and normalization settings as
        :meth:`embed_documents` to keep query and document vectors in the same space.

        Args:
            text: Non-empty query string.

        Returns:
            Embedding vector as a Python ``list[float]``.

        Raises:
            ValueError: If ``text`` is not a non-empty string.
        """
        validated_query = _validate_text(text, label="query text")

        encoded = self._model.encode(
            [validated_query],
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        vector = _to_float_list(encoded[0])
        if self.normalize_embeddings and vector:
            # Ensure unit length even if a backend/mock does not normalize internally.
            norm = math.sqrt(sum(v * v for v in vector))
            if norm > 0 and not math.isclose(norm, 1.0, rel_tol=1e-5, abs_tol=1e-5):
                vector = [v / norm for v in vector]
        return vector

    def get_embedding_dimension(self) -> int:
        """Return the dimensionality of embeddings produced by the loaded model.

        Returns:
            Positive integer embedding vector length.

        Raises:
            RuntimeError: If the model does not expose a valid embedding dimension.
        """
        dimension = self._model.get_sentence_embedding_dimension()
        if dimension is None or int(dimension) <= 0:
            raise RuntimeError(
                f"Model '{self.model_name}' did not report a valid embedding dimension."
            )
        return int(dimension)
