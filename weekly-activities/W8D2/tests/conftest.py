"""Shared offline test fixtures for W8D2 RAG + Ragas evaluation tests."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable


class DeterministicHashEmbeddings(Embeddings):
    """Lightweight offline bag-of-words projection embedding for fast unit tests."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        for raw_tok in text.lower().split():
            tok = raw_tok.strip(".,:;!?()[]{}\"'`")
            if not tok:
                continue
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of passages deterministically."""
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string deterministically."""
        return self._embed(text)


class EchoContextRunnable(Runnable[Any, AIMessage]):
    """Minimal runnable mimicking ChatOllama returning deterministic grounded text."""

    def invoke(self, input_value: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        text = str(input_value)
        first_line = next((line.strip() for line in text.splitlines() if line.strip()), "Grounded test answer.")
        return AIMessage(content=f"Grounded response based on context: {first_line[:120]}")


@pytest.fixture()
def offline_embeddings() -> DeterministicHashEmbeddings:
    """Provide deterministic hash embeddings without contacting Ollama."""
    return DeterministicHashEmbeddings()


@pytest.fixture()
def offline_llm() -> EchoContextRunnable:
    """Provide deterministic mock LLM runnable without contacting Ollama."""
    return EchoContextRunnable()
