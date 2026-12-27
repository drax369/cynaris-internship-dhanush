"""Deterministic mock Haystack embedders and generator for fast offline W8D3 tests."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest

from W8D3.src.config import configure_haystack_env

configure_haystack_env()

from haystack import Document, component
from haystack.dataclasses import ChatMessage


def _hash_vec(text: str, dim: int = 96) -> list[float]:
    vec = np.zeros(dim, dtype=np.float32)
    for raw in text.lower().split():
        tok = raw.strip(".,:;!?()[]{}\"'`")
        if not tok:
            continue
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        vec[idx] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec.tolist()


@component
class MockOllamaDocumentEmbedder:
    """Offline Haystack DocumentEmbedder replacement producing normalized hash vectors."""

    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        embedded: list[Document] = []
        for d in documents:
            copied = Document(id=d.id, content=d.content, meta=dict(d.meta), embedding=_hash_vec(d.content or ""))
            embedded.append(copied)
        return {"documents": embedded}


@component
class MockOllamaTextEmbedder:
    """Offline Haystack TextEmbedder replacement matching MockOllamaDocumentEmbedder."""

    @component.output_types(embedding=list[float])
    def run(self, text: str) -> dict[str, list[float]]:
        return {"embedding": _hash_vec(text)}


class MockOllamaChatGenerator:
    """Offline Haystack ChatGenerator returning concise grounded text from prompt context."""

    def run(self, messages: list[ChatMessage], **kwargs: Any) -> dict[str, list[ChatMessage]]:
        prompt_text = messages[-1].text if messages else ""
        snippet = " ".join(prompt_text.split())[:220]
        return {"replies": [ChatMessage.from_assistant(f"Grounded offline answer referencing context: {snippet}")]}


@pytest.fixture()
def mock_embedders() -> tuple[MockOllamaDocumentEmbedder, MockOllamaTextEmbedder]:
    """Provide matched offline document and text embedders."""
    return MockOllamaDocumentEmbedder(), MockOllamaTextEmbedder()


@pytest.fixture()
def mock_generator() -> MockOllamaChatGenerator:
    """Provide deterministic offline Haystack chat generator."""
    return MockOllamaChatGenerator()
