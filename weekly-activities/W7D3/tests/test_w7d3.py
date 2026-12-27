"""Automated offline tests for W7D3 LlamaIndex indexing, 10 queries, and ChromaVectorStore persistence."""

from __future__ import annotations

import hashlib
from pathlib import Path

from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import MockLLM

from W7D3.src.llamaindex_pipeline import LLAMAINDEX_10_QUERIES, LlamaIndexBenchmarkRunner


class DeterministicHashEmbedding(BaseEmbedding):
    """Lightweight deterministic embedding model for offline LlamaIndex unit tests."""

    embed_dim: int = 32

    @classmethod
    def class_name(cls) -> str:
        return "DeterministicHashEmbedding"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.embed_dim
        for tok in text.lower().split():
            idx = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16) % self.embed_dim
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed(text)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._embed(text)


def test_w7d3_llamaindex_inmemory_and_chroma_persistence_offline(tmp_path: Path) -> None:
    runner = LlamaIndexBenchmarkRunner(
        text_dir=tmp_path / "text_docs",
        chroma_dir=tmp_path / "chroma_store",
        collection_name="test_w7d3_docs",
        llm=MockLLM(max_tokens=32),
        embed_model=DeterministicHashEmbedding(),
    )
    payload = runner.run_all(queries=LLAMAINDEX_10_QUERIES)

    assert payload["corpus"]["text_files"] == 5
    assert payload["corpus"]["persisted_vectors"] >= 5
    assert payload["corpus"]["reloaded_vectors"] == payload["corpus"]["persisted_vectors"]
    assert len(payload["in_memory_results"]) == 10
    assert len(payload["chroma_results"]) == 10
    assert payload["citation_summary"]["chroma_source_hit_rate"] > 0.4
