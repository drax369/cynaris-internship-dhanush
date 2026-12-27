"""Persistent Okapi BM25 retriever (zero extra runtime dependencies)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from W8D5.src.ingestion import DocumentChunk

TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Deterministically lowercase and tokenize alphanumeric + underscore words."""
    return TOKEN_PATTERN.findall(text.lower())


class PersistentBM25Index:
    """Okapi BM25 (k1=1.5, b=0.75) with JSON persistence and document removal."""

    def __init__(self, index_path: Path | None = None, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.index_path = Path(index_path) if index_path is not None else None
        self.k1 = k1
        self.b = b
        self._records: dict[str, dict[str, Any]] = {}
        self._doc_freqs: Counter[str] = Counter()
        self._total_len = 0
        if self.index_path is not None and self.index_path.exists():
            self.load()

    @property
    def chunk_count(self) -> int:
        return len(self._records)

    def _rebuild_stats(self) -> None:
        self._doc_freqs.clear()
        total_len = 0
        for rec in self._records.values():
            tokens = rec["tokens"]
            total_len += len(tokens)
            for term in set(tokens):
                self._doc_freqs[term] += 1
        self._total_len = total_len

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Add or update DocumentChunk items and persist index state."""
        added = 0
        for ch in chunks:
            tokens = tokenize(ch.text)
            if ch.chunk_id not in self._records:
                added += 1
            self._records[ch.chunk_id] = {
                "chunk_id": ch.chunk_id,
                "doc_id": ch.doc_id,
                "source": ch.source,
                "file_type": ch.file_type,
                "page_or_section": ch.page_or_section,
                "chunk_index": ch.chunk_index,
                "content_hash": ch.content_hash,
                "text": ch.text,
                "tokens": tokens,
            }
        self._rebuild_stats()
        self.save()
        return added

    def remove_by_doc_id(self, doc_id: str) -> int:
        """Remove all chunks belonging to doc_id and persist updated stats."""
        keys = [cid for cid, rec in self._records.items() if rec["doc_id"] == doc_id]
        for cid in keys:
            del self._records[cid]
        self._rebuild_stats()
        self.save()
        return len(keys)

    def query(self, question: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        """Score stored chunks with Okapi BM25 and return top_k ranked results."""
        q_tokens = tokenize(question)
        n_docs = len(self._records)
        if not q_tokens or n_docs == 0:
            return []

        avg_dl = max(1e-9, self._total_len / n_docs)
        scored: list[dict[str, Any]] = []
        for rec in self._records.values():
            tokens: list[str] = rec["tokens"]
            dl = len(tokens)
            if dl == 0:
                continue
            tf_counts = Counter(tokens)
            score = 0.0
            for term in q_tokens:
                df = self._doc_freqs.get(term, 0)
                if df == 0:
                    continue
                tf = tf_counts.get(term, 0)
                if tf == 0:
                    continue
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append(
                    {
                        "chunk_id": rec["chunk_id"],
                        "doc_id": rec["doc_id"],
                        "source": rec["source"],
                        "file_type": rec["file_type"],
                        "page_or_section": rec["page_or_section"],
                        "chunk_index": rec["chunk_index"],
                        "content_hash": rec["content_hash"],
                        "text": rec["text"],
                        "bm25_score": round(score, 6),
                    }
                )
        scored.sort(key=lambda item: (-item["bm25_score"], item["chunk_id"]))
        return scored[:top_k]

    def save(self) -> None:
        if self.index_path is None:
            return
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "records": list(self._records.values())}
        self.index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> None:
        if self.index_path is None or not self.index_path.exists():
            return
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        self._records = {rec["chunk_id"]: rec for rec in raw.get("records", [])}
        self._rebuild_stats()
