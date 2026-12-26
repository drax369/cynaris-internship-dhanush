"""Lightweight container-ready RAG engine using Ollama API with deterministic lexical fallback."""

from __future__ import annotations

import hashlib
import math
import os
import time
from dataclasses import dataclass
from threading import Lock
from typing import Any

import numpy as np
import requests

ABSTENTION_TEXT = "Insufficient evidence in retrieved context."


def chunk_text(text: str, chunk_size: int = 450, chunk_overlap: int = 75) -> list[str]:
    """Split text cleanly into overlapping character windows without breaking dependencies."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if chunk_size <= chunk_overlap:
        raise ValueError("chunk_size must exceed chunk_overlap.")
    chunks: list[str] = []
    start = 0
    step = chunk_size - chunk_overlap
    while start < len(cleaned):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
        start += step
    return chunks


def _hash_embed(text: str, dim: int = 128) -> list[float]:
    """Deterministic local token-hashing embedding used strictly for offline fallback / unit tests."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = [tok.strip(".,:;!?()[]{}\"'").lower() for tok in text.split()]
    for tok in tokens:
        if not tok:
            continue
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        vec[idx] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec.tolist()


@dataclass(frozen=True)
class StoredChunk:
    """Indexed document chunk with normalized dense vector and SHA-256 hash."""

    chunk_id: str
    source: str
    content: str
    content_hash: str
    embedding: list[float]


class ContainerRAGEngine:
    """Standalone thread-safe RAG index designed for containerised FastAPI serving."""

    def __init__(
        self,
        ollama_url: str | None = None,
        chat_model: str | None = None,
        embed_model: str | None = None,
        min_similarity: float = 0.25,
        enable_ollama: bool = True,
        timeout_s: float = 45.0,
    ) -> None:
        self.ollama_url = (ollama_url or os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.chat_model = chat_model or os.environ.get("OLLAMA_CHAT_MODEL", "llama3.2:3b")
        self.embed_model = embed_model or os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        self.min_similarity = float(min_similarity)
        self.enable_ollama = enable_ollama
        self.timeout_s = float(timeout_s)
        self._lock = Lock()
        self._chunks: list[StoredChunk] = []
        self._hashes: set[str] = set()
        self._using_ollama_embeddings: bool | None = None

    def check_ollama_health(self, timeout_s: float = 2.0) -> bool:
        """Check whether the configured Ollama HTTP endpoint responds cleanly."""
        if not self.enable_ollama:
            return False
        try:
            resp = requests.get(f"{self.ollama_url}/api/tags", timeout=timeout_s)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def _embed_texts(self, texts: list[str]) -> tuple[list[list[float]], str]:
        if self.enable_ollama and self.check_ollama_health(timeout_s=1.5):
            try:
                resp = requests.post(
                    f"{self.ollama_url}/api/embed",
                    json={"model": self.embed_model, "input": texts},
                    timeout=self.timeout_s,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    vecs = data.get("embeddings", [])
                    if isinstance(vecs, list) and len(vecs) == len(texts):
                        normalized: list[list[float]] = []
                        for vec in vecs:
                            arr = np.asarray(vec, dtype=np.float32)
                            norm = float(np.linalg.norm(arr))
                            normalized.append((arr / norm).tolist() if norm > 0 else arr.tolist())
                        self._using_ollama_embeddings = True
                        return normalized, f"ollama:{self.embed_model}"
            except requests.RequestException:
                pass
        self._using_ollama_embeddings = False
        return [_hash_embed(t) for t in texts], "local_hash_fallback"

    def ingest_documents(
        self,
        documents: list[dict[str, str]],
        chunk_size: int = 450,
        chunk_overlap: int = 75,
    ) -> dict[str, Any]:
        """Chunk, deduplicate, embed, and store documents cleanly."""
        if not documents:
            raise ValueError("documents must contain at least one item.")

        t0 = time.perf_counter()
        pending_meta: list[tuple[str, str, str, str]] = []
        skipped = 0
        with self._lock:
            existing = set(self._hashes)

        batch_seen: set[str] = set()
        for doc in documents:
            source = str(doc.get("source", "untitled.txt")).strip() or "untitled.txt"
            content = str(doc.get("content", "")).strip()
            if not content:
                continue
            for idx, piece in enumerate(chunk_text(content, chunk_size=chunk_size, chunk_overlap=chunk_overlap), start=1):
                c_hash = hashlib.sha256(f"{source}|{piece}".encode()).hexdigest()
                if c_hash in existing or c_hash in batch_seen:
                    skipped += 1
                    continue
                batch_seen.add(c_hash)
                pending_meta.append((f"{source}#c{idx}_{c_hash[:8]}", source, piece, c_hash))

        backend = "none"
        if pending_meta:
            vectors, backend = self._embed_texts([item[2] for item in pending_meta])
            with self._lock:
                # Clear index if switching embedding dimension cleanly (e.g., hash -> nomic 768-D).
                if self._chunks and len(self._chunks[0].embedding) != len(vectors[0]):
                    self._chunks.clear()
                    self._hashes.clear()
                for (cid, source, piece, c_hash), vec in zip(pending_meta, vectors):
                    if c_hash in self._hashes:
                        skipped += 1
                        continue
                    self._hashes.add(c_hash)
                    self._chunks.append(
                        StoredChunk(
                            chunk_id=cid,
                            source=source,
                            content=piece,
                            content_hash=c_hash,
                            embedding=vec,
                        )
                    )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        with self._lock:
            total = len(self._chunks)
        return {
            "submitted_docs": len(documents),
            "added_chunks": len(pending_meta),
            "skipped_duplicates": skipped,
            "total_chunks": total,
            "embedding_backend": backend,
            "latency_ms": elapsed_ms,
        }

    def query(self, question: str, top_k: int = 3) -> dict[str, Any]:
        """Retrieve top-k chunks and synthesize a grounded answer or abstain safely."""
        clean_q = question.strip()
        if not clean_q:
            raise ValueError("question must not be empty.")

        with self._lock:
            snapshot = list(self._chunks)

        if not snapshot:
            return {
                "question": clean_q,
                "answer": ABSTENTION_TEXT,
                "abstained": True,
                "top_similarity": 0.0,
                "citations": [],
                "backend": "empty_store",
            }

        q_vecs, emb_backend = self._embed_texts([clean_q])
        q_arr = np.asarray(q_vecs[0], dtype=np.float32)

        # Ensure matching vector dimensions if Ollama restarted between ingest and query.
        if len(snapshot[0].embedding) != len(q_arr):
            q_arr = np.asarray(_hash_embed(clean_q, dim=len(snapshot[0].embedding)), dtype=np.float32)
            emb_backend = "local_hash_fallback"

        scored: list[tuple[float, StoredChunk]] = []
        q_tokens = {tok.strip(".,:;!?()[]{}\"'").lower() for tok in clean_q.split() if len(tok) > 2}
        for ch in snapshot:
            vec = np.asarray(ch.embedding, dtype=np.float32)
            cosine = float(np.dot(q_arr, vec)) if vec.shape == q_arr.shape else 0.0
            if math.isnan(cosine):
                cosine = 0.0
            c_tokens = {tok.strip(".,:;!?()[]{}\"'").lower() for tok in ch.content.split()}
            lexical = len(q_tokens.intersection(c_tokens)) / max(1, len(q_tokens))
            blended = round(max(cosine, 0.7 * cosine + 0.3 * lexical), 4)
            scored.append((blended, ch))

        scored.sort(key=lambda item: item[0], reverse=True)
        top_hits = scored[: max(1, top_k)]
        top_score = float(top_hits[0][0]) if top_hits else 0.0

        citations = [
            {
                "chunk_id": ch.chunk_id,
                "source": ch.source,
                "score": round(score, 4),
                "snippet": ch.content[:220],
            }
            for score, ch in top_hits
        ]

        if top_score < self.min_similarity:
            return {
                "question": clean_q,
                "answer": ABSTENTION_TEXT,
                "abstained": True,
                "top_similarity": round(top_score, 4),
                "citations": citations,
                "backend": emb_backend,
            }

        answer, gen_backend = self._synthesize_answer(clean_q, top_hits)
        abstained = ABSTENTION_TEXT.lower() in answer.lower()
        return {
            "question": clean_q,
            "answer": answer,
            "abstained": abstained,
            "top_similarity": round(top_score, 4),
            "citations": citations,
            "backend": f"{emb_backend}+{gen_backend}",
        }

    def _synthesize_answer(self, question: str, top_hits: list[tuple[float, StoredChunk]]) -> tuple[str, str]:
        context_block = "\n\n".join(
            f"[Source: {ch.source}, chunk:{ch.chunk_id}]\n{ch.content}"
            for _, ch in top_hits
        )
        if self.enable_ollama and self.check_ollama_health(timeout_s=1.5):
            try:
                resp = requests.post(
                    f"{self.ollama_url}/api/chat",
                    json={
                        "model": self.chat_model,
                        "stream": False,
                        "options": {"temperature": 0.1, "num_predict": 200, "seed": 42},
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Answer ONLY using the supplied context and cite [Source: <file>, chunk:<id>]. "
                                    f"If unsupported, reply exactly: '{ABSTENTION_TEXT}'"
                                ),
                            },
                            {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {question}"},
                        ],
                    },
                    timeout=self.timeout_s,
                )
                if resp.status_code == 200:
                    text = str((resp.json().get("message") or {}).get("content", "")).strip()
                    if text:
                        return text, f"ollama:{self.chat_model}"
            except requests.RequestException:
                pass

        # Transparent deterministic extractive summary when LLM service is disabled/unreachable.
        top_score, lead_chunk = top_hits[0]
        return (
            f"Extractive fallback match (score={top_score:.4f}) [Source: {lead_chunk.source}, chunk:{lead_chunk.chunk_id}]: "
            f"{lead_chunk.content}"
        ), "extractive_fallback"

    def chunk_count(self) -> int:
        with self._lock:
            return len(self._chunks)
