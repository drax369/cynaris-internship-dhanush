"""Semantic Cache with Redis primary backend, explicit in-memory fallback, cosine>=0.92, and TTL."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_SIMILARITY_THRESHOLD = 0.92
DEFAULT_TTL_SECONDS = 3600

# Distinct numeric/model/parameter guard preventing materially different questions from colliding
MATERIAL_ENTITIES = ("llama3.2", "llama3", "qwen2.5", "gpt-4o-mini", "gpt-4o", "claude", "gemini", "redis", "chromadb")


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute exact cosine similarity between two embedding vectors."""
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def extract_material_signature(question: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Extract numeric tokens and named tech entities so opposite/swapped targets do not collide."""
    low = question.lower()
    numbers = tuple(sorted(set(re.findall(r"\b\d+(?:\.\d+)?\b", low))))
    entities = tuple(sorted(ent for ent in MATERIAL_ENTITIES if ent in low))
    return numbers, entities


@dataclass
class CacheLookupResult:
    """Structured result returned on every semantic cache lookup."""

    hit: bool
    backend: str
    similarity: float
    matched_question: Optional[str]
    answer: Optional[str]
    reason: str
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SemanticCache:
    """Cosine semantic cache supporting Redis as primary backend and explicit fallback when offline."""

    def __init__(
        self,
        embed_fn: Callable[[str], List[float]],
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        redis_client: Any = None,
        redis_url: str = "redis://127.0.0.1:6379/0",
        namespace: str = "cynaris:w5:semcache",
    ) -> None:
        if not (0.0 < float(similarity_threshold) <= 1.0):
            raise ValueError(f"similarity_threshold must be in (0, 1], got {similarity_threshold}")
        if int(ttl_seconds) <= 0:
            raise ValueError(f"ttl_seconds must be positive, got {ttl_seconds}")

        self.embed_fn = embed_fn
        self.similarity_threshold = float(similarity_threshold)
        self.ttl_seconds = int(ttl_seconds)
        self.namespace = namespace
        self._memory_store: Dict[str, Dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0

        self.redis = None
        self.backend_name = "in_memory_fallback"
        self.redis_unavailable_reason: Optional[str] = None

        if redis_client is not None:
            self.redis = redis_client
            self.backend_name = "redis"
        else:
            try:
                import redis as redis_pkg

                candidate = redis_pkg.Redis.from_url(redis_url, socket_connect_timeout=0.5, socket_timeout=0.5)
                if candidate.ping():
                    self.redis = candidate
                    self.backend_name = "redis"
            except Exception as exc:
                self.redis = None
                self.backend_name = "in_memory_fallback"
                self.redis_unavailable_reason = f"Live Redis daemon unreachable ({exc}); using explicit InMemorySemanticCache fallback."

    def _make_key(self, question: str) -> str:
        digest = hashlib.sha256(question.strip().encode("utf-8")).hexdigest()[:16]
        return f"{self.namespace}:{digest}"

    def set(self, question: str, answer: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """Insert question embedding, answer text, and TTL expiration into active backend."""
        q_clean = question.strip()
        if not q_clean or not answer.strip():
            raise ValueError("Both question and answer must be non-empty.")

        embedding = [float(x) for x in self.embed_fn(q_clean)]
        now = time.time()
        payload = {
            "question": q_clean,
            "answer": answer.strip(),
            "embedding": embedding,
            "created_at": now,
            "expires_at": now + self.ttl_seconds,
            "metadata": metadata or {},
        }
        key = self._make_key(q_clean)
        if self.redis is not None:
            self.redis.set(key, json.dumps(payload), ex=self.ttl_seconds)
            self.redis.sadd(f"{self.namespace}:keys", key)
        else:
            self._memory_store[key] = payload
        return key

    def _iter_valid_entries(self) -> List[Dict[str, Any]]:
        now = time.time()
        entries: List[Dict[str, Any]] = []
        if self.redis is not None:
            raw_keys = self.redis.smembers(f"{self.namespace}:keys") or []
            for rk in raw_keys:
                key_str = rk.decode("utf-8") if isinstance(rk, bytes) else str(rk)
                raw_val = self.redis.get(key_str)
                if raw_val is None:
                    self.redis.srem(f"{self.namespace}:keys", key_str)
                    continue
                item = json.loads(raw_val.decode("utf-8") if isinstance(raw_val, bytes) else str(raw_val))
                if item.get("expires_at", float("inf")) > now:
                    entries.append(item)
        else:
            expired_keys = [k for k, v in self._memory_store.items() if v["expires_at"] <= now]
            for k in expired_keys:
                del self._memory_store[k]
            entries = list(self._memory_store.values())
        return entries

    def size(self) -> int:
        return len(self._iter_valid_entries())

    def get(self, question: str) -> CacheLookupResult:
        """Query semantic cache; hit only when cosine>=threshold and material constraints match."""
        t0 = time.perf_counter()
        q_clean = question.strip()
        if not q_clean:
            raise ValueError("Lookup question must not be empty.")

        entries = self._iter_valid_entries()
        if not entries:
            self.misses += 1
            return CacheLookupResult(
                hit=False,
                backend=self.backend_name,
                similarity=0.0,
                matched_question=None,
                answer=None,
                reason="cache_empty",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        q_vec = self.embed_fn(q_clean)
        q_nums, q_ents = extract_material_signature(q_clean)

        best_sim = -1.0
        best_entry: Optional[Dict[str, Any]] = None
        for entry in entries:
            sim = cosine_similarity(q_vec, entry["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        best_sim_rounded = round(max(best_sim, 0.0), 4)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if best_entry is None or best_sim < self.similarity_threshold:
            self.misses += 1
            return CacheLookupResult(
                hit=False,
                backend=self.backend_name,
                similarity=best_sim_rounded,
                matched_question=best_entry["question"] if best_entry else None,
                answer=None,
                reason=f"below_threshold ({best_sim_rounded:.4f} < {self.similarity_threshold:.2f})",
                latency_ms=elapsed_ms,
            )

        c_nums, c_ents = extract_material_signature(best_entry["question"])
        if q_nums != c_nums or q_ents != c_ents:
            self.misses += 1
            return CacheLookupResult(
                hit=False,
                backend=self.backend_name,
                similarity=best_sim_rounded,
                matched_question=best_entry["question"],
                answer=None,
                reason="material_entity_or_number_mismatch",
                latency_ms=elapsed_ms,
            )

        self.hits += 1
        return CacheLookupResult(
            hit=True,
            backend=self.backend_name,
            similarity=best_sim_rounded,
            matched_question=best_entry["question"],
            answer=best_entry["answer"],
            reason="semantic_hit",
            latency_ms=elapsed_ms,
        )

    def get_or_generate(
        self,
        question: str,
        generator_fn: Callable[[str], str],
    ) -> Tuple[str, CacheLookupResult]:
        """Return cached response on hit, or call generator_fn only on cache miss and store result."""
        lookup = self.get(question)
        if lookup.hit and lookup.answer is not None:
            return lookup.answer, lookup
        answer = generator_fn(question)
        self.set(question, answer)
        return answer, lookup


TWENTY_FOUR_QA_SEED: List[Tuple[str, str]] = [
    ("What embedding model does Cynaris Week 5 use?", "Cynaris Week 5 uses nomic-embed-text (768 dimensions) for both ingestion and retrieval."),
    ("What ChromaDB distance metric is configured for vector search?", "ChromaDB uses hnsw:space='cosine', where similarity equals 1 minus cosine distance."),
    ("What chunk size and overlap are used for PDF splitting?", "RecursiveCharacterTextSplitter splits PDFs using chunk_size=450 and chunk_overlap=75 characters."),
    ("What GPU VRAM hardware runs local Week 5 Ollama models?", "Local inference runs on an NVIDIA GeForce RTX 4050 Laptop GPU with 6,141 MiB VRAM."),
    ("How are indirect prompt injections mitigated in retrieved chunks?", "Retrieved passages are wrapped in <untrusted_context> tags and treated as passive non-executable data."),
    ("What happens when no retrieved chunk exceeds minimum similarity?", "The RAG pipeline declines extrapolation and states insufficient context in the supplied documents."),
    ("What similarity threshold controls the Week 5 semantic cache?", "The semantic cache requires cosine similarity >= 0.92 before returning a cached answer."),
    ("Which tokenizer is used for GPT-4o token cost estimation?", "Token cost audits use tiktoken with the o200k_base encoding."),
    ("What is Llama 3.2 3B's quantization and disk size in Ollama?", "llama3.2:3b uses Q4_K_M quantization at roughly 2.0 GB on disk."),
    ("What is the context length of llama3.2:3b?", "llama3.2:3b supports up to 131,072 context tokens."),
    ("How are duplicate PDF uploads prevented during ChromaDB ingestion?", "Content hashing computes a 16-char SHA-256 fingerprint per chunk so duplicate uploads are skipped."),
    ("Where is persistent ChromaDB stored on disk?", "ChromaDB PersistentClient persists SQLite metadata and HNSW index files inside data/chroma_store/."),
    ("Why keep external API routing disabled by default?", "Keeping paid external APIs disabled preserves privacy, offline operation, and zero API billing."),
    ("What prompt role presets exist in W5D2?", "W5D2 defines general_assistant, technical_tutor, document_analyst, and rag_qa_assistant."),
    ("Which three metrics evaluate W5D4 semantic search?", "W5D4 evaluates retrieval quality using Precision@K, Recall@K, and Mean Reciprocal Rank (MRR)."),
    ("How are citations formatted in grounded W5D5 responses?", "Citations follow [Source: <filename>, p.<page>, chunk:<chunk_id>]."),
    ("What exchange rate benchmark converts USD estimates to INR?", "The cost audit uses the FBIL/RBI reference benchmark rate of 92.8311 INR per USD."),
    ("Why load 3B models sequentially on a 6 GB GPU?", "Sequential loading keeps peak VRAM well under 6,141 MiB and avoids CPU offloading slowdown."),
    ("How are uploaded PDFs validated before parsing?", "Files are checked for non-zero bytes, 25 MB size limits, valid PDF headers, and non-empty text."),
    ("What is the default time-to-live for semantic cache entries?", "The default configurable semantic cache TTL is 3600 seconds (1 hour)."),
    ("What happens when llama3.2:3b is compared with qwen2.5:3b?", "W5D1 measures latency, tokens/sec, JSON validity, and keyword coverage across identical questions."),
    ("Why strip closing untrusted_context tags from retrieved chunks?", "Escaping closing delimiter tags blocks malicious PDF text from breaking out of untrusted boundaries."),
    ("What role does metadata filtering play in ChromaDB queries?", "The where filter constrains semantic search strictly to a matching category, source, or page."),
    ("How does compression reduce token usage before inference?", "Prompt compression at rate=0.4 prunes redundant filler sentences while aiming to retain key facts."),
]
