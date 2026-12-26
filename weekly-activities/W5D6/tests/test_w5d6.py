"""W5D6 Unit & Integration Tests covering token cost, compression, semantic cache, Redis mock, and router."""

from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Dict, List

import numpy as np
import pytest

from W5D6.src.cost_tracker import CostTracker
from W5D6.src.prompt_compression import build_approx_2000_token_rag_context, compress_prompt_fallback
from W5D6.src.router import QueryRouter, RoutingRequest
from W5D6.src.semantic_cache import SemanticCache, cosine_similarity
from W5D6.src.token_economics import USD_TO_INR_RATE, calculate_token_cost_usd, count_tokens_o200k


def _toy_embed(text: str) -> List[float]:
    """Deterministic unit-normalized character-3gram vector for fast isolated cache unit tests."""
    vec = np.zeros(64, dtype=np.float64)
    low = text.lower()
    for i in range(max(len(low) - 2, 1)):
        gram = low[i : i + 3]
        bucket = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16) % 64
        vec[bucket] += 1.0
    norm = np.linalg.norm(vec)
    return (vec / norm).tolist() if norm > 0 else vec.tolist()


class InMemoryFakeRedis:
    """Minimal Redis mock implementing set/get/sadd/smembers/srem/ping with TTL expiry."""

    def __init__(self) -> None:
        self.kv: Dict[str, tuple[str, float]] = {}
        self.sets: Dict[str, set[str]] = {}

    def ping(self) -> bool:
        return True

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        exp = time.time() + ex if ex else float("inf")
        self.kv[key] = (value, exp)
        return True

    def get(self, key: str) -> str | None:
        if key not in self.kv:
            return None
        val, exp = self.kv[key]
        if time.time() >= exp:
            del self.kv[key]
            return None
        return val

    def sadd(self, name: str, value: str) -> None:
        self.sets.setdefault(name, set()).add(value)

    def smembers(self, name: str) -> set[str]:
        return set(self.sets.get(name, set()))

    def srem(self, name: str, value: str) -> None:
        if name in self.sets:
            self.sets[name].discard(value)


def test_token_counting_and_pricing_inr_formula() -> None:
    """Verify tiktoken o200k_base counting, USD cost formula, and INR conversion."""
    tokens = count_tokens_o200k("Cynaris W5 RAG cost audit verification test sentence.")
    assert tokens > 5
    res = calculate_token_cost_usd(input_tokens=1_000_000, output_tokens=500_000, input_price_per_1m=2.50, output_price_per_1m=10.00)
    assert res["estimated_input_cost_usd"] == 2.50
    assert res["estimated_output_cost_usd"] == 5.00
    assert res["total_cost_usd"] == 7.50
    assert res["total_cost_inr"] == round(7.50 * USD_TO_INR_RATE, 6)


def test_prompt_compression_approx_2000_tokens() -> None:
    """Verify fallback compressor hits ~0.4 ratio cleanly on ~2000-token context."""
    ctx = build_approx_2000_token_rag_context(target_min_tokens=1900)
    orig_tok = count_tokens_o200k(ctx)
    assert orig_tok >= 1900
    comp_txt, stats = compress_prompt_fallback(ctx, "What VRAM and cosine threshold are used?", target_rate=0.4)
    assert stats["is_fallback"] is True
    assert 0.30 <= stats["achieved_ratio"] <= 0.45
    assert count_tokens_o200k(comp_txt) < orig_tok * 0.5


def test_semantic_cache_redis_mock_threshold_ttl_and_material_guard() -> None:
    """Verify hit/miss, cosine>=0.92, mocked Redis storage, TTL expiration, and number mismatch block."""
    fake_redis = InMemoryFakeRedis()
    cache = SemanticCache(embed_fn=_toy_embed, similarity_threshold=0.92, ttl_seconds=1, redis_client=fake_redis)
    assert cache.backend_name == "redis"

    cache.set("What is the semantic cache cosine threshold 0.92?", "Threshold is 0.92.")
    hit = cache.get("What is the semantic cache cosine threshold 0.92?")
    assert hit.hit is True and hit.similarity >= 0.99

    # Material numeric difference ('0.75' vs '0.92') must NOT return cached 0.92 answer
    trap = cache.get("What is the semantic cache cosine threshold 0.75?")
    assert trap.hit is False

    # TTL expiry clears expired entry cleanly
    time.sleep(1.05)
    after_ttl = cache.get("What is the semantic cache cosine threshold 0.92?")
    assert after_ttl.hit is False


def test_router_privacy_and_external_api_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify external API routing stays disabled by default and sensitive data stays local."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    router = QueryRouter()

    d_cache = router.route(RoutingRequest("r1", "cached?", "factual", 500, cache_eligible_hit=True))
    assert d_cache.selected_target == "semantic_cache"

    d_sens = router.route(RoutingRequest("r2", "secret?", "long_context", 12000, sensitive=True))
    assert d_sens.selected_target == "local:qwen2.5:3b" and d_sens.external_api_allowed is False

    d_long = router.route(RoutingRequest("r3", "big?", "long_context", 12000, sensitive=False))
    assert d_long.selected_target == "local:llama3.2:3b+compression" and d_long.external_api_allowed is False


def test_cost_tracker_aggregation(tmp_path: Path) -> None:
    """Verify request-level logging and summary KPI calculation."""
    tracker = CostTracker(log_jsonl_path=tmp_path / "usage.jsonl")
    tracker.record("llama3.2:3b", input_tokens=800, output_tokens=150, cache_hit=False, compression_enabled=True, latency_ms=420.0)
    tracker.record("semantic_cache", input_tokens=800, output_tokens=150, cache_hit=True, compression_enabled=False, latency_ms=8.0)
    kpis = tracker.summarize()
    assert kpis["total_requests"] == 2
    assert kpis["cache_hit_rate"] == 0.5
    assert kpis["total_input_tokens"] == 800
    assert kpis["actual_local_billed_usd"] == 0.0
    assert kpis["estimated_spend_usd"] > 0.0
    assert pytest.approx(cosine_similarity([1.0, 0.0], [1.0, 0.0]), abs=1e-6) == 1.0
