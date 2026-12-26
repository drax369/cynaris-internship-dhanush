"""Privacy-first, deterministic rule-based model router for local RAG cost optimisation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from typing import Any, Dict, List


@dataclass(frozen=True)
class RoutingRequest:
    """Typed request profile evaluated by QueryRouter."""

    query_id: str
    query: str
    query_type: str
    context_tokens: int
    sensitive: bool = False
    cache_eligible_hit: bool = False


@dataclass(frozen=True)
class RoutingDecision:
    """Transparent routing outcome with rule justification and external-API safety guard."""

    query_id: str
    query_type: str
    selected_target: str
    external_api_allowed: bool
    rule_triggered: str
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class QueryRouter:
    """Rule-based router prioritising semantic cache and local Ollama 3B inference over paid APIs."""

    def __init__(self, long_context_local_limit: int = 8192) -> None:
        self.long_context_local_limit = int(long_context_local_limit)

    @staticmethod
    def is_external_api_configured() -> bool:
        """External API routing stays OFF unless an explicit credential env var is non-empty."""
        return bool(os.getenv("OPENAI_API_KEY", "").strip() or os.getenv("ANTHROPIC_API_KEY", "").strip())

    def route(self, req: RoutingRequest) -> RoutingDecision:
        """Apply ordered deterministic rules balancing privacy, cost, latency, and reasoning depth."""
        ext_ok = self.is_external_api_configured()

        if req.cache_eligible_hit:
            return RoutingDecision(
                query_id=req.query_id,
                query_type=req.query_type,
                selected_target="semantic_cache",
                external_api_allowed=ext_ok,
                rule_triggered="R1_SEMANTIC_CACHE_HIT",
                rationale="Query matches verified cache entry (cosine>=0.92 & matching entities); zero LLM inference needed.",
            )

        if req.sensitive:
            target = "local:qwen2.5:3b" if req.query_type in {"complex_multi_doc", "long_context"} else "local:llama3.2:3b"
            return RoutingDecision(
                query_id=req.query_id,
                query_type=req.query_type,
                selected_target=target,
                external_api_allowed=False,
                rule_triggered="R2_PRIVACY_STRICT_LOCAL",
                rationale="Sensitive/confidential document flag forbids external transmission; pinned strictly to local Ollama.",
            )

        if req.context_tokens > self.long_context_local_limit:
            if ext_ok:
                return RoutingDecision(
                    query_id=req.query_id,
                    query_type=req.query_type,
                    selected_target="external:claude_sonnet_or_gpt4o",
                    external_api_allowed=True,
                    rule_triggered="R3_LONG_CONTEXT_EXTERNAL_OPT_IN",
                    rationale="Non-sensitive context exceeds local 8k window target AND external API key is explicitly configured.",
                )
            return RoutingDecision(
                query_id=req.query_id,
                query_type=req.query_type,
                selected_target="local:llama3.2:3b+compression",
                external_api_allowed=False,
                rule_triggered="R3B_LONG_CONTEXT_LOCAL_COMPRESSED",
                rationale="External API disabled; compress context before running local llama3.2:3b within 6 GB VRAM budget.",
            )

        if req.query_type in {"complex_multi_doc"}:
            return RoutingDecision(
                query_id=req.query_id,
                query_type=req.query_type,
                selected_target="local:qwen2.5:3b",
                external_api_allowed=ext_ok,
                rule_triggered="R4_COMPLEX_SYNTHESIS_LOCAL_QWEN",
                rationale="Multi-document synthesis routes locally to qwen2.5:3b for strong structured instruction following.",
            )

        # Simple factual & short summarisation default to fast low-VRAM llama3.2:3b
        return RoutingDecision(
            query_id=req.query_id,
            query_type=req.query_type,
            selected_target="local:llama3.2:3b",
            external_api_allowed=ext_ok,
            rule_triggered="R5_FAST_LOCAL_LLAMA",
            rationale="Simple factual / short summarisation query handled cleanly by fast local llama3.2:3b.",
        )

    def evaluate_matrix(self, requests_list: List[RoutingRequest]) -> List[Dict[str, Any]]:
        return [self.route(r).to_dict() for r in requests_list]
