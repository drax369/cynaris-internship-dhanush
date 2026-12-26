"""Request-level LLM usage logger computing USD/INR equivalents and daily optimisation metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

import pandas as pd

from W5D6.src.token_economics import (
    COMMERCIAL_PRICING,
    USD_TO_INR_RATE,
    calculate_token_cost_usd,
)


@dataclass
class UsageLogEntry:
    """Single audited inference or cache request record."""

    timestamp: str
    request_id: str
    model: str
    reference_commercial_model: str
    input_tokens: int
    output_tokens: int
    estimated_input_cost_usd: float
    estimated_output_cost_usd: float
    total_cost_usd: float
    estimated_cost_inr: float
    currency: str
    cache_hit: bool
    compression_enabled: bool
    latency_ms: float
    actual_local_billed_usd: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CostTracker:
    """Tracks per-request token usage, USD hypothetical equivalents, INR spend, and daily summaries."""

    def __init__(
        self,
        log_jsonl_path: Optional[Path] = None,
        reference_commercial_model: str = "GPT-4o mini",
    ) -> None:
        if reference_commercial_model not in COMMERCIAL_PRICING:
            raise ValueError(f"Unknown commercial benchmark model: {reference_commercial_model}")
        self.reference_commercial_model = reference_commercial_model
        self.log_jsonl_path = Path(log_jsonl_path) if log_jsonl_path else None
        self.entries: List[UsageLogEntry] = []

    def record(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cache_hit: bool,
        compression_enabled: bool,
        latency_ms: float,
        reference_model: Optional[str] = None,
        timestamp_utc: Optional[str] = None,
    ) -> UsageLogEntry:
        """Record a request, billing $0 on cache hit and computing commercial USD/INR equivalent."""
        ref_name = reference_model or self.reference_commercial_model
        spec = COMMERCIAL_PRICING[ref_name]
        effective_in = 0 if cache_hit else int(input_tokens)
        effective_out = 0 if cache_hit else int(output_tokens)
        cost = calculate_token_cost_usd(
            input_tokens=effective_in,
            output_tokens=effective_out,
            input_price_per_1m=spec.input_per_1m_usd,
            output_price_per_1m=spec.output_per_1m_usd,
        )
        entry = UsageLogEntry(
            timestamp=timestamp_utc or datetime.now(timezone.utc).isoformat(),
            request_id=uuid.uuid4().hex[:12],
            model=model,
            reference_commercial_model=ref_name,
            input_tokens=effective_in,
            output_tokens=effective_out,
            estimated_input_cost_usd=cost["estimated_input_cost_usd"],
            estimated_output_cost_usd=cost["estimated_output_cost_usd"],
            total_cost_usd=cost["total_cost_usd"],
            estimated_cost_inr=cost["total_cost_inr"],
            currency="USD (INR converted @ 92.8311)",
            cache_hit=bool(cache_hit),
            compression_enabled=bool(compression_enabled),
            latency_ms=round(float(latency_ms), 2),
        )
        self.entries.append(entry)
        if self.log_jsonl_path is not None:
            self.log_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_jsonl_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry.to_dict()) + "\n")
        return entry

    def to_dataframe(self) -> pd.DataFrame:
        if not self.entries:
            return pd.DataFrame(columns=list(UsageLogEntry.__dataclass_fields__.keys()))
        return pd.DataFrame([e.to_dict() for e in self.entries])

    def summarize(self) -> Dict[str, Any]:
        """Compute aggregate KPIs, daily spend, cache hit rate, and model counts for dashboard."""
        df = self.to_dataframe()
        if df.empty:
            return {
                "total_requests": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "estimated_spend_usd": 0.0,
                "estimated_spend_inr": 0.0,
                "actual_local_billed_usd": 0.0,
                "cache_hit_rate": 0.0,
                "compression_usage_rate": 0.0,
                "avg_latency_ms": 0.0,
                "model_usage": {},
                "daily_spend": [],
            }

        df["date"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d")
        daily = (
            df.groupby("date")[["total_cost_usd", "estimated_cost_inr"]]
            .sum()
            .reset_index()
            .to_dict(orient="records")
        )
        return {
            "total_requests": int(len(df)),
            "total_input_tokens": int(df["input_tokens"].sum()),
            "total_output_tokens": int(df["output_tokens"].sum()),
            "estimated_spend_usd": round(float(df["total_cost_usd"].sum()), 6),
            "estimated_spend_inr": round(float(df["estimated_cost_inr"].sum()), 4),
            "usd_to_inr_rate": USD_TO_INR_RATE,
            "actual_local_billed_usd": 0.0,
            "cache_hit_rate": round(float(df["cache_hit"].mean()), 4),
            "compression_usage_rate": round(float(df["compression_enabled"].mean()), 4),
            "avg_latency_ms": round(float(df["latency_ms"].mean()), 2),
            "model_usage": {str(k): int(v) for k, v in df["model"].value_counts().items()},
            "daily_spend": daily,
        }
