"""Operational telemetry, alert thresholds, and retraining/re-indexing triggers for W8D1."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, field
from threading import Lock
from typing import Any


@dataclass(frozen=True)
class MonitoringThresholds:
    """SLO and drift thresholds governing API health alerts and re-indexing triggers."""

    max_p95_latency_ms: float = 2500.0
    max_5xx_error_rate: float = 0.05
    max_abstention_rate: float = 0.35
    min_mean_similarity: float = 0.35
    min_eval_samples_for_rate_alerts: int = 5


@dataclass(frozen=True)
class AlertEvent:
    """Structured monitoring alert emitted when telemetry crosses SLO/drift thresholds."""

    code: str
    severity: str
    metric_name: str
    observed_value: float
    threshold_value: float
    recommended_action: str


def compute_percentile(values: list[float], percentile: float) -> float:
    """Compute exact linear-interpolated percentile without external dependencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 2)
    rank = (percentile / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(float(ordered[low]), 2)
    frac = rank - low
    val = ordered[low] + frac * (ordered[high] - ordered[low])
    return round(float(val), 2)


@dataclass
class MonitoringRegistry:
    """Thread-safe telemetry aggregator evaluating SLOs, alerts, and retraining triggers."""

    thresholds: MonitoringThresholds = field(default_factory=MonitoringThresholds)
    window_size: int = 500
    _lock: Lock = field(default_factory=Lock, repr=False)
    _requests_total: int = 0
    _errors_5xx: int = 0
    _errors_4xx: int = 0
    _query_total: int = 0
    _abstentions_total: int = 0
    _latencies_ms: deque[float] = field(init=False, repr=False)
    _top_scores: deque[float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._latencies_ms = deque(maxlen=self.window_size)
        self._top_scores = deque(maxlen=self.window_size)

    def record_http_request(self, latency_ms: float, status_code: int) -> None:
        """Record any HTTP request latency and status code."""
        with self._lock:
            self._requests_total += 1
            self._latencies_ms.append(max(0.0, float(latency_ms)))
            if status_code >= 500:
                self._errors_5xx += 1
            elif status_code >= 400:
                self._errors_4xx += 1

    def record_rag_outcome(self, abstained: bool, top_score: float) -> None:
        """Record RAG retrieval confidence and abstention outcome."""
        with self._lock:
            self._query_total += 1
            if abstained:
                self._abstentions_total += 1
            self._top_scores.append(max(0.0, float(top_score)))

    def snapshot(self) -> dict[str, Any]:
        """Compute current SLO metrics, active alerts, and retraining/re-indexing triggers."""
        with self._lock:
            req_total = self._requests_total
            err_5xx = self._errors_5xx
            err_4xx = self._errors_4xx
            q_total = self._query_total
            abst_total = self._abstentions_total
            lat_list = list(self._latencies_ms)
            score_list = list(self._top_scores)

        err_rate = round(err_5xx / max(1, req_total), 4)
        abst_rate = round(abst_total / max(1, q_total), 4) if q_total else 0.0
        mean_lat = round(sum(lat_list) / len(lat_list), 2) if lat_list else 0.0
        p50_lat = compute_percentile(lat_list, 50.0)
        p95_lat = compute_percentile(lat_list, 95.0)
        mean_score = round(sum(score_list) / len(score_list), 4) if score_list else 0.0

        alerts = self._evaluate_alerts(
            req_total=req_total,
            q_total=q_total,
            err_rate=err_rate,
            p95_lat=p95_lat,
            abst_rate=abst_rate,
            mean_score=mean_score,
        )
        retraining_triggers = self._evaluate_retraining_triggers(
            q_total=q_total,
            abst_rate=abst_rate,
            mean_score=mean_score,
        )

        return {
            "requests_total": req_total,
            "errors_4xx": err_4xx,
            "errors_5xx": err_5xx,
            "error_5xx_rate": err_rate,
            "queries_total": q_total,
            "abstentions_total": abst_total,
            "abstention_rate": abst_rate,
            "mean_latency_ms": mean_lat,
            "p50_latency_ms": p50_lat,
            "p95_latency_ms": p95_lat,
            "mean_top_similarity": mean_score,
            "thresholds": asdict(self.thresholds),
            "alerts": [asdict(a) for a in alerts],
            "retraining_triggers": retraining_triggers,
        }

    def _evaluate_alerts(
        self,
        req_total: int,
        q_total: int,
        err_rate: float,
        p95_lat: float,
        abst_rate: float,
        mean_score: float,
    ) -> list[AlertEvent]:
        th = self.thresholds
        alerts: list[AlertEvent] = []
        if req_total >= th.min_eval_samples_for_rate_alerts and err_rate > th.max_5xx_error_rate:
            alerts.append(
                AlertEvent(
                    code="API_HIGH_5XX_RATE",
                    severity="CRITICAL",
                    metric_name="error_5xx_rate",
                    observed_value=err_rate,
                    threshold_value=th.max_5xx_error_rate,
                    recommended_action="Inspect application traceback logs and Ollama daemon connectivity.",
                )
            )
        if req_total >= 1 and p95_lat > th.max_p95_latency_ms:
            alerts.append(
                AlertEvent(
                    code="RAG_LATENCY_SLO_BREACH",
                    severity="WARNING",
                    metric_name="p95_latency_ms",
                    observed_value=p95_lat,
                    threshold_value=th.max_p95_latency_ms,
                    recommended_action="Check GPU/CPU offload, cold model swap frequency, or reduce top_k/num_predict.",
                )
            )
        if q_total >= th.min_eval_samples_for_rate_alerts and abst_rate > th.max_abstention_rate:
            alerts.append(
                AlertEvent(
                    code="RAG_ABSTENTION_SPIKE",
                    severity="WARNING",
                    metric_name="abstention_rate",
                    observed_value=abst_rate,
                    threshold_value=th.max_abstention_rate,
                    recommended_action="Audit corpus coverage gaps and update document ingestion pipelines.",
                )
            )
        if q_total >= th.min_eval_samples_for_rate_alerts and mean_score < th.min_mean_similarity:
            alerts.append(
                AlertEvent(
                    code="RETRIEVAL_SIMILARITY_DRIFT",
                    severity="WARNING",
                    metric_name="mean_top_similarity",
                    observed_value=mean_score,
                    threshold_value=th.min_mean_similarity,
                    recommended_action="Inspect query distribution shift; schedule chunking/embedding re-index.",
                )
            )
        return alerts

    def _evaluate_retraining_triggers(
        self,
        q_total: int,
        abst_rate: float,
        mean_score: float,
    ) -> dict[str, Any]:
        th = self.thresholds
        coverage_drift = q_total >= th.min_eval_samples_for_rate_alerts and abst_rate > th.max_abstention_rate
        embedding_drift = q_total >= th.min_eval_samples_for_rate_alerts and mean_score < th.min_mean_similarity
        return {
            "reindex_recommended": coverage_drift or embedding_drift,
            "reasons": [
                reason
                for flag, reason in (
                    (coverage_drift, f"Abstention rate {abst_rate:.2%} > {th.max_abstention_rate:.2%}"),
                    (embedding_drift, f"Mean top similarity {mean_score:.4f} < {th.min_mean_similarity:.4f}"),
                )
                if flag
            ],
        }
