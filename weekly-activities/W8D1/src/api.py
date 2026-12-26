"""FastAPI serving layer for W8D1 Containerised Production RAG & Monitoring API."""

from __future__ import annotations

import os
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from W8D1.src.monitoring import MonitoringRegistry, MonitoringThresholds
from W8D1.src.rag_engine import ContainerRAGEngine

API_VERSION = "1.0.0"


class DocumentPayload(BaseModel):
    """Single source document accepted for RAG chunking and indexing."""

    source: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1, max_length=50000)


class IngestRequest(BaseModel):
    """Batch document ingestion request."""

    documents: list[DocumentPayload] = Field(..., min_length=1, max_length=50)
    chunk_size: int = Field(default=450, ge=100, le=2000)
    chunk_overlap: int = Field(default=75, ge=0, le=500)


class IngestResponse(BaseModel):
    """Batch ingestion telemetry response."""

    submitted_docs: int
    added_chunks: int
    skipped_duplicates: int
    total_chunks: int
    embedding_backend: str
    latency_ms: float


class QueryRequest(BaseModel):
    """Grounded RAG query request."""

    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)


class CitationItem(BaseModel):
    """Retrieved source chunk reference."""

    chunk_id: str
    source: str
    score: float
    snippet: str


class QueryResponse(BaseModel):
    """Grounded RAG query response with citations and backend metadata."""

    question: str
    answer: str
    abstained: bool
    top_similarity: float
    citations: list[CitationItem]
    backend: str
    latency_ms: float


def create_app(
    engine: ContainerRAGEngine | None = None,
    monitoring: MonitoringRegistry | None = None,
    seed_default_docs: bool = True,
) -> FastAPI:
    """Create configured FastAPI app with HTTP SLO middleware and clean error handling."""
    application = FastAPI(
        title="Cynaris W8D1 Production RAG & ML API",
        version=API_VERSION,
        description="Containerised FastAPI RAG service with SLO monitoring, abstention telemetry, and CI/CD readiness.",
    )

    rag_engine = engine or ContainerRAGEngine(
        enable_ollama=os.environ.get("W8D1_ENABLE_OLLAMA", "true").lower() == "true",
        min_similarity=float(os.environ.get("W8D1_MIN_SIMILARITY", "0.25")),
    )
    monitor = monitoring or MonitoringRegistry(thresholds=MonitoringThresholds())

    if seed_default_docs and rag_engine.chunk_count() == 0:
        rag_engine.ingest_documents(
            [
                {
                    "source": "w8d1_production_rag_guide.txt",
                    "content": (
                        "Production RAG APIs track p95 request latency (threshold 2500 ms), "
                        "HTTP 5xx error rate (threshold 5 percent), retrieval cosine similarity drift "
                        "(minimum threshold 0.35), and abstention spike rate (threshold 35 percent). "
                        "When mean retrieval similarity falls below 0.35 or abstention exceeds 35 percent, "
                        "automated re-indexing or chunking/embedding retraining triggers fire."
                    ),
                },
                {
                    "source": "w8d1_docker_cicd_spec.txt",
                    "content": (
                        "Container builds run lint with ruff, unit and API tests with pytest, build a "
                        "python:3.11-slim FastAPI image, and push to GitHub Container Registry (ghcr.io) "
                        "using short-lived GITHUB_TOKEN permissions with zero hardcoded secrets."
                    ),
                },
            ]
        )

    application.state.engine = rag_engine
    application.state.monitoring = monitor

    @application.middleware("http")
    async def telemetry_middleware(request: Request, call_next):
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            monitor.record_http_request(elapsed_ms, response.status_code)
            return response
        except Exception as exc:  # noqa: BLE001 — middleware intentionally maps unhandled errors to monitored 500 JSON responses
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            monitor.record_http_request(elapsed_ms, status.HTTP_500_INTERNAL_SERVER_ERROR)
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"detail": f"Internal server error: {type(exc).__name__}"},
            )

    @application.get("/health")
    def health() -> dict[str, Any]:
        snap = monitor.snapshot()
        ollama_ok = rag_engine.check_ollama_health(timeout_s=1.5)
        return {
            "status": "healthy" if snap["error_5xx_rate"] <= monitor.thresholds.max_5xx_error_rate else "degraded",
            "version": API_VERSION,
            "indexed_chunks": rag_engine.chunk_count(),
            "ollama_enabled": rag_engine.enable_ollama,
            "ollama_reachable": ollama_ok,
            "ollama_url": rag_engine.ollama_url,
            "active_alerts": snap["alerts"],
        }

    @application.get("/metrics")
    def metrics() -> dict[str, Any]:
        snap = monitor.snapshot()
        snap["indexed_chunks"] = rag_engine.chunk_count()
        return snap

    @application.post("/ingest", response_model=IngestResponse)
    def ingest(payload: IngestRequest) -> dict[str, Any]:
        if payload.chunk_size <= payload.chunk_overlap:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="chunk_size must be strictly greater than chunk_overlap.",
            )
        docs = [{"source": d.source, "content": d.content} for d in payload.documents]
        return rag_engine.ingest_documents(
            docs,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
        )

    @application.post("/query", response_model=QueryResponse)
    def query(payload: QueryRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        result = rag_engine.query(payload.question, top_k=payload.top_k)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        monitor.record_rag_outcome(
            abstained=bool(result["abstained"]),
            top_score=float(result["top_similarity"]),
        )
        result["latency_ms"] = latency_ms
        return result

    return application


app = create_app()
