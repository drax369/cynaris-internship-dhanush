"""FastAPI deployment serving layer for W8D3 Haystack BM25 vs Dense RAG pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from W8D3.src.config import (
    DEFAULT_PDF_DIR,
    DEFAULT_PROCESSED_DIR,
    W8D3Settings,
    get_logger,
)
from W8D3.src.corpus import ensure_w8d3_pdf_corpus
from W8D3.src.haystack_rag import HaystackRetrievalService

API_VERSION = "1.0.0"
logger = get_logger("w8d3.api")


class QueryPayload(BaseModel):
    """Query request supporting explicit BM25 or Dense Haystack retrieval."""

    question: str = Field(..., min_length=2, max_length=1000)
    method: str = Field(default="bm25", pattern="^(bm25|dense)$")
    top_k: int = Field(default=3, ge=1, le=10)


class RetrievedPassage(BaseModel):
    """Single retrieved PDF chunk returned by /query."""

    rank: int
    doc_id: str
    source: str
    score: float
    content: str


class QueryResponse(BaseModel):
    """Typed FastAPI response returned by POST /query."""

    query: str
    method: str
    top_k: int
    answer: str
    retrieval_ms: float
    generation_ms: float
    retrieved_passages: list[RetrievedPassage]


class HealthResponse(BaseModel):
    """Typed FastAPI response returned by GET /health."""

    status: str
    version: str
    indexed_pdfs: int
    chunk_count: int
    ollama_reachable: bool
    railway_port_env: str


class IndexRequest(BaseModel):
    """Optional PDF directory trigger for re-indexing."""

    pdf_dir: str | None = None


def _check_ollama(url: str) -> bool:
    try:
        resp = requests.get(f"{url.rstrip('/')}/api/tags", timeout=2.0)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def create_app(
    service: HaystackRetrievalService | None = None,
    auto_index_default: bool = True,
    eval_summary_path: Path | None = None,
) -> FastAPI:
    """Create deployable FastAPI service exposing health, documents, query, and evaluation endpoints."""
    settings = W8D3Settings()
    rag_service = service or HaystackRetrievalService(settings=settings)
    summary_file = Path(eval_summary_path or (DEFAULT_PROCESSED_DIR / "w8d3_comparison_summary.json"))

    if auto_index_default and rag_service.chunk_count == 0 and DEFAULT_PDF_DIR.exists():
        pdfs = sorted(DEFAULT_PDF_DIR.glob("*.pdf"))
        if pdfs:
            try:
                rag_service.index_pdfs(pdfs)
            except (RuntimeError, OSError, FileNotFoundError, ValueError) as exc:
                # Allow service startup cleanly in offline/minimal mode when Ollama daemon is absent
                logger.warning("Startup auto-index skipped (degraded mode): %s", exc)

    app = FastAPI(
        title="Cynaris W8D3 Haystack BM25 vs Dense API",
        version=API_VERSION,
        description="Deployable FastAPI wrapper for Haystack PyPDF -> DocumentStore -> BM25/Dense -> Reader pipeline.",
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="healthy" if rag_service.chunk_count > 0 else "degraded_unindexed",
            version=API_VERSION,
            indexed_pdfs=len(rag_service.indexed_files),
            chunk_count=rag_service.chunk_count,
            ollama_reachable=_check_ollama(settings.ollama_url),
            railway_port_env=os.environ.get("PORT", "unset_default_8000"),
        )

    @app.get("/documents")
    def documents_status() -> dict[str, Any]:
        return rag_service.get_index_status()

    @app.post("/index")
    def reindex(payload: IndexRequest | None = None) -> dict[str, Any]:
        if payload and payload.pdf_dir:
            requested = Path(payload.pdf_dir).resolve()
            allowed_root = DEFAULT_PDF_DIR.resolve().parent
            if not requested.is_relative_to(allowed_root):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="pdf_dir must reside within W8D3/data/ directory.",
                )
            target_dir = requested
        else:
            target_dir = DEFAULT_PDF_DIR
        pdfs = ensure_w8d3_pdf_corpus(target_dir, DEFAULT_PROCESSED_DIR) if target_dir == DEFAULT_PDF_DIR else sorted(target_dir.glob("*.pdf"))
        if not pdfs:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No PDFs found in {target_dir}")
        return rag_service.index_pdfs(pdfs)

    @app.post("/query", response_model=QueryResponse)
    def query_pipeline(payload: QueryPayload) -> dict[str, Any]:
        try:
            return rag_service.query(query=payload.question, method=payload.method, top_k=payload.top_k)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    @app.get("/evaluation")
    def evaluation_metrics() -> dict[str, Any]:
        if not summary_file.exists():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation summary not generated yet.")
        return json.loads(summary_file.read_text(encoding="utf-8"))

    return app


app = create_app(auto_index_default=os.environ.get("W8D3_AUTO_INDEX", "false").lower() == "true")
