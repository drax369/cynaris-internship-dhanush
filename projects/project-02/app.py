"""FastAPI application entrypoint for the RAG Pipeline with LangChain, ChromaDB, and Groq."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import re
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from src.ingestion.ingestion_pipeline import ingest_directory
from src.rag_pipeline import RAGPipeline, create_rag_pipeline

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent
_DEFAULT_DATA_DIR = (_PROJECT_ROOT / "data").resolve()


def _redact_secrets(text: str) -> str:
    """Redact potential API keys and bearer tokens from log or diagnostic strings."""
    cleaned = text
    api_key = os.environ.get("GROQ_API_KEY", "")
    if api_key and api_key.strip():
        cleaned = cleaned.replace(api_key.strip(), "[REDACTED]")
    cleaned = re.sub(r"gsk_[A-Za-z0-9_-]+", "[REDACTED]", cleaned)
    cleaned = re.sub(r"(?i)Bearer\s+\S+", "Bearer [REDACTED]", cleaned)
    return cleaned


class HealthResponse(BaseModel):
    """Response payload for ``GET /health``."""

    status: Literal["ok", "unavailable"]
    pipeline_ready: bool
    collection_name: str | None = None
    collection_count: int = 0
    detail: str | None = None


class IngestRequest(BaseModel):
    """Request payload for ``POST /ingest``."""

    directory_path: str = "data/raw"
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)

    @field_validator("directory_path")
    @classmethod
    def _validate_directory_path(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("directory_path must be a non-empty string.")
        if "\x00" in value:
            raise ValueError("directory_path contains invalid characters.")
        return value.strip()

    @field_validator("chunk_size", "chunk_overlap", mode="before")
    @classmethod
    def _reject_boolean_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Boolean values are not valid integers.")
        return value

    @model_validator(mode="after")
    def _validate_overlap(self) -> IngestRequest:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        return self


class IngestResponse(BaseModel):
    """Response payload for ``POST /ingest``."""

    files_processed: int
    documents_loaded: int
    chunks_created: int
    chunks_added: int
    collection_count: int


class AskRequest(BaseModel):
    """Request payload for ``POST /ask``."""

    question: str
    k: int = Field(default=3, gt=0, le=20)

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("question must be a non-empty string.")
        return value.strip()

    @field_validator("k", mode="before")
    @classmethod
    def _reject_boolean_k(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("k must be an integer, not a boolean.")
        return value


class AskResponse(BaseModel):
    """Response payload for ``POST /ask``."""

    question: str
    answer: str
    sources: list[dict[str, Any]]
    retrieved_document_count: int


def _resolve_allowed_directory(
    raw_path: str,
    *,
    project_root: Path,
    allowed_data_dir: Path,
) -> Path:
    """Resolve and enforce that ``raw_path`` stays strictly inside ``allowed_data_dir``."""
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = project_root / candidate

    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid directory path.",
        ) from exc

    if not resolved.is_relative_to(allowed_data_dir):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: directory_path must be inside the configured data directory.",
        )
    if not resolved.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Ingestion directory not found.",
        )
    if not resolved.is_dir():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Ingestion path must point to a directory.",
        )
    return resolved


def _get_ready_pipeline(request: Request) -> RAGPipeline:
    """Return the initialized pipeline from app state or raise HTTP 503."""
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG pipeline is unavailable.",
        )
    return pipeline


def create_app(
    *,
    pipeline: RAGPipeline | None = None,
    pipeline_factory: Callable[[], RAGPipeline] = create_rag_pipeline,
    allowed_data_dir: str | Path | None = None,
    project_root: str | Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI RAG application.

    Heavy model/client initialization is deferred to the application lifespan
    handler so importing this module has no side effects.
    """
    resolved_project_root = (
        Path(project_root).resolve() if project_root is not None else _PROJECT_ROOT
    )
    resolved_data_dir = (
        Path(allowed_data_dir).resolve()
        if allowed_data_dir is not None
        else (resolved_project_root / "data").resolve()
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        fastapi_app.state.project_root = resolved_project_root
        fastapi_app.state.allowed_data_dir = resolved_data_dir
        fastapi_app.state.startup_error = None

        if pipeline is not None:
            fastapi_app.state.pipeline = pipeline
        else:
            try:
                fastapi_app.state.pipeline = pipeline_factory()
            except Exception as exc:
                safe_error = _redact_secrets(f"{type(exc).__name__}: {exc}")
                logger.error("RAG pipeline startup initialization failed: %s", safe_error)
                fastapi_app.state.pipeline = None
                fastapi_app.state.startup_error = "Pipeline initialization failed."
        yield

    fastapi_app = FastAPI(
        title="Cynaris Project 02 RAG API",
        description="RAG pipeline backed by LangChain, ChromaDB, and Groq.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @fastapi_app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse | JSONResponse:
        active_pipeline = getattr(request.app.state, "pipeline", None)
        if active_pipeline is None:
            detail = (
                getattr(request.app.state, "startup_error", None)
                or "RAG pipeline is unavailable."
            )
            payload = HealthResponse(
                status="unavailable",
                pipeline_ready=False,
                detail=detail,
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(),
            )

        vector_store = getattr(getattr(active_pipeline, "retriever", None), "vector_store", None)
        collection_name = getattr(vector_store, "collection_name", None)
        try:
            collection_count = (
                int(vector_store.get_collection_count())
                if vector_store is not None and callable(getattr(vector_store, "get_collection_count", None))
                else 0
            )
        except Exception as exc:
            logger.error("Health check vector store inspection failed: %s", _redact_secrets(str(exc)))
            payload = HealthResponse(
                status="unavailable",
                pipeline_ready=False,
                collection_name=collection_name,
                detail="Vector store check failed.",
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(),
            )

        return HealthResponse(
            status="ok",
            pipeline_ready=True,
            collection_name=collection_name,
            collection_count=collection_count,
        )

    @fastapi_app.post("/ingest", response_model=IngestResponse)
    def ingest(payload: IngestRequest, request: Request) -> IngestResponse:
        active_pipeline = _get_ready_pipeline(request)
        vector_store = getattr(getattr(active_pipeline, "retriever", None), "vector_store", None)
        if vector_store is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Vector store is unavailable.",
            )

        target_dir = _resolve_allowed_directory(
            payload.directory_path,
            project_root=request.app.state.project_root,
            allowed_data_dir=request.app.state.allowed_data_dir,
        )

        try:
            summary = ingest_directory(
                target_dir,
                vector_store=vector_store,
                chunk_size=payload.chunk_size,
                chunk_overlap=payload.chunk_overlap,
            )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Ingestion directory not found.",
            ) from exc
        except (NotADirectoryError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=_redact_secrets(str(exc)),
            ) from exc
        except Exception as exc:
            logger.error("Ingestion failed: %s", _redact_secrets(f"{type(exc).__name__}: {exc}"))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Document ingestion failed.",
            ) from exc

        return IngestResponse(**summary)

    @fastapi_app.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest, request: Request) -> AskResponse:
        active_pipeline = _get_ready_pipeline(request)

        try:
            result = active_pipeline.ask(payload.question, k=payload.k)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=_redact_secrets(str(exc)),
            ) from exc
        except RuntimeError as exc:
            logger.error("RAG pipeline execution failed: %s", _redact_secrets(str(exc)))
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Upstream retrieval or generation request failed.",
            ) from exc
        except Exception as exc:
            logger.error(
                "Unexpected error during /ask: %s",
                _redact_secrets(f"{type(exc).__name__}: {exc}"),
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Upstream retrieval or generation request failed.",
            ) from exc

        return AskResponse(**result)

    return fastapi_app


app = create_app()
