"""Pydantic v2 request and response schemas for W4D5 FastAPI serving layer."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    """Service readiness and startup component status."""

    status: str
    ready: bool
    sentiment_model: Dict[str, Any]
    rag_service: Dict[str, Any]
    tabular_model_loaded: bool


class SentimentPredictRequest(BaseModel):
    """Validated binary sentiment inference request."""

    text: str = Field(..., min_length=1, max_length=5000, description="Review or feedback text to classify.")

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Input 'text' must contain non-whitespace characters.")
        return stripped


class SentimentPredictResponse(BaseModel):
    """Binary sentiment inference output."""

    sentiment: str
    label: int
    confidence: float
    probabilities: Dict[str, float]
    model_id: str


class TabularTitanicRequest(BaseModel):
    """Separate request schema preserving the W4D2 Titanic survival classifier (never mixed with text)."""

    pclass: int = Field(..., ge=1, le=3)
    sex: str = Field(..., min_length=1)
    age: Optional[float] = Field(default=None, ge=0.0, le=120.0)
    sibsp: int = Field(default=0, ge=0)
    parch: int = Field(default=0, ge=0)
    fare: Optional[float] = Field(default=None, ge=0.0)
    embarked: Optional[str] = Field(default="S")
    deck: Optional[str] = Field(default=None)


class TabularTitanicResponse(BaseModel):
    """Separate Titanic survival classification output."""

    survived: int
    survival_probability: float
    model_id: str


class RAGQueryRequest(BaseModel):
    """Validated RAG retrieval & generation request."""

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)
    metadata_filter: Optional[Dict[str, str]] = Field(
        default=None,
        description="Optional W4D4 metadata filter predicate (e.g. {'week_id': 'W4D2'}).",
    )

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Input 'question' must contain non-whitespace characters.")
        return stripped


class RAGQueryResponse(BaseModel):
    """Grounded RAG answer with retrieved metadata and transparent generation mode."""

    question: str
    answer: str
    generation_mode: str
    query_generation_mode: str
    multi_queries_used: List[str]
    retrieved_sources: List[str]
    retrieved_metadata: List[Dict[str, str]]
    cosines: List[float]
    filter_fallback_applied: bool
