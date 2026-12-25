"""W4D5 Modular FastAPI Serving Layer for Sentiment Classification & RAG."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from src.rag_service import RAGService
from src.schemas import (
    HealthResponse,
    RAGQueryRequest,
    RAGQueryResponse,
    SentimentPredictRequest,
    SentimentPredictResponse,
    TabularTitanicRequest,
    TabularTitanicResponse,
)
from src.sentiment_pipeline import load_saved_sentiment_model


def default_w4d5_root() -> Path:
    """Resolve W4D5 root cleanly."""
    return Path(__file__).resolve().parent.parent


def create_app(
    sentiment_model_path: Optional[Path] = None,
    rag_persist_dir: Optional[Path] = None,
    use_ollama_if_available: bool = True,
    enable_rag: bool = True,
) -> FastAPI:
    """Application factory loading sentiment model, optional W4D2 tabular model, and RAG once at startup."""
    w4d5_root = default_w4d5_root()
    resolved_model_path = (
        Path(sentiment_model_path)
        if sentiment_model_path is not None
        else (w4d5_root / "models" / "sentiment_model.pkl")
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.sentiment_model = None
        application.state.sentiment_ready = False
        application.state.sentiment_error = None
        application.state.sentiment_model_id = "unloaded"
        application.state.tabular_model = None
        application.state.tabular_ready = False
        application.state.rag_service = None
        application.state.rag_error = None

        try:
            loaded_sentiment = load_saved_sentiment_model(resolved_model_path)
            application.state.sentiment_model = loaded_sentiment
            application.state.sentiment_ready = True
            clf_name = type(loaded_sentiment.named_steps["classifier"]).__name__
            application.state.sentiment_model_id = f"{clf_name}_TFIDF"
        except Exception as exc:
            # Keep initialization failures explicit without masking readiness checks
            application.state.sentiment_error = f"{type(exc).__name__}: {exc}"

        if enable_rag:
            try:
                rag = RAGService(
                    persist_dir=rag_persist_dir,
                    use_ollama_if_available=use_ollama_if_available,
                )
                application.state.rag_service = rag
                # Expose already-loaded W4D2 model cleanly for separate tabular route
                application.state.tabular_model = rag.enhancement.model
                application.state.tabular_ready = rag.enhancement.model is not None
            except Exception as exc:
                application.state.rag_error = f"{type(exc).__name__}: {exc}"

        try:
            yield
        finally:
            if application.state.rag_service is not None:
                application.state.rag_service.close()

    application = FastAPI(
        title="Cynaris W4D5 ML & RAG Serving API",
        description="Binary Sentiment Classification API paired with W4D3/W4D4 LangChain + ChromaDB RAG.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse, tags=["Health"])
    async def health(request: Request) -> JSONResponse:
        sentiment_ready = bool(request.app.state.sentiment_ready)
        rag: Optional[RAGService] = request.app.state.rag_service
        payload = HealthResponse(
            status="healthy" if sentiment_ready else "unhealthy",
            ready=sentiment_ready,
            sentiment_model={
                "loaded": sentiment_ready,
                "model_id": request.app.state.sentiment_model_id,
                "error": request.app.state.sentiment_error,
            },
            rag_service={
                "ready": rag is not None,
                "indexed_chunks": rag.indexed_chunks if rag is not None else 0,
                "ollama_reachable": rag.ollama_reachable() if rag is not None else False,
                "error": request.app.state.rag_error,
            },
            tabular_model_loaded=bool(request.app.state.tabular_ready),
        )
        code = status.HTTP_200_OK if sentiment_ready else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(status_code=code, content=payload.model_dump())

    @application.post("/predict", response_model=SentimentPredictResponse, tags=["Sentiment"])
    async def predict_sentiment(payload: SentimentPredictRequest, request: Request) -> SentimentPredictResponse:
        model = request.app.state.sentiment_model
        if not request.app.state.sentiment_ready or model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Sentiment model is unavailable; check /health for initialization status.",
            )
        try:
            probs = model.predict_proba([payload.text])[0]
            label = int(model.predict([payload.text])[0])
            neg_prob = round(float(probs[0]), 4)
            pos_prob = round(float(probs[1]), 4)
            confidence = pos_prob if label == 1 else neg_prob
            return SentimentPredictResponse(
                sentiment="positive" if label == 1 else "negative",
                label=label,
                confidence=confidence,
                probabilities={"negative": neg_prob, "positive": pos_prob},
                model_id=request.app.state.sentiment_model_id,
            )
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Prediction inference failed unexpectedly.",
            )

    @application.post("/predict/tabular", response_model=TabularTitanicResponse, tags=["Tabular (W4D2 Preserved)"])
    async def predict_tabular(payload: TabularTitanicRequest, request: Request) -> TabularTitanicResponse:
        model = request.app.state.tabular_model
        if not request.app.state.tabular_ready or model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="W4D2 Titanic tabular model is not loaded.",
            )
        try:
            row_df = pd.DataFrame([payload.model_dump()])
            label = int(model.predict(row_df)[0])
            surv_prob = round(float(model.predict_proba(row_df)[0][1]), 4)
            return TabularTitanicResponse(
                survived=label,
                survival_probability=surv_prob,
                model_id="W4D2_RandomForest_Titanic_Pipeline",
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Tabular inference failed unexpectedly.",
            )

    @application.post("/query", response_model=RAGQueryResponse, tags=["RAG"])
    async def query_rag(payload: RAGQueryRequest, request: Request) -> RAGQueryResponse:
        rag: Optional[RAGService] = request.app.state.rag_service
        if rag is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="RAG service is unavailable; check /health for initialization status.",
            )
        try:
            result = rag.answer_question(
                question=payload.question,
                top_k=payload.top_k,
                metadata_filter=payload.metadata_filter,
            )
            return RAGQueryResponse(**result)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="RAG retrieval failed unexpectedly.",
            )

    return application


app = create_app()
