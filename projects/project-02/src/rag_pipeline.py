"""End-to-end RAG pipeline orchestration combining retrieval and answer generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.generation.answer_generator import AnswerGenerator
from src.generation.groq_client import DEFAULT_TEMPERATURE, create_groq_chat_model
from src.ingestion.embedding_model import DEFAULT_EMBEDDING_MODEL, EmbeddingModel
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    VectorStore,
)


class RAGPipeline:
    """Orchestrates document retrieval and grounded answer generation."""

    def __init__(
        self,
        retriever: Retriever,
        answer_generator: AnswerGenerator,
    ) -> None:
        """Initialize the RAG pipeline with injectable retriever and generator instances.

        Args:
            retriever: Initialized :class:`Retriever` (or compatible object
                providing a callable ``retrieve`` method).
            answer_generator: Initialized :class:`AnswerGenerator` (or compatible
                object providing a callable ``generate_answer`` method).

        Raises:
            ValueError: If either dependency is missing its required interface.
        """
        if retriever is None or not callable(getattr(retriever, "retrieve", None)):
            raise ValueError("retriever must provide a callable retrieve method.")
        if answer_generator is None or not callable(
            getattr(answer_generator, "generate_answer", None)
        ):
            raise ValueError(
                "answer_generator must provide a callable generate_answer method."
            )

        self.retriever = retriever
        self.answer_generator = answer_generator

    def ask(self, question: str, k: int = 3) -> dict[str, Any]:
        """Answer a user question using retrieved context and grounded generation.

        Args:
            question: Non-empty natural-language user question.
            k: Number of top relevant document chunks to retrieve. Must be positive.

        Returns:
            Dictionary containing:
                - ``question``: Normalized question string.
                - ``answer``: Grounded answer generated from retrieved documents.
                - ``sources``: Preserved metadata dictionaries for retrieved documents.
                - ``retrieved_document_count``: Number of documents returned by retrieval.

        Raises:
            ValueError: If ``question`` is empty/invalid or ``k`` is not a positive integer.
            RuntimeError: If retrieval or answer generation fails.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError(f"k must be a positive integer, got {k!r}.")

        clean_question = question.strip()

        try:
            retrieved_docs = self.retriever.retrieve(clean_question, k=k)
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Retrieval failed while answering question: {exc}"
            ) from exc

        if retrieved_docs is None:
            retrieved_docs = []

        try:
            generation_result = self.answer_generator.generate_answer(
                clean_question,
                retrieved_docs,
            )
        except (ValueError, RuntimeError):
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Answer generation failed while answering question: {exc}"
            ) from exc

        return {
            "question": generation_result.get("question", clean_question),
            "answer": generation_result["answer"],
            "sources": list(generation_result.get("sources", [])),
            "retrieved_document_count": len(retrieved_docs),
        }


def create_rag_pipeline(
    *,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    groq_model: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    load_environment: bool = True,
    embedding_model: EmbeddingModel | None = None,
    vector_store: VectorStore | None = None,
    llm: Any | None = None,
) -> RAGPipeline:
    """Assemble a configured :class:`RAGPipeline` from existing project components.

    Args:
        embedding_model_name: Hugging Face / Sentence-Transformers model identifier
            passed to :class:`EmbeddingModel` when ``embedding_model`` and
            ``vector_store`` are not injected.
        collection_name: ChromaDB collection name passed to :class:`VectorStore`
            when ``vector_store`` is not injected.
        persist_directory: Directory for persistent ChromaDB storage when
            ``vector_store`` is not injected.
        groq_model: Optional Groq model name override forwarded to
            :func:`create_groq_chat_model` when ``llm`` is not injected.
        temperature: Sampling temperature forwarded to :func:`create_groq_chat_model`
            when ``llm`` is not injected. Defaults to ``0.0``.
        load_environment: Whether to call ``dotenv.load_dotenv(override=False)``
            before constructing components. Defaults to ``True``.
        embedding_model: Optional pre-built ``EmbeddingModel`` (or compatible mock).
        vector_store: Optional pre-built ``VectorStore`` (or compatible mock).
        llm: Optional pre-built LangChain-compatible LLM (or mock).

    Returns:
        Fully wired :class:`RAGPipeline` instance.

    Raises:
        ValueError: If configuration or injected components fail validation.
        RuntimeError: If underlying model initialization fails.
    """
    if not isinstance(load_environment, bool):
        raise ValueError(
            f"load_environment must be a boolean, got {load_environment!r}."
        )

    if load_environment:
        load_dotenv(override=False)

    resolved_store = vector_store
    if resolved_store is None:
        resolved_embedding_model = (
            embedding_model
            if embedding_model is not None
            else EmbeddingModel(model_name=embedding_model_name)
        )
        resolved_store = VectorStore(
            embedding_model=resolved_embedding_model,
            collection_name=collection_name,
            persist_directory=persist_directory,
        )

    retriever = Retriever(vector_store=resolved_store)

    resolved_llm = (
        llm
        if llm is not None
        else create_groq_chat_model(model_name=groq_model, temperature=temperature)
    )
    answer_generator = AnswerGenerator(llm=resolved_llm)

    return RAGPipeline(retriever=retriever, answer_generator=answer_generator)
