"""Grounded answer-generation service accepting an injectable LLM."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from src.generation.prompt_template import format_context_documents, get_rag_prompt_template

INSUFFICIENT_CONTEXT_ANSWER = (
    "I do not have enough information in the provided context to answer this question."
)


class AnswerGenerator:
    """Generate grounded answers with source metadata using an injected LLM."""

    def __init__(
        self,
        llm: Any,
        prompt_template: ChatPromptTemplate | None = None,
    ) -> None:
        """Initialize the answer generator with an injectable LLM.

        Args:
            llm: Any LangChain-compatible LLM/chat model or mock exposing a
                callable ``invoke`` method.
            prompt_template: Optional ``ChatPromptTemplate`` override. Defaults to
                :func:`get_rag_prompt_template`.

        Raises:
            ValueError: If ``llm`` is ``None`` or does not provide a callable ``invoke``.
        """
        if llm is None or not callable(getattr(llm, "invoke", None)):
            raise ValueError("llm must provide a callable invoke method.")
        if prompt_template is not None and not isinstance(prompt_template, ChatPromptTemplate):
            raise ValueError("prompt_template must be a ChatPromptTemplate instance or None.")

        self.llm = llm
        self.prompt_template = prompt_template or get_rag_prompt_template()

    def generate_answer(
        self,
        question: str,
        documents: Sequence[Document],
    ) -> dict[str, Any]:
        """Generate a grounded answer from a question and retrieved Documents.

        Args:
            question: Non-empty user question string.
            documents: Sequence of retrieved LangChain ``Document`` objects.

        Returns:
            Dictionary containing:
                - ``question``: Normalized question string.
                - ``answer``: Generated grounded answer string (or an explicit
                  insufficient-context response when no usable context is supplied).
                - ``sources``: List of preserved source metadata dictionaries for
                  the supplied retrieved documents.

        Raises:
            ValueError: If ``question`` is empty/invalid or ``documents`` is malformed.
            RuntimeError: If invoking the injected LLM fails or returns an empty response.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")

        clean_question = question.strip()
        formatted_context, sources = format_context_documents(documents)

        if not formatted_context:
            return {
                "question": clean_question,
                "answer": INSUFFICIENT_CONTEXT_ANSWER,
                "sources": [],
            }

        prompt_value = self.prompt_template.invoke(
            {
                "context": formatted_context,
                "question": clean_question,
            }
        )

        try:
            response = self.llm.invoke(prompt_value)
        except Exception as exc:
            raise RuntimeError(f"LLM invocation failed during answer generation: {exc}") from exc

        raw_content = getattr(response, "content", response)
        if not isinstance(raw_content, str) or not raw_content.strip():
            raise RuntimeError("LLM returned an empty or non-text response.")

        return {
            "question": clean_question,
            "answer": raw_content.strip(),
            "sources": sources,
        }
