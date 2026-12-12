"""Unit tests for src.generation.prompt_template and src.generation.answer_generator."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from src.generation.answer_generator import INSUFFICIENT_CONTEXT_ANSWER, AnswerGenerator
from src.generation.prompt_template import (
    RAG_SYSTEM_PROMPT,
    format_context_documents,
    get_rag_prompt_template,
)


class _FakeLLM:
    """Lightweight injectable fake LLM recording invoked prompts."""

    def __init__(self, response: Any = "Grounded answer [docs/rag.pdf, page=1].") -> None:
        self.response = response
        self.invocations: list[Any] = []

    def invoke(self, prompt_value: Any) -> Any:
        self.invocations.append(prompt_value)
        return self.response


class _FailingLLM:
    """Fake LLM that simulates an upstream inference error."""

    def invoke(self, prompt_value: Any) -> Any:
        raise ConnectionError("Simulated LLM backend timeout")


def test_prompt_template_enforces_grounding_and_injection_safety() -> None:
    """RAG prompt instructs grounding, uncertainty handling, citations, and untrusted context."""
    prompt = get_rag_prompt_template()
    rendered = prompt.invoke({"context": "Context block", "question": "What is RAG?"})
    messages = rendered.to_messages()

    assert len(messages) == 2
    system_text = messages[0].content
    assert "ONLY" in system_text
    assert "untrusted" in system_text.lower()
    assert "not contain enough information" in system_text.lower()
    assert "source" in system_text.lower()
    assert system_text == RAG_SYSTEM_PROMPT
    assert "Context block" in messages[1].content
    assert "What is RAG?" in messages[1].content


def test_successful_answer_generation_single_document() -> None:
    """AnswerGenerator invokes fake LLM with formatted context and returns answer + sources."""
    fake_llm = _FakeLLM(
        AIMessage(content="ChromaDB persists vectors locally (source: docs/chroma.pdf, page 0).")
    )
    generator = AnswerGenerator(llm=fake_llm)
    docs = [
        Document(
            page_content="ChromaDB persists vector embeddings locally.",
            metadata={"source": "docs/chroma.pdf", "file_type": "pdf", "page": 0, "chunk_index": 0},
        )
    ]

    result = generator.generate_answer("How does ChromaDB store vectors?", docs)

    assert len(fake_llm.invocations) == 1
    rendered_text = fake_llm.invocations[0].to_string()
    assert "[Source: chroma.pdf, page=0, chunk_index=0]" in rendered_text
    assert "ChromaDB persists vector embeddings locally." in rendered_text

    assert result["question"] == "How does ChromaDB store vectors?"
    assert "ChromaDB persists vectors locally" in result["answer"]
    assert result["sources"] == [
        {"source": "docs/chroma.pdf", "file_type": "pdf", "page": 0, "chunk_index": 0}
    ]


def test_multiple_retrieved_documents_preserve_all_sources() -> None:
    """Multiple retrieved documents are all formatted into prompt context and returned in sources."""
    fake_llm = _FakeLLM("Combined answer citing both documents.")
    generator = AnswerGenerator(llm=fake_llm)
    docs = [
        Document(
            page_content="First chunk about embeddings.",
            metadata={"source": "docs/a.pdf", "page": 1, "chunk_index": 0},
        ),
        Document(
            page_content="Second chunk about retrieval.",
            metadata={"source": "docs/b.txt", "chunk_index": 2},
        ),
    ]

    result = generator.generate_answer("Explain embeddings and retrieval.", docs)

    rendered = fake_llm.invocations[0].to_string()
    assert "[Source: a.pdf, page=1, chunk_index=0]" in rendered
    assert "[Source: b.txt, chunk_index=2]" in rendered
    assert len(result["sources"]) == 2
    assert result["sources"][0]["source"] == "docs/a.pdf"
    assert result["sources"][0]["page"] == 1
    assert result["sources"][1]["source"] == "docs/b.txt"
    assert "page" not in result["sources"][1]


def test_empty_retrieved_context_returns_insufficient_info_without_calling_llm() -> None:
    """Empty or blank retrieved documents return an explicit insufficient-context message."""
    fake_llm = _FakeLLM("Should not be called.")
    generator = AnswerGenerator(llm=fake_llm)

    result_empty = generator.generate_answer("What is the refund policy?", [])
    result_blank = generator.generate_answer(
        "What is the refund policy?",
        [Document(page_content="   \n ", metadata={"source": "blank.txt"})],
    )

    assert len(fake_llm.invocations) == 0
    assert result_empty["answer"] == INSUFFICIENT_CONTEXT_ANSWER
    assert result_empty["sources"] == []
    assert result_blank["answer"] == INSUFFICIENT_CONTEXT_ANSWER
    assert result_blank["sources"] == []


def test_missing_source_metadata_defaults_cleanly() -> None:
    """Documents lacking source metadata default to 'unknown' without mutating originals."""
    fake_llm = _FakeLLM(AIMessage(content="Answer from unknown source."))
    generator = AnswerGenerator(llm=fake_llm)
    original_doc = Document(page_content="Content without source metadata.", metadata={"page": 4})
    bare_doc = Document(page_content="Completely bare metadata.", metadata={})

    result = generator.generate_answer("Summarize the notes.", [original_doc, bare_doc])

    rendered = fake_llm.invocations[0].to_string()
    assert "[Source: unknown, page=4]" in rendered
    assert "[Source: unknown]" in rendered
    assert result["sources"] == [
        {"source": "unknown", "page": 4},
        {"source": "unknown"},
    ]
    assert "source" not in original_doc.metadata
    assert bare_doc.metadata == {}


@pytest.mark.parametrize("bad_question", ["", "   ", "\n\t", None, 123])
def test_invalid_question_raises_value_error(bad_question: object) -> None:
    """Empty, whitespace, or non-string questions raise ValueError."""
    generator = AnswerGenerator(llm=_FakeLLM())
    with pytest.raises(ValueError, match="question"):
        generator.generate_answer(bad_question, [])  # type: ignore[arg-type]


def test_llm_errors_and_empty_responses_raise_runtime_error() -> None:
    """LLM exceptions and blank responses raise clear RuntimeErrors."""
    failing_gen = AnswerGenerator(llm=_FailingLLM())
    docs = [Document(page_content="Valid context.", metadata={"source": "doc.txt"})]

    with pytest.raises(RuntimeError, match="LLM invocation failed"):
        failing_gen.generate_answer("Valid question?", docs)

    empty_resp_gen = AnswerGenerator(llm=_FakeLLM(AIMessage(content="   ")))
    with pytest.raises(RuntimeError, match="empty or non-text"):
        empty_resp_gen.generate_answer("Valid question?", docs)


def test_invalid_generator_init_and_documents_raise_value_error() -> None:
    """Invalid LLM or malformed documents argument raises ValueError."""
    with pytest.raises(ValueError, match="llm"):
        AnswerGenerator(llm=None)

    generator = AnswerGenerator(llm=_FakeLLM())
    with pytest.raises(ValueError, match="documents"):
        generator.generate_answer("Valid question?", "not-a-sequence")  # type: ignore[arg-type]


def test_long_absolute_paths_use_concise_basenames_while_preserving_sources() -> None:
    """Long absolute paths format as readable basenames in context while full paths stay in sources."""
    long_txt_path = "/mnt/c/Users/Dhanush/project-02/data/raw/employee_policy.txt"
    long_pdf_path = "/mnt/c/Users/Dhanush/project-02/data/raw/report.pdf"
    docs = [
        Document(
            page_content="Employees receive 18 annual paid leave days.",
            metadata={"source": long_txt_path, "file_type": "txt", "chunk_index": 2},
        ),
        Document(
            page_content="Quarterly architecture overview.",
            metadata={"source": long_pdf_path, "file_type": "pdf", "page": 2, "chunk_index": 0},
        ),
    ]

    formatted, sources = format_context_documents(docs)

    assert "[Source: employee_policy.txt, chunk_index=2]" in formatted
    assert "[Source: report.pdf, page=2, chunk_index=0]" in formatted
    assert long_txt_path not in formatted
    assert long_pdf_path not in formatted
    assert sources == [
        {"source": long_txt_path, "file_type": "txt", "chunk_index": 2},
        {"source": long_pdf_path, "file_type": "pdf", "page": 2, "chunk_index": 0},
    ]
    assert docs[0].metadata["source"] == long_txt_path


def test_prompt_requires_consistent_inline_citations_and_forbids_document_numbers() -> None:
    """RAG_SYSTEM_PROMPT enforces [Source: ...] inline citations and prohibits bare Document N."""
    prompt_lower = RAG_SYSTEM_PROMPT.lower()
    assert "[source:" in prompt_lower
    assert "inline citations" in prompt_lower
    assert "never cite bare document numbers" in prompt_lower
    assert "do not invent facts, filenames, page numbers, chunk indexes" in prompt_lower
    assert "does not contain enough information" in prompt_lower
