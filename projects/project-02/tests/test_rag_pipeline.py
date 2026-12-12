"""Unit and integration tests for src.rag_pipeline using fake/mocked components."""

from __future__ import annotations

import math
from pathlib import Path
import socket
from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from src.generation.answer_generator import INSUFFICIENT_CONTEXT_ANSWER, AnswerGenerator
import src.rag_pipeline as rag_pipeline_module
from src.rag_pipeline import RAGPipeline, create_rag_pipeline
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore


class _MockEmbeddingModel:
    """Deterministic keyword-projection embedding mock (no model downloads)."""

    _KEYWORDS = ("chroma", "langchain", "rag", "pdf", "chunk", "groq")

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [1.0 if kw in lowered else 0.0 for kw in self._KEYWORDS]
        vec.append(0.1)
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class _FakeLLM:
    """Injectable fake LLM returning deterministic responses and recording calls."""

    def __init__(self, response: str = "Grounded RAG answer [source=docs/rag.pdf, page=0].") -> None:
        self.response = response
        self.prompts: list[Any] = []

    def invoke(self, prompt_value: Any) -> AIMessage:
        self.prompts.append(prompt_value)
        return AIMessage(content=self.response)


class _RecordingRetriever:
    """Fake retriever that records calls and returns configured documents."""

    def __init__(self, docs: list[Document]) -> None:
        self.docs = docs
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, k: int = 3) -> list[Document]:
        self.calls.append((query, k))
        return self.docs[:k]


class _FailingRetriever:
    """Fake retriever that simulates a backend failure."""

    def retrieve(self, query: str, k: int = 3) -> list[Document]:
        raise ConnectionError("Simulated vector store failure")


class _FailingLLM:
    """Fake LLM that simulates an upstream inference error."""

    def invoke(self, prompt_value: Any) -> AIMessage:
        raise TimeoutError("Simulated LLM timeout")


def _sample_docs() -> list[Document]:
    return [
        Document(
            page_content="ChromaDB persists dense vector embeddings locally.",
            metadata={"source": "docs/chroma.pdf", "file_type": "pdf", "page": 0, "chunk_index": 0},
        ),
        Document(
            page_content="LangChain text splitters preserve metadata across chunks.",
            metadata={"source": "docs/splitter.txt", "file_type": "txt", "chunk_index": 1},
        ),
        Document(
            page_content="RAG pipelines combine semantic retrieval with grounded generation.",
            metadata={"source": "docs/rag.pdf", "file_type": "pdf", "page": 2, "chunk_index": 0},
        ),
    ]


def test_end_to_end_ask_with_vector_store_and_fake_llm(tmp_path: Path) -> None:
    """RAGPipeline connects VectorStore, Retriever, and AnswerGenerator end-to-end."""
    store = VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name="rag_e2e",
        persist_directory=tmp_path / "chroma_db",
    )
    store.add_documents(_sample_docs())

    retriever = Retriever(store)
    fake_llm = _FakeLLM("ChromaDB stores embeddings locally (docs/chroma.pdf, page 0).")
    generator = AnswerGenerator(llm=fake_llm)
    pipeline = RAGPipeline(retriever=retriever, answer_generator=generator)

    result = pipeline.ask("  How does ChromaDB store embeddings?  ", k=2)

    assert result["question"] == "How does ChromaDB store embeddings?"
    assert result["answer"] == "ChromaDB stores embeddings locally (docs/chroma.pdf, page 0)."
    assert result["retrieved_document_count"] == 2
    assert len(result["sources"]) == 2
    assert result["sources"][0]["source"] == "docs/chroma.pdf"
    assert result["sources"][0]["page"] == 0
    assert result["sources"][0]["chunk_index"] == 0
    assert len(fake_llm.prompts) == 1


def test_multiple_retrieved_documents_and_source_preservation() -> None:
    """Multiple retrieved documents are passed to AnswerGenerator with all metadata preserved."""
    docs = _sample_docs()
    retriever = _RecordingRetriever(docs)
    generator = AnswerGenerator(llm=_FakeLLM("Synthesized grounded answer."))
    pipeline = RAGPipeline(retriever=retriever, answer_generator=generator)  # type: ignore[arg-type]

    result = pipeline.ask("Summarize the architecture", k=3)

    assert result["retrieved_document_count"] == 3
    assert result["sources"] == [
        {"source": "docs/chroma.pdf", "file_type": "pdf", "page": 0, "chunk_index": 0},
        {"source": "docs/splitter.txt", "file_type": "txt", "chunk_index": 1},
        {"source": "docs/rag.pdf", "file_type": "pdf", "page": 2, "chunk_index": 0},
    ]


def test_custom_k_values_are_forwarded_to_retriever() -> None:
    """Custom k values control retrieval count and are forwarded accurately."""
    docs = _sample_docs()
    retriever = _RecordingRetriever(docs)
    generator = AnswerGenerator(llm=_FakeLLM())
    pipeline = RAGPipeline(retriever=retriever, answer_generator=generator)  # type: ignore[arg-type]

    res_k1 = pipeline.ask("First question", k=1)
    res_k2 = pipeline.ask("Second question", k=2)

    assert retriever.calls == [("First question", 1), ("Second question", 2)]
    assert res_k1["retrieved_document_count"] == 1
    assert len(res_k1["sources"]) == 1
    assert res_k2["retrieved_document_count"] == 2
    assert len(res_k2["sources"]) == 2


def test_empty_retrieval_result_handled_gracefully(tmp_path: Path) -> None:
    """Empty retrieval returns insufficient-context answer with 0 sources and 0 count."""
    empty_store = VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name="empty_rag",
        persist_directory=tmp_path / "chroma_empty",
    )
    fake_llm = _FakeLLM("Should not be called")
    pipeline = RAGPipeline(
        retriever=Retriever(empty_store),
        answer_generator=AnswerGenerator(llm=fake_llm),
    )

    result = pipeline.ask("What is in the empty store?")

    assert result == {
        "question": "What is in the empty store?",
        "answer": INSUFFICIENT_CONTEXT_ANSWER,
        "sources": [],
        "retrieved_document_count": 0,
    }
    assert len(fake_llm.prompts) == 0


@pytest.mark.parametrize("bad_question", ["", "   ", "\n\t", None, 123])
def test_invalid_questions_raise_value_error(bad_question: object) -> None:
    """Empty, whitespace, or non-string questions raise ValueError."""
    pipeline = RAGPipeline(
        retriever=_RecordingRetriever([]),  # type: ignore[arg-type]
        answer_generator=AnswerGenerator(llm=_FakeLLM()),
    )
    with pytest.raises(ValueError, match="question"):
        pipeline.ask(bad_question)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_k", [0, -1, True, False, "2"])
def test_invalid_k_raises_value_error(bad_k: object) -> None:
    """Invalid k values raise ValueError."""
    pipeline = RAGPipeline(
        retriever=_RecordingRetriever([]),  # type: ignore[arg-type]
        answer_generator=AnswerGenerator(llm=_FakeLLM()),
    )
    with pytest.raises(ValueError, match="k"):
        pipeline.ask("Valid question?", k=bad_k)  # type: ignore[arg-type]


def test_retrieval_failure_propagates_clear_error() -> None:
    """Retriever exceptions propagate as clear RuntimeErrors."""
    pipeline = RAGPipeline(
        retriever=_FailingRetriever(),  # type: ignore[arg-type]
        answer_generator=AnswerGenerator(llm=_FakeLLM()),
    )
    with pytest.raises(RuntimeError, match="Retrieval failed"):
        pipeline.ask("Valid question?")


def test_generation_failure_propagates_clear_error() -> None:
    """Generator/LLM exceptions propagate as clear RuntimeErrors."""
    pipeline = RAGPipeline(
        retriever=_RecordingRetriever(_sample_docs()),  # type: ignore[arg-type]
        answer_generator=AnswerGenerator(llm=_FailingLLM()),
    )
    with pytest.raises(RuntimeError, match="LLM invocation failed"):
        pipeline.ask("Valid question?")


def test_invalid_pipeline_initialization_raises_value_error() -> None:
    """Missing retriever or answer_generator interfaces raise ValueError."""
    valid_gen = AnswerGenerator(llm=_FakeLLM())
    valid_ret = _RecordingRetriever([])

    with pytest.raises(ValueError, match="retriever"):
        RAGPipeline(retriever=None, answer_generator=valid_gen)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="answer_generator"):
        RAGPipeline(retriever=valid_ret, answer_generator=None)  # type: ignore[arg-type]


def test_create_rag_pipeline_assembles_and_wires_components_with_custom_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_rag_pipeline forwards config and wires EmbeddingModel->VectorStore->Retriever->AnswerGenerator."""
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Unexpected network call")),
    )

    recorded: dict[str, Any] = {}
    mock_embedder = _MockEmbeddingModel()
    fake_llm = _FakeLLM("Factory-wired grounded response.")

    def _fake_embedding_ctor(model_name: str) -> _MockEmbeddingModel:
        recorded["embedding_model_name"] = model_name
        return mock_embedder

    def _fake_groq_factory(model_name: str | None = None, temperature: float = 0.0) -> _FakeLLM:
        recorded["groq_model"] = model_name
        recorded["temperature"] = temperature
        return fake_llm

    env_calls: list[bool] = []
    monkeypatch.setattr(
        rag_pipeline_module,
        "load_dotenv",
        lambda override=False: env_calls.append(override) or True,
    )
    monkeypatch.setattr(rag_pipeline_module, "EmbeddingModel", _fake_embedding_ctor)
    monkeypatch.setattr(rag_pipeline_module, "create_groq_chat_model", _fake_groq_factory)

    persist_dir = tmp_path / "factory_chroma"
    pipeline = create_rag_pipeline(
        embedding_model_name="custom/MiniLM",
        collection_name="custom_collection",
        persist_directory=persist_dir,
        groq_model="openai/gpt-oss-20b",
        temperature=0.15,
        load_environment=True,
    )

    assert isinstance(pipeline, RAGPipeline)
    assert env_calls == [False]
    assert recorded == {
        "embedding_model_name": "custom/MiniLM",
        "groq_model": "openai/gpt-oss-20b",
        "temperature": 0.15,
    }
    assert isinstance(pipeline.retriever, Retriever)
    assert isinstance(pipeline.retriever.vector_store, VectorStore)
    assert pipeline.retriever.vector_store.embedding_model is mock_embedder
    assert pipeline.retriever.vector_store.collection_name == "custom_collection"
    assert pipeline.retriever.vector_store.persist_directory == persist_dir
    assert isinstance(pipeline.answer_generator, AnswerGenerator)
    assert pipeline.answer_generator.llm is fake_llm

    pipeline.retriever.vector_store.add_documents(_sample_docs())
    result = pipeline.ask("How does ChromaDB work?", k=1)
    assert result["answer"] == "Factory-wired grounded response."
    assert result["retrieved_document_count"] == 1


def test_create_rag_pipeline_with_injected_components_skips_real_init(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Injected embedding_model/vector_store/llm bypass real model and Groq client creation."""
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Unexpected network call")),
    )
    monkeypatch.setattr(
        rag_pipeline_module,
        "EmbeddingModel",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Real EmbeddingModel should not be called")),
    )
    monkeypatch.setattr(
        rag_pipeline_module,
        "create_groq_chat_model",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Real create_groq_chat_model should not be called")),
    )

    mock_embedder = _MockEmbeddingModel()
    fake_llm = _FakeLLM("Injected pipeline answer.")
    persist_dir = tmp_path / "injected_store"

    # Case 1: inject embedding_model + llm (factory constructs VectorStore)
    p1 = create_rag_pipeline(
        collection_name="injected_col",
        persist_directory=persist_dir,
        load_environment=False,
        embedding_model=mock_embedder,  # type: ignore[arg-type]
        llm=fake_llm,
    )
    assert p1.retriever.vector_store.embedding_model is mock_embedder
    assert p1.answer_generator.llm is fake_llm

    # Case 2: inject pre-built vector_store + llm
    p2 = create_rag_pipeline(
        load_environment=False,
        vector_store=p1.retriever.vector_store,
        llm=fake_llm,
    )
    assert p2.retriever.vector_store is p1.retriever.vector_store
    assert p2.answer_generator.llm is fake_llm


def test_create_rag_pipeline_environment_loading_toggle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """load_environment controls whether dotenv.load_dotenv(override=False) is invoked."""
    calls: list[bool] = []
    monkeypatch.setattr(
        rag_pipeline_module,
        "load_dotenv",
        lambda override=False: calls.append(override) or True,
    )

    store = VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name="env_toggle",
        persist_directory=tmp_path / "env_chroma",
    )
    fake_llm = _FakeLLM()

    create_rag_pipeline(load_environment=False, vector_store=store, llm=fake_llm)
    assert calls == []

    create_rag_pipeline(load_environment=True, vector_store=store, llm=fake_llm)
    assert calls == [False]


def test_create_rag_pipeline_invalid_config_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid configuration and component construction errors raise clear exceptions."""
    store = VectorStore(
        embedding_model=_MockEmbeddingModel(),  # type: ignore[arg-type]
        collection_name="err_col",
        persist_directory=tmp_path / "err_chroma",
    )

    with pytest.raises(ValueError, match="load_environment"):
        create_rag_pipeline(
            load_environment="yes",  # type: ignore[arg-type]
            vector_store=store,
            llm=_FakeLLM(),
        )

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        create_rag_pipeline(load_environment=False, vector_store=store)

    monkeypatch.setenv("GROQ_API_KEY", "test-dummy-groq-key")
    with pytest.raises(ValueError, match="temperature"):
        create_rag_pipeline(load_environment=False, vector_store=store, temperature=-1.0)

    monkeypatch.setattr(
        rag_pipeline_module,
        "EmbeddingModel",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Model load failure")),
    )
    with pytest.raises(RuntimeError, match="Model load failure"):
        create_rag_pipeline(load_environment=False, llm=_FakeLLM())

    with pytest.raises(ValueError, match="vector_store"):
        create_rag_pipeline(
            load_environment=False,
            vector_store=object(),  # type: ignore[arg-type]
            llm=_FakeLLM(),
        )

    with pytest.raises(ValueError, match="llm"):
        create_rag_pipeline(
            load_environment=False,
            vector_store=store,
            llm=object(),
        )
