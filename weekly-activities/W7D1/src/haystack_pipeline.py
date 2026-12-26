"""Modern Haystack 3.x (2.x API) PDF indexing and BM25 + Ollama reader pipeline for W7D1."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any

from W7_shared.corpus import BENCHMARK_QUESTIONS, ensure_shared_pdf_corpus
from W7_shared.metrics import QueryEvalMetrics, evaluate_query_ranking, summarize_metrics
from W7_shared.ollama_client import DEFAULT_CHAT_MODEL, DEFAULT_OLLAMA_URL, configure_haystack_runtime

configure_haystack_runtime()

from haystack import Document, Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.components.writers import DocumentWriter
from haystack.dataclasses import ChatMessage
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.generators.ollama import OllamaChatGenerator


API_CONCEPT_MAPPING: dict[str, dict[str, str]] = {
    "FileConverter": {
        "modern_haystack_component": "haystack.components.converters.PyPDFToDocument + DocumentSplitter",
        "rationale": (
            "Haystack 2.x/3.x separates PDF extraction (PyPDFToDocument) from chunk granularity "
            "(DocumentSplitter) inside an explicit indexing Pipeline."
        ),
    },
    "DocumentStore": {
        "modern_haystack_component": "haystack.document_stores.in_memory.InMemoryDocumentStore + DocumentWriter",
        "rationale": "Stores chunked Document objects and metadata in memory with explicit DuplicatePolicy.",
    },
    "BM25Retriever": {
        "modern_haystack_component": "haystack.components.retrievers.in_memory.InMemoryBM25Retriever",
        "rationale": "Performs sparse Okapi BM25 lexical scoring over indexed Document content.",
    },
    "Reader": {
        "modern_haystack_component": "ChatPromptBuilder + OllamaChatGenerator",
        "rationale": (
            "Haystack 3.6 removed legacy extractive FARMReader/TransformersReader classes; "
            "grounded reading is performed cleanly by ChatPromptBuilder + local OllamaChatGenerator."
        ),
    },
}

DEFAULT_SYSTEM_PROMPT = (
    "You are a factual technical QA reader. Answer ONLY using the retrieved PDF chunks below. "
    "Cite every claim using the document filename shown in brackets. If the context does not "
    "contain the answer, respond exactly with: 'Insufficient evidence in retrieved context.'"
)

DEFAULT_USER_TEMPLATE = """Retrieved context passages:
{% for doc in documents %}
[{{ loop.index }}] Source={{ doc.meta.get('source_name', 'unknown') }} | Score={{ "%.4f"|format(doc.score or 0.0) }}
{{ doc.content }}
{% endfor %}

Question: {{ query }}

Provide a concise, strictly grounded answer citing the source filename(s)."""


def extract_source_name(doc: Document) -> str:
    """Normalize source filename from Haystack converter metadata."""
    for key in ("source_name", "file_path", "source"):
        val = doc.meta.get(key)
        if val:
            return Path(str(val)).name
    return "unknown.pdf"


@dataclass
class HaystackBM25RagSystem:
    """Modular Haystack indexing + BM25 retrieval + Ollama generative reader system."""

    split_length: int = 55
    split_overlap: int = 12
    top_k: int = 3
    model: str = DEFAULT_CHAT_MODEL
    ollama_url: str = DEFAULT_OLLAMA_URL
    generator: Any | None = None
    document_store: InMemoryDocumentStore = field(default_factory=InMemoryDocumentStore)
    indexed_files: list[str] = field(default_factory=list)
    chunk_count: int = 0
    indexing_latency_ms: float = 0.0

    def __post_init__(self) -> None:
        self._indexing_pipeline = self._build_indexing_pipeline()
        self._retrieval_pipeline = self._build_retrieval_only_pipeline()
        self._rag_pipeline = self._build_rag_pipeline()

    def _build_indexing_pipeline(self) -> Pipeline:
        pipe = Pipeline()
        pipe.add_component("converter", PyPDFToDocument())
        pipe.add_component(
            "splitter",
            DocumentSplitter(
                split_by="word",
                split_length=self.split_length,
                split_overlap=self.split_overlap,
            ),
        )
        pipe.add_component(
            "writer",
            DocumentWriter(document_store=self.document_store, policy=DuplicatePolicy.OVERWRITE),
        )
        pipe.connect("converter.documents", "splitter.documents")
        pipe.connect("splitter.documents", "writer.documents")
        return pipe

    def _build_retrieval_only_pipeline(self) -> Pipeline:
        pipe = Pipeline()
        pipe.add_component("retriever", InMemoryBM25Retriever(document_store=self.document_store, top_k=self.top_k))
        return pipe

    def _build_rag_pipeline(self) -> Pipeline:
        prompt_template = [
            ChatMessage.from_system(DEFAULT_SYSTEM_PROMPT),
            ChatMessage.from_user(DEFAULT_USER_TEMPLATE),
        ]
        llm_component = self.generator or OllamaChatGenerator(
            model=self.model,
            url=self.ollama_url,
            timeout=120.0,
            keep_alive="5m",
            generation_kwargs={"temperature": 0.1, "num_predict": 220, "seed": 42},
        )
        pipe = Pipeline()
        pipe.add_component("retriever", InMemoryBM25Retriever(document_store=self.document_store, top_k=self.top_k))
        pipe.add_component("prompt_builder", ChatPromptBuilder(template=prompt_template, required_variables=["documents", "query"]))
        pipe.add_component("reader", llm_component)
        pipe.connect("retriever.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "reader.messages")
        return pipe

    def index_pdfs(self, pdf_paths: list[Path]) -> dict[str, Any]:
        """Convert, split, normalize metadata, and write PDF chunks into InMemoryDocumentStore."""
        if not pdf_paths:
            raise ValueError("pdf_paths must contain at least one PDF file.")
        t0 = time.perf_counter()
        result = self._indexing_pipeline.run({"converter": {"sources": [str(p) for p in pdf_paths]}})
        written = int(result["writer"]["documents_written"])

        # Normalize `source_name` in stored documents for clean downstream citations & eval.
        all_docs = self.document_store.filter_documents()
        for doc in all_docs:
            doc.meta["source_name"] = extract_source_name(doc)
        self.document_store.write_documents(all_docs, policy=DuplicatePolicy.OVERWRITE)

        self.indexing_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.indexed_files = [Path(p).name for p in pdf_paths]
        self.chunk_count = self.document_store.count_documents()
        return {
            "files_indexed": len(self.indexed_files),
            "documents_written": written,
            "stored_chunks": self.chunk_count,
            "indexing_latency_ms": self.indexing_latency_ms,
        }

    def retrieve(self, query: str, top_k: int | None = None) -> tuple[list[Document], float]:
        """Run standalone BM25 retrieval so retrieval latency is measured separately from LLM reading."""
        effective_k = top_k or self.top_k
        t0 = time.perf_counter()
        res = self._retrieval_pipeline.run({"retriever": {"query": query, "top_k": effective_k}})
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        docs: list[Document] = res["retriever"]["documents"]
        for doc in docs:
            doc.meta["source_name"] = extract_source_name(doc)
        return docs, latency_ms

    def ask(self, query: str, top_k: int | None = None) -> dict[str, Any]:
        """Execute end-to-end BM25 retrieval + generative reading over indexed PDFs."""
        effective_k = top_k or self.top_k
        t0 = time.perf_counter()
        res = self._rag_pipeline.run(
            {
                "retriever": {"query": query, "top_k": effective_k},
                "prompt_builder": {"query": query},
            },
            include_outputs_from={"retriever"},
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        docs: list[Document] = res["retriever"]["documents"]
        replies: list[ChatMessage] = res["reader"]["replies"]
        answer = replies[0].text.strip() if replies and replies[0].text else ""
        retrieved_summary = [
            {
                "rank": idx,
                "source_name": extract_source_name(doc),
                "score": round(float(doc.score or 0.0), 4),
                "page_number": doc.meta.get("page_number"),
                "snippet": " ".join(doc.content.split())[:180],
            }
            for idx, doc in enumerate(docs, start=1)
        ]
        return {
            "query": query,
            "answer": answer,
            "retrieved": retrieved_summary,
            "total_latency_ms": total_ms,
        }


def run_benchmark_evaluation(
    rag_system: HaystackBM25RagSystem,
    questions: tuple[dict[str, Any], ...] = BENCHMARK_QUESTIONS,
) -> dict[str, Any]:
    """Run all 10 benchmark questions, computing retrieval metrics and full QA traces."""
    records: list[dict[str, Any]] = []
    metric_rows: list[QueryEvalMetrics] = []
    for item in questions:
        qid = item["question_id"]
        question = item["question"]
        relevant = list(item["relevant_filenames"])
        expected_kw = [kw.lower() for kw in item.get("expected_keywords", [])]

        docs_k5, ret_ms = rag_system.retrieve(question, top_k=5)
        ranked_sources = [extract_source_name(doc) for doc in docs_k5]
        eval_metrics = evaluate_query_ranking(qid, ranked_sources, relevant, ret_ms)
        metric_rows.append(eval_metrics)

        qa_out = rag_system.ask(question, top_k=rag_system.top_k)
        answer_lower = qa_out["answer"].lower()
        keyword_hits = [kw for kw in item.get("expected_keywords", []) if kw.lower() in answer_lower]

        records.append(
            {
                "question_id": qid,
                "category": item.get("category", "general"),
                "question": question,
                "relevant_filenames": relevant,
                "top_5_sources": ranked_sources,
                "precision_at_1": eval_metrics.precision_at_1,
                "precision_at_3": eval_metrics.precision_at_3,
                "precision_at_5": eval_metrics.precision_at_5,
                "recall_at_5": eval_metrics.recall_at_5,
                "reciprocal_rank": eval_metrics.reciprocal_rank,
                "retrieval_latency_ms": eval_metrics.latency_ms,
                "rag_total_latency_ms": qa_out["total_latency_ms"],
                "top_3_chunks": qa_out["retrieved"],
                "answer": qa_out["answer"],
                "expected_keywords": item.get("expected_keywords", []),
                "matched_keywords": keyword_hits,
                "keyword_hit_rate": round(len(keyword_hits) / max(1, len(expected_kw)), 2),
                "top1_relevant_hit": bool(ranked_sources and ranked_sources[0] in relevant),
            }
        )

    return {
        "api_mapping": API_CONCEPT_MAPPING,
        "summary": summarize_metrics(metric_rows),
        "top1_accuracy": round(sum(1 for r in records if r["top1_relevant_hit"]) / max(1, len(records)), 4),
        "records": records,
    }


def prepare_and_index_w7d1(
    pdf_dir: Path | None = None,
    generator: Any | None = None,
) -> tuple[HaystackBM25RagSystem, dict[str, Any]]:
    """Ensure the 5-PDF corpus exists, index it with Haystack, and return system + stats."""
    pdf_paths = ensure_shared_pdf_corpus(pdf_dir)
    system = HaystackBM25RagSystem(generator=generator)
    stats = system.index_pdfs(pdf_paths)
    return system, stats
