"""Side-by-side Haystack BM25 vs Dense (Ollama nomic-embed-text) retrieval evaluation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from W7_shared.corpus import BENCHMARK_QUESTIONS, ensure_shared_pdf_corpus
from W7_shared.metrics import QueryEvalMetrics, evaluate_query_ranking, summarize_metrics
from W7_shared.ollama_client import DEFAULT_EMBED_MODEL, DEFAULT_OLLAMA_URL, configure_haystack_runtime
from W7D1.src.haystack_pipeline import extract_source_name

configure_haystack_runtime()

from haystack import Document, Pipeline
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever, InMemoryEmbeddingRetriever
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.embedders.ollama import OllamaDocumentEmbedder, OllamaTextEmbedder


CONTRAST_PROBES: tuple[dict[str, Any], ...] = (
    {
        "probe_id": "P01_ZERO_OVERLAP_SEMANTIC",
        "question": "Why does transferring neural weights out of host memory stall the opening reply?",
        "relevant_source": "03_local_llm_quantization_vram.pdf",
        "note": "Vocabulary-mismatch paraphrase with minimal exact token overlap against Document 03.",
    },
    {
        "probe_id": "P02_SYNONYM_PARAPHRASE",
        "question": "How do cosine neighborhoods overcome vocabulary gaps for everyday phrasing?",
        "relevant_source": "02_hybrid_retrieval_bm25_dense.pdf",
        "note": "Tests semantic comprehension of dense embedding manifolds.",
    },
    {
        "probe_id": "P03_EXACT_CODE",
        "question": "ERR-CHROMA-409",
        "relevant_source": "02_hybrid_retrieval_bm25_dense.pdf",
        "note": "Pure alphanumeric identifier lookup highlighting exact BM25 token matching.",
    },
    {
        "probe_id": "P04_ABSTENTION_REFORMULATION",
        "question": "Which safeguards block untrusted deserialized files from hijacking pipelines?",
        "relevant_source": "05_mlops_rag_evaluation_security.pdf",
        "note": "Tests cross-phrase recall of pickle/joblib and injection security rules.",
    },
)


@dataclass
class HybridComparisonBenchmark:
    """Evaluates Haystack BM25 vs Dense retrieval on the exact same 5-PDF chunk set."""

    split_length: int = 55
    split_overlap: int = 12
    top_k: int = 5
    embed_model: str = DEFAULT_EMBED_MODEL
    ollama_url: str = DEFAULT_OLLAMA_URL
    doc_embedder: Any | None = None
    text_embedder: Any | None = None

    def __post_init__(self) -> None:
        self.bm25_store = InMemoryDocumentStore()
        self.dense_store = InMemoryDocumentStore(embedding_similarity_function="cosine")
        self._doc_embedder = self.doc_embedder or OllamaDocumentEmbedder(
            model=self.embed_model,
            url=self.ollama_url,
            timeout=180.0,
            keep_alive="5m",
            progress_bar=False,
        )
        self._text_embedder = self.text_embedder or OllamaTextEmbedder(
            model=self.embed_model,
            url=self.ollama_url,
            timeout=180.0,
            keep_alive="5m",
        )

    def _prepare_chunks(self, pdf_paths: list[Path]) -> list[Document]:
        prep_pipe = Pipeline()
        prep_pipe.add_component("converter", PyPDFToDocument())
        prep_pipe.add_component(
            "splitter",
            DocumentSplitter(split_by="word", split_length=self.split_length, split_overlap=self.split_overlap),
        )
        prep_pipe.connect("converter.documents", "splitter.documents")
        out = prep_pipe.run({"converter": {"sources": [str(p) for p in pdf_paths]}})
        chunks: list[Document] = out["splitter"]["documents"]
        for doc in chunks:
            doc.meta["source_name"] = extract_source_name(doc)
        return chunks

    def index_both(self, pdf_paths: list[Path]) -> dict[str, Any]:
        """Index the identical chunk list into BM25 and Dense InMemoryDocumentStores."""
        base_chunks = self._prepare_chunks(pdf_paths)
        bm25_docs = [Document(id=f"bm25_{i}", content=d.content, meta=dict(d.meta)) for i, d in enumerate(base_chunks)]
        dense_docs = [Document(id=f"dense_{i}", content=d.content, meta=dict(d.meta)) for i, d in enumerate(base_chunks)]

        t0 = time.perf_counter()
        self.bm25_store.write_documents(bm25_docs, policy=DuplicatePolicy.OVERWRITE)
        bm25_index_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        dense_pipe = Pipeline()
        dense_pipe.add_component("embedder", self._doc_embedder)
        dense_pipe.add_component("writer", DocumentWriter(document_store=self.dense_store, policy=DuplicatePolicy.OVERWRITE))
        dense_pipe.connect("embedder.documents", "writer.documents")
        dense_pipe.run({"embedder": {"documents": dense_docs}})
        dense_index_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        return {
            "files_indexed": len(pdf_paths),
            "chunk_count": len(base_chunks),
            "bm25_index_ms": bm25_index_ms,
            "dense_index_ms": dense_index_ms,
        }

    def evaluate(self, questions: tuple[dict[str, Any], ...] = BENCHMARK_QUESTIONS) -> dict[str, Any]:
        """Execute fair top-k BM25 and Dense retrieval comparison over all benchmark questions."""
        bm25_ret = InMemoryBM25Retriever(document_store=self.bm25_store, top_k=self.top_k)

        dense_query_pipe = Pipeline()
        dense_query_pipe.add_component("text_embedder", self._text_embedder)
        dense_query_pipe.add_component("retriever", InMemoryEmbeddingRetriever(document_store=self.dense_store, top_k=self.top_k))
        dense_query_pipe.connect("text_embedder.embedding", "retriever.query_embedding")

        bm25_rows: list[QueryEvalMetrics] = []
        dense_rows: list[QueryEvalMetrics] = []
        per_query: list[dict[str, Any]] = []

        for item in questions:
            qid = item["question_id"]
            query = item["question"]
            relevant = list(item["relevant_filenames"])

            t_b = time.perf_counter()
            b_docs = bm25_ret.run(query=query, top_k=self.top_k)["documents"]
            b_ms = (time.perf_counter() - t_b) * 1000.0
            b_sources = [extract_source_name(d) for d in b_docs]
            b_metrics = evaluate_query_ranking(qid, b_sources, relevant, b_ms)
            bm25_rows.append(b_metrics)

            t_d = time.perf_counter()
            d_docs = dense_query_pipe.run(
                {"text_embedder": {"text": query}, "retriever": {"top_k": self.top_k}}
            )["retriever"]["documents"]
            d_ms = (time.perf_counter() - t_d) * 1000.0
            d_sources = [extract_source_name(d) for d in d_docs]
            d_metrics = evaluate_query_ranking(qid, d_sources, relevant, d_ms)
            dense_rows.append(d_metrics)

            if d_metrics.reciprocal_rank > b_metrics.reciprocal_rank:
                winner = "dense"
            elif b_metrics.reciprocal_rank > d_metrics.reciprocal_rank:
                winner = "bm25"
            else:
                winner = "tie"

            per_query.append(
                {
                    "question_id": qid,
                    "category": item.get("category", "general"),
                    "question": query,
                    "relevant_source": relevant[0],
                    "bm25_top1": b_sources[0] if b_sources else "none",
                    "dense_top1": d_sources[0] if d_sources else "none",
                    "bm25_top3": b_sources[:3],
                    "dense_top3": d_sources[:3],
                    "bm25_p1": b_metrics.precision_at_1,
                    "dense_p1": d_metrics.precision_at_1,
                    "bm25_p3": b_metrics.precision_at_3,
                    "dense_p3": d_metrics.precision_at_3,
                    "bm25_p5": b_metrics.precision_at_5,
                    "dense_p5": d_metrics.precision_at_5,
                    "bm25_r5": b_metrics.recall_at_5,
                    "dense_r5": d_metrics.recall_at_5,
                    "bm25_rr": b_metrics.reciprocal_rank,
                    "dense_rr": d_metrics.reciprocal_rank,
                    "bm25_latency_ms": b_metrics.latency_ms,
                    "dense_latency_ms": d_metrics.latency_ms,
                    "winner": winner,
                }
            )

        return {
            "bm25_summary": summarize_metrics(bm25_rows),
            "dense_summary": summarize_metrics(dense_rows),
            "per_query": per_query,
            "contrast_probes": self.run_contrast_probes(bm25_ret, dense_query_pipe),
        }

    def run_contrast_probes(
        self,
        bm25_ret: InMemoryBM25Retriever,
        dense_query_pipe: Pipeline,
    ) -> list[dict[str, Any]]:
        """Run supplemental lexical-vs-semantic stress probes without altering the core 10-QA metrics."""
        out: list[dict[str, Any]] = []
        for probe in CONTRAST_PROBES:
            q = probe["question"]
            rel = {probe["relevant_source"]}
            b_docs = bm25_ret.run(query=q, top_k=self.top_k)["documents"]
            b_sources = [extract_source_name(d) for d in b_docs]
            b_metrics = evaluate_query_ranking(probe["probe_id"], b_sources, list(rel), 0.0)

            d_docs = dense_query_pipe.run({"text_embedder": {"text": q}, "retriever": {"top_k": self.top_k}})["retriever"]["documents"]
            d_sources = [extract_source_name(d) for d in d_docs]
            d_metrics = evaluate_query_ranking(probe["probe_id"], d_sources, list(rel), 0.0)

            out.append(
                {
                    "probe_id": probe["probe_id"],
                    "question": q,
                    "relevant_source": probe["relevant_source"],
                    "bm25_top1": b_sources[0] if b_sources else "none",
                    "dense_top1": d_sources[0] if d_sources else "none",
                    "bm25_rr": b_metrics.reciprocal_rank,
                    "dense_rr": d_metrics.reciprocal_rank,
                    "note": probe["note"],
                }
            )
        return out


def save_comparison_chart(eval_data: dict[str, Any], out_path: Path) -> Path:
    """Render clean side-by-side Matplotlib comparison chart for BM25 vs Dense."""
    bm25 = eval_data["bm25_summary"]
    dense = eval_data["dense_summary"]

    labels = ["Precision@1", "Precision@3", "Precision@5", "Recall@5", "MRR"]
    bm25_vals = [
        bm25["mean_precision_at_1"],
        bm25["mean_precision_at_3"],
        bm25["mean_precision_at_5"],
        bm25["mean_recall_at_5"],
        bm25["mrr"],
    ]
    dense_vals = [
        dense["mean_precision_at_1"],
        dense["mean_precision_at_3"],
        dense["mean_precision_at_5"],
        dense["mean_recall_at_5"],
        dense["mrr"],
    ]

    x = list(range(len(labels)))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [2.2, 1.0]})
    bars_b = ax1.bar([i - width / 2 for i in x], bm25_vals, width, label="BM25 (Sparse)", color="#2B6CB0")
    bars_d = ax1.bar([i + width / 2 for i in x], dense_vals, width, label="Dense (nomic-embed-text)", color="#2F855A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0.0, 1.15)
    ax1.set_ylabel("Macro Mean Score")
    ax1.set_title("Haystack Retrieval Quality (5 PDFs, 10 Questions)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.5)
    for bar in list(bars_b) + list(bars_d):
        val = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    lat_labels = ["BM25", "Dense"]
    lat_vals = [bm25["mean_latency_ms"], dense["mean_latency_ms"]]
    lat_bars = ax2.bar(lat_labels, lat_vals, color=["#2B6CB0", "#2F855A"], width=0.45)
    ax2.set_ylabel("Mean Query Latency (ms)")
    ax2.set_title("Per-Query Latency")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in lat_bars:
        val = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, val + max(lat_vals, default=1.0) * 0.02, f"{val:.1f} ms", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def write_per_query_csv(per_query: list[dict[str, Any]], csv_path: Path) -> None:
    """Save clean CSV of per-query comparison metrics."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "question_id",
        "category",
        "relevant_source",
        "bm25_top1",
        "dense_top1",
        "bm25_p1",
        "dense_p1",
        "bm25_p3",
        "dense_p3",
        "bm25_p5",
        "dense_p5",
        "bm25_r5",
        "dense_r5",
        "bm25_rr",
        "dense_rr",
        "bm25_latency_ms",
        "dense_latency_ms",
        "winner",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_query:
            writer.writerow({k: row[k] for k in fieldnames})
