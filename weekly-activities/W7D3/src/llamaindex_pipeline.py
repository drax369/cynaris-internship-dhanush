"""LlamaIndex VectorStoreIndex (in-memory & ChromaVectorStore) pipeline with latency separation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
import time
from typing import Any

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from W7_shared.chroma_helpers import close_chroma_client, get_or_create_cosine_collection, open_persistent_client
from W7_shared.corpus import ensure_shared_text_corpus
from W7_shared.ollama_client import DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL, DEFAULT_OLLAMA_URL


LLAMAINDEX_10_QUERIES: tuple[dict[str, Any], ...] = (
    {
        "query_id": "LI01",
        "type": "factual_lookup",
        "query": "What chunk_size, chunk_overlap, and HNSW ef_construction settings are specified in Technical Guide 01?",
        "expected_sources": ["01_rag_chunking_and_indexing.txt"],
    },
    {
        "query_id": "LI02",
        "type": "factual_lookup",
        "query": "What do ERR-CHROMA-409 and VEC-DIM-768 represent in the hybrid retrieval guide?",
        "expected_sources": ["02_hybrid_retrieval_bm25_dense.txt"],
    },
    {
        "query_id": "LI03",
        "type": "factual_lookup",
        "query": "What Okapi BM25 k1 and b constants and RRF constant k are documented in Technical Guide 02?",
        "expected_sources": ["02_hybrid_retrieval_bm25_dense.txt"],
    },
    {
        "query_id": "LI04",
        "type": "summarization",
        "query": "Summarize the 6 GB RTX 4050 VRAM memory budget and sequential execution constraints from Technical Guide 03.",
        "expected_sources": ["03_local_llm_quantization_vram.txt"],
    },
    {
        "query_id": "LI05",
        "type": "factual_lookup",
        "query": "How does keep_alive = 0 relate to cold-start model swaps versus warm inference latency?",
        "expected_sources": ["03_local_llm_quantization_vram.txt"],
    },
    {
        "query_id": "LI06",
        "type": "factual_lookup",
        "query": "Which LlamaIndex classes connect to disk-backed Chroma storage across restarts?",
        "expected_sources": ["04_llamaindex_chroma_architecture.txt"],
    },
    {
        "query_id": "LI07",
        "type": "conceptual_rationale",
        "query": "Why must RAG benchmarks track indexing latency separately from query and generation latency?",
        "expected_sources": ["04_llamaindex_chroma_architecture.txt"],
    },
    {
        "query_id": "LI08",
        "type": "factual_lookup",
        "query": "What abstention policy phrase and MLflow metrics are required in Technical Guide 05?",
        "expected_sources": ["05_mlops_rag_evaluation_security.txt"],
    },
    {
        "query_id": "LI09",
        "type": "summarization",
        "query": "Summarize the security rules against prompt injection and untrusted pickle or joblib files.",
        "expected_sources": ["05_mlops_rag_evaluation_security.txt"],
    },
    {
        "query_id": "LI10",
        "type": "cross_file_synthesis",
        "query": "Compare how Guide 01 configures ChromaDB cosine metadata versus how Guide 04 reloads ChromaVectorStore with similarity_top_k.",
        "expected_sources": ["01_rag_chunking_and_indexing.txt", "04_llamaindex_chroma_architecture.txt"],
    },
)


def extract_citations(response: Any) -> list[dict[str, Any]]:
    """Extract normalized filename and score citations from LlamaIndex response.source_nodes."""
    citations: list[dict[str, Any]] = []
    for rank, node_with_score in enumerate(getattr(response, "source_nodes", []) or [], start=1):
        meta = getattr(node_with_score.node, "metadata", {}) or {}
        file_name = meta.get("file_name") or (Path(meta["file_path"]).name if meta.get("file_path") else "unknown.txt")
        score = getattr(node_with_score, "score", None)
        snippet = " ".join(node_with_score.node.get_content().split())[:150]
        citations.append(
            {
                "rank": rank,
                "file_name": str(file_name),
                "score": round(float(score), 4) if score is not None else None,
                "snippet": snippet,
            }
        )
    return citations


@dataclass
class LlamaIndexBenchmarkRunner:
    """Runs identical 10 queries across in-memory VectorStoreIndex and persistent ChromaVectorStore."""

    text_dir: Path | None = None
    chroma_dir: Path | None = None
    collection_name: str = "w7d3_llamaindex_docs"
    similarity_top_k: int = 3
    chat_model: str = DEFAULT_CHAT_MODEL
    embed_model_name: str = DEFAULT_EMBED_MODEL
    ollama_url: str = DEFAULT_OLLAMA_URL
    llm: Any | None = None
    embed_model: Any | None = None
    transformations: list[Any] = field(default_factory=lambda: [SentenceSplitter(chunk_size=320, chunk_overlap=40)])

    def _get_llm(self) -> Any:
        if self.llm is not None:
            return self.llm
        return Ollama(
            model=self.chat_model,
            base_url=self.ollama_url,
            temperature=0.1,
            request_timeout=120.0,
            keep_alive="5m",
            additional_kwargs={"num_predict": 220, "seed": 42},
        )

    def _get_embed_model(self) -> Any:
        if self.embed_model is not None:
            return self.embed_model
        return OllamaEmbedding(
            model_name=self.embed_model_name,
            base_url=self.ollama_url,
            embed_batch_size=8,
            keep_alive="5m",
            client_kwargs={"timeout": 180.0},
        )

    def _run_queries(self, query_engine: Any, queries: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for item in queries:
            t0 = time.perf_counter()
            response = query_engine.query(item["query"])
            query_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            citations = extract_citations(response)
            cited_files = [c["file_name"] for c in citations]
            expected = set(item["expected_sources"])
            hit = any(src in expected for src in cited_files)
            results.append(
                {
                    "query_id": item["query_id"],
                    "type": item["type"],
                    "query": item["query"],
                    "expected_sources": item["expected_sources"],
                    "cited_files": cited_files,
                    "source_hit": hit,
                    "citations": citations,
                    "answer": str(response).strip(),
                    "query_generation_latency_ms": query_ms,
                }
            )
        return results

    def run_all(self, queries: tuple[dict[str, Any], ...] = LLAMAINDEX_10_QUERIES) -> dict[str, Any]:
        """Run document loading, in-memory indexing/querying, Chroma persistence/reload, and comparison."""
        txt_paths = ensure_shared_text_corpus(self.text_dir)
        input_dir = txt_paths[0].parent

        documents = SimpleDirectoryReader(input_dir=str(input_dir), required_exts=[".txt"]).load_data()
        embed_model = self._get_embed_model()
        llm = self._get_llm()

        # Phase A: In-Memory VectorStoreIndex
        t_mem_idx = time.perf_counter()
        mem_index = VectorStoreIndex.from_documents(
            documents,
            embed_model=embed_model,
            transformations=self.transformations,
        )
        in_memory_indexing_ms = round((time.perf_counter() - t_mem_idx) * 1000.0, 2)
        mem_engine = mem_index.as_query_engine(llm=llm, similarity_top_k=self.similarity_top_k)
        mem_results = self._run_queries(mem_engine, queries)

        # Phase B: Persistent ChromaVectorStore (fresh write + clean disk reload)
        store_path = self.chroma_dir or (Path(__file__).resolve().parents[1] / "data" / "chroma_store")
        client = None
        reloaded_client = None
        try:
            client = open_persistent_client(store_path)
            try:
                client.delete_collection(self.collection_name)
            except Exception:
                pass
            chroma_col = get_or_create_cosine_collection(client, self.collection_name)
            vector_store = ChromaVectorStore(chroma_collection=chroma_col)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)

            t_chr_idx = time.perf_counter()
            VectorStoreIndex.from_documents(
                documents,
                storage_context=storage_context,
                embed_model=embed_model,
                transformations=self.transformations,
            )
            chroma_indexing_ms = round((time.perf_counter() - t_chr_idx) * 1000.0, 2)
            persisted_count = chroma_col.count()
            del storage_context, vector_store, chroma_col
            close_chroma_client(client)
            client = None

            # Reload from disk without re-embedding documents
            t_reload = time.perf_counter()
            reloaded_client = open_persistent_client(store_path)
            reloaded_col = get_or_create_cosine_collection(reloaded_client, self.collection_name)
            reloaded_store = ChromaVectorStore(chroma_collection=reloaded_col)
            reloaded_index = VectorStoreIndex.from_vector_store(reloaded_store, embed_model=embed_model)
            chroma_reload_ms = round((time.perf_counter() - t_reload) * 1000.0, 2)
            reloaded_count = reloaded_col.count()

            chroma_engine = reloaded_index.as_query_engine(llm=llm, similarity_top_k=self.similarity_top_k)
            chroma_results = self._run_queries(chroma_engine, queries)
        finally:
            close_chroma_client(client)
            close_chroma_client(reloaded_client)

        return {
            "corpus": {
                "text_files": len(txt_paths),
                "loaded_documents": len(documents),
                "chroma_collection": self.collection_name,
                "persisted_vectors": persisted_count,
                "reloaded_vectors": reloaded_count,
            },
            "latency_summary": {
                "in_memory_indexing_ms": in_memory_indexing_ms,
                "chroma_indexing_ms": chroma_indexing_ms,
                "chroma_disk_reload_ms": chroma_reload_ms,
                "in_memory_mean_query_ms": round(mean(r["query_generation_latency_ms"] for r in mem_results), 2),
                "chroma_mean_query_ms": round(mean(r["query_generation_latency_ms"] for r in chroma_results), 2),
            },
            "citation_summary": {
                "in_memory_source_hit_rate": round(sum(1 for r in mem_results if r["source_hit"]) / len(mem_results), 4),
                "chroma_source_hit_rate": round(sum(1 for r in chroma_results if r["source_hit"]) / len(chroma_results), 4),
            },
            "in_memory_results": mem_results,
            "chroma_results": chroma_results,
        }
