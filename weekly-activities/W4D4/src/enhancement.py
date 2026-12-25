"""W4D4 Enhancement Day 1 Skeleton: Metadata-Filtered & Multi-Query RAG Foundation."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.pipeline import Pipeline

ALLOWED_METADATA_FIELDS = frozenset(
    {"week_id", "module_name", "doc_type", "section_header", "file_path", "source"}
)


def _resolve_repo_paths() -> Dict[str, Path]:
    """Locate sibling read-only Week 2, Week 3, and Week 4 directories cleanly."""
    wa_root = Path(__file__).resolve().parents[2]
    return {
        "wa_root": wa_root,
        "w2d5": wa_root / "W2D5",
        "w3d5": wa_root / "W3D5",
        "w4d2": wa_root / "W4D2",
        "w4d3": wa_root / "W4D3",
    }


def load_w4d3_rag_module():
    """Load W4D3/src/rag_pipeline.py via importlib without colliding with W4D4's src package."""
    mod_name = "w4d3_rag_pipeline"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    paths = _resolve_repo_paths()
    target = paths["w4d3"] / "src" / "rag_pipeline.py"
    if not target.exists():
        raise FileNotFoundError(f"Expected W4D3 RAG module at {target}")
    spec = importlib.util.spec_from_file_location(mod_name, str(target))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec for {target}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _import_w4d3_and_w2d5() -> Tuple[Any, Any, Any]:
    """Reuse existing W2D5 preprocessing and W4D3 RAG utilities without modifying them."""
    paths = _resolve_repo_paths()
    if str(paths["w2d5"]) not in sys.path:
        sys.path.insert(0, str(paths["w2d5"]))

    from preprocessing.pipeline import REQUIRED_BASE_COLUMNS, TARGET_COLUMN

    w4d3_rag = load_w4d3_rag_module()
    return (
        (REQUIRED_BASE_COLUMNS, TARGET_COLUMN),
        (w4d3_rag.LocalDeterministicEmbeddings, w4d3_rag.is_ollama_reachable, w4d3_rag.release_chroma_client),
        paths,
    )


def extract_metadata_for_doc(doc_path: Path, week_id: str, doc_type: str) -> Dict[str, str]:
    """Construct Subtask 1 structured metadata matching W3D5 enhancement_plan.md schema."""
    text = doc_path.read_text(encoding="utf-8")
    first_header = "General"
    for line in text.splitlines():
        if line.startswith("#"):
            first_header = line.lstrip("# ").strip()
            break
    return {
        "week_id": week_id,
        "module_name": doc_path.parent.name,
        "doc_type": doc_type,
        "section_header": first_header,
        "file_path": str(doc_path.name),
        "source": doc_path.name,
    }


def build_metadata_chunks(
    doc_specs: List[Dict[str, Any]],
    chunk_size: int = 450,
    chunk_overlap: int = 75,
) -> List[Document]:
    """Ingest Markdown docs and split into LangChain chunks with enriched section metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    all_chunks: List[Document] = []
    for spec in doc_specs:
        path = Path(spec["path"])
        if not path.exists():
            raise FileNotFoundError(f"Corpus document missing: {path}")
        content = path.read_text(encoding="utf-8")
        if not content.strip():
            continue
        base_meta = extract_metadata_for_doc(
            path,
            week_id=str(spec["week_id"]),
            doc_type=str(spec["doc_type"]),
        )
        raw_doc = Document(page_content=content, metadata=base_meta)
        split_docs = splitter.split_documents([raw_doc])
        for chunk in split_docs:
            # Capture chunk-level Markdown heading if present at chunk start
            match = re.search(r"^#{1,3}\s+(.+)$", chunk.page_content, flags=re.MULTILINE)
            if match:
                chunk.metadata["section_header"] = match.group(1).strip()
            all_chunks.append(chunk)
    if not all_chunks:
        raise ValueError("Metadata chunk builder produced zero chunks.")
    return all_chunks


class Enhancement:
    """Day 1 Enhancement skeleton bridging W4D2 tabular pipeline and Day 1 RAG foundations."""

    def __init__(self, model_path: str = "models/tuned_model.pkl") -> None:
        """Load the W4D2 tuned model safely and initialize Day 1 RAG enhancement state."""
        tabular_consts, rag_helpers, paths = _import_w4d3_and_w2d5()
        self._required_base_cols, self._target_col = tabular_consts
        self._EmbeddingsCls, self._is_ollama_reachable, self._release_chroma = rag_helpers
        self._paths = paths

        requested = Path(model_path)
        if not requested.exists():
            # Preserve starter default 'models/tuned_model.pkl' compatibility when invoked from W4D4
            if model_path == "models/tuned_model.pkl":
                fallback_model = paths["w4d2"] / "models" / "tuned_model.pkl"
                if fallback_model.exists():
                    requested = fallback_model
                else:
                    raise FileNotFoundError(f"Default model artifact not found at {fallback_model}")
            else:
                raise FileNotFoundError(f"Specified model_path does not exist: {model_path}")

        loaded = joblib.load(requested)
        if not isinstance(loaded, Pipeline):
            raise TypeError(f"Expected sklearn Pipeline in {requested}, got {type(loaded)}")

        self.model_path: str = str(requested)
        self.model: Pipeline = loaded
        self.vectorstore: Optional[Chroma] = None
        self.indexed_chunks: int = 0
        self.ollama_model: str = "llama3.2:latest"
        self.ollama_base_url: str = "http://127.0.0.1:11434"
        self.day1_status: Dict[str, Any] = {
            "implemented": [
                "W4D2 tuned_model.pkl loading & raw-DataFrame preprocessing compatibility",
                "Subtask 1 foundation: structured metadata schema (week_id, module_name, doc_type, section_header, file_path)",
                "Metadata filter validation and ChromaDB where-clause query interface",
                "Multi-query reformulation interface with offline deterministic fallback",
            ],
            "todos_pending": [
                "TODO (W4D4+ / Subtask 2): Implement Reciprocal Rank Fusion (RRF) weighted ranking & citation verifier",
                "TODO (W4D5 / Subtask 3): Build 20-question golden Q&A set & run baseline vs filtered vs multi-query ablation",
            ],
        }

    def initialize_rag_index(
        self,
        persist_dir: Path,
        doc_specs: Optional[List[Dict[str, Any]]] = None,
        collection_name: str = "w4d4_enhancement_day1",
    ) -> int:
        """Ingest repository docs with Day 1 metadata schema into a persistent ChromaDB store."""
        if doc_specs is None:
            doc_specs = [
                {
                    "path": self._paths["w3d5"] / "docs" / "enhancement_plan.md",
                    "week_id": "W3D5",
                    "doc_type": "enhancement_plan",
                },
                {
                    "path": self._paths["w4d2"] / "models" / "model_card.md",
                    "week_id": "W4D2",
                    "doc_type": "model_card",
                },
                {
                    "path": self._paths["w4d3"] / "docs" / "model_performance.md",
                    "week_id": "W4D3",
                    "doc_type": "evaluation_report",
                },
                {
                    "path": self._paths["w4d3"] / "docs" / "rag_metrics_reference.md",
                    "week_id": "W4D3",
                    "doc_type": "reference_guide",
                },
            ]

        chunks = build_metadata_chunks(doc_specs)
        persist_path = Path(persist_dir)
        persist_path.mkdir(parents=True, exist_ok=True)
        if self.vectorstore is not None:
            self._release_chroma(self.vectorstore)

        embeddings = self._EmbeddingsCls(n_features=384)
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=collection_name,
            persist_directory=str(persist_path),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.indexed_chunks = int(self.vectorstore._collection.count())
        return self.indexed_chunks

    def close_rag_index(self) -> None:
        """Release ChromaDB client handles cleanly so temporary directories can be deleted."""
        if self.vectorstore is not None:
            self._release_chroma(self.vectorstore)
            self.vectorstore = None

    @staticmethod
    def validate_metadata_filter(metadata_filter: Optional[Dict[str, str]]) -> Optional[Dict[str, Any]]:
        """Validate metadata filter keys against the approved schema and format ChromaDB predicate."""
        if metadata_filter is None or len(metadata_filter) == 0:
            return None
        if not isinstance(metadata_filter, dict):
            raise TypeError("metadata_filter must be a dict mapping field -> value.")

        invalid = set(metadata_filter.keys()) - ALLOWED_METADATA_FIELDS
        if invalid:
            raise ValueError(
                f"Unsupported metadata filter fields {sorted(invalid)}; allowed={sorted(ALLOWED_METADATA_FIELDS)}"
            )

        items = [{str(k): str(v)} for k, v in metadata_filter.items()]
        return items[0] if len(items) == 1 else {"$and": items}

    def generate_multi_queries(
        self,
        query: str,
        n_variants: int = 3,
        use_ollama_if_available: bool = True,
    ) -> Tuple[List[str], str]:
        """Generate multi-query variants using Ollama when available, else deterministic templates."""
        clean_q = query.strip()
        if not clean_q:
            raise ValueError("Query string cannot be empty.")

        if use_ollama_if_available and self._is_ollama_reachable(self.ollama_base_url):
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "Generate concise search reformulations of the user's AI/ML question, one per line, without numbering or preamble.",
                    ),
                    ("human", "Produce {n} distinct search queries for:\n{query}"),
                ]
            )
            llm = ChatOllama(
                model=self.ollama_model,
                base_url=self.ollama_base_url,
                temperature=0.0,
                num_predict=100,
                client_kwargs={"timeout": 30.0},
            )
            try:
                raw_text = (prompt | llm | StrOutputParser()).invoke({"n": n_variants, "query": clean_q})
                lines = [ln.strip("-*0123456789. ").strip() for ln in raw_text.splitlines() if ln.strip()]
                unique = [clean_q]
                for ln in lines:
                    if ln and ln.lower() not in {u.lower() for u in unique}:
                        unique.append(ln)
                if len(unique) >= 2:
                    return unique[: max(n_variants, 2)], f"ollama_live:{self.ollama_model}"
            except Exception:
                pass

        # Deterministic offline multi-query expansion fallback
        variants = [
            clean_q,
            f"evaluation metrics and baseline comparison for {clean_q}",
            f"technical summary details about {clean_q}",
        ]
        return variants[:n_variants], "deterministic_offline_fallback"

    def preprocess(self, data: pd.DataFrame) -> pd.DataFrame:
        """Validate raw Titanic input DataFrame while preserving W4D2 pipeline compatibility."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Expected input data to be a pandas DataFrame.")
        if data.empty:
            raise ValueError("Input DataFrame cannot be empty.")

        missing = [c for c in self._required_base_cols if c not in data.columns]
        if missing:
            raise ValueError(f"Missing required raw Titanic predictor columns: {missing}")

        cleaned = data.copy()
        if self._target_col in cleaned.columns:
            cleaned = cleaned.drop(columns=[self._target_col])
        return cleaned

    def run(
        self,
        input_data: Union[pd.DataFrame, str],
        metadata_filter: Optional[Dict[str, str]] = None,
        top_k: int = 3,
        use_ollama_if_available: bool = True,
    ) -> Dict[str, Any]:
        """Run compatible W4D2 tabular prediction on DataFrames or Day 1 RAG retrieval on queries."""
        if isinstance(input_data, pd.DataFrame):
            X_ready = self.preprocess(input_data)
            preds = self.model.predict(X_ready)
            probs = self.model.predict_proba(X_ready)[:, 1]
            return {
                "mode": "tabular_prediction",
                "n_records": int(len(X_ready)),
                "predictions": [int(v) for v in preds],
                "probabilities": [round(float(p), 4) for p in probs],
            }

        if isinstance(input_data, str):
            if self.vectorstore is None:
                raise RuntimeError("RAG index not initialized. Call initialize_rag_index() first.")

            chroma_where = self.validate_metadata_filter(metadata_filter)
            queries, query_gen_mode = self.generate_multi_queries(
                input_data, n_variants=3, use_ollama_if_available=use_ollama_if_available
            )

            # Day 1 skeleton deduplication (TODO: replace simple distance sort with full RRF in Day 2)
            seen_hashes: set[str] = set()
            merged_hits: List[Tuple[Document, float]] = []
            fallback_applied = False

            for q in queries:
                hits = self.vectorstore.similarity_search_with_score(q, k=top_k, filter=chroma_where)
                for doc, dist in hits:
                    digest = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()[:16]
                    if digest not in seen_hashes:
                        seen_hashes.add(digest)
                        merged_hits.append((doc, float(dist)))

            if not merged_hits and chroma_where is not None:
                # Safe fallback if overly narrow metadata filter returned zero chunks
                fallback_applied = True
                hits = self.vectorstore.similarity_search_with_score(queries[0], k=top_k)
                for doc, dist in hits:
                    merged_hits.append((doc, float(dist)))

            merged_hits.sort(key=lambda pair: pair[1])
            top_docs = [doc for doc, _ in merged_hits[:top_k]]

            return {
                "mode": "rag_day1_skeleton",
                "original_query": input_data,
                "multi_queries": queries,
                "query_generation_mode": query_gen_mode,
                "metadata_filter": chroma_where,
                "filter_fallback_applied": fallback_applied,
                "retrieved_sources": [d.metadata.get("source", "unknown") for d in top_docs],
                "retrieved_week_ids": [d.metadata.get("week_id", "unknown") for d in top_docs],
                "cosines": [round(1.0 - dist, 4) for _, dist in merged_hits[:top_k]],
                "retrieved_excerpts": [d.page_content[:180] for d in top_docs],
            }

        raise TypeError("input_data must be a raw Titanic pd.DataFrame or a RAG query str.")

    def evaluate(self) -> Dict[str, Any]:
        """Report honest Day 1 skeleton readiness status and pending Subtask 2/3 TODOs."""
        return {
            "status": "day1_skeleton_ready_todos_pending",
            "model_loaded": self.model is not None,
            "model_class": type(self.model).__name__,
            "final_estimator": type(self.model.named_steps["classifier"]).__name__,
            "rag_index_ready": self.vectorstore is not None,
            "indexed_chunks": self.indexed_chunks,
            **self.day1_status,
        }
