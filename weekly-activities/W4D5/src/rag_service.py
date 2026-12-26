"""W4D5 RAG Service integrating W4D3 LangChain/ChromaDB/Ollama and W4D4 metadata filtering & multi-query."""

from __future__ import annotations

import gc
import importlib.util
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama


def _resolve_wa_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_sibling_module(mod_name: str, file_path: Path):
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    if not file_path.exists():
        raise FileNotFoundError(f"Expected sibling module at {file_path}")
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec for {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


class RAGService:
    """Reusable startup-initialized RAG engine reusing W4D3 + W4D4 capabilities safely."""

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        use_ollama_if_available: bool = True,
        ollama_model: str = "llama3.2:latest",
        ollama_base_url: str = "http://127.0.0.1:11434",
    ) -> None:
        self.wa_root = _resolve_wa_root()
        self.use_ollama_if_available = use_ollama_if_available
        self.ollama_model = ollama_model
        self.ollama_base_url = ollama_base_url

        self._temp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
        if persist_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="w4d5_rag_", ignore_cleanup_errors=True)
            self.persist_dir = Path(self._temp_dir.name)
        else:
            self.persist_dir = Path(persist_dir)

        self.w4d3_rag = _load_sibling_module(
            "w4d3_rag_pipeline_for_w4d5",
            self.wa_root / "W4D3" / "src" / "rag_pipeline.py",
        )
        # Ensure W4D4's helper does not look inside W4D5's 'src'
        self.w4d4_enh_mod = _load_sibling_module(
            "w4d4_enhancement_for_w4d5",
            self.wa_root / "W4D4" / "src" / "enhancement.py",
        )

        # Initialize W4D4 Enhancement RAG index without loading W4D2 model twice unless needed
        w4d2_model_path = str(self.wa_root / "W4D2" / "models" / "tuned_model.pkl")
        self.enhancement = self.w4d4_enh_mod.Enhancement(model_path=w4d2_model_path)
        self.indexed_chunks: int = self.enhancement.initialize_rag_index(
            persist_dir=self.persist_dir,
            collection_name="w4d5_serving_rag",
        )

    def ollama_reachable(self) -> bool:
        """Probe Ollama daemon reachability."""
        if not self.use_ollama_if_available:
            return False
        return bool(self.w4d3_rag.is_ollama_reachable(self.ollama_base_url))

    def answer_question(
        self,
        question: str,
        top_k: int = 3,
        metadata_filter: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Run W4D4 metadata-filtered multi-query retrieval and W4D3 Ollama / offline generation."""
        retrieval = self.enhancement.run(
            question,
            metadata_filter=metadata_filter,
            top_k=top_k,
            use_ollama_if_available=self.use_ollama_if_available,
        )

        # Fetch full Document objects matching retrieved excerpts for rich metadata & prompt context
        assert self.enhancement.vectorstore is not None
        chroma_where = retrieval["metadata_filter"] if not retrieval["filter_fallback_applied"] else None
        raw_hits = self.enhancement.vectorstore.similarity_search_with_score(
            retrieval["multi_queries"][0],
            k=top_k,
            filter=chroma_where,
        )
        docs = [doc for doc, _ in raw_hits]
        metadata_list = [
            {str(k): str(v) for k, v in d.metadata.items()}
            for d in docs
        ]
        sources = [d.metadata.get("source", "unknown") for d in docs]
        cosines = [round(1.0 - float(dist), 4) for _, dist in raw_hits]

        context_block = "\n\n---\n\n".join(
            f"Source: {d.metadata.get('source', 'unknown')} (week={d.metadata.get('week_id', 'N/A')})\n{d.page_content}"
            for d in docs
        )

        generation_mode = "extractive_offline_fallback"
        answer: str
        if self.ollama_reachable():
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "Answer concisely using ONLY the retrieved context below and cite the exact source filenames.",
                    ),
                    ("human", "Context:\n{context}\n\nQuestion: {question}"),
                ]
            )
            llm = ChatOllama(
                model=self.ollama_model,
                base_url=self.ollama_base_url,
                temperature=0.0,
                num_predict=200,
                client_kwargs={"timeout": 45.0},
            )
            try:
                answer = (prompt | llm | StrOutputParser()).invoke(
                    {"context": context_block, "question": question}
                ).strip()
                generation_mode = f"ollama_live:{self.ollama_model}"
            except Exception:
                answer = self.w4d3_rag._extractive_grounded_answer(question, docs)
        else:
            answer = self.w4d3_rag._extractive_grounded_answer(question, docs)

        return {
            "question": question,
            "answer": answer,
            "generation_mode": generation_mode,
            "query_generation_mode": retrieval["query_generation_mode"],
            "multi_queries_used": retrieval["multi_queries"],
            "retrieved_sources": sources,
            "retrieved_metadata": metadata_list,
            "cosines": cosines,
            "filter_fallback_applied": retrieval["filter_fallback_applied"],
        }

    def close(self) -> None:
        """Release ChromaDB resources and temporary index cleanly on shutdown."""
        self.enhancement.close_rag_index()
        gc.collect()
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None
