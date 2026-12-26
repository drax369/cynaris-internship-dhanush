"""Integrated Document Chatbot combining ChromaDB RAG, ConversationBufferMemory, LCEL, and 2-tool Agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.embeddings import Embeddings
from langchain_core.runnables import Runnable

from W6D1.src.agent_runner import build_two_tool_agent, extract_agent_trace
from W6D1.src.llm_config import build_chat_ollama, get_logger, is_ollama_online
from W6D1.src.memory import ConversationBufferMemory
from W6D4.src.rag_store import (
    LangChainChromaRAG,
    create_w6_sample_pdf,
    parse_and_chunk_pdf,
)

logger = get_logger("w6.d5.chatbot")


class DocumentChatbotService:
    """Cumulative Week 6 Document Chatbot supporting PDF RAG, conversational follow-ups, and agent tools."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "cynaris_w6d5_chatbot",
        llm: Optional[Runnable] = None,
        embedding_function: Optional[Embeddings] = None,
        model_name: Optional[str] = None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.model_name = model_name or "llama3.2:3b"
        self.llm = llm or build_chat_ollama(model=self.model_name, temperature=0.1, num_predict=260)
        self.rag = LangChainChromaRAG(
            persist_dir=self.persist_dir,
            collection_name=collection_name,
            embedding_function=embedding_function,
        )
        self.memory = ConversationBufferMemory(memory_key="history", return_messages=False)

    def close(self) -> None:
        self.rag.close()

    def collection_info(self) -> Dict[str, Any]:
        return self.rag.inspect()

    def reset_memory(self, session_id: str = "default") -> None:
        self.memory.clear(session_id)

    def ingest_pdfs(
        self,
        pdf_paths: List[Path],
        category: str = "uploaded_pdf",
        chunk_size: int = 400,
        chunk_overlap: int = 60,
    ) -> Dict[str, Any]:
        """Validate, chunk, deduplicate, and persist one or more PDF documents into ChromaDB."""
        total_added = 0
        total_skipped = 0
        errors: List[str] = []
        file_reports: List[Dict[str, Any]] = []

        for p in pdf_paths:
            path = Path(p)
            try:
                chunks = parse_and_chunk_pdf(
                    path,
                    category=category,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                ins = self.rag.add_documents_dedup(chunks)
                total_added += ins["added"]
                total_skipped += ins["skipped"]
                file_reports.append(
                    {
                        "file": path.name,
                        "status": "ingested",
                        "chunks": len(chunks),
                        "added": ins["added"],
                        "skipped": ins["skipped"],
                    }
                )
            except Exception as exc:
                msg = str(exc)
                errors.append(msg)
                file_reports.append({"file": path.name, "status": "error", "error": msg})

        return {
            "total_added": total_added,
            "total_skipped": total_skipped,
            "errors": errors,
            "files": file_reports,
            "collection_count": self.rag.count(),
        }

    def ask_document(
        self,
        question: str,
        session_id: str = "default",
        top_k: int = 3,
        min_similarity: float = 0.35,
        where: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Answer document question using memory-contextualized Chroma retrieval + grounded LCEL chain."""
        q_clean = (question or "").strip()
        if not q_clean:
            raise ValueError("Question must not be empty.")

        if self.rag.count() == 0:
            return {
                "mode": "rag",
                "question": q_clean,
                "answer": "Insufficient information in the supplied documents. Please ingest at least one PDF first.",
                "citations": [],
                "retrieved_chunks": [],
                "grounded_refusal": True,
                "retrieval_latency_ms": 0.0,
                "inference_latency_ms": 0.0,
                "session_turns": self.memory.turn_count(session_id),
            }

        prior_msgs = self.memory.get_session_messages(session_id)
        history_summary = self.memory.load_memory_variables(session_id)["history"] or "None"
        # Condense prior user subject into retrieval query when follow-ups reference earlier turns
        recent_human = [str(m.content) for m in prior_msgs if m.type == "human"][-1:]
        retrieval_query = f"{recent_human[0]} | Follow-up: {q_clean}" if recent_human else q_clean

        try:
            rag_res = self.rag.answer_question(
                question=q_clean if not recent_human else q_clean,
                llm=self.llm,
                top_k=top_k,
                where=where,
                min_similarity=min_similarity,
                history_summary=str(history_summary)[-1200:],
            )
            # If current follow-up alone yields 0 hits and a prior turn exists, retry search with condensed context
            if rag_res["grounded_refusal"] and not rag_res["retrieved_chunks"] and recent_human:
                hits = self.rag.similarity_search(
                    retrieval_query,
                    top_k=top_k,
                    where=where,
                    min_similarity=min_similarity,
                )
                if hits:
                    rag_res = self.rag.answer_question(
                        question=f"{q_clean} (context clarification: {recent_human[0]})",
                        llm=self.llm,
                        top_k=top_k,
                        where=where,
                        min_similarity=min_similarity,
                        history_summary=str(history_summary)[-1200:],
                    )
        except Exception as exc:
            logger.error("RAG execution failure: %s", exc)
            return {
                "mode": "rag",
                "question": q_clean,
                "answer": f"Service error while querying Ollama/ChromaDB: {exc}",
                "citations": [],
                "retrieved_chunks": [],
                "grounded_refusal": True,
                "retrieval_latency_ms": 0.0,
                "inference_latency_ms": 0.0,
                "error": str(exc),
                "session_turns": self.memory.turn_count(session_id),
            }

        self.memory.save_context(q_clean, rag_res["answer"], session_id=session_id)
        return {
            "mode": "rag",
            **rag_res,
            "session_turns": self.memory.turn_count(session_id),
        }

    def ask_agent(self, task: str) -> Dict[str, Any]:
        """Run two-tool LangChain agent for explicit arithmetic or simulated web-search tasks."""
        q_clean = (task or "").strip()
        if not q_clean:
            raise ValueError("Agent task must not be empty.")
        agent = build_two_tool_agent(llm=self.llm)
        state = agent.invoke({"messages": [{"role": "user", "content": q_clean}]})
        trace = extract_agent_trace(state.get("messages", []))
        return {
            "mode": "agent",
            "question": q_clean,
            "answer": trace["final_answer"],
            "tools_invoked": trace["tools_invoked"],
            "steps": trace["steps"],
        }

    @staticmethod
    def service_health() -> Dict[str, Any]:
        return {"ollama_online": is_ollama_online()}


def prepare_default_w6d5_pdfs(raw_dir: Path) -> List[Path]:
    """Create reproducible sample PDF fixture inside W6D5/data/raw/."""
    out_dir = Path(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return [create_w6_sample_pdf(out_dir / "cynaris_w6_langchain_guide.pdf")]
