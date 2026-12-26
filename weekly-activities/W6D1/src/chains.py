"""Reusable LangChain 1.x LCEL chains: PromptTemplate -> Ollama LLM -> OutputParser."""

from __future__ import annotations

import time
from typing import Any, Dict, List

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable

from .llm_config import get_logger

logger = get_logger("w6.chains")


DEFAULT_TEXT_TEMPLATE = (
    "You are a concise technical assistant. Answer clearly in at most three sentences.\n"
    "Topic Area: {topic}\n"
    "Request: {question}"
)

DEFAULT_JSON_TEMPLATE = (
    "Return valid JSON only with keys {{\"summary\": string, \"key_takeaway\": string}}.\n"
    "Topic Area: {topic}\n"
    "Request: {question}"
)


def build_prompt_chain(
    llm: Runnable,
    template: str = DEFAULT_TEXT_TEMPLATE,
    json_output: bool = False,
) -> Runnable:
    """Compose PromptTemplate | LLM | OutputParser using modern LangChain LCEL."""
    prompt = PromptTemplate.from_template(template)
    parser: Runnable = JsonOutputParser() if json_output else StrOutputParser()
    return prompt | llm | parser


def run_five_chain_inputs(
    llm: Runnable,
    inputs: List[Dict[str, str]] | None = None,
    template: str = DEFAULT_TEXT_TEMPLATE,
) -> List[Dict[str, Any]]:
    """Execute PromptTemplate -> LLM -> StrOutputParser across 5 distinct validated inputs."""
    cases = inputs or [
        {"id": "C1_rag_concept", "topic": "RAG Systems", "question": "Why does Retrieval-Augmented Generation lower hallucination rates?"},
        {"id": "C2_lcel_pipes", "topic": "LangChain LCEL", "question": "What role does the pipe operator play in PromptTemplate | LLM | OutputParser?"},
        {"id": "C3_cosine_norm", "topic": "Vector Search", "question": "Why choose cosine similarity over raw Euclidean distance for document chunks?"},
        {"id": "C4_chunk_overlap", "topic": "Text Splitting", "question": "What problem does chunk overlap solve when splitting multi-paragraph PDFs?"},
        {"id": "C5_memory_tradeoff", "topic": "Conversational AI", "question": "What is the main context-window risk of unbounded ConversationBufferMemory?"},
    ]
    chain = build_prompt_chain(llm=llm, template=template, json_output=False)
    results: List[Dict[str, Any]] = []
    for idx, item in enumerate(cases, start=1):
        topic = item.get("topic", "").strip()
        question = item.get("question", "").strip()
        if not topic or not question:
            raise ValueError(f"Chain input #{idx} must provide non-empty 'topic' and 'question'.")
        t0 = time.perf_counter()
        output = str(chain.invoke({"topic": topic, "question": question})).strip()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        results.append(
            {
                "id": item.get("id", f"input_{idx}"),
                "topic": topic,
                "question": question,
                "output": output,
                "latency_ms": latency_ms,
                "char_count": len(output),
            }
        )
        logger.info("Chain %s completed in %.1f ms (%d chars)", results[-1]["id"], latency_ms, len(output))
    return results
