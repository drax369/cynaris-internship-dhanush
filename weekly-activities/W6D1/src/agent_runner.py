"""Reusable LangChain 1.7 agent builder and ReAct trace extractor using Ollama + 2 tools."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage

from .llm_config import get_logger
from .tools import DEFAULT_TOOLS

logger = get_logger("w6.agent")

AGENT_SYSTEM_PROMPT = (
    "You are a precise technical assistant with access to two tools:\n"
    "1. `calculator` for exact arithmetic expressions.\n"
    "2. `web_search_stub` for simulated static lookup notes about Ollama, ChromaDB, LangChain, and RTX 4050.\n"
    "Always invoke the appropriate tool rather than guessing arithmetic or simulated web facts, then summarize concisely."
)


def build_two_tool_agent(llm: Any, tools: Sequence[Any] | None = None, system_prompt: str = AGENT_SYSTEM_PROMPT) -> Any:
    """Create a LangChain 1.7 CompiledStateGraph agent with calculator and web_search_stub."""
    return create_agent(model=llm, tools=list(tools or DEFAULT_TOOLS), system_prompt=system_prompt)


def extract_agent_trace(messages: Sequence[Any]) -> Dict[str, Any]:
    """Extract Thought/Action -> Observation -> Final Answer steps from LangGraph agent messages."""
    steps: List[Dict[str, Any]] = []
    tool_calls_used: List[Dict[str, Any]] = []
    final_answer = ""

    pending_calls: Dict[str, Dict[str, Any]] = {}
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                call_info = {
                    "id": tc.get("id"),
                    "tool": tc.get("name"),
                    "args": tc.get("args"),
                }
                pending_calls[str(tc.get("id"))] = call_info
                tool_calls_used.append(call_info)
                steps.append(
                    {
                        "phase": "Thought/Action",
                        "tool": tc.get("name"),
                        "args": tc.get("args"),
                    }
                )
        elif isinstance(msg, ToolMessage):
            steps.append(
                {
                    "phase": "Observation",
                    "tool": getattr(msg, "name", "tool"),
                    "observation": str(msg.content),
                }
            )
        elif isinstance(msg, AIMessage) and str(msg.content).strip():
            final_answer = str(msg.content).strip()

    return {
        "steps": steps,
        "tools_invoked": tool_calls_used,
        "final_answer": final_answer,
    }


def run_agent_tasks(
    agent: Any,
    tasks: List[Dict[str, str]] | None = None,
) -> List[Dict[str, Any]]:
    """Run three representative agent tasks and record traces, tools called, and latency."""
    task_list = tasks or [
        {
            "id": "T1_calculator_budget",
            "task": "Use the calculator tool to compute (6141 - 2048) * 2 and report the exact result.",
        },
        {
            "id": "T2_web_stub_lookup",
            "task": "Use web_search_stub to look up ChromaDB cosine configuration notes and summarize it clearly.",
        },
        {
            "id": "T3_multi_tool_synthesis",
            "task": "Use web_search_stub to check RTX 4050 VRAM and calculator to compute 15 percent of 450 characters, combining both findings.",
        },
    ]

    results: List[Dict[str, Any]] = []
    for item in task_list:
        t0 = time.perf_counter()
        raw_state = agent.invoke({"messages": [{"role": "user", "content": item["task"]}]})
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = extract_agent_trace(raw_state.get("messages", []))
        results.append(
            {
                "id": item["id"],
                "task": item["task"],
                "latency_ms": latency_ms,
                "tools_called": [t["tool"] for t in trace["tools_invoked"]],
                "trace_steps": trace["steps"],
                "final_answer": trace["final_answer"],
            }
        )
        logger.info("Agent task %s used tools %s in %.1f ms", item["id"], results[-1]["tools_called"], latency_ms)
    return results
