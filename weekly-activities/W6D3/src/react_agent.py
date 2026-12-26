"""W6D3 ReAct-style tool orchestration, error handling, and trace formatting over shared W6D1 tools."""

from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.runnables import Runnable

from W6D1.src.agent_runner import build_two_tool_agent, extract_agent_trace, run_agent_tasks
from W6D1.src.tools import TOOL_EXECUTION_LOG, calculator, clear_tool_log, web_search_stub


def format_react_trace(trace_steps: List[Dict[str, Any]], final_answer: str) -> str:
    """Format LangGraph tool-calling messages into readable ReAct Thought/Action -> Observation lines."""
    lines: List[str] = []
    for idx, step in enumerate(trace_steps, start=1):
        phase = step.get("phase")
        if phase == "Thought/Action":
            lines.append(f"Step {idx} [Thought/Action]: tool={step.get('tool')} args={step.get('args')}")
        elif phase == "Observation":
            lines.append(f"Step {idx} [Observation]: {step.get('observation')}")
    lines.append(f"Final Answer: {final_answer}")
    return "\n".join(lines)


def run_tool_error_handling_probes() -> List[Dict[str, Any]]:
    """Verify calculator and simulated web-search error recovery cleanly without raising unhandled crashes."""
    clear_tool_log()
    probes = [
        ("divide_by_zero", calculator, {"expression": "100 / 0"}),
        ("unsafe_code_injection", calculator, {"expression": "open('secret.txt').read()"}),
        ("empty_web_query", web_search_stub, {"query": "   "}),
        ("unmatched_web_query", web_search_stub, {"query": "quantum flux capacitor"}),
    ]
    results: List[Dict[str, Any]] = []
    for probe_id, tool_obj, args in probes:
        output = tool_obj.invoke(args)
        results.append({"probe_id": probe_id, "tool": tool_obj.name, "args": args, "output": output})
    return results


def run_w6d3_react_suite(llm: Runnable) -> Dict[str, Any]:
    """Execute 3 multi-domain tool tasks and capture ReAct traces alongside error-recovery probes."""
    error_probes = run_tool_error_handling_probes()
    clear_tool_log()
    agent = build_two_tool_agent(llm=llm)
    custom_tasks = [
        {
            "id": "A1_arithmetic_token_cost",
            "task": "Use calculator to compute ((1937 - 775) * 2.50) / 1000000 and explain the numeric savings.",
        },
        {
            "id": "A2_web_stub_ollama_facts",
            "task": "Search with web_search_stub for Ollama local runtime model sizes and state clearly that results come from a simulated stub.",
        },
        {
            "id": "A3_hybrid_rag_tool_reasoning",
            "task": "Use web_search_stub to inspect ChromaDB distance settings and calculator to evaluate (1 - 0.3101) * 100 as similarity percentage.",
        },
    ]
    task_runs = run_agent_tasks(agent, tasks=custom_tasks)
    for tr in task_runs:
        tr["react_formatted"] = format_react_trace(tr["trace_steps"], tr["final_answer"])

    return {
        "error_probes": error_probes,
        "agent_tasks": task_runs,
        "tool_log": list(TOOL_EXECUTION_LOG),
    }
