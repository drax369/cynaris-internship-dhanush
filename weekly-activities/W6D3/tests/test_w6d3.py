"""W6D3 Unit Tests for ReAct trace formatting, tool validation/errors, and 3-task agent dispatch."""

from __future__ import annotations

from langchain_core.messages import AIMessage, ToolMessage

from W6D3.src.react_agent import format_react_trace, run_tool_error_handling_probes, run_w6d3_react_suite


def test_tool_error_handling_probes() -> None:
    """Verify calculator and simulated web search handle division by zero, injection, and empty queries safely."""
    probes = run_tool_error_handling_probes()
    assert len(probes) == 4
    by_id = {p["probe_id"]: p["output"] for p in probes}
    assert "not permitted" in by_id["divide_by_zero"]
    assert "Unsupported" in by_id["unsafe_code_injection"]
    assert "error" in by_id["empty_web_query"].lower()
    assert "[SIMULATED WEB STUB]" in by_id["unmatched_web_query"]


def test_react_trace_formatting_and_mocked_suite() -> None:
    """Verify ReAct step formatting across Thought/Action -> Observation -> Final Answer."""
    formatted = format_react_trace(
        [
            {"phase": "Thought/Action", "tool": "calculator", "args": {"expression": "6 * 7"}},
            {"phase": "Observation", "tool": "calculator", "observation": "42"},
        ],
        "The computed result is 42.",
    )
    assert "Step 1 [Thought/Action]" in formatted
    assert "Step 2 [Observation]: 42" in formatted
    assert "Final Answer: The computed result is 42." in formatted

    class MockAgent:
        def invoke(self, state):
            return {
                "messages": [
                    AIMessage(content="", tool_calls=[{"id": "t1", "name": "web_search_stub", "args": {"query": "chromadb"}}]),
                    ToolMessage(content="[SIMULATED WEB STUB] ChromaDB info", name="web_search_stub", tool_call_id="t1"),
                    AIMessage(content="ChromaDB uses cosine distance."),
                ]
            }

    from unittest.mock import patch

    with patch("W6D3.src.react_agent.build_two_tool_agent", return_value=MockAgent()):
        res = run_w6d3_react_suite(llm=None)  # type: ignore[arg-type]
    assert len(res["agent_tasks"]) == 3
    assert "Step 1 [Thought/Action]" in res["agent_tasks"][0]["react_formatted"]
