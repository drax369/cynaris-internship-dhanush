"""W6D1 Unit Tests for LCEL chains, ConversationBufferMemory, calculator/web tools, and 2-tool agent."""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
import pytest

from W6D1.src.agent_runner import extract_agent_trace, run_agent_tasks
from W6D1.src.chains import build_prompt_chain, run_five_chain_inputs
from W6D1.src.memory import ConversationBufferMemory, ConversationalMemoryChain
from W6D1.src.tools import TOOL_EXECUTION_LOG, calculator, clear_tool_log, safe_calculate, web_search_stub


def test_lcel_chain_five_inputs_and_json_parser() -> None:
    """Verify PromptTemplate -> LLM -> StrOutputParser runs across 5 distinct inputs."""
    echo_llm = RunnableLambda(lambda pv: AIMessage(content=f"Handled prompt cleanly ({len(pv.to_string())} chars)"))
    results = run_five_chain_inputs(echo_llm)
    assert len(results) == 5
    assert all("Handled prompt cleanly" in r["output"] for r in results)

    json_llm = RunnableLambda(lambda _: AIMessage(content='{"summary": "RAG works", "key_takeaway": "Grounded"}'))
    j_chain = build_prompt_chain(json_llm, "Summarize {topic}: {question}", json_output=True)
    parsed = j_chain.invoke({"topic": "RAG", "question": "Summarize"})
    assert parsed["summary"] == "RAG works"

    with pytest.raises(ValueError):
        run_five_chain_inputs(echo_llm, [{"id": "bad", "topic": "", "question": "missing"}])


def test_conversation_buffer_memory_five_turns_retention() -> None:
    """Verify ConversationBufferMemory retains 5 turns and passes history into prompts."""
    seen_history_lengths = []

    def fake_chat(prompt_value):
        msgs = prompt_value.to_messages()
        seen_history_lengths.append(len(msgs))
        last_user = msgs[-1].content
        return AIMessage(content=f"Reply acknowledging: {last_user}")

    mem = ConversationBufferMemory(memory_key="history", return_messages=True)
    runner = ConversationalMemoryChain(llm=RunnableLambda(fake_chat), memory=mem)

    turns = ["T1 name Dhanush", "T2 GPU 4050", "T3 chunk 450", "T4 overlap 75", "T5 summarize"]
    for idx, text in enumerate(turns, start=1):
        res = runner.ask(text, session_id="s1")
        assert res["turn"] == idx
        assert res["total_messages_in_buffer"] == idx * 2

    # Turn 1 has [system, human]; Turn 5 has [system, 8 prior history msgs, human] = 10 msgs
    assert seen_history_lengths == [2, 4, 6, 8, 10]
    mem.clear("s1")
    assert mem.turn_count("s1") == 0


def test_calculator_safety_and_web_search_stub() -> None:
    """Verify AST calculator security guards and explicit simulated web search stub."""
    clear_tool_log()
    assert safe_calculate("(450 - 75) * 2") == "750"
    assert safe_calculate("sqrt(144)") == "12"
    assert "not permitted" in calculator.invoke({"expression": "10 / 0"})
    assert "Unsupported" in calculator.invoke({"expression": "__import__('os').system('dir')"})

    web_out = web_search_stub.invoke({"query": "chromadb cosine"})
    assert "[SIMULATED WEB STUB]" in web_out
    assert "cosine" in web_out.lower()
    assert len(TOOL_EXECUTION_LOG) == 3


def test_extract_agent_trace_and_three_tasks() -> None:
    """Verify structured trace extraction and 3-task agent execution with mocked state graph."""

    class MockCompiledAgent:
        def invoke(self, state):
            user_q = state["messages"][0]["content"]
            return {
                "messages": [
                    AIMessage(content="", tool_calls=[{"id": "call_1", "name": "calculator", "args": {"expression": "2+2"}}]),
                    AIMessage(content=f"Completed task '{user_q}' with tool result 4."),
                ]
            }

    out = run_agent_tasks(MockCompiledAgent())
    assert len(out) == 3
    assert all(r["tools_called"] == ["calculator"] for r in out)
    trace = extract_agent_trace(
        [
            AIMessage(content="", tool_calls=[{"id": "1", "name": "web_search_stub", "args": {"query": "ollama"}}]),
            AIMessage(content="Final summarized response."),
        ]
    )
    assert trace["final_answer"] == "Final summarized response."
