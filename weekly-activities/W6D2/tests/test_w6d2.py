"""W6D2 Unit Tests verifying 5-turn follow-up context retention and session isolation."""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from W6D2.src.conversation_manager import MultiSessionMemoryEvaluator


def test_five_turn_followup_memory_and_session_isolation() -> None:
    """Verify follow-up recall across 5 turns and strict isolation between session IDs."""

    def stateful_mock_llm(prompt_value):
        msgs = prompt_value.to_messages()
        full_history = " ".join(str(m.content).lower() for m in msgs[:-1])
        latest = str(msgs[-1].content).lower()

        if "codename" in latest and "dimension" in latest and "what" in latest:
            if "sentinel" in full_history and "768" in full_history:
                return AIMessage(content="You named it Project Sentinel with 768 dimensions.")
            return AIMessage(content="No project codename or hardware has been shared in this session.")
        if "which gpu" in latest:
            return AIMessage(content="It runs on an RTX 4050 GPU with chunk_size 450.")
        if "recap" in latest:
            return AIMessage(content="Project Sentinel, 768-D, RTX 4050, chunk_size 450.")
        return AIMessage(content="Understood and stored in buffer.")

    evaluator = MultiSessionMemoryEvaluator(llm=RunnableLambda(stateful_mock_llm))
    ret = evaluator.run_five_turn_retention_check(session_id="alpha")
    assert ret["turn_count"] == 5
    assert ret["buffered_messages"] == 10
    assert ret["mean_followup_recall"] == 1.0

    iso = evaluator.verify_session_isolation(session_a="alpha", session_b="beta")
    assert iso["cross_session_leak"] is False
    assert iso["session_b_turns"] == 1
