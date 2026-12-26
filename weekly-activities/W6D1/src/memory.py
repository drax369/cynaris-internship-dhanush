"""Modern LangChain 1.9 deprecation-free ConversationBufferMemory using ChatPromptTemplate + BaseMessage buffers."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable

from .llm_config import get_logger

logger = get_logger("w6.memory")


class ConversationBufferMemory:
    """Deprecation-free ConversationBufferMemory storing typed HumanMessage/AIMessage lists per session."""

    def __init__(
        self,
        memory_key: str = "history",
        return_messages: bool = True,
    ) -> None:
        self.memory_key = memory_key
        self.return_messages = return_messages
        self._store: Dict[str, List[BaseMessage]] = {}

    def get_session_messages(self, session_id: str = "default") -> List[BaseMessage]:
        """Return mutable message list for an isolated conversation session."""
        sid = session_id.strip() or "default"
        if sid not in self._store:
            self._store[sid] = []
        return self._store[sid]

    def save_context(self, user_input: str, ai_output: str, session_id: str = "default") -> None:
        """Append one complete human/AI turn to the active session buffer."""
        msgs = self.get_session_messages(session_id)
        msgs.append(HumanMessage(content=user_input))
        msgs.append(AIMessage(content=ai_output))

    def load_memory_variables(self, session_id: str = "default") -> Dict[str, Any]:
        """Return buffered messages (or plain transcript) keyed by memory_key."""
        messages = list(self.get_session_messages(session_id))
        if self.return_messages:
            return {self.memory_key: messages}
        formatted = "\n".join(f"{m.type}: {m.content}" for m in messages)
        return {self.memory_key: formatted}

    def clear(self, session_id: str = "default") -> None:
        """Clear messages for a session cleanly."""
        if session_id in self._store:
            self._store[session_id].clear()

    def turn_count(self, session_id: str = "default") -> int:
        """Return number of complete turns (2 messages per turn) stored for a session."""
        return len(self.get_session_messages(session_id)) // 2


class ConversationalMemoryChain:
    """Deprecation-free LCEL multi-turn runner injecting session history via MessagesPlaceholder."""

    def __init__(
        self,
        llm: Runnable,
        system_prompt: str = (
            "You are a helpful AI engineering assistant. Use the conversation history accurately when "
            "answering follow-up questions. Be concise and truthful."
        ),
        memory: Optional[ConversationBufferMemory] = None,
    ) -> None:
        self.memory = memory or ConversationBufferMemory(memory_key="history", return_messages=True)
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder(variable_name="history"),
                ("human", "{input}"),
            ]
        )
        self.chain = self.prompt | llm | StrOutputParser()

    def ask(self, user_input: str, session_id: str = "default") -> Dict[str, Any]:
        """Execute one turn against session history, save response, and report telemetry."""
        text = (user_input or "").strip()
        if not text:
            raise ValueError("Conversational input must not be empty.")
        history_snapshot = list(self.memory.get_session_messages(session_id))
        t0 = time.perf_counter()
        response = str(
            self.chain.invoke({"history": history_snapshot, "input": text})
        ).strip()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.memory.save_context(text, response, session_id=session_id)
        total_msgs = len(self.memory.get_session_messages(session_id))
        logger.info("Turn %d (session=%s) answered in %.1f ms", total_msgs // 2, session_id, latency_ms)
        return {
            "session_id": session_id,
            "turn": total_msgs // 2,
            "input": text,
            "output": response,
            "total_messages_in_buffer": total_msgs,
            "latency_ms": latency_ms,
        }
