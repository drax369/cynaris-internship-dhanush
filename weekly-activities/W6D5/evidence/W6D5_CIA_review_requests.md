# W6D5 - CIA Full Stack Mentor Mode Review Requests

> **Status:** Genuine CIA portal interactions **Pending**. Do not mark complete until two genuine portal interactions occur.

## Interaction 1 - Unified Chatbot Architecture, Memory-Aware RAG & UI Separation
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please review `weekly-activities/W6D5/src/chatbot.py` and `src/app.py`:
> 1. Does `DocumentChatbotService` unify W6D1-W6D4 modules cleanly (`ChatOllama`, `ConversationBufferMemory`, AST/stub tools, and persistent cosine `LangChainChromaRAG`) without re-implementing prior pipelines?
> 2. Does condensing prior turn cues on follow-up queries improve retrieval without leaking ungrounded assumptions into the prompt?

## Interaction 2 - Error Handling, UI Polishing, Testing & Verification Evidence
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please review `weekly-activities/W6D5/tests/test_w6d5.py`, `src/main.py`, and `evidence/`:
> 1. Are empty collections, corrupted PDFs, duplicate uploads, absent-answer refusals, and Streamlit UI rendering thoroughly covered in `test_w6d5.py`?
> 2. Are loading, error, and empty UI states in `app.py` cleanly presented without blocking execution when Ollama is offline?
