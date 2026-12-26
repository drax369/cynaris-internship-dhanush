# W5D2 — CIA Full Stack Mentor Mode Review Requests

> **Status:** Genuine CIA portal interactions **Pending**. Do not mark complete until two genuine portal interactions occur.

## Interaction 1 — Prompt Engineering Architecture & Modular Reuse
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please review `weekly-activities/W5D2/src/prompt_templates.py`:
> 1. Does reusing W5D1's `OllamaClient` while centralizing the 4 role presets (`general_assistant`, `technical_tutor`, `document_analyst`, `rag_qa_assistant`) eliminate duplication cleanly?
> 2. Are `PromptValidationError` checks on required template variables and character budget truncation (`max_context_chars`, `max_user_chars`) well-proportioned for 3B local models?

## Interaction 2 — Prompt Injection Defense, Edge Cases & Strategy Comparison
- **Date/Time:** Pending manual CIA portal submission
- **Disposition:** Pending

**Request Prompt:**
> Please inspect `sanitize_untrusted_text`, `detect_prompt_injection`, `format_untrusted_context`, and `tests/test_w5d2.py`:
> 1. Does escaping closing `</untrusted_context>` delimiters combined with passive-data system rules mitigate indirect prompt injections safely without mutating valid technical terminology?
> 2. Are my measured metrics comparing naive (`temp=0.8`) vs role-guarded structured prompting (`temp=0.1`) technically fair and reproducible?
