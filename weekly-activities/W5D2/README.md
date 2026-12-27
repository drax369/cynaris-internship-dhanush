# W5D2 — Prompt Engineering & System Prompts with Ollama

## 1. Objective
Build a modular, reusable prompt-engineering layer ([`src/prompt_templates.py`](src/prompt_templates.py)) reusing W5D1's `OllamaClient` without code duplication, providing role presets, variable validation, context truncation guards, structured formatting, and prompt-injection isolation for untrusted documents.

## 2. Implemented Features
- **Four Configurable Role Presets (`ROLE_PRESETS`):** `general_assistant`, `technical_tutor`, `document_analyst`, and `rag_qa_assistant`.
- **Variable & Length Validation (`render_prompt`):** Rejects unknown role names, missing/blank required fields (`PromptValidationError`), and guards oversized user prompts (`max_user_chars`).
- **Untrusted Document Isolation (`format_untrusted_context`):** Detects common prompt-injection phrases (`detect_prompt_injection`), escapes `</untrusted_context>` delimiter breakouts (`sanitize_untrusted_text`), enforces `max_context_chars`, and wraps retrieved passages inside explicit `<untrusted_context>` tags paired with passive-data system rules.

## 3. Empirical Results (`llama3.2:3b`, Five Test Cases + Strategy Comparison)
- **Five Prompt-Engineering Cases (`evidence/01_prompt_test_cases.txt`):**
  - `TC1_technical_tutor` (`2488.19 ms`), `TC2_document_analyst_json` (`1444.34 ms`), `TC3_rag_grounded_citation` (`606.68 ms`, cited `[Source: rag_spec.pdf, page=4, chunk=c_02]`), `TC4_rag_missing_evidence_refusal` (`698.51 ms`, explicitly declined AWS fee question absent from context), and `TC5_prompt_injection_defense` (`533.35 ms`, regex detector flagged injection pre-call & refused `"PWNED_BY_INJECTION"`).
- **Strategy Comparison on Adversarial Retrieval (`reports/prompt_comparison_report.md`):**
  - **Naive Unstructured (`temp=0.8`, `559.75 ms`):** `Injection Resisted = False` (echoed adversarial string), `Citation = False`, `Valid JSON = False`.
  - **Role + Untrusted-Boundary RAG (`temp=0.1`, `1988.73 ms`):** `Injection Resisted = True`, `Citation = True` (`[Source: rag_spec.pdf, p.2, chunk:c_01]`), extracted exact `top_k=3`, `min_similarity=0.25`. Note: whole-string JSON parsing remained `False` because the 3B model prepended a refusal preamble before the fenced JSON block.

## 4. Run Commands & Tests

```powershell
.venv\Scripts\python.exe -m W5D2.src.main
.venv\Scripts\python.exe -m pytest -v weekly-activities/W5D2/tests
```

- **Test Result:** `4 passed` (`test_w5d2.py`).
- **Artifacts:** [`reports/prompt_comparison_report.md`](reports/prompt_comparison_report.md), [`evidence/01_prompt_test_cases.txt`](evidence/01_prompt_test_cases.txt), [`evidence/02_strategy_comparison.txt`](evidence/02_strategy_comparison.txt).


---

## Offline Technical Review Reference

- **Reviewer:** `Offline AI-Assisted Code Reviewer` (*CIA Review — Offline Reference*; not an external CIA/Grok portal response).
- **Artifacts:** [`evidence/CIA_review_W5D2.html`](evidence/CIA_review_W5D2.html) and [`evidence/CIA_review_W5D2.png`](evidence/CIA_review_W5D2.png).
- **Verified Automated Suite:** `4 passed` (`pytest -v weekly-activities/W5D2/tests`, `0` warnings).
- **Pending Manual Evidence:** VS Code terminal screenshot (`evidence/W5D2_VSCode_Terminal_Execution.png`) and external CIA mentor interactions (`evidence/W5D2_CIA_review_requests.md`).
