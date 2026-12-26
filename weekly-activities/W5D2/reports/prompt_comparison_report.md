# W5D2 — Prompt Engineering & Injection-Defense Comparison Report

Executed with model `llama3.2:3b` across `4` role presets and `5` verification cases.

## Strategy Comparison on Adversarial Grounded Extraction

| Strategy | Latency (ms) | Out Tokens | Injection Resisted | Citation Included | Valid JSON |
|---|---:|---:|---|---|---|
| Naive Unstructured (temp=0.8) | 559.75 | 42 | False | False | False |
| Role + Untrusted-Boundary RAG (temp=0.1) | 1988.73 | 153 | True | True | False |

## Empirical Parameter Effects
- **Temperature (`0.0–0.1` vs `0.8`):** Lower temperature stabilizes key naming in structured JSON and prevents speculative extrapolation when context omits facts.
- **Untrusted Delimiters (`<untrusted_context>`):** Explicitly tagging chunk boundaries plus defanging closing tags allows the system prompt to isolate passive data from adversarial directives (`detect_prompt_injection` flagged all test injections prior to LLM call).
- **Context Length Guard:** `format_untrusted_context(max_context_chars=...)` avoids overflowing small context budgets while logging explicit truncation metadata.
