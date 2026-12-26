# W5D6 — Privacy-First Model Routing Strategy

- **External API Default State:** Disabled (`is_external_api_configured() = False`).

| Query ID | Category | Context Tokens | Sensitive | Selected Target | Rule |
|---|---|---:|---|---|---|
| `Q_cache` | simple_factual | 120 | False | `semantic_cache` | `R1_SEMANTIC_CACHE_HIT` |
| `Q_simple` | simple_factual | 180 | False | `local:llama3.2:3b` | `R5_FAST_LOCAL_LLAMA` |
| `Q_summary` | short_summarisation | 420 | False | `local:llama3.2:3b` | `R5_FAST_LOCAL_LLAMA` |
| `Q_multi` | complex_multi_doc | 1100 | False | `local:qwen2.5:3b` | `R4_COMPLEX_SYNTHESIS_LOCAL_QWEN` |
| `Q_private` | complex_multi_doc | 2200 | True | `local:qwen2.5:3b` | `R2_PRIVACY_STRICT_LOCAL` |
| `Q_long` | long_context | 14000 | False | `local:llama3.2:3b+compression` | `R3B_LONG_CONTEXT_LOCAL_COMPRESSED` |
