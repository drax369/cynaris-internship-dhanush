# W5D5 — End-to-End Local Q&A Bot Evaluation Report

- **Model:** `llama3.2:3b` | **Embedding:** `nomic-embed-text` (`768-D` cosine)
- **Multi-PDF Persistence:** `12` chunks ingested across `2` PDFs; duplicate pass skipped `12`; reopened collection count verified at `12`.

## Evaluation Results

| Query ID | Type | Refusal Expected / Actual | Citations | Keywords | Latency (ms) |
|---|---|---|---|---|---:|
| `QA1_present_single_chunk` | present_single_pdf | False / False | True | 2/2 | 1351.15 |
| `QA2_synthesis_multi_pdf` | cross_document_synthesis | False / True | None | 1/2 | 899.7 |
| `QA3_absent_out_of_scope` | absent_answer | True / True | None | 1/1 | 849.21 |
| `QA4_ambiguous_query` | ambiguous_question | False / True | None | N/A (ambiguous) | 1341.45 |
