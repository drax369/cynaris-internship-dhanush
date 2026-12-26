# W7D1 - CIA Review Requests (Prepared for Mentor Portal)

Status: **Pending** (Prepared for genuine interactive submission; not yet executed in portal.)

## Interaction 1 Prompt
Please review `weekly-activities/W7D1/` (Haystack Pipeline Architecture using `haystack-ai==3.6.0` and `ollama-haystack==7.2.5`). Specifically inspect how `FileConverter -> DocumentStore -> BM25Retriever -> Reader` is mapped cleanly to `PyPDFToDocument`, `DocumentSplitter`, `InMemoryDocumentStore`, `InMemoryBM25Retriever`, `ChatPromptBuilder`, and `OllamaChatGenerator`, as well as metadata citation extraction and offline testability (`FakeChatReader`). Identify any edge cases in chunk boundaries or prompt grounding.

## Interaction 2 Prompt
Verify any changes made after Interaction 1 across `W7D1/src/haystack_pipeline.py`, `W7D1/reports/w7d1_pipeline_report.md`, and `W7D1/tests/test_w7d1.py`, plus confirm final pytest and live execution telemetry match documented outputs.
