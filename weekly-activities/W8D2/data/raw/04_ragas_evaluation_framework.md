# Ragas 0.4.4 Evaluation Metrics and API Mechanics

## 1. Core Generation and Retrieval Metric Definitions
Ragas evaluates RAG pipelines across four complementary dimensions. Faithfulness measures the fraction of factual claims in the generated response that can be strictly inferred from retrieved_contexts alone. Answer Relevancy reverses generated claims into synthetic questions and computes mean cosine similarity against user_input using the configured embedding model.

## 2. Reference-Grounded Retrieval Diagnostics
Context Precision (LLMContextPrecisionWithReference) checks whether ground-truth relevant chunks appear ahead of irrelevant chunks in retrieved_contexts using weighted Average Precision@k. Context Recall measures what proportion of claims in the human reference answer can be attributed back to retrieved_contexts. Because retrieval changes directly reorder and resize contexts, tuning chunk_size and top_k alters Context Precision and Context Recall first.

## 3. Local Ollama Compatibility and RunConfig Serialization
In Ragas 0.4.4, ragas.evaluate() operates cleanly with LangchainLLMWrapper(ChatOllama(..., format='json')) and LangchainEmbeddingsWrapper(OllamaEmbeddings(model='nomic-embed-text')) alongside RunConfig(max_workers=1, timeout=180). Setting max_workers = 1 enforces strictly sequential judge calls, avoiding concurrent Ollama request queues and TimeoutError spikes without hiding genuine parser or timeout failures via raise_exceptions=False NaN tracking.
