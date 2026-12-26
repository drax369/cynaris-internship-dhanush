# W5D6 — Prompt Compression Experiment Report

## LLMLingua Investigation & Limitation
- **Installed in `.venv`:** `False`
- **Finding:** Dry-run (`pip install --dry-run llmlingua`) established that `llmlingua==0.2.2` pulls `torch==2.16.0`, `transformers==5.27.1`, and forces downgrading `tokenizers==1.0.1` (required by `chromadb==1.5.9`) to `tokenizers==0.23.3`, while downloading HuggingFace compressor weights (~0.7–1.4 GB) on top of local Ollama 3B models inside a 6 GB VRAM budget. To protect `.venv` ChromaDB integrity and GPU headroom, this module executes an explicitly labelled deterministic fallback compressor and never calls it LLMLingua.

## Explicitly Labelled Fallback Experiment (`ExtractiveSentencePrunerFallback`, `rate=0.4`)

| Variant | tiktoken (`o200k_base`) | Ollama Latency (ms) | Fact Retention | Missing Facts |
|---|---:|---:|---|---|
| Original Uncompressed Context | 1937 | 1882.39 | 4/5 (0.8) | ['gpt4o_2.50'] |
| Fallback Compressed (`ratio=0.4001`, `-59.99%`) | 775 | 1322.85 | 4/5 (0.8) | ['gpt4o_2.50'] |

- **Original Answer (`llama3.2:3b`):** Here are the requested values:

1. Semantic cache cosine threshold: >= 0.92
2. Default TTL in seconds: 3600s
3. GPU VRAM total in MiB: 6,141
4. ChromaDB hnsw:space setting: 'cosine'
5. Verified GPT-4o input price per 1M tokens: $0.15
- **Compressed Answer (`llama3.2:3b`):** Here are the requested values:

1. Semantic cache cosine threshold: >= 0.92
2. Default TTL in seconds: 3600s
3. GPU VRAM total: 6,141 MiB
4. ChromaDB hnsw:space setting: 'cosine'
5. Verified GPT-4o input price per 1M tokens: $0.15
