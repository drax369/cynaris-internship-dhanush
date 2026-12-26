# Local Ollama Quantization and 6 GB VRAM Discipline

## 1. Memory Budget on RTX 4050 Laptop GPUs
The development workstation houses an NVIDIA RTX 4050 Laptop GPU with 6141 MiB of dedicated VRAM. Quantized Q4_K_M checkpoints occupy approximately 1.93 GB for qwen2.5:3b (3.1B parameters) and 2.02 GB for llama3.2:3b (3.2B parameters), whereas nomic-embed-text (137M parameters) requires roughly 0.27 GB. Keeping generation context at num_ctx = 4096 leaves comfortable headroom inside VRAM without spilling layers onto host DDR memory.

## 2. Sequential Execution and Cold vs Warm Latency
Loading both a 7B+ model and a secondary judge concurrently triggers CPU offload thrashing. Evaluating models sequentially and issuing keep_alive = 0 when swapping checkpoints isolates cold model load overhead from steady-state decode timing. With llama3.2:3b or qwen2.5:3b resident in VRAM, sequential generation avoids GPU contention timeouts during multi-step evaluation.

## 3. JSON Output Mode for Compact Local Judges
Small 3B checkpoints occasionally emit conversational preambles or markdown bullet lists when prompted for strict schema output. Configuring Ollama format='json' alongside temperature = 0.0 and explicit parser error logging prevents silent fallback fabrication.
