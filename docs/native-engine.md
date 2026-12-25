# LightLlama native engine

Goal: LightLlama itself is the engine, with HormigaAI philosophy.

Owned by LightLlama now:
- Ollama-compatible CLI/API.
- Remote GGUF mapping by HTTP Range.
- Native GGUF parser: metadata, tensor table, expert tensor detection.
- Expert index and chunk-cache policy.
- Memory policy: RAM for context/KV/operations, SSD cache for hot chunks, CDN for cold weights.
- Scheduler plan: router trace, frequency, recency, prediction, admission control.
- Backends: llama.cpp for runnable GGUF, Colibri optional for huge MoE.

Still to land for full native generation:
- Tokenizer and chat templates per architecture.
- Dequantization kernels for GGUF quant types.
- Attention, RoPE, RMSNorm, FFN and MoE router execution.
- KV cache and sampler.
- Metal/CUDA/Vulkan kernels.
- Router-trace driven CDN/SSD expert fetch during decode.
- Exactness tests against llama.cpp/Colibri per model family.
