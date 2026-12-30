# Colibri analysis for LightLlama/HormigaAI

> **Development update (2026-12-30):** Treat the preceding comparison as a design reference, not a current head-to-head benchmark. New native Metal paths need matched hardware, model, quantization and cache measurements before comparing throughput. See [current status and roadmap](current-status.md) and [source map](source-map.md).

Source: https://github.com/JustVugg/colibri (Apache-2.0).

What Colibri proves:
- Hierarchical MoE inference works: hot experts GPU, warm RAM, cold NVMe.
- Dense/shared parts resident; routed experts streamed when router asks.
- Pure C engines per model family, including Qwen4-35B-A3B and DeepSeek V4.1 Flash.
- GGUF can be read as published; expert matrices adjacent and read in one pread.
- Cache route/prefetch, O_DIRECT, mirror SSD striping and expert maps matter.
- Anti-hype benchmarks: huge MoE on consumer hardware is often batch/agent speed, not chat speed.

What LightLlama takes:
- Ollama-compatible CLI/API surface.
- HormigaAI CDN-first philosophy: map remote GGUF, fetch only needed chunks, SSD cache, RAM for context/operations.
- Optional Colibri backend when the user has installed Colibri and set `COLI_BIN`/`COLI_MODEL`; LightLlama delegates MoE generation to `coli chat` instead of pretending llama.cpp mmap is expert streaming.
- Expert-fetch command path for HormigaAI chunk planner/store when available.

What not to copy blindly:
- Model containers that only one engine reads.
- Huge local downloads as default; HormigaAI keeps CDN/chunk cache first.
- Per-family C engines before proving router traces and cache hit rates on Santos' M1.
