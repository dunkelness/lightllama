# Comparative: Ollama vs llama.cpp vs Colibri vs LightLlama

VM: Linux x86_64, 4 cores, 7.8 GiB RAM, CPU only, slow network.

| Engine | Install/model footprint | Qwen2.5 0.5B hello | Qwen3.5 4B | Qwen4 35B-A3B | DeepSeek V4.1 | Quality |
|---|---:|---|---|---|---|---|
| Ollama | Linux asset 1.757 GB before model | not installed in VM | would download model | likely too large/slow in VM | cannot move in VM | same GGUF quality if runs |
| llama.cpp | official binary cached by LightLlama | prompt 78.0 t/s, gen 19.0 t/s earlier | model download incomplete >12 min | mmap only, no expert CDN fetch | cannot move in VM | correct hello, verbose |
| Colibri | not executed here: external code risk check | n/a | n/a | designed for it, SSD streaming | designed for it, huge disk | upstream claims strong, unverified here |
| LightLlama | 6.1-6.4 MB binary | 5.689-7.808 s hello, correct | pull maps 16.8 MB header, no 2.741 GB download | bench maps 911 tensors/123 expert tensors, no 21.27 GB download | pull maps 5.78 MB first shard, no 232.98 GB download | correct small model; huge MoE quality pending native/Colibri generation |

Conclusion: LightLlama wins footprint/CDN mapping and Ollama-compatible surface. llama.cpp wins proven local generation today. Colibri wins proven huge MoE SSD streaming design. Ollama wins maturity/catalog. LightLlama native kernels are now in-tree; full architecture generation remains the closing block.
