# Hardware detection, adaptive RAM cache, installed models

> **Development update (2026-12-30):** On the latest short M1 run the footprint was 12,918 MiB with a 4.5 GiB Metal resident charge and 4 GiB fetch RAM budget (these are not independent RAM pools). Preserve memory-pressure headroom rather than assigning the full 16 GiB. Auto-tuning is a roadmap item, not yet validated across devices. See [current status and roadmap](current-status.md) and [source map](source-map.md).

## Backend choice

LightLlama detects CPU SIMD/cores/RAM, Apple Metal, NVIDIA CUDA,
AMD ROCm and Vulkan (vendor/device/VRAM where tools expose it).
Detection alone never enables a GPU kernel.

`lightllama gpu-selftest metal|cuda|vulkan` validates kernels against
the CPU reference and records measured resident-matvec throughput in
`~/.lightllama/hardware-measurements.json`. With
`LIGHTLLAMA_BACKEND=auto` (default), LightLlama then selects the GPU
only if it is detected, compiled, resident-capable, validated and
measured faster than CPU. Otherwise it stays on CPU SIMD and doctor
states the exact rejection reason. ROCm is detected/reported; a
resident ROCm binding is not claimed until implemented and measured.
AMD devices can use Vulkan when that binding passes the same gate.

## Adaptive RAM cache, never swap-targeted

The shared expert/head RAM tier is resized every 5 seconds from
available RAM, memory pressure, load and swap movement. It expands
slowly with hysteresis/cooldown and shrinks immediately under
pressure; swap capacity is never counted as usable memory, stable
swap blocks expansion, growing/severe swap forces shrink. A safety
reserve (at least RAM/8) and a 50%-of-RAM cap leave room for KV,
trunk caches, the OS and other apps.

- `LIGHTLLAMA_ADAPTIVE_RAM_CACHE=0` disables adaptation.
- `LIGHTLLAMA_EXPERT_RAM_CACHE_MB=<n>` fixes the budget.
- `LIGHTLLAMA_EXPERT_RAM_CACHE_MB=auto` explicitly enables adaptation.
- `lightllama doctor` and `lightllama top` show budget/pressure/swap.

## Pull = installed model

`lightllama pull <model>` maps CDN headers, builds/reuses the
persistent index, and writes `~/.lightllama/model-manifest.json`
(name/spec/digest/size/index path/cache refs/capabilities/dates).
The model then appears in:

- `lightllama list`
- Ollama/DSH `GET /api/tags`
- OpenAI `GET /v1/models`

Unpulled aliases are not listed as installed (`list --remote` shows
them). Legacy registry-only pulls migrate to the manifest on first
list/tags without network access or index recreation. `rm` removes
registry + manifest entry; SSD chunks remain governed by
`lightllama cache prune`.
