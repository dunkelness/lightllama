# Comparative: Ollama vs llama.cpp vs Colibri vs LightLlama

Updated 2026-12-25 (phase 6/7 state). VM: Linux x86_64, 4 vCPU visible
(~1.5 CPU quota, shared/noisy), 7.8 GiB RAM, CPU only, slow CDN
(~2.3 MB/s aggregate). Numbers below are measured on this VM unless marked
*extrapolated* or *unverified*; cold-cache and warm-cache results differ by
orders of magnitude, so they are never mixed in one cell.

| Engine | Install/model footprint | Qwen2.5 0.5B hello | Qwen3.5 4B | Qwen4 35B-A3B | DeepSeek V4.1 Flash | Quality |
|---|---:|---|---|---|---|---|
| Ollama | Linux asset 1.757 GB before model (at first test) | not installed in VM | would download model | model download + local weights; not tried in VM | cannot move in VM | same GGUF quality if it runs |
| llama.cpp | official binary cached by LightLlama | prompt 78.0 t/s, gen 19.0 t/s (earlier run) | model download incomplete >12 min on this link | mmap only, no expert CDN fetch | cannot move in VM | correct hello, verbose |
| Colibri | not executed here (external code, not run) | n/a | n/a | designed for it, SSD expert streaming | designed for it, huge local disk | upstream claims strong, *unverified here* |
| LightLlama | 7,573,764-byte binary (linux/amd64, stripped, measured 2026-12-25); huge models never downloaded whole | 5.689–7.808 s hello via llama.cpp backend, correct; native `hello` (max_new=8, cold chunk cache) did not finish in 240 s and emitted no text on 2026-12-25 — fetch-bound, correctness path only for now | `pull` maps ≤16 MiB header, no 2.741 GB download | native generation real: raw `hello` → `, i have a`, 4 tokens, 497.7 s cold, RSS ~295 MB, 925 MB expert slices fetched of 21.27 GB; chat prefill cold still CDN-bound (~23 min *extrapolated*, phase-6 layer-major prefill + matmat) | `pull` maps 5.78 MB header shard, no 232.98 GB download; `prewarm` plan ~6.15 GiB deterministic+LM-head, resumable/capped; cold first token 1.5–2.5 h *extrapolated* without prewarm, warm decode ~55–65 s/token *extrapolated* | correct small model; huge MoE generates natively (qwen4exp/deepseek41/glimmer/generic), token-exactness vs llama.cpp per family still pending |

What changed since the first version of this table: LightLlama is no longer
"CDN mapping + llama.cpp". The native engine generates for qwen4exp,
deepseek41, muse-glimmer and generic dense/MoE architectures with exact
dequant (incl. IQ1–IQ4, Q2_K–Q8_K), quantized matvec/matmat, shard-aware
split GGUF, a budgeted LRU SSD chunk cache on every load path, next-layer
expert prefetch, layer-major batched prefill (bit-identical to
token-by-token, test-pinned) and resumable `prewarm` of the deterministic
trunk + LM head. `go vet ./...` and `go test ./... -count=1` pass
(146 tests, re-verified 2026-12-25), as do `doctor` and `selftest`;
the bounded native `hello` above is the current weak spot. Full
numbers: `docs/benchmark.md`.

Honest limits, same VM: cold huge-MoE chat is fetch-bound, not chat-speed —
prewarm + persistent cache move that cost offline, they do not remove it.
`run`/`serve` still use llama.cpp for dense models and only map (not
generate) huge MoE aliases; native generation is `native-run`/`hello` CLI
only. No GPU kernels yet (Metal/CUDA/Vulkan pending), no signed releases,
embeddings are pooled model vectors on the native engine with a
labelled feature-hashing fallback (encoder/bert models not yet),
`ps`/`stop` are stubs.

Conclusion: LightLlama wins footprint, CDN-first storage and now native
huge-MoE generation without the download, at ~300 MB RSS. llama.cpp wins
proven fast local dense generation today. Colibri wins proven huge-MoE SSD
streaming design (unverified here). Ollama wins maturity/catalog. The
closing blocks for LightLlama are decode speed (CPU matvec, GPU), native
dense in `run`/`serve`, and per-family exactness tests — see
`docs/native-engine.md`.
