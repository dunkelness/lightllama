# Comparative: Ollama vs llama.cpp vs Colibri vs LightLlama

> **Development update (2026-12-30):** The comparison above is historically scoped to its stated VM and cache conditions. The separate M1 result of 2.48 decode tok/s is not directly comparable; repeat each backend with the same model digest, prompt and hardware. See [current status and roadmap](current-status.md) and [source map](source-map.md).

Updated 2026-12-26. VM: Linux x86_64, 4 vCPU visible
(~1.5 CPU quota, shared/noisy), 7.8 GiB RAM, CPU only, slow CDN
(~2.3 MB/s aggregate). Numbers below are measured on this VM unless marked
*extrapolated* or *unverified*; cold-cache and warm-cache results differ by
orders of magnitude, so they are never mixed in one cell.

| Engine | Install/model footprint | Qwen2.5 0.5B hello | Qwen3.5 4B | Qwen4 35B-A3B | DeepSeek V4.1 Flash | Quality |
|---|---:|---|---|---|---|---|
| Ollama | Linux asset 1.757 GB before model (at first test) | not installed in VM | would download model | model download + local weights; not tried in VM | cannot move in VM | same GGUF quality if it runs |
| llama.cpp | official binary cached by LightLlama | prompt 78.0 t/s, gen 19.0 t/s (earlier run) | model download incomplete >12 min on this link | mmap only, no expert CDN fetch | cannot move in VM | correct hello, verbose |
| Colibri | not executed here (external code, not run) | n/a | n/a | designed for it, SSD expert streaming | designed for it, huge local disk | upstream claims strong, *unverified here* |
| LightLlama | 7,573,764-byte binary (linux/amd64, stripped, measured 2026-12-25); huge models never downloaded whole | 5.689–7.808 s hello via llama.cpp backend, correct; native local-file run 2026-12-26: 16 tokens in 24.3 s, `cdn_bytes=0` (on-disk GGUF reused; the 2026-12-25 cold-cache native `hello` timeout predates local-file reuse) | `pull` maps ≤16 MiB header, no 2.741 GB download | native generation real: raw `hello` → `, i have a`, 4 tokens, 497.7 s cold, RSS ~295 MB, 925 MB expert slices fetched of 21.27 GB; warm-cache chat 2026-12-26 generated 4 tokens, TTFT 849 s under contention (not representative); cold chat prefill still CDN-bound | `pull` maps 5.78 MB header shard, no 232.98 GB download; prewarm complete + first native token `.` in 666.7 s, RSS ~1.78 GiB (2026-12-26); warm decode ~55–65 s/token still *extrapolated* | correct small model; huge MoE generates natively (qwen4exp/deepseek41/glimmer/generic), token-exactness vs llama.cpp per family still pending |

What changed since the first version of this table: LightLlama is no longer
"CDN mapping + llama.cpp". The native engine generates for qwen4exp,
deepseek41, muse-glimmer and generic dense/MoE architectures with exact
dequant (incl. IQ1–IQ4, Q2_K–Q8_K), quantized matvec/matmat, shard-aware
split GGUF, a budgeted LRU SSD chunk cache on every load path, next-layer
expert prefetch, layer-major batched prefill (bit-identical to
token-by-token, test-pinned) and resumable `prewarm` of the deterministic
trunk + LM head. `go vet ./...` and `go test ./... -count=1` pass
(313 PASS, 3 env-gated SKIP, 2026-12-26), as does `doctor`. CPU SIMD
dot/axpy (AVX/SSE2/NEON, bit-identical, scalar kill switch) is in. Full
numbers: `docs/benchmark.md`.

Honest limits, same VM: cold huge-MoE chat is fetch-bound, not chat-speed —
prewarm + persistent cache move that cost offline, they do not remove it.
`run`/`serve` generate on the native engine for dense and huge MoE
alike (auto mode keeps a llama.cpp fallback only for small dense
aliases / pre-first-token native failure, within an explicit download
budget). No GPU kernels yet (Metal/CUDA/Vulkan detected, explicit CPU
SIMD fallback; design in `docs/gpu-design.md`), no signed releases,
embeddings are pooled model vectors on the native engine (causal
trunks and the bert/nomic-bert bidirectional encoder forward), erroring
explicitly when a model cannot embed here (other encoders not yet;
lexical feature-hashing only on explicit `LIGHTLLAMA_EMBEDDINGS=hashing|auto`
opt-in, never by default), and `ps`/`stop` are real client commands
against the running `serve` instance.

Conclusion: LightLlama wins footprint, CDN-first storage and now native
huge-MoE generation without the download, at ~300 MB RSS. llama.cpp wins
proven fast local dense generation today. Colibri wins proven huge-MoE SSD
streaming design (unverified here). Ollama wins maturity/catalog. The
closing blocks for LightLlama are decode speed (CPU matvec, GPU) and
per-family exactness tests — see
`docs/native-engine.md`.

## vs AirLLM vs KTransformers vs llama.cpp mmap (added 2026-12-26)

Labels: **[measured]** here, **[upstream]** project claim not verified
here, **[arithmetic]** physical floor (bytes/token ÷ bandwidth),
**[extrapolated]** labelled estimate. Governing rule for all four: in
decode each token touches the active weights once, so
`s/token ≥ active bytes/token ÷ bandwidth of where they live`
(VRAM ≫ DRAM ≫ NVMe ≫ CDN). Streaming tricks change which bytes count
as active (MoE: routed experts only) and where they are read from;
none removes the floor.

| | LightLlama | AirLLM | KTransformers | llama.cpp (mmap) |
|---|---|---|---|---|
| Idea | Weights on CDN; HTTP Range fetch of chunks/experts on demand + budgeted LRU SSD cache + `prewarm` of the deterministic trunk | Layer-by-layer streaming from local SSD to GPU; one layer resident in VRAM | Heterogeneous CPU+GPU: attention/shared on GPU, MoE experts resident in DRAM, CPU AMX/AVX kernels, NUMA | Local GGUF memory-mapped; OS page cache decides residency |
| Full download first? | **No**: `pull` maps ≤16 MiB header; Qwen4 generated after fetching 925 MB of 21.27 GB [measured]; DeepSeek first token after prewarm, 232.98 GB never downloaded [measured] | Yes: full HF model + per-layer shards on disk | Yes: full weights local, resident in DRAM | Yes: full GGUF on local disk |
| Working memory | RSS ~295 MB Qwen4 35B-A3B, ~996 MiB Glimmer first token, ~1.78 GiB DeepSeek first token [measured] | VRAM ≈ largest layer: ~4 GB for 70B FP, DeepSeek-V3 671B ~12 GB [upstream] | VRAM 14–24 GB **+ 382 GB DRAM** for DeepSeek-R1/V3 671B Q4_K_M [upstream] | RSS misleading: evictable file-backed pages; resident if it fits, page faults to SSD if not |
| Disk needed | Bounded cache (default 32 GiB budget); DeepSeek prewarm ~6.15 GiB of 232.98 GB [measured plan] | Whole model + layer shards on fast NVMe | Whole model; real cost is DRAM | Whole model |
| Assumed hardware | Any CPU, no GPU, little RAM (VM 1.5 CPU/7.8 GiB; target M1 16 GB) | Small GPU (≥4 GB) + fast NVMe; Python/PyTorch/HF | 24 GB GPU + many-core server CPU (AMX ideal) + hundreds of GB DRAM | Whatever exists: CPU and/or GPU (Metal/CUDA/Vulkan), mature kernels |
| Decode speed | Qwen4 cold 4 tokens/497.7 s incl. prefill+fetch [measured]; DeepSeek/Glimmer first tokens 666.7/488.7 s after prewarm [measured]; warm decode extrapolations only | No controlled official benchmark found; floor [arithmetic]: 70B FP16 ≈140 GB/token → ~20 s/token on Gen4 NVMe 7 GB/s, ~5 s/token 4-bit; "up to 3×" 4-bit [upstream] | DeepSeek-R1/V3 Q4 decode 8.73→11.26→16 tok/s, prefill 54→286 tok/s with AMX [upstream, server hardware] | 0.5B here: gen 19.0 tok/s [measured]; fastest of the four when resident; SSD/thrashing-bound when not |
| MoE | Only routed experts fetched (Qwen4 ~1.68 GiB active/token, 8.5% of model, per `analyze` without downloading) | Full layers dense; recent MoE expert streaming claimed [upstream, unverified] | Designed for MoE: experts in DRAM, CPU/GPU scheduling | Generic mmap: MoE locality helps page cache, no router-aware prefetch/budget |
| Huge dense | Works by chunks, all weights count each token: Glimmer 30B first token 488.7 s after 9.45 GiB prewarm [measured] | Its star case: 70B FP unquantized in 4 GB VRAM [upstream] | Not its focus (MoE) | Fine if it fits RAM; bad if paging |
| Surface | Single Go binary ~8 MB, Ollama+OpenAI CLI/API (11434), GGUF search/analyze without downloading | Python library, HF Transformers API | Python/C++ framework, also fine-tuning (kt-sft) | Mature CLI/server, GGUF ecosystem |
| Maturity | Young: per-family token-exactness vs llama.cpp pending; no GPU kernels | Mature in its niche, many HF families | Research project, numbers tied to AMX/server hardware | Most proven of the four |

When each wins: trying a giant MoE without disk/RAM for it (M1 16 GB,
small VM) → **LightLlama** (only one needing neither full download nor
proportional DRAM/VRAM). Interactive chat with a model that fits
RAM/VRAM → **llama.cpp mmap**. 70B dense FP on a 4 GB GPU, overnight
batch, fast NVMe → **AirLLM**. MoE 671B at usable speed on a
workstation/server (24 GB VRAM + ~382 GB DRAM + AMX) →
**KTransformers** (also the only fine-tuning option). Offline/slow
network after first download → llama.cpp/AirLLM/KT; LightLlama cold
depends on CDN, warm cache approaches an SSD streamer. Predictable
production latency → resident llama.cpp or KT.

LightLlama's gap, honestly priced: nobody else combines (1) no model
download (Range fetch at chunk/expert granularity), (2) working
memory of hundreds of MB regardless of total size, (3) budgeted SSD
cache + resumable prewarm (moves network cost offline, does not
remove it), (4) single CPU-only binary with Ollama/OpenAI surface and
generic GGUF analysis (active-bytes/token plan before fetching
anything). The price today: slowest decode of the four on equal
hardware (Go CPU, SIMD in, no GPU kernels), fetch-bound cold start,
per-family exactness pending. Its warm floor is physical too: Qwen4
touches ~1.68 GiB/token (I/O floor ~0.25 s/token even on Gen4 NVMe,
CPU compute dominates); DeepSeek ~7.88 GB active/token (I/O floor
>1 s/token on the best SSD). Beating KTransformers on speed is not
the gap; the gap is the model never had to fit or be downloaded.

Sources: AirLLM https://github.com/lyogavin/airllm ;
KTransformers https://github.com/kvcache-ai/ktransformers and its
DeepSeek tutorial; llama.cpp mmap behaviour + local 19.0 tok/s above;
LightLlama `docs/benchmark.md`.
