# LightLlama native engine

> **Development update (2026-12-30):** Recent common Metal improvements are selected by tensor format and shape; architecture-specific paths remain separate. The latest Qwen4 short user run reached 2.48 tok/s with no matrix fallback, but dense, other MoE and other backends require their own validation. See [current status and roadmap](current-status.md) and [source map](source-map.md).

Goal: LightLlama itself is the engine, with HormigaAI philosophy: RAM for
context/KV/operations, SSD cache for hot weight chunks, CDN (HTTP Range)
for cold weights. Models are never downloaded whole.

## What generation is real today (phase 5)

- `native-run <model> <prompt>` is real native generation: GGUF tokenizer
  (BPE/SentencePiece) + chat template → per-architecture forward over real
  weights fetched by Range → sampler/EOS → detokenizer. Control is by env:
  `LIGHTLLAMA_MAX_NEW`, `LIGHTLLAMA_RAW_PROMPT`, `LIGHTLLAMA_PROGRESS`,
  `LIGHTLLAMA_TEMP/TOP_K/TOP_P/...`, `LIGHTLLAMA_FETCH_PARALLEL`,
  `LIGHTLLAMA_CACHE_BUDGET_MB` (default 32 GiB cap; effective budget
  folds in free disk + `LIGHTLLAMA_DISK_RESERVE_MB` reserve, default
  1 GiB scaled on small volumes — `lightllama cache prune` is the
  dry-run-by-default cleanup, `doctor` warns on low disk),
  `LIGHTLLAMA_PREFETCH=0`,
  `LIGHTLLAMA_PREFILL_BATCH=0`, `LIGHTLLAMA_MEM_LIMIT_MB`.
- `run`/`serve` generate on the native engine for dense and huge MoE
  alike; auto mode keeps a llama.cpp fallback only for small dense
  aliases / pre-first-token native failure within an explicit download
  budget. An on-disk GGUF is reused by the native path (local-file
  resident reads, zero CDN) instead of being re-fetched by chunks.
- Architectures: qwen4exp (HC, QSA+indexer, PLE, SSM Gated DeltaNet, MoE),
  deepseek41 (MLA shared-KV, indexer, HC, Engram/PLE, sqrtsoftplus gating,
  YaRN, MoE top-6/384), muse-glimmer (SWA/NoPE, centered norms, gated
  attention, QK/logit scale+softcap), generic dense/MoE (GQA, RoPE
  interleaved/NeoX, shared experts).
- Dequant exact incl. IQ1/IQ2/IQ3/IQ4 and Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K;
  quantized matvec keeps matrices in GGML bytes (bit-identical to
  dequant+matvec, tested on 30 types).
- Split GGUF shard-aware (Qwen4 2 shards, DeepSeek 5, Glimmer 1).
- Fetch: budgeted LRU SSD chunk cache wired into every load path
  (singleflight dedup, optional RAM tier, metrics), next-layer expert
  prefetch predicted from previous-token routing (never evicts demand),
  layer-major batched prefill (trunk loaded once per layer for the whole
  prompt, lm-head only on the last prefill position), layer streaming so
  RSS stays in the hundreds of MB on multi-GB models.

## Measured on the test VM (Linux x86_64, 1.5 CPU, 7.8 GiB, slow CDN ~2.3 MB/s aggregate)

- Qwen4-35B-A3B MoE (21.27 GB, not downloaded): raw prompt `hello` →
  `, i have a`, 497.7 s, 4 tokens, RSS ~295 MB, 925 MB expert slices.
  Chat prefill is fetch-bound cold; batched prefill + prefetch + warm
  persistent cache are the phase-5 answer, chat hello still slow on this VM.
- DeepSeek V4.1 Flash (232.98 GB): ~7.88 GB active weights/token
  (5.78 GB deterministic + 1.58 GB experts + 0.52 GB LM head).
  2026-12-26: prewarm complete, first native token `.` in 666.7 s,
  RSS ~1.78 GiB. Warm decode ~55-65 s/token remains an extrapolation.
- Muse Glimmer 30B (10.74 GB dense IQ2_XXS): 2026-12-26 prewarm
  730/730 (~9.45 GiB), first native token (raw `Hola`) 488.7 s,
  RSS ~996 MiB, no OOM.
- Qwen4 warm-cache chat 2026-12-26: 4 tokens (`The user just said`),
  TTFT 849 s under contention — contended, not a benchmark number.
- Small dense local file 2026-12-26: native `run qwen2.5:0.5b` from
  the on-disk GGUF, network proxy broken: 16 tokens/24.3 s,
  `cdn_bytes=0`.

## Qwen4 layer-major prefill + quantized matmat (phase 6)

- qwen4exp prefill is now layer-major in chunks of 32 positions
  (`LIGHTLLAMA_PREFILL_BATCH=0` restores token-by-token): each layer's
  trunk loads once per chunk instead of once per prompt token, every
  projection (HC down/up, SSM qkvz/beta_alpha/out, QSA indexer/Q/K/V/Wo,
  PLE key/value, router, shared expert) is a quantized matmat that
  decodes each GGML block once for the chunk instead of once per
  position, routed experts are grouped by expert (one fetch + one
  matmat per distinct expert per layer, not per position), PLE hashed
  rows and embeddings fetch concurrently, and the lm-head runs only on
  the last prompt position. Sequential state (SSM conv/delta, QSA cache
  appends + selection, PLE conv history) still steps position by
  position, so prefill is bit-identical to token-by-token Forward —
  logits, residual, choices and all state, pinned by tests in f32 and
  quantized-resident forms. Synthetic 9-token prompt: trunk loads
  48 vs 432, lm-head 1 vs 9, expert fetches 4 vs 18. Matmat vs 23
  repeated matvecs on a 2048x2048 projection on this VM (noisy,
  shared CPU): IQ1_S ~80-105 ms vs ~284-901 ms, Q4_K ~72-81 ms vs
  ~197-323 ms per chunk.
- Decode is unchanged (single-token Forward, matvec); the win is
  prefill compute + repeated trunk/expert reads. Cold chat prefill
  remains CDN-fetch-bound on this VM: the deterministic trunk and the
  distinct routed experts of 23 positions still have to arrive once.
  Measured 2026-12-25, chat `hello` (23 prompt tokens, max_new=4,
  mem limit 2 GiB, RSS ~310 MB): first attempt died on a GGUF header
  fetch timeout after 361 s; second attempt hit the 600 s timeout at
  layer 15/40 of prefill (576 s, 546 MB expert slices, 2409 misses,
  0 hits, ~30-38 s/layer after the 91 s PLE layer, only 72 s user CPU
  in 600 s wall). No token was generated; cold prefill extrapolates to
  ~23 min on this CDN, which is what `prewarm` + the persistent cache
  are for. The layers fetched stay cached for the next run.

## Offline cache prewarming (phase 6)

- `prewarm <model>` warms deterministic trunk + LM-head 1024-row chunks
  (exact decode cache keys, shard-routed) into the budgeted SSD cache
  ahead of generation: resumable manifest in `cache/prewarm/` (plan
  stored, so resume/`--offline` need no shard-header fetch; `--refresh`
  re-inspects), progress + metrics (cached/fetched/deferred/failed/
  bypassed/evicted, rate, ETA, cache snapshot; `--json` for machines),
  hard per-run caps (`--max-bytes`, `--max-items`), scope narrowing
  (`--only`, `--layers`), budget gate (plan that cannot fit the cache
  budget is refused unless `--force`), Ctrl-C stops after in-flight
  items, and a final SSD verification pass so `complete` means on disk.
  Routed experts and row-addressed embedding/PLE tables are excluded
  and reported as skipped. This is the answer to the cold first token
  below: pay the ~6.15 GiB deterministic+head set once, in bounded
  resumable slices, instead of inside the first chat.

## Current gaps and next engineering work

- Native GPU dispatch exists as an opt-in path (`gpu_dispatch.go`). Metal
  has resident-buffer matvec kernels for F32/Q8_0/Q4_K/Q6_K plus selected
  elementwise/reference operations. It is not a general GPU inference
  engine: prefill matmat, attention and most GGML IQ/QK types remain on
  CPU SIMD. CUDA/Vulkan resident dispatch is not implemented. `auto`
  must remain conservative until hardware correctness, token identity and
  end-to-end speed are demonstrated on the target device.
- For Qwen4-35B-A3B IQ1_S, the immediate compute gap on Apple Silicon is
  the missing fused ARM64 quantized-dot path (`fusedQuantAvailable`
  currently returns false). The current exact fallback dequantizes one
  GGML block into per-worker scratch and then calls NEON dot. Implementing
  fused IQ1_S/IQ3_S kernels is a high-priority candidate, but only with
  bit-exact tests against the current path for every block edge case.
- Metal coverage for IQ1_S/IQ3_S and the other formats actually used by
  target MoE models is a separate high-priority track. Until those formats
  are supported, enabling Metal does not accelerate the dominant Qwen4
  expert/trunk projections. Do not increase the Metal cache budget to
  compensate: GPU-resident buffers consume unified memory in addition to
  the pinned Go weight slices.
- GPU memory budgeting must be coordinated with Go heap limits and the
  adaptive trunk/expert/fetch RAM caches. The current GPU cache has its own
  LRU budget; it is not yet part of one global unified-memory budget.
- Native dense small-model generation fast enough to retire llama.cpp in
  `run`/`serve`; fused QKV (qwen3.5) support.
- Exactness tests token-by-token against llama.cpp per family.
- Dense projection heads after pooling and non-bert/nomic encoders
  (jina-bert, modern-bert); causal pooled embeddings and the
  bert/nomic-bert bidirectional encoder forward landed
  (`embeddings.go`, `encoder.go`). Signed releases.
  (Tools/structured outputs
  landed in `serve`: prompt-instructed `<tool_call>` JSON + schema
  validation/repair, buffered rather than streamed.)
