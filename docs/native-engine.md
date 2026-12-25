# LightLlama native engine

Goal: LightLlama itself is the engine, with HormigaAI philosophy: RAM for
context/KV/operations, SSD cache for hot weight chunks, CDN (HTTP Range)
for cold weights. Models are never downloaded whole.

## What generation is real today (phase 5)

- `native-run <model> <prompt>` is real native generation: GGUF tokenizer
  (BPE/SentencePiece) + chat template → per-architecture forward over real
  weights fetched by Range → sampler/EOS → detokenizer. Control is by env:
  `LIGHTLLAMA_MAX_NEW`, `LIGHTLLAMA_RAW_PROMPT`, `LIGHTLLAMA_PROGRESS`,
  `LIGHTLLAMA_TEMP/TOP_K/TOP_P/...`, `LIGHTLLAMA_FETCH_PARALLEL`,
  `LIGHTLLAMA_CACHE_BUDGET_MB` (default 32 GiB), `LIGHTLLAMA_PREFETCH=0`,
  `LIGHTLLAMA_PREFILL_BATCH=0`, `LIGHTLLAMA_MEM_LIMIT_MB`.
- `run`/`serve` still use the llama.cpp backend for runnable dense models;
  huge MoE aliases are `runnable:false` there and generate via `native-run`.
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
  (5.78 GB deterministic + 1.58 GB experts + 0.52 GB LM head). Warm
  SSD/RAM decode extrapolates to ~55-65 s/token compute-bound; cold first
  chat token is 1.5-2.5 h on this CDN without offline cache prewarming.
- Muse Glimmer 30B (10.74 GB dense IQ2_XXS): forward runs at ~290 MB RSS
  with mem limit; chat template is 158 prompt tokens, so prefill compute
  dominates on 1.5 CPU.

## Still to land

- Matmat (batched) prefill kernels and faster CPU matvec; Metal/CUDA/Vulkan.
- Native dense small-model generation fast enough to retire llama.cpp in
  `run`/`serve`; fused QKV (qwen3.5) support.
- Exactness tests token-by-token against llama.cpp per family.
- Semantic embeddings, tools/structured outputs, signed releases.
