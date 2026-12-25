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
- MoE decode path (`cmd/lightllama/moe_forward.go`): real router weight
  loaded from CDN/SSD, top-k routing (softmax-renorm and sigmoid+bias),
  parallel per-expert gate/up/down slice fetch with correct ggml slice
  sizing (incl. IQ geometry), atomic length-validated SSD chunk cache,
  dequant, SwiGLU expert FFN, weighted residual sum, optional shared
  expert, and cache-warming prefetch. `fetch-decode <model> [layer] [topk]`
  exercises it against the remote GGUF with a labelled probe hidden state.
- Attention kernels: single-vector attention, GQA (`attentionGQA`), RoPE
  interleaved and NeoX half-split (`ropeHalf`), RMSNorm, quantized KV cache,
  sampler. Dense and MoE blocks share the attention residual.

What generation is real today:
- Runnable dense models: real text via the llama.cpp backend.
- Native: kernels/forward/MoE math are real and unit-tested with known
  weights, and router+expert fetch is real against CDN. But `native-run`
  still runs a toy dim-4 identity block (no embedding, no lm-head, no
  tokens out): it proves control flow, not generation.
- MoE aliases are IQ1_S: expert slices fetch/cache at correct offsets, but
  IQ dequant needs its codebook tables, so expert compute stops with an
  explicit error instead of fabricated weights.

Still to land for a textual MoE hello world:
- IQ* (and Q3_K) dequant codebooks, or a Q4_K/Q8_0 MoE alias to prove the
  path end to end first.
- Tokenizer (BPE from GGUF vocab) + chat template + detokenizer.
- Per-architecture forward assembly: token embedding row fetch, per-layer
  dense weights (attn q/k/v/o with GQA head counts, QK-norms, biases),
  norms, router config from metadata, shared-expert gating, hybrid
  attention variants, final norm + lm-head (tied or not), EOS handling.
- Split-GGUF shard mapping (multi-file aliases currently map shard 1 only).
- Decode loop over real weights with KV cache per layer, then exactness
  tests against llama.cpp per model family.
- Metal/CUDA/Vulkan kernels; CPU matvec is the current ceiling.
