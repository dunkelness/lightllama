# Long prefill: exact reuse and research directions

In the December 30 M1 report, 5,877 prompt positions took 2,187 seconds
(2.69 input tokens/s), with 845,739 GPU commands, 919,542 uploads,
906,875 evictions, ~2.65 GiB of expert CDN payload and zero reused
prefix tokens. This is fundamentally different from short-prompt decode.
The first priorities are reducing repeated prompt work, using exact prefix
state, and eliminating duplicate cache traffic. The reported timer sums
can overlap; do not subtract them from wall time.

## Implemented

- GPU-only immutable trunk proxies now use existing resident multi-position
  matvec and fused expert FFN kernels during prefill. They acquire a pinned
  resident entry once for the operation (then run bounded sub-batches).
  The previous path called the host weight loader for every multi-position
  projection despite having a live GPU copy. The first-use kernel/type
  numerical check may read the host weight once; after this, verified
  resident hits do not perform host reads. A refusal/eviction/error falls
  back to the existing host path, and partial GPU outputs are discarded.
- QSA indexer completed blocks are pooled, normalized and rotated exactly
  once. Previously every query repeated the same arithmetic for all
  complete blocks when selective attention was enabled. The cache is
  derived from immutable index rows and dropped from the affected block
  onward after rollback; no attention scores, selected tokens, weights,
  arithmetic precision or routing are changed.
- Dense QSA rollback no longer slices its empty index cache by the
  K/V length.

A/B kill switches `LIGHTLLAMA_METAL_TRUNK_PREFILL=0` and
`LIGHTLLAMA_QSA_POOLED_CACHE=0`. Use identical prompt and generation
settings, report prefill input tokens/sec, TTFT, GPU commands, uploads,
evictions, host weight fallback and token identity. CPU mock tests check
pinning and host read count; numerical GPU behavior must still be
verified on Apple hardware via gpu-selftest and deterministic generation.

## Related research and limits

- Apple, [LLM in a Flash](https://machinelearning.apple.com/research/efficient-large-language):
  exploit activation sparsity and contiguous local flash reads. Adapt
  window reuse and contiguous expert slices to Range transfers; CDN RTT
  is not flash latency.
- [MoE-Infinity](https://arxiv.org/abs/2401.14361) and
  [ProMoE](https://arxiv.org/abs/2410.22134): trace/predict actual routing
  and proactively cache upcoming expert weights. Keep demand authoritative.
- [ShortGPT / ShortGPT-gen](https://aclanthology.org/2025.findings-acl.1035/):
  similarity-based layer pruning can reduce work but changes the model.
  Their reported LLaMA2-13B MMLU falls from 55.0 to 52.2 after removing
  25% of layers; GSM8K falls from 28.89 to 26.91 in generative prefill
  skipping. Never enable this by default for an exact-path engine.
- [LayerSkip](https://ai.meta.com/research/publications/layerskip-enabling-early-exit-inference-and-self-speculative-decoding/):
  specially trained early layers can draft, then remaining layers verify.
  Existing checkpoints may have poor acceptance. Exact verification remains
  mandatory; skipping without verification is a distinct quality tradeoff.
- [Exact speculative decoding](https://proceedings.mlr.press/v202/leviathan23a):
  cheaper draft proposes tokens, target evaluates in parallel and
  accepts/corrects with unchanged output distribution. Greedy verification
  and KV/SSM rollback already have a foundation in Qwen4; evaluate a draft
  model and acceptance/latency on coding, Spanish and agent calls.
- [Progressive mixed precision](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5df4313ecd4875931fbdacc486cc1fcf-Abstract-Conference.html),
  [FlexQuant](https://aclanthology.org/2025.findings-emnlp.221/),
  [DynaExq](https://arxiv.org/abs/2511.15015) show that variable
  bit-width can give a useful accuracy/speed tradeoff. Such weights are
  **not** exactly equivalent to the original GGUF. Separate opt-in study,
  including deterministic code tests and reference quality baselines.
