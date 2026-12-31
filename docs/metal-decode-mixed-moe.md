# Decode: mixed Metal experts, shared FFN, exact sampling

The target remains 5 generated tokens/s (200 ms/token). This change does
not establish that result on an M1; use the same real model, prompt, cache
temperature, sampling parameters and hardware to measure it.

- The original homogeneous MoE command remains the fast path when routed
  experts share kernel types and intermediate shapes. Mixed shapes or
  quantization formats can now share one Metal command, using aligned
  disjoint activation ranges and three dependency-ordered encoder phases.
  No expert or layer is omitted. Numerical first-use gates check each
  type/shape against CPU (raw weights) or the already verified per-expert
  fused path (resident-only). The new optional path is independently
  disabled on launch refusal; the complete original computation is retried.
- For a decode layer where *all* actual routed experts and the shared FFN
  are eligible resident weights, the shared FFN joins the same command,
  up to nine experts total. Exact router-order weighting and the shared
  sigmoid gate remain on the host. A cold/partial route retains the
  previous overlap path. The predictor never chooses actual experts.
- Ready queues drain without a timer when full or already closed. Auto
  coalescing starts at <=250 us instead of 1.8 ms during warmup; explicitly
  configured coalescing values still override this. Do not equate timer
  reductions with realized GPU speedups.
- Far predictions use the newest observed router timestamp for their
  deadline; expired candidates do not spend the quota, but still provide
  shadow feedback. Exact routing continues independently of predictions.
- Speculative costs and adaptive length are learned independently for
  contextual matches, contextual consensus and weaker successor-only
  proposals. A bad weak draft no longer suppresses strong matches.
  Verification, journal rollback, greedy-only semantics and stochastic
  sampling rules are unchanged.
- For stochastic sampling, select exact top-k from the existing normalized
  float32 probabilities with a bounded heap rather than sorting the entire
  vocabulary. Same token ID tie-break, ordered candidate list, top-p/min-p
  filtering and seeded draws. NaN or large/unbounded top-k uses the old
  sort. This does not change the sampler temperature or distribution.

Counters: mixed_moe_groups, mixed_moe_experts, shared_moe_groups.
The latter counts eligible shared+routed commands, not a measured latency.

Controls (set 0 to opt out): LIGHTLLAMA_METAL_MOE_MIXED,
LIGHTLLAMA_METAL_MOE_SHARED, LIGHTLLAMA_SPEC_SOURCE_LEARNING,
LIGHTLLAMA_SAMPLER_HEAP. Existing batch/fusion/concurrent, verification
and resource controls remain in effect. The deadline logic honors
LIGHTLLAMA_ROUTE_PLAN_DEADLINE.

Synthetic Linux ranking microbenchmark (150000 uniformly random float32
scores, top-k=40): compare legacy full sort with bounded heap via

    go test ./cmd/lightllama -run TestSamplerHeapExact -bench BenchmarkSamplerRank150k -benchmem

For real device validation:

    lightllama update --channel main --build metal
    lightllama gpu-selftest metal
    lightllama benchtest qwen4:35b-a3b --backend metal --profiles auto --repeat 3 --max-new 130

Compare identical token IDs for greedy and exact seeded samples in
stochastic mode; compare separate prefill/decode wall times, queue wait
sums and mixed/shared group counts. The new mixed-width and mixed-kernel
Metal paths need validation on the actual device.
