# M1 performance report

> **Development update (2026-12-30):** The long coding log illustrates why sums and wall times differ: 291.292 s predictor work, 110.156 s route-plan join, 81.909 s IO wall and 7,277 tiny PLE demand requests. Track route join and demand counts alongside tok/s, not only cache hit rate. The short run was 2.48 tok/s with zero matrix fallback. See [current status and roadmap](current-status.md) and [source map](source-map.md).

The native chat prints a short [perf] report after each terminal response.
Use LIGHTLLAMA_PERF_REPORT=1 to force it on stderr (including redirected
output), or LIGHTLLAMA_PERF_REPORT=0 to suppress it. /stats keeps the last
report.

- decode_tok_s excludes the initial prompt/first-token latency; ttft_s and
  total_s are wall times.
- gpu_device_s comes from command GPU timestamps, when available.
  gpu_call_sum_s and gpu_upload_sum_s accumulate caller durations (including
  waits and possible contention). These and the I/O sums can overlap; do not
  add them to total_s.
- io_wall_s is the union of measured demand I/O; network/SSD/local/gate are
  sums over workers. CDN MB, RAM/SSD hits and demand misses are turn deltas.
- Prediction recall = predict_hits/routed; precision = predict_hits/predicted
  when denominators are nonzero. Stage requests, ready, used, dropped and
  not_local count separate RAM staging events. Asynchronous events can cross
  turn boundaries.
- GPU resident charge is a conservative budget estimate, not dedicated VRAM.
  macOS physical footprint is the appropriate unified-memory measure. Do not
  add RSS and GPU residency to estimate total physical RAM.
- Pressure 0/1/2 = normal/constrained/critical.

Concurrent MoE dispatch uses independent scratch slices for each expert,
buffer barriers between gate/up, activation and down phases, and the original
router reductions. A command failure switches to the older serialized path.

Check it on Apple Silicon:
```sh
lightllama update --channel main --build metal
LIGHTLLAMA_METAL_MOE_PARALLEL=force lightllama gpu-selftest metal
LIGHTLLAMA_BACKEND=metal LIGHTLLAMA_PERF_REPORT=1 lightllama run qwen4:35b-a3b
```

For A/B tests use the identical model/prompt, with warm cache and the same
generation limit. Set LIGHTLLAMA_METAL_MOE_PARALLEL=0 for the serialized
GPU path. The default enables concurrent dispatch with safe fallback.
Keep numerical verification enabled. No change to model weights, topK,
sampling or KV precision is required. Real throughput depends on actual model
quantization, RAM pressure, cache residency and network.

## Multi-layer predictor and prompt pipeline

Qwen4 now learns observed direct transitions at distances 2, 3 and 4.
Each prompt chunk samples up to four aligned positions, while decode
uses the actual route. No forecast is fed into training. Precision is
scored against the real target layer; prefill and decode have separate
adaptive confidence histories. Far horizons start as shadow forecasts
before spending bandwidth, and each source layer shares a bounded far
CDN budget (at most 24 MiB per layer, plus a shared 48 MiB ceiling per decoded token or 96 MiB per prefill chunk; no new far CDN work while demand is queued).

The RAM-stage share adapts from 1/32 to 1/4 of the expert budget by
observed use/discard. Wrong predictions are dropped at the actual router
decision. The cache may replace an old rarely used expert, not a recently
used expert or an in-flight demand. Memory pressure stops new speculation.

The prefill pipeline separates bounded IO workers from compute and
runs the largest expert batches first. Long prompts on healthy 16 GiB+
hosts can use 64-position blocks; constrained/critical pressure reduces
the block size. The mathematical operations, weights, router decisions,
and accumulation order are unchanged.

Additional report fields:
- `prefill_tokens`, `prefill_chunks`, `reused_prompt_tokens`, `prefill_s`
  distinguish newly processed prompt positions from exact cached prefix.
- `h2_hits`, `h3_hits`, `h4_hits`: hits / scored forecast expert ids;
  shadow forecasts count too, and these are not per-token recall.
- `hN_plan_chunks`: range scheduling attempts at each distance, not
  successful CDN downloads; actual CDN bytes are reported separately.
- `lookahead_plan_s`: sum of direct-model learning/prediction time.

A/B switches:
```sh
LIGHTLLAMA_ML_LOOKAHEAD=0 lightllama run qwen4:35b-a3b
LIGHTLLAMA_PREFILL_PIPELINE=0 LIGHTLLAMA_ADAPTIVE_PREFILL=0 lightllama run qwen4:35b-a3b
```
`LIGHTLLAMA_LOOKAHEAD_LAYERS=2|3|4` limits distance (default 4).
`LIGHTLLAMA_PREFILL_CHUNK=1..128` overrides automatic chunk size;
`LIGHTLLAMA_ADAPTIVE_EXPERT_RESIDENCY=0` keeps the prior fixed speculative share.

## Wider Metal groups and independent projections

The default expert batch target is now eight (previously four), matching
Qwen4's eight active experts. A verified singleton can remain on the
same resident MoE path; no host fetch is required. Independent grouped
matvec projections and the gate/up phase of a shape-compatible fused
FFN use concurrent dispatch, with disjoint output ranges and phase
barriers. Each path falls back independently to the ordered implementation
if Metal rejects its command. No router weighting or summation order
changes.

Strict hardware check (also exercises 1, 2 and 8 expert slots):
```sh
LIGHTLLAMA_METAL_MOE_PARALLEL=force LIGHTLLAMA_METAL_PROJECTIONS_PARALLEL=force lightllama gpu-selftest metal
```

A/B switches: `LIGHTLLAMA_METAL_MOE_BATCH_SIZE=4` restores the previous
batch target; `LIGHTLLAMA_METAL_PROJECTIONS_PARALLEL=0` disables the new
concurrent projection/FFN path. Compare warm decode speed and
`gpu_call_sum_s`, `gpu_device_s`, `moe_experts` and `moe_groups`.
Larger groups can be less beneficial if IO is slow or memory pressure
is high. Numerical first-use checks and fallback remain enabled by default.

## Expert-only plan and PLE page counters

The new line reports `expert_plan_hits` / `expert_plan_misses` (actual expert demand observations used by the warm planner), `far_warm_skips` (suppressed far speculative staging), and `ple_page_lookups` / `ple_page_fallbacks` (logical attempts and exact-row retries, not network requests). Compare `cdn_demand_by_type`, `route_plan_join_s`, `ple_join_s` and decode tok/s. Disable paging with `LIGHTLLAMA_PLE_PAGE_ROWS=0` to A/B; disable adaptive warm planning with `LIGHTLLAMA_METAL_WARM_PLAN=0`. Use the same binary and prompt, and report both warm and novel coding workloads.
