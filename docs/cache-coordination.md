# Coordinated native cache and deadline-aware prefetch

This change targets the 16 GiB Apple Silicon profile, but only the
cache-residency hint needs verified Metal expert buffers. Exact model
routing, quantization, logits and demand loading are unchanged.

## Why

From a reported 5,877-token resumed coding turn: prefill 2,187 s,
~2.65 GiB of expert CDN demand, 919,542 GPU uploads, 906,875 GPU
evictions, 48337 staging requests and 567 staging uses. These are
overlapping stage counters, not a measured 2% overall model cache hit
rate. They nevertheless identify expensive and frequently unusable
speculation plus a severe residency working-set problem. No GPU hardware
speedup is asserted before a real-device comparison.

## Implementation and safety

- RAM now has a dedicated speculative-only LRU with exact order
  relative to the ordinary LRU; eviction is O(1) even if just one
  prefetched entry is hidden among thousands of hot demanded entries.
- During decode, forecast experts found fully verified/resident in GPU
  skip host staging and optional CDN work, as before. Their existing
  demanded RAM chunks are now eligible as low-priority duplicate copies
  **only** when an indexed ready SSD copy exists at the expected size.
  The GPU lock is released before cache locks. A current host demand
  cancels the hint. A disk removal cancels the hint; external truncation
  is checked at candidate eviction. No speculative admission can evict
  a demanded RAM entry, no immediate deletion is done based on a
  prediction, and a Metal eviction still falls back to exact demand.
  This coordinates eviction priorities, not yet true zero-copy
  ownership across Metal and Go; RSS footprint improvement depends on
  other references to the same backing array.
- Far-layer forecasts carry a deadline based on time between actual
  routers, separate EWMA for decode and batch prefill. The optional CDN
  cap prices the estimated transfer bytes in time remaining using
  observed per-request throughput, up to 4 speculative lanes and 25%
  headroom, less when the gate is busy. Existing hard caps and
  demand-priority gates remain. Local host staging stays independent.
  Networks may vary; deadline is an admission heuristic, not a guarantee.
- Stage success/failure now includes reads that failed to become resident.
  Once at least 32 outcomes point to poor utility, host speculation is
  sampled (one in 16 with under 10% success, one in four under 20%).
  Periodic trials allow recovery if locality changes. Recent feedback
  decays to avoid locking an old workload into the wrong policy.

## A/B switches

All independent and default ON:
- `LIGHTLLAMA_CACHE_COORDINATION=0`
- `LIGHTLLAMA_PREFETCH_TIME_BUDGET=0`
- `LIGHTLLAMA_STAGE_PROBE=0`

New perf counters: `gpu_shadow_hints`, `gpu_shadow_evicted_mib`
(not necessarily physical RAM freed), `prefetch_deadline_clamps`,
`stage_probe_skipped`.

Compare identical prompts/quantization and exact generated IDs, short
warm decode as well as long cold/resumed prefill. Compare TTFT, decode
t/s, actual CDN demand by type, I/O wall time, GPU evictions, staging
use/drop, unified footprint. Test repeated in a rotating order because
cache contents/learning change. Regression tests cover durable fallback
after GPU eviction, RAM-only protection, speculative victim ordering,
deadline bounds and stage throttling recovery. Metal hardware validation
remains necessary.
