# LightLlama architecture: native core + distribution complement

> **Development update (2026-12-30):** Actual routing remains authoritative. Current priorities are range coalescing for PLE, coordinated RAM/GPU residency and bounded speculative prefetch. Native GPU acceleration is complementary to distribution, not a replacement for it. See [current status and roadmap](current-status.md) and [source map](source-map.md).

## Objective (confirmed, not negotiable in this design)

LightLlama is its own engine. The core is the native engine — MoE and
dense, large and small — with the HormigaAI memory model: RAM for
context/KV/operations, SSD cache for hot weight chunks, CDN (HTTP
Range) for cold weights, models never downloaded whole.

The distribution layer described here is a **complement** to that
engine: placement, cache and planning over the executors. It is not a
downgrade of the objective to "a layer over llama.cpp". In auto mode
the planner always chooses the native executor when the architecture
is supported, at every model size; llama.cpp is fallback for
architectures native does not support yet, or an explicitly requested
complement.

External engines and analyses (llama.cpp, Colibri, papers, other
runtimes) are references, not ground truth. Reuse what is already
solved — GGUF, GGML quantization formats, mmap, layer offload,
singleflight fetching — and contribute what is ours: expert-slice
streaming from CDN, the measured cache policy, co-activation expert
packing, and a planner that is honest about granularity and GPU.

## Pieces implemented (`cmd/lightllama/distribution.go`, pure + tested)

Everything below is pure Go (no I/O, env or network), fixture-tested in
`distribution_test.go`. Wiring into call sites owned by other work
(analyze output, llama.cpp launch, fetch-cache config) is a thin
adapter step listed at the end; it is not claimed as done here.

### 1. Placement planner — `buildDistributionPlan`

Inputs: tensor geometry (from `analyze_plan.go`: deterministic trunk,
routed experts, LM head, KV, per-expert bytes, top-k), hardware
budgets (RAM, VRAM, SSD cache budget, free disk, fallback download
budget), and executor capabilities. Output: executor + reasons,
per-component tier placement (GPU / RAM / SSD / CDN) with the
granularity the executor really supports, budget totals, abstract
directives for the adapter, and warnings.

Honesty rules enforced by construction and tests:

- **No fake GPU.** A GPU tier is planned only when the chosen executor
  can really execute there: native needs `NativeGPUKernels` (false
  today — detection + CPU SIMD fallback is the real state,
  `backend.go`), llama.cpp needs `LlamaGPU` = verified GPU support in
  that build, not mere device detection. Otherwise VRAM is reported
  unused, with the reason.
- **Granularity is explicit.** Native places expert slices; stock
  llama.cpp places whole layers/tensors from a whole mmap'd GGUF and
  cannot consume the per-expert chunk cache. A plan never promises
  per-expert placement through llama.cpp.
- **Native core at every size.** Auto mode: native for MoE (expert
  streaming, no whole download), dense large (layer streaming from
  SSD cache) and dense small (resident). llama.cpp only when native
  does not support the architecture or on explicit request, and only
  within the whole-download budget.

Hybrid GPU+SSD, both paths:

- Native (once GPU kernels exist): deterministic trunk + LM head +
  KV resident in VRAM, routed experts on SSD with a bounded RAM tier,
  CDN on miss. Until then the same plan runs trunk/KV in RAM or
  layer-streamed from SSD, GPU tier empty and said out loud.
- llama.cpp complement: whole model materialized in the SSD cache
  home and mmap'd; `GPULayers = floor(0.9·VRAM / bytes-per-layer)`
  layers offloaded, the rest paged from SSD; 10% VRAM reserved for
  KV/compute buffers. Directives are abstract — the adapter translates
  only flags verified against the installed build.

Native expert RAM tier is sized from RAM left after KV + resident
trunk (capped at a few tokens of active experts), keeping the
RAM-for-context rule; `fetch_cache.go` keeps it demand-admitted.

### 2. Contiguous expert format by co-activation — LLXP v1

Experts that fire together should sit together on SSD, so one token's
expert set is a few sequential spans instead of top-k random reads,
and one Range request can warm a co-active cluster. LLXP is a
cache-side repacking of slices already fetched; the GGUF on the CDN
is untouched and the native engine can read either form.

- Ordering: `distCoactivationOrder` — layers sequential; within a
  layer a deterministic greedy chain over the routing-trace
  co-activation graph (start at highest degree, repeatedly append the
  unplaced expert most co-active with the last placed; ties by degree
  then id). Only same-layer pairs co-fire, so only they count.
- Objective, measured in the manifest: weighted adjacency cost
  (`distAdjacencyCost`) and sequential read spans (`distReadSpans`)
  before (identity order) vs after. The fixture (clusters {0,7} and
  {3,5} interleaved by id) shows both dropping, co-active pairs
  adjacent.
- Layout (little-endian): 32 B header (`LLXP`, version, entry count,
  alignment, index offset, total length); expert blobs at
  alignment-aligned offsets (default 4096), parts (gate/up/down)
  concatenated in execution order; index with layer/id, offset,
  length, per-part lengths and CRC32 per expert.
- `packExpertBundle` / `openExpertBundle` round-trip byte-exact,
  deterministic for identical inputs, and reject duplicates, empty
  experts, truncation, misalignment and CRC corruption.

### 3. Measured cache policy — `distMeasuredCachePolicy`

Policy adapts from `fetch_cache.go` metrics, never from guesses, and
every decision cites its numbers in `Reasons`:

- Below 100 measured demand accesses: keep current settings, say so.
- Prefetch precision = used/(used+wasted) bytes. < 0.35: prefetch
  disabled, admission threshold 0.8. ≥ 0.7: concurrency +2 (cap 8),
  threshold 0.2, and proven hot experts earn a bounded RAM tier
  (2 tokens of active experts, demand-admitted only). In between:
  threshold = clamp(1 − precision, 0.2, 0.6).
- Hit rate < 0.5 with evictions: SSD budget grows ×1.5, bounded by
  actually-free disk minus 1 GiB headroom; no free disk → rely on
  eviction scoring + admission, stated plainly.
- Admission (`distPrefetchAdmit`): predicted-use probability above
  threshold **and** fits without evicting demanded data (only unused
  prefetches may be displaced) — checked before any CDN traffic,
  mirroring `fetch_cache.go`.
- Eviction value (`distCacheKeepScore` / `distCacheVictim`): expected
  saved refetch cost per byte, decayed by idle age; unused prefetches
  discounted ×0.1; pinned entries (reader in flight, next layer)
  never evicted.

## Integration steps (adapter work, not done in this change)

1. `analyze`: attach `buildDistributionPlan` output next to
   `analyzePlan` (geometry + hardware already computed there).
2. llama.cpp launch (`chat.go`/`consensus.go`): translate directives
   to flags verified against the installed build (`--help` probe);
   keep the whole-file SSD home outside the budgeted chunk cache when
   the plan warns it exceeds the budget.
3. `fetch_cache.go`: feed `fetchCacheMetrics` into
   `distMeasuredCachePolicy` per session and apply
   concurrency/admission/budget; use `distCacheVictim` scoring where
   LRU order alone is too blunt.
4. Routing traces: record per-layer expert choices during native
   decode (already available as `ExpertChoice`), periodically repack
   hot layers into LLXP bundles in the SSD cache, and read experts
   from the bundle when present (CRC-checked, GGUF slices as
   fallback).
5. Native GPU kernels remain their own workstream; when they land,
   flip `NativeGPUKernels` only behind end-to-end GPU tests, and the
   planner starts using the VRAM tier for the native path unchanged.

## Limits, stated plainly

- No native GPU kernels exist yet; nothing here claims GPU execution.
- LLXP is implemented and tested as a format, not yet wired into the
  decode path or measured on a real routing trace from a big MoE.
- The planner is pure and tested on fixtures; its numbers are only as
  good as the geometry/budgets fed in, and llama.cpp directives need
  per-build flag verification at the adapter.

## Cold CDN first token (2026-12-26)

With nothing in RAM or SSD, exact first token is bounded by
`unavoidable bytes / aggregate bandwidth`; scheduling only removes
bubbles around that floor. At the test VM's ~2.3 MB/s CDN plateau:
Qwen4 chat prefill needs ~1.60 GB trunk+head plus ~1.45 GB distinct
routed experts over 23 prompt positions, i.e. ~22 min floor and
~28 min with rate sag/contention (extrapolation, not a measured cold
TTFT); DeepSeek ~6.61 GB trunk+head + ~1.58 GB experts/token
(~57 min); dense Glimmer ~10.15 GB (~74 min fetch + compute). No
exact trick turns that into seconds on that link; the large levers
are fetching fewer bytes (hosted progressive/lower-bit packs,
refine-to-proof) or proving the cap is per-host and striping
sources.

Implemented and tested in this pass, all exactness-preserving:

- Priority CDN gate: demand jumps queued prefetch, prefetch holds a
  reserve while demand runs (`LIGHTLLAMA_RANGE_PRIORITY=0` disables).
- Redirect memoization: HF resolve hop probed once per file, signed
  URL reused, 401/403 invalidates and re-resolves
  (`LIGHTLLAMA_RANGE_REDIRECT_CACHE=0`).
- Adaptive/load-shaped subranges from measured throughput and gate
  load (`LIGHTLLAMA_RANGE_ADAPTIVE=0`); mirror striping across
  `LIGHTLLAMA_RANGE_MIRRORS` origins with exact-byte fallback.
- GGUF header steps chunk-cached by revision: repeat inspect costs
  zero CDN requests.
- No-evidence cold speculation suppressed by default: same-ID
  expert prediction was near-random and burned first-token bandwidth
  (`LIGHTLLAMA_PREFETCH_COLD=1` explicitly budgets it). Calibrated
  expected-value admission prices speculation by probability,
  bandwidth and deadline.
- Parallel LM-head chunk fetch+dot (generic/quantized paths, bounded
  in-flight RAM, bit-identical logits); deeper layer/trunk overlap.
- Cold planner (`coldplan.go`): critical-path order for prewarm
  (certain trunk+head before traced experts), range coalescing with
  gap waste counted, adaptive prewarm concurrency 8-16, and a TTFT
  estimator that labels measured vs extrapolated basis. The planner
  estimate is a model, not a measured runtime claim.
- Benchmark cold isolation enforced (sanitized child env, isolated
  HOME/XDG/HF_HOME, `cold_valid` flag, phase breakdown, CDN incl.
  load, partial report on timeout).

Still not claimed: LLXP packs are format/plan only, not decode;
progressive-quant packs need hosted artifacts; multi-source gain
depends on whether the cap is per-host or the link itself; Metal/MLX
and native GPU kernels are unproven on hardware (M1 checklist).
