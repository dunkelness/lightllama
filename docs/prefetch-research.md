# Streaming weights: the path to 5 tokens/s on a 16 GiB M1

## Hypothesis and baseline (user hardware traces)

LightLlama's aim is to overlap exact data access, speculative expert staging and
compute without altering routing or quantization. A prediction is never a
substitute for the exact router. Unified memory does not make SSD or HTTP
latency free. At 5 tokens/s the decode budget is 200 ms/token, or about 5 ms
per layer for a 40-layer model (including all other work).

The following are user-supplied traces, not controlled cross-model benchmarks.
The long request was entered as ordinary chat, not a valid /files agent command;
it exhausted 512 generation tokens and retried. The traces precede the
expert-only planner pricing and PLE paging changes in dbb54ca.

| Metric | Weekdays | Code request | Retry |
|---|---:|---:|---:|
| Generated tokens | 130 | 512 | 512 |
| Decode tok/s | 2.48 | 1.30 | 1.57 |
| TTFT seconds | 8.881 | 22.718 | 66.644 |
| Total seconds | 62.835 | 418.135 | 395.755 |
| GPU device seconds | 29.186 | 117.184 | 135.071 |
| Demand IO wall seconds | 5.401 | 81.909 | 57.073 |
| CDN MiB | 2.95 | 75.18 | 191.09 |
| CDN PLE requests | 0 | 7277 | 2461 |
| CDN expert requests | 11 | 291 | 744 |
| Route-plan join seconds | 0.977 | 110.156 | see original trace |
| Decode PLE join seconds | 0 | 43.006 | 17.627 |

Counter sums overlap, include prefill, and must not be added as mutually
exclusive wall-clock phases. GPU device seconds are not a utilization measure.
PLE reads were about 72 bytes/request in the first long request, so HTTP
latency and concurrency, not volume, hurt. Prompt reuse was 159 tokens in
the first code request, but 55 new tokens still needed prefill.

## Current mechanics

- Header/metadata/tokenizer -> template -> tokenize -> reuse matching saved
  prefix state -> layer-major prefill -> sample first token -> sequential decode.
- Trunk and LM head are known and can be warmed; Qwen4 PLE hashes depend on
  token IDs and preceding IDs, not router activations. Exact prompt PLE reads
  can begin before their layer. Decode reads already overlap embedding/trunk.
- MoE exact top-K router defines gate/up/down chunks. Fetch cache checks RAM,
  SSD, in-flight work, local GGUF, then CDN ranges. In-flight requests dedup.
  Existing demand-priority gates and bounded speculative queues protect demand.
- Online expert predictions influence staging and retention only. History and
  layer transitions are useful but need to be cheap. Plan queue joins can stall
  decode: never equate forecast recall with critical-path savings.
- Agent turns add instructions, tool schema, workspace and tool results, then
  further inference; elapsed time includes every generation and tool execution.

## External implementations inspected

- [MoE-Infinity predictor](https://github.com/EfficientMoE/MoE-Infinity/blob/main/moe_infinity/memory/expert_predictor.py):
  records activation traces; picks a similar partial trace and discounts
  candidates farther in the future. [Scheduler](https://github.com/EfficientMoE/MoE-Infinity/blob/main/core/prefetch/task_scheduler.cpp)
  prioritizes and removes obsolete work. [Cache simulator](https://github.com/EfficientMoE/MoE-Infinity/blob/main/benchmarks/cache_simulator/prefetchers.py)
  separates policy from admission, models previous-token/frequency baselines,
  speculative probation and admission that avoids destroying useful cache.
- [Mixtral offloading](https://github.com/dvmazur/mixtral-offloading/blob/master/src/expert_cache.py):
  per-layer eviction groups, resident-first yield and nonblocking swaps with
  reusable transfer buffers.
- [Fiddler](https://github.com/efeslab/fiddler/blob/main/src/fiddler/mixtral.py):
  computes exact routing, estimates per-expert CPU/GPU cost from token count
  and residency; avoid moving weights when local CPU is cheaper. On unified
  memory retest rather than assuming PCIe cost.
- [ProMoE](https://arxiv.org/abs/2410.22134): paper, intermediate-state
  prediction, prioritized precise vs speculative work, chunked preemption.
  Reported speedups are not M1 measurements.
- [LLM in a Flash](https://arxiv.org/abs/2312.11514): paper, reuse temporal
  windows and bundle contiguous reads; use measured storage cost.
- [PowerInfer-2](https://arxiv.org/abs/2406.06282): paper, cluster-level
  computation and storage pipelines. Different hardware and sparsity model.

No external code copied. These are hypotheses to test, not performance promises.

## This iteration

- Fetch exact PLE embeddings once per prefill chunk in an independent worker;
  start before ordinary embeddings and join at the configured PLE layer.
  Preserve sequential PLE state update and exact results; drain worker on
  errors. A/B switch LIGHTLLAMA_PLE_PREFILL_OVERLAP=0; global
  LIGHTLLAMA_PLE_OVERLAP=0 still disables overlap.
- Add first-demand prefetched expert cache hits in RAM/SSD and late in-flight
  joins, with summed wait. They count chunks, not distinct experts; SSD ready
  still incurs SSD read cost; late wait includes failures and concurrent
  waits. GPU-local staging has separate counters. Add PLE prefill join time.
- Synthetic state/logit equality test and cache first-hit/late-join tests.

## Experiments in order

1. On same model revision, same quant, same prompt/template/seed, compare
   short chat, 512-token code, and actual /files agent with identical fixture.
   Repeat cold and warm runs, preserve cache for warm; compare token IDs,
   output file checks, TTFT, decode and total wall time. Report each run,
   not only fastest. Record memory pressure and swaps.
2. Compare PLE overlap on/off; page size 1 vs default vs larger only if
   measured miss latency and extra bytes justify it. Prefill prompt IDs are
   exact: prioritize known rows, coalesce contiguous page ranges, do not
   speculatively fetch unrelated rows without evidence.
3. Isolate predictor cost: compare previous-token top-K, frequency, current
   online predictor, and no speculation. Capture route trace and replay
   policies on identical exact demands (separate RAM and SSD tiers, variable
   byte sizes). Offline oracle is a lower bound, never a production predictor.
4. Deadline-aware ranking: estimated probability of use times stall avoided,
   minus transfer/eviction and predictor cost. Reserve demand lanes;
   adapt lookahead by IO latency and compute slack, not layer count alone.
   Use bounded probation for speculative data and compare with demand-only
   LRU. Record on-time/late/wasted bytes as well as recall.
5. If trace replay proves benefit, move policy to runtime behind a flag,
   add identity/race tests, test pressure and non-MoE/dense. Dense trunks
   have known order but lack MoE's selective expert sparsity.

At 300 Mbit/s ideal bandwidth is 37.5 MB/s: at 5 tokens/s this is 7.5 MB/token
before overhead. Even a single 1 MB miss is 27 ms plus latency. Prefetching
2–4 layers ahead at 5 ms/layer may not cover such a miss. Streaming all active
weights is not viable over that network; the majority of repeatedly used
weights must stay resident or be on local storage. Neither caching nor
prediction changes model quality when exact demands are always honored.


## CDN-first pipeline (second iteration)

The distinguishing target is not only offloading weights from memory to a
local full-model file: keep remote GGUF ranges as backing storage and cache
only useful slices locally. Remote loading itself has precedent:
[Model Streamer](https://github.com/dsx-ai-factory/model-streamer) supports
concurrent ranged object storage reads, bounded staging buffers and
concurrent copies to GPU during model loading. Its
[object-storage worker](https://github.com/dsx-ai-factory/model-streamer/blob/master/cpp/streamer/impl/object_storage_worker/object_storage_worker.h),
[staging pool](https://github.com/dsx-ai-factory/model-streamer/blob/master/cpp/streamer/impl/device_io/staging_pool/staging_pool.h)
and [chunk splitter](https://github.com/dsx-ai-factory/model-streamer/blob/master/cpp/streamer/impl/chunk_splitter/chunk_splitter.h)
were inspected. The distinction LightLlama aims to demonstrate is ongoing
selective per-token MoE retrieval and continued inference without requiring
a complete local checkpoint. This is not a claim of historical priority.

Changes:
- Demand-proven RAM is demoted rather than deleted by a low-confidence
  retention forecast. Normal bounded LRU still decides under pressure.
- Expert prefetch can directly use genuinely free RAM when the SSD cannot
  admit a chunk. It never evicts proven RAM to speculate; queue/in-flight
  admission remains bounded. A/B: LIGHTLLAMA_CDN_RAM_ONLY_PREFETCH=0.
- If a fetched block is already retained in RAM, a demand joining the
  fetch does not wait for an inline SSD write. The pinned SSD placeholder
  protects the gap if RAM is evicted. Small PLE and expert stores (>=1KiB)
  can use the existing bounded async pool. A/B:
  LIGHTLLAMA_CDN_ASYNC_SMALL_STORE=0 (or global LIGHTLLAMA_ASYNC_STORE=0).
- A failed speculative fetch joined by exact demand is retried once as
  demand; no change to errors after the retry or exact byte validation.
- Qwen4 route planning checks whether the next router has already run
  when a queued plan starts. If stale, retain exact learning but skip
  useless next-layer forecasting and speculative far work for that plan.
  A/B: LIGHTLLAMA_ROUTE_PLAN_DEADLINE=0. Running expensive plans are not
  cancelled; this is a bounded first step, not a fully preemptive pipeline.
- Optional LIGHTLLAMA_CDN_STRICT_RESERVE=1 keeps demand slots free even
  during idle gaps (default off because it may slow cold prewarm). Same
  congestion limit and minimum speculative floor as before.
- New per-turn counters: stale_route_plans, cdn_ram_only_admitted_mib,
  ram_only_used_mib, ram_only_wasted_mib, async_small_stores.

Test matrix: full native CPU tests; blocked disk write with concurrent demand
and byte identity; SSD budget zero with RAM-only prefetch and proven-data
protection; speculative failure followed by exact retry; strict idle gate
reserve; stale route deadline and explicit kill switch. Cold/warm M1 A/B still
required. RAM-only speculative bytes may be lost at shutdown; offline
prewarm must use a sufficient SSD budget and now verifies SSD presence explicitly, not RAM alone.

Next: deadline promotion of in-flight reads at the CDN gate, latency-aware
range merging of exact neighboring slices (there is already an offline
coalescer in distribution.go but no live integration yet), reusable bounded
staging buffers, and real route-trace replay. Compare no-disk, small-disk,
normal-disk configurations without deleting users' existing caches or
changing quantization. Measure request count, gap bytes, critical-path
waits and token identity, not just throughput or cache hit rate.
