# Current status and engineering roadmap

Updated: 2026-12-31. Hardware reference: Mac mini M1, 16 GiB unified memory,
native Metal, GGUF, Qwen4 35B-A3B (19.81 GiB reported). This document is a
living engineering status, not a release announcement. Older documents and
their measurements are preserved as historical records. See [source map](source-map.md).

## Design

The long-term goal is model virtual memory for any architecture that can
be implemented correctly: make weights larger than local RAM usable on
ordinary machines, with minimal critical-path transfer cost. This is a
goal, not current universal model support. Preserve the chosen GGUF
weights and authoritative computation; do not trade away experts or
precision just to improve benchmarks. The hardware bandwidth and actual
working set still impose physical limits.

LightLlama presents an Ollama-compatible CLI and OpenAI-compatible server.
The native engine parses GGUF metadata, resolves exact tensor byte ranges,
uses RAM and SSD caches and fetches missing data from the CDN. MoE routing
selects the actual experts; prediction can stage data but must never choose
different experts or alter logits. Dense models can use the same quantized
matrix/vector operations and cache, but need all weights for each forward
pass. An individually supported architecture is required; being listed in a
catalog or a model index does not prove correct inference.

Backend selection and fallback are explicit. Native Metal uses Go plus an
Objective-C host and embedded MSL; MLX is a separate backend. CUDA/Vulkan
have separate capabilities and must be validated on their own target hardware.
Do not infer identical acceleration or supported operators from the label alone.

## Measured user runs

Single interactive prompts, **not** repeated benchmark medians; the model
and prompt are the same for the short runs, but cache state and commits vary.
The initial pre-Metal 0.1 tok/s was an informal report.

| Warm prompt/run | Decode tok/s | TTFT s | Total s | Tokens |
|---|---:|---:|---:|---:|
| Previous SIMD run | 1.66 | 9.509 | 89.087 | 130 |
| Fast route planner + merged head | 2.30 | 10.447 | 68.591 | 130 |
| Trunk resident + grouped FFN + SSM pair | 2.48 | 8.881 | 62.835 | 130 |
| Persistent route / previous Metal run | 1.77 | 9.622 | 85.134 | 130 |
| Initial GPU residency experiment | 1.56 | 9.585 | 95.644 | 130 |
| Residency backoff, no speculative uploads | 1.47 | 9.504 | 100.188 | 130 |
| Follow-up turn, same conversation (different context/output) | 1.21 | 8.330 | 55.384 | 54 |
| Long coding conversation (agent not enabled; thinking cutoff) | 1.30 | 22.718 | 418.135 | 512 |
| Retry of long conversation | 1.57 | 66.644 | 395.755 | 512 |

December 31 regression: the initial residency experiment was 11.9% slower
on the repeated 130-token prompt; 30.928 vs 30.750 s device time, 28,444 vs
28,426 commands, 12.186 vs 10.497 s summed command-queue waits, 940 vs 454
evictions. 1,865 residency jobs produced 76 uploaded matrices, of which
58 were acquired and 18 evicted unused. 468 busy skips; persistent hints
74/94 hits, loaded 371 records. Next turn: 943 jobs, 3 uploads, all used;
only 0.78 MiB CDN traffic, but different context and output and 4 sampled
speculation replays. The new policy rate-limits residency probes and backs
off on busy/no-op/budget outcomes; draft-route unions now require a separate
opt-in. This is a hypothesis-driven response, not a measured speed recovery.

Earlier short prompt: "dime los dias de la semana". User log reported Metal, 55,581
commands, 227,735 projections, 6,221 MoE groups, 40,192 expert computations,
0 matrix fallback attempts, 29.186 s GPU command-device time, 50.595 s
sum of GPU calls, 5.401 s IO wall time, 2.95 MiB CDN, 23.225 s predictor
planning (sum), 0.977 s route plan join, unified footprint 12,918 MiB.
The long turn had 110.156 s route-plan join, 291.292 s predictor work,
81.909 s IO wall and 7,277 tiny PLE CDN demands (0.50 MiB). Counters
measuring sums of parallel operations can overlap and cannot be added
to obtain wall time. GPU command duty is not a hardware utilisation counter.

## Current pieces and validation status

| Component | State | Next gate |
|---|---|---|
| GGUF native and CPU reference | implemented | diverse model fingerprints and long-context regression |
| Metal quantized matvec / grouped MoE | user M1 selftests passed for previous kernels | rerun after SIMD changes, token identity, multi-run throughput |
| Experimental 2/4/8 SIMD rows and extended types | implemented, opt-in extended | real M1 tests for each group size, compare dense/MoE |
| Native pipeline/resident reference caches | implemented | real hardware and cache lifetime regression |
| CPU/GPU trunk pinning, grouped head and SSM pair | user run observed counters | profile per-layer and memory pressure |
| Expert predictor and staged lookahead | implemented; 57–69% recall on earlier runs, variable | bound predictor cost on diverse prompts and measure blocking join |
| RAM/SSD/CDN and resource budgets | implemented | avoid duplicated host/GPU residency, eviction/churn under pressure |
| Terminal agent | implemented; files: alias correction and tests added | CI, interactive tool and permission checks on macOS |
| CUDA/Vulkan, MLX | separate backend paths, hardware dependent | backend-specific end-to-end gates |
| Other architectures | code paths vary; historical native samples exist | validate each actual revision and quantization; no universal speed claim |

## Reproduce

```bash
go test ./cmd/lightllama/toolcall -count=1
go test ./cmd/lightllama -run 'Test(TerminalAgent|RunChat|ParseAgentCommandArgs)' -count=1
go test ./cmd/lightllama ./internal/gpu ./internal/iqgrid
sh scripts/metal-syntax-check.sh
# On macOS with Apple SDK:
CGO_ENABLED=1 go build -tags lightllama_metal -o ./lightllama-metal ./cmd/lightllama
LIGHTLLAMA_METAL_SIMD_ROWS=1 ./lightllama-metal gpu-selftest metal
LIGHTLLAMA_METAL_SIMD_ROWS=1 LIGHTLLAMA_METAL_SIMD_GROUP_ROWS=4 LIGHTLLAMA_METAL_SIMD_EXTENDED=1 ./lightllama-metal gpu-selftest metal
```

On an installed binary, first use `lightllama update --channel main --build metal`.
For apples-to-apples evaluation: same binary commit, model digest, quantization,
prompt, sampling settings, context, RAM budget, power and cache conditions.
Collect at least three warm measurements after initial warm-up (use --repeat 4
or more), report median and range, and capture exact generation/quality
checks against CPU. Run a long coding/tool task as well as a short chat.
See [Metal protocol](metal-m1.md), [benchmark](benchmark.md),
[performance report](m1-performance-report.md) and [agent](agent.md).

The host syntax mock is not an Apple SDK compile or GPU execution test.
CPU CI and portable Apple Silicon cross-compile passed for aa8e4c4; the
macOS Metal build job was cancelled. No claim that every new kernel has
passed on hardware until the corresponding selftest is observed.

## Roadmap and acceptance criteria

1. **Predictor critical path:** make speculative learning and lookahead
   bounded and optional; foreground routing is authoritative. Target near-zero
   route-plan join on warm caches, especially coding tokens, while monitoring
   actual CDN demand and predictor recall. Measure p50/p95 before/after.
2. **PLE/embedding IO:** exact range coalescing for adjacent bytes, local
   lookup first, bounded row cache and batch prefetch for known prompt tokens.
   No padding bytes consumed as weights or stale identity across model changes.
3. **GPU command graph:** keep intermediate activations resident, combine
   independent projections and expert FFNs; reduce synchronized commands and
   CPU/GPU round trips. Validate reference error and deterministic token
   identity before default activation.
4. **Unified memory:** coordinate RAM and GPU caches with macOS pressure,
   prioritize useful experts and avoid cache duplication. Keep headroom for
   OS and KV; no swap storm. Optimize resident models independently.
5. **Autotuning:** compare 2/4/8 SIMD row groups and format-specific kernels
   under matching workloads; persist a validated choice keyed to device,
   model/quant and kernel revision, with rollback.
6. **Exact speculative decoding and batched prefill:** optional candidate
   generation followed by authoritative model verification; preserve recurrent
   state/KV on rejection, including tool call syntax. Measure accepted tokens
   and net throughput, not unverified drafts.
7. **Tool reliability:** strict protocol parser, normalized formats, bounded
   repair loops; test read/list/write/edit/shell/finish, user confirmation,
   containment and cancellation. Never report success without tool evidence.
8. **Portability and quality:** dense and MoE model matrix, CPU/Metal/CUDA/
   Vulkan/MLX where supported; fixed prompts and regression checks, long
   contexts, no precision downgrade or expert pruning to manufacture speed.

Goal on the 16 GiB M1: stable >=5 decode tok/s for Qwen4 with warm caches;
2.48 corresponds to ~403 ms/token, 5 to 200 ms/token. This requires ~50%
less critical-path time. Ten tok/s is a stretch goal (~100 ms/token),
not a demonstrated result. For other models report measured speed separately.

## Optimization round: expert-only adaptive pricing and PLE paging

- The warm planner now observes expert demand hits/misses only; PLE and
  embedding requests no longer incorrectly switch it into cold pricing.
  A 64-call window enters warm mode at <=2% expert misses (at least 256
  observations), returns to expensive planning on a >5% burst of at least
  eight misses, and rotates full pricing every eighth layer/token combination.
  Far staging is skipped on warm fast-plan layers; shadow learning remains.
  `LIGHTLLAMA_METAL_WARM_PLAN=0` disables the fast path.
- `LIGHTLLAMA_PLE_PAGE_ROWS=16` (default, 0 or 1 disables) fetches a bounded,
  aligned row page only for missing exact rows of the PLE table. Existing
  exact-row entries are reused; a page is capped at 16 KiB, never crosses
  the tensor end, and is sliced before dequantization. Pressure disables
  paging; a failed page retries only the requested row. Pages can increase
  bytes for random accesses; compare both request count and IO wall time.
- `LIGHTLLAMA_SPECULATIVE=auto` remains opt-in and greedy-only. It searches
  bounded history for a longer repeated suffix whose first continuation
  matches the already sampled token, starts with two draft positions and
  adjusts up to four. Every candidate still goes through model verification;
  rejection restores the recurrent/KV state. Auto stops speculation after
  sustained poor acceptance. Test exact token identity before using.
- New report fields: expert_plan_hits, expert_plan_misses, far_warm_skips,
  ple_page_lookups, ple_page_fallbacks. Page lookups count logical attempts
  (not HTTP requests), and actual CDN counts remain in cdn_demand_by_type.

These are unmeasured hypotheses on the user's M1, not a 5 tok/s achievement.
Compare long coding and short chat on both defaults and controls, with
identical prompt, seed and cache conditions. CPU regressions cover warm-plan
classification/hysteresis, exact page ranges and fallback, and known-first
draft selection; hardware checks are still required.
