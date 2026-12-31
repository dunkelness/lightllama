# Adaptive streaming and speculative decoding

## What is exact, what is experimental

The routing predictor only schedules transfers and retention. Actual router outputs
still determine every expert used by the forward pass. No layer is removed and
no weights are requantized. Persisted observations are per model: actual route
counts and measured horizon precision, separately for decode and batch prefill.
The loader accepts the previous version of the binary counts file.

The predictor keeps only the best four candidates per horizon, without sorting
all candidates. A rejected or unfinished earlier plan can be reconsidered once
at each closer horizon. The normal cache and demand singleflight remain the
authority. Speculation cannot override a real expert selection.

`LIGHTLLAMA_SPECULATIVE=auto` (opt-in) proposes 2–4 tokens from the recent
history. The first token must equal the already sampled greedy token. The full
model verifies candidate tokens in a layer-major batch; any mismatch rejects
the whole draft and restores recurrent state. The controller measures actual
forward time and verification+rollback time. If trials do not save time it waits
16 ordinary decode steps and probes again. It does not enable speculative
sampling for nonzero temperature. This still requires token-ID comparison on
real GPU hardware, because batched floating-point kernels can differ.

`LIGHTLLAMA_PREFILL_AUTOTUNE=1` retains a confirmed chunk size across
long prompts within the model instance and periodically reconsiders failed
larger sizes. Explicit chunk size, memory pressure and speculative verification
override or disable tuning. Default behavior is unchanged.

## Measurements

    lightllama benchtest qwen4:35b-a3b --backend metal --profiles auto,spec-auto,spec-ngram --repeat 3 --max-new 128
    lightllama benchtest qwen4:35b-a3b --backend metal --prefill-long --profiles auto,prefill-tune --repeat 3 --max-new 16 --timeout 3600

Inspect token hashes, TTFT, decode rate, unified memory, cold/warm transfer bytes,
`spec_auto_trial_s`, `spec_cooldown_skips` and `lookahead_closer_retries`.
Short identical outputs are a minimum gate, not evidence of equivalent quality
over all workloads. Do not select a profile on a single warm run.

## Research and next steps

- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*:
  exact verification, avoiding acceptance of guessed output.
- LayerSkip (Elhoushi et al.): self-speculation with early-exit-trained models
  and verification by later layers; not evidence that arbitrary Qwen4 layers
  can be omitted from an existing checkpoint.
- ShortGPT: layer redundancy is an approximation and needs a task-level
  quality evaluation; do not activate layer removal in the production engine.
- ProMoE: proactive expert residency and prefetch based on intermediate routing.
  LightLlama adds the CDN tier, where deadline and transfer costs matter.

Future: measure GPU-resident multi-position output head, partial draft commit
with exact recurrent checkpoints, per-model draft cost learning across sessions,
and larger layer-major prefill schedules. Require token identity and hardware
benchmarks before promoting any experimental path. Five tokens/second remains
a target, not a measured result.

### Faster predictor and grouped exact verification

The index predictor now builds numeric history/topic counts for only the target
layer, resolves previous transition rows once and reuses numeric coactivation
counts. The JSON sidecar format and all blending weights remain unchanged.
The global predictor uses safeguarded Newton steps within its original logistic
calibration bracket, retaining the bisection fallback. Neither predictor changes
the target router or sampling policy.

Qwen4 auto speculation now also learns bounded two-token contexts from committed
output tokens across turns in a single model instance. Conflicting observations
decay confidence; a separate measured cost/cooldown policy controls these
proposals. All draft tokens still pass the full-target verifier (including RNG
replay for sampled generation). Disable with `LIGHTLLAMA_SPEC_LEARNED=0`.

Resident speculative LM-head multi-position verification is enabled by default
on Metal and can group 2–8 merged head extents in one command. Each shape and
execution path must pass exact bitwise logit comparison before reuse; unsupported
grouping falls back to the original per-extent operation. Disable with
`LIGHTLLAMA_METAL_SPEC_HEAD_MULTI=0`. Qwen4 also retains up to 8 MiB of
immutable dequantized small vectors, bypassing repeat raw-cache reads; the
cache clears under resource pressure (`LIGHTLLAMA_QWEN4_VECTOR_CACHE=0`
disables it).

On Linux amd64, the dense synthetic 40-layer/256-expert index prediction
benchmark measured 11.56 ms/op before vs 0.69 ms/op after. This is a
microbenchmark, not an M1 decode throughput measurement. Compare
`plan_predict_s`, `route_plan_join_s`, `spec_head_multi_groups`, `commands`,
`decode_tok_s` and `ttft_s` on identical warm M1 runs.

### Warm decode after the 1.45 tok/s regression

The latest M1 measurement showed plan prediction down to 3.855 s and
route-plan join down to 0, yet GPU call wall sum increased to 88.355 s.
Do not interpret overlapping call sums as elapsed utilization. This round
targets optional work and resident shared FFN dispatches:

- A partial resident MoE batch can include the shared FFN in the same
  command while actual cold expert reads run. Full-hot, CPU, unsupported
  shape and failure paths retain their existing correct fallback. Disable
  with `LIGHTLLAMA_METAL_MOE_SHARED_PARTIAL=0`.
- On the 16 GiB Apple unified-memory profile with automatic budgets,
  confirmed shared overlap can now earn the existing bounded GPU budget
  credit (at most 768 MiB; only measured available memory and no pressure).
  Opt out using `LIGHTLLAMA_METAL_SHARED_BUDGET=0`.
- GPU eviction prefers colder entries among the oldest 16 transient
  candidates; a stronger real-route heat score can promote a reupload.
  Disable with `LIGHTLLAMA_METAL_HEAT_EVICTION=0`.
- When the rolling demand hit rate is at least 99.8%, quiet warm planning
  skips optional rank/stage work on three of four eligible layers.
  Learning and periodic probes remain active. A cold burst exits the
  quiet mode. Disable with `LIGHTLLAMA_METAL_QUIET_WARM_PLAN=0`.
- SSM convolution, decay, bias and normalization weights now use the
  bounded 16 MiB immutable small-vector cache. The existing source and
  shape checks remain. Disable the SSM-specific path with
  `LIGHTLLAMA_QWEN4_SSM_VECTOR_CACHE=0`.
- Four-row interleaved SSM CPU arithmetic is bit-identical in the Linux
  test, but its microbenchmark was nearly neutral on x86; it is **opt-in**
  (`LIGHTLLAMA_SSM_INTERLEAVE=1`) until measured on Apple Silicon.

Use the controlled A/B profiles (fresh processes, rotated order, same
greedy prompt and generated token hash):

```sh
lightllama benchtest qwen4:35b-a3b --backend metal --profiles decode-prev,decode-fast --repeat 3 --max-new 130
```

These profiles toggle the new paths rather than changing the binary or
clearing the disk cache. Compare median decode tok/s, identity, GPU
commands, `partial_shared_moe_groups`, `quiet_warm_plans`,
`ssm_core_sum_s`, `vector_cache_hits`, and memory pressure.
The M1 is required to validate the real throughput and Metal numerical
behavior. Linux reference backend tests do not establish 3 tok/s.
