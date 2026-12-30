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
