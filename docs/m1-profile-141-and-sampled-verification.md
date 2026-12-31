# M1 profile 1.41 tokens/s: sampled speculation and HC fusion

User profile: 130 generated tokens, 1.41 tokens/s decode, TTFT 9.948s,
prefill 8.360s, 51,441 total GPU commands, device time 29.586s,
summed GPU calls 84.591s, 17,066 uploads, zero recorded CPU fallback.
Counters include prefill and overlap; summed durations are not a
wall-clock decomposition. Predictor 21,233 of 40,146 predicted experts
correct (52.9% precision). No speculative trials were recorded.

## Enable the actual default sampler

The default temperature is 0.2; Qwen4 previously gated all speculative
verification on temperature zero. In positive-temperature mode the
history draft now remains a guess. Each proposed continuation is compared
to a draw from the *full target* sampler with the exact preceding
history. The first rejected draw (or EOS) is carried forward, never
resampled. If no journal checkpoint is available, all outstanding
target draws are replayed from the restored prefix in order. The
intermediate early-exit proposal remains greedy-only. Auto mode still
measures wall-clock costs and cools down unprofitable proposals; the
first output token is emitted before any auto draft.

The synthetic test compares output IDs **and next RNG draw** with normal
sampling, for both partial checkpoints enabled and disabled, including
rejected drafts. The usual Metal numerical tolerances still apply.
Disable just this feature with LIGHTLLAMA_SPEC_SAMPLED=0.

## HC dependent projection fusion

Each of the 40 layers has an attention HC and an FFN HC, plus the final
output mixer. Previously each HC performed two independent synchronous
host calls (down/inject, then up). The low-rank scaled SiLU is now computed
in a device buffer between two matvec dispatches in one command. Return
only the final gate and raw injection tail; the existing CPU normalization,
sigmoid weighting and accumulation order are unchanged. Cache leases
remain pinned through completion. Optional kernel failures fall back to
the original path; numerical first-use failures use the existing global
verification safeguard. Maximum theoretical reduction: 81 commands per
decode token if all HC mixers can be fused (not a measured M1 result).
Disable with LIGHTLLAMA_METAL_HC_FUSED=0.

## Verify

Run gpu-selftest on Metal (includes fused HC vs CPU reference) and run
the same prompt with the same model, flags and seed. Report:
- hc_mix_groups (number of fused commands)
- sampled_spec_trials and sampled_spec_replays
- spec_moe_groups and speculative acceptance
- decode_tok_s, ttft_s, commands and GPU time

No change to the default temperature, top-k, penalties, weight precision
or actual routes. Native GPU speed remains to be measured on the Mac.
