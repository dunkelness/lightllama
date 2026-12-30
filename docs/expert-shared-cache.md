# Shared expert-cache reads and warm agent prefill

## Goal

Reduce host I/O, predictor CPU time and repeated agent prefill without changing
router choices, expert tensors, quantization or sampling. This is a staged
unification: one immutable SSD read buffer can be shared by demand and staging;
Metal's allocation and host RAM accounting remain distinct and bounded.

## Changes

- SSD singleflight is keyed by the pinned cache-entry identity. Demand and local
  staging share successful buffers, never speculative data. Corrupt/wrong-sized
  files follow the existing demand refetch path. CDN singleflight is unchanged.
- Local stages may admit that same buffer into the common RAM tier with
  speculative-only eviction. Disable stage admission with
  `LIGHTLLAMA_SHARED_SSD_STAGE_RAM=0`.
- Batched prefill can use an already verified resident expert for a single
  position. If the resident path cannot execute, exact host loading remains
  authoritative. Disable with `LIGHTLLAMA_METAL_RESIDENT_PREFILL_SINGLE=0`.
- Lookahead scoring visits only nonzero observed transitions, in the same order
  as before. Counts and file format stay compatible; the sparse mask is rebuilt
  from persisted counts. Writes serialize and failures no longer consume the
  save interval.
- Native active agent history retains a modestly larger append-only window
  (18,000 characters, instead of 12,000) only without memory pressure. A warm
  same-process resume uses that window. Cold resumes still compact at 3,200.
  Disable the larger window with `LIGHTLLAMA_AGENT_PREFIX_REUSE=0`.

## Measurement and validation

The per-turn report adds `ssd_shared_reads` and
`ssd_duplicate_mib_avoided`. Compare identical prompts and model/quantization,
cold vs warm runs separately. For agents compare TTFT, prefill tokens, reused
prompt tokens, total tool calls and final verification, not only decode tokens/s.
Existing resident prefill counters capture reuse. Measure actual memory pressure
and swap on Apple Silicon. No fixed 5 tok/s guarantee or token-identity claim
until the real model passes the hardware gate. The new tests cover overlapping
disk reads, sparse scoring/decay, failed persistence retry, singleton resident
prefill and avoiding premature context rewrite.

## Next steps

Physical zero-copy residency across Metal/host (with a unified memory
coordinator), adaptive admission based on future reuse and per-mode prediction
feedback, and larger verified speculative batches. No losing experts or
approximating actual logits to achieve a speed target.
