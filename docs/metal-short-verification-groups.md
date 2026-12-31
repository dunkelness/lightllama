# Metal decode and short exact verification groups

This pass targets the number of CPU/GPU synchronization points on the
Mac mini M1, not reduced model precision or different sampling.

* A 2–4-position layer can batch actual router expert/position jobs with
  distinct inputs in a single Metal command (up to nine FFNs). The
  gate/up, SiLU and down phases retain their dependencies; every job has
  independent input, activation and output offsets. Decode-verified
  residents are queued immediately; ready demand fetches can join
  without waiting for a slow sibling. Unavailable or failed groups use
  the original exact expert execution, preserving accumulation order.
  Disable only this route with `LIGHTLLAMA_METAL_MOE_SPEC_BATCH=0`.
* QSA, PLE and short SSM projection groups can hold a mixture of
  quantized host weights and already verified GPU proxies, rather than
  falling back to individual commands on a single cold member. Long
  prefill still uses the original path for cold projections. Disable
  with `LIGHTLLAMA_METAL_COLD_PROJECTION_GROUP=0`.
* The early-route prefetcher prioritizes choices recurring in three
  real routes over choices seen in two, while keeping the existing
  precision gate and local-only staging policy. Filter GPU-resident
  experts before applying the eight-candidate cap, so they cannot
  consume slots intended to cover missing experts.

## Validation

The new dispatch test checks two different hidden vectors against the
original CPU route, one command for four jobs, zero host fetches when
resident, and no leaked leases or accepted partial result on failure.
The mixed projection test exercises cold and mixed resident/host grouping
with CPU references and injected command failure. The hardware
`gpu-selftest` now additionally compares mixed-width, mixed-quantization
FFNs with independent input offsets against CPU references.

On the M1, use the same model, prompt, context, sampling flags,
seed and resource settings before and after the update. Run
`lightllama gpu-selftest` first. Compare warm decode tokens/s, TTFT,
command counts, Metal/CPU waits, and speculative accepted/drafted.
New perf counters `spec_moe_groups` and `spec_moe_jobs` expose the
actual grouping. A value of zero means this path was not exercised.
A/B the two feature flags independently. The 5 tokens/s target is a
hardware benchmark target, not a measured result of this patch.
