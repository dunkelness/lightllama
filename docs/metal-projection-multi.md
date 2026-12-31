# Multi-position projections, deadline-aware lookahead and speculation reuse

Goal: reduce Metal command completion waits and agent prefill wall time,
without changing model weights, router choices or causal state updates.

- When resident trunk weights are eligible, QSA index/Q/K/V, PLE key/value
  and SSM QKVZ/beta-alpha projections can run across a bounded group of
  positions in one Metal command. This replaces one multi-vector command per
  projection (or one group command per speculative position). Input/output
  sections are aligned and nonoverlapping. The same existing shader kernels
  are used; a new numerical gate checks the layout against CPU reference.
  Concurrent encoder refusal falls back to an ordered encoder; any command
  failure discards the whole optional group and retains the former path.
- Persistent QSA rows no longer keep unrelated projection outputs alive via
  a common slice backing allocation when using the grouped path.
- Far lookahead can still usefully predict layer L+2/+3/+4 when the immediate
  successor has routed. Do not fetch a target that has already routed.
  Shadow scores and learning still use observed routes; cache admission,
  shared CDN gate, and byte/deadline limits remain in force.
- Reuse the bounded mutable speculative journal across consecutive trials
  with the same shape. Clear every validity field before reuse; partial
  verification still restores only exact accepted state. Under pressure
  the reusable journal is dropped. A conservative successor-only draft
  is eligible with at least four examples and 90% agreement, only after
  the existing context-based proposals fail. Full greedy verification
  and measured-cost cooldown remain mandatory; stochastic sampling is
  unchanged. No token is emitted on predictor confidence alone.
- Reuse existing checkpoint allocations/identical prefix state rather than
  allocating another recurrent snapshot for the same exact prompt position.

Controls: LIGHTLLAMA_METAL_PROJECTION_MULTI=0 disables the new grouped
position path; it also honors METAL_TRUNK_PREFILL=0 and METAL_PREFILL_MULTI=0
(with LIGHTLLAMA_ prefix). LIGHTLLAMA_METAL_PREFILL_POSITIONS bounds the
sub-batch (2–16, default 8). LIGHTLLAMA_SPEC_SUCCESSOR=0 disables the new
draft source. Existing environment controls and numerical gates remain.

Counters: projection_multi_groups, projection_multi_positions,
projection_multi_waits_avoided. The last is a structural count relative to
one multi-vector command per projection; it is not milliseconds or a
measured throughput gain. Compare gpu queue waits and actual end-to-end
prefill and decode times. Verify GPU selftest and identical greedy token
hashes on a real M1, comparing the same prompt and cache condition.

    lightllama update --channel main --build metal
    lightllama gpu-selftest metal
    lightllama benchtest qwen4:35b-a3b --backend metal --profiles auto --repeat 3 --max-new 130

For the A/B, repeat with LIGHTLLAMA_METAL_PROJECTION_MULTI=0 and with
LIGHTLLAMA_SPEC_SUCCESSOR=0. Also compare the real file-agent task with
identical prompt, sampling settings and cache conditions. The 5 tok/s target
(200 ms/token) is not yet a demonstrated result.
