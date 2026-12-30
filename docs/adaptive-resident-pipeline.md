# Adaptive resident pipeline

This iteration is directed at observed M1 bottlenecks: redundant host reads in
long prefill, launch coalescing gaps at each MoE layer, and output-head work in
speculative verification. All true router choices and model weights are retained.

- Resident expert prefill: only reuse an immutable GPU expert after the same
  multi-position fused operation succeeded; pin all three matrices for the
  command, and re-enter normal demand on eviction or error. No host read is
  needed on a hit. Disable with LIGHTLLAMA_METAL_RESIDENT_PREFILL_EXPERTS=0.
- Real-route ghost heat: track recent actual expert use per model namespace,
  layer and expert, decay after inactivity and remember hotness after eviction.
  Bounded metadata; promotion never expands the GPU budget. Disable with
  LIGHTLLAMA_METAL_EXPERT_HEAT=0. Only session-local; persisted cross-layer
  route confidence remains in the previous binary predictor store.
- Stage join: reuse an already materialized local stage result, waiting at most
  2 ms before normal demand. Disable with LIGHTLLAMA_STAGE_DEMAND_JOIN=0.
- Coalescing: after 128 commands, cap wait at half the measured mean command
  duration, bounded to 50–500 microseconds by default. Explicit coalesce env
  still wins. Disable with LIGHTLLAMA_METAL_ADAPTIVE_COALESCE=0.
- Speculative head: opt-in LIGHTLLAMA_METAL_SPEC_HEAD_MULTI=1 with
  LIGHTLLAMA_SPECULATIVE=auto. Reuses all resident merged head ranges over 2–8
  positions, checks every logit against the single-vector resident path on
  first use per shape/range/candidate count. A discrepancy disables that
  optional head route. Full model token-ID gate is still required.
- Speculative cost controller now retains measured state across turns.
- Intermediate layer candidate research: LIGHTLLAMA_LAYER_PROBE=20 samples
  the residual after layer 20 every 64 forwarded positions, compares the
  projected argmax with the final model argmax. Diagnostic only; it adds
  work and is not for speed benchmarks. Layers are never skipped.

## Research

Draft & Verify (ACL 2024) proposes training-free self-speculation with skipped
layers during drafts and full verification; LayerSkip (Meta) requires a training
recipe for reliable early exits. Qwen4's hybrid SSM/QSA recurrent state requires
exact rollback or recomputation for every skipped layer before production use.
Directly applying an intermediate head is not sufficient. ProMoE supports the
hypothesis that actual intermediate routing can guide proactive caching.
Next: use probe accuracy and costs to decide whether to build draft-only layer
skipping; do not activate unverified drafts.

## M1 experiments

    lightllama benchtest qwen4:35b-a3b --backend metal --profiles auto,spec-auto,spec-head,coalesce-static --repeat 3 --max-new 128
    lightllama benchtest qwen4:35b-a3b --backend metal --prefill-long --profiles auto,resident-prefill-off --repeat 2 --max-new 16 --timeout 3600

Perf reports include spec_head_multi_groups/positions/rejected,
resident_prefill_experts and host_weight_mib_avoided, heat_promotions,
stage_demand_joined, stage_join_s/timeouts, intermediate_probe_hits and probe
time. These are diagnostic counts, not a measured improvement. Compare exact
token hashes and real M1 latency/footprint before concluding a speed-up.

- Early-token wraparound: while projecting the current token's output, learn successive actual routing overlap in the first four layers and stage at most eight likely local experts for the next token, excluding verified GPU residents. Disable with LIGHTLLAMA_EARLY_ROUTE_STAGE=0. Existing horizon prediction retains responsibility for CDN admissions.

## Exact per-model rows and benchmark telemetry

The immutable embedding and PLE row cache is bounded to 4 MiB each (8 MiB total), evicts LRU rows, and clears on memory pressure. It is shared across calls in one loaded Qwen4 model. Keys are actual token IDs or actual PLE table row IDs, never contextual activations. Disable with LIGHTLLAMA_MODEL_EXACT_ROWS=0. The final prompt position also seeds early-route staging; rejected speculative drafts do not seed that path.

The JSON pipeline report now includes all new experimental counters, including actual speculative rounds, accepted/drafted tokens, verification cost, intermediate probe accuracy, model row hits, resident experts reused, and avoided host weights. Use profiles model-rows-off and early-stage-off to isolate these paths. No speed claim is made without hardware data.
