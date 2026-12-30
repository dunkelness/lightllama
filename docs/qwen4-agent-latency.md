# Qwen4 agent latency and streaming optimization

> **Development update (2026-12-30):** The attached new coding log did not enter agent mode because `files:` lacked the slash. The alias is now recognized; test that `Agent on` appears before generation. Long prompts still show expensive predictor join and tiny PLE requests; optimize these separately from tool parsing. See [current status and roadmap](current-status.md) and [source map](source-map.md).

The observed Mac mini M1 log had approximately 0.37–0.58 generated tokens/s
during agent steps and TTFT of 67 seconds to over 20 minutes. Raw decode
speed and TTFT need separate measurements. A 2-second token is 0.5 tok/s.

Changes:
- Qwen-Coder nested XML tool envelopes are recognised as one native
  protocol; reject duplicate parameters, incomplete/mixed batches.
- Malformed assistant calls are not replayed in the next repair prompt.
  No permission or tool schema checks are bypassed.
- Single-position FFN batches now use the resident fused Metal path.
- Bounded simultaneous gate/up/down downloads through a shared 12-slot
  pool by default (explicit LIGHTLLAMA_FETCH_PARALLEL overrides).
- RAM prefetch obtains a worker before publishing an in-flight entry.
  Demand can fetch directly instead of waiting on queued speculation.
- Prediction/index retention overlaps routed demand processing; waits
  before the next layer so learner ordering is preserved.
- Exact prompt rollback checkpoints within the preceding prompt avoid
  full replay when turns diverge at the assistant/tool/template suffix.
  Checkpoint copies mutable SSM/PLE state, not the append-only KV arrays.
  Disable with LIGHTLLAMA_PROMPT_CHECKPOINT=0 or set
  LIGHTLLAMA_PROMPT_CHECKPOINT_MB=0; default copy cap 128 MiB.
- Auto agent reasoning budget 96 rather than 192. Explicit thinking
  configuration remains available; repairs request thinking off.

Measure with the existing M1 verification and sweep scripts.
Target 5–10 tok/s is aspirational, not yet measured. Local SSD model files,
quantization, vectorized Metal kernels, multi-position GPU matrix products
and cross-layer resident graphs may be needed for that target. Exact
speculative decoding is an opt-in alternative; compare its acceptance
and overhead instead of assuming it wins. Verify real model tool actions
with restricted workspace permissions.


### 2026-12-30 follow-up: diagnose time-to-action

Observed on M1 (16 GiB): first step 3,147 prompt tokens, 1,254.7 s
TTFT, 2,494.55 MiB CDN, 20,134 cache misses. Step 2 reused 3,136
tokens but added 2,383 new tokens (1,007.5 s TTFT). Step 3 re-prefilled
5,790 tokens after the reasoning-template change (2,304 s TTFT).
Later steps generated 512/1024/2048 tokens of incomplete tool payloads.
No successful mutation occurred in that trace. The bottleneck was
repeated prefill plus truncated generation, not a slow filesystem tool.

The compact agent changes are above in agent.md. The adaptive index
planner now uses measured cumulative prediction time and demand-only
expert hit/miss windows (64 calls) to select full-scoring sampling
intervals of 8/16/32 layers in warm Metal decode. A cold burst restores
full scoring. Real routing and persistent learner updates stay exact.
This is a feedback controller, not a pretrained prediction model or
an automatically verified best hardware configuration. It may change
I/O performance but not the selected experts. Test on hardware with
benchtest profiles auto,adaptive-off and compare token IDs and wall
time. GPU kernel acceleration and larger prefill batches remain
separate experiments.


### Long-prompt prefill, exact row reuse, and adaptive lead

`lightllama benchtest --prefill-long --max-new 8 --timeout 1800` runs a
fixed synthetic HTML context with the default and experimental prefill-tune
profiles. No files are read or written by the model. Compare prompt token
counts, prefill wall time, TTFT, CDN demand by type, exact generated-token
hash, avoided embedding and PLE row fetches, chunk count, and tuner events.
Additional profiles: `prefill-64,prefill-128,rows-off,lookahead-static`.
A long prompt may take minutes even with a warm SSD. Use --repeat 3 for
stable comparisons; shared-cache ordering can bias results.

During Qwen4 prefill, actual token IDs and actual PLE table row numbers
are deduplicated and memoized within one generation (8 MiB each including
estimated metadata, cleared on pressure; disabled via
LIGHTLLAMA_PREFILL_EXACT_ROWS=0). State updates and router are unchanged.
Direct skip-layer transition counts now persist in a bounded versioned
per-model .lookahead.bin sidecar, atomically, on generation completion
after sufficient observations (LIGHTLLAMA_LOOKAHEAD_PERSIST=0 disables).
Conflicting concurrent processes may replace one another's learned counts;
no weights or raw prompts are saved. Invalid/incompatible sidecars are
ignored. Measured late-join duration relative to layer interval adapts
candidate priority among the 2–4-layer horizons; the same precision gate,
six-candidate limit and demand priority still apply. This is a global
feedback heuristic, not horizon-specific latency attribution. Disable via
LIGHTLLAMA_ADAPTIVE_LOOKAHEAD=0.

Opt-in LIGHTLLAMA_PREFILL_AUTOTUNE=1 tests 64/96/128 position chunks on
long real Metal prefills and reverts on >15% per-position time regression
or resource pressure. Explicit LIGHTLLAMA_PREFILL_CHUNK remains fixed;
CPU, collect/speculative verification and short prompts retain the previous
path. Measurements across chunks can differ due to cache warmth and token
mix; this is a bounded experimental controller, not an unconditional
speed guarantee. Do not promote the tuned Metal profile to default until
the M1 token-identity and repeatability gates pass.
