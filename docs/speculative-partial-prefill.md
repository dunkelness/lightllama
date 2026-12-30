# Exact partial speculative verification and pipelined prefill

## Speculation

The n-gram draft is a proposal only. Greedy generation first samples the next token
with the full target. The verifier then evaluates every candidate position through
all model layers. Previously a single mismatch discarded every computed position.
The bounded journal captures the SSM convolution/delta state and PLE history at
each eligible position inside the batched recurrent loops. Attention KV and
compressed QSA index state are append-only and rewind by exact prefix length.
After a successful verifier batch, commit only the longest verified prefix with
an available checkpoint; otherwise restore the original state and proceed
normally. No unverified token is emitted, no weights are requantized and no
layer is skipped. Speculative routes are not used to train persistent forecasts;
only the last actually accepted route is recorded, as in ordinary batched prefill.

- LIGHTLLAMA_SPECULATIVE=auto (still opt-in, greedy only).
- LIGHTLLAMA_SPEC_PARTIAL=0 disables prefix reuse for A/B tests.
- LIGHTLLAMA_SPEC_CHECKPOINT_MB bounds extra mutable-state copies (default 64 MiB).
  The previous rollback snapshot is separate. Skip journals under pressure or if
  no prefix fits. A journal that was not fully captured cannot be restored.
- Auto speculation measures actual accepted/committed token count, not the
  draft length. Failed or slower trials trigger cooldown through the cost policy.
- Optional LIGHTLLAMA_METAL_SPEC_HEAD_MULTI=1 retains its existing numerical gate.

## Prefill

PLE row keys depend on exact input token IDs and their predecessor window.
When chunk size is fixed, launch one next-chunk PLE future after the current PLE
layer; it overlaps the remaining current chunk's trunk, instead of joining
before that work starts. A changed chunk boundary drains the obsolete future and
uses the actual range, never an approximate row. Autotune and memory pressure
suppress next-chunk launch. LIGHTLLAMA_PLE_PREFILL_PIPELINE=0 disables it.

## Tests

- Synthetic Qwen4 journal rewind with a different continuation after each partial
  prefix (SSM, PLE and QSA), budget refusal, uncommitted journal rejection.
- Multi-chunk PLE pipeline compared against the former execution and its next token.
- Adaptive cost counts verified prefixes rather than all-or-nothing outcomes.
- Preserve the fresh-agent thinking UX (action-first is default on automatic resume;
  LIGHTLLAMA_AGENT_ACTION_FIRST=1 opts in for fresh file tasks).
- CPU and Metal compilation are necessary, but real token-ID and latency
  equivalence on an Apple Silicon device is still required.

Suggested controlled M1 comparisons (repeat the same cache condition):

    lightllama benchtest qwen4:35b-a3b --backend metal --profiles auto,spec-auto,spec-partial-off,spec-head --repeat 3 --max-new 128
    lightllama benchtest qwen4:35b-a3b --backend metal --prefill-long --profiles auto,ple-pipeline-off,prefill-tune --repeat 2 --max-new 16 --timeout 3600

The target remains 5 tok/s, not an observed result. Compare actual accepted
tokens, trial time, prefill wall time, token hashes and memory footprint.
