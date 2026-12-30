# Agent recovery and throughput

## Reproduction (M1 16 GiB, Qwen4 35B-A3B)

The supplied trace shows a short 29-token prompt taking 8.33 s prefill and 1.89 decode tok/s. The resumed agent step processed 3,127 prompt tokens in about 1,685 s, then produced 2,048 tokens before truncating a Hermes write. The retry processed 288 new prompt tokens (3,072 reused), generated 4,096 tokens, and was paused without a successful write. Total time for those two attempts: about 119.6 minutes. Metal fallback was zero. Long prefill churned hundreds of thousands of expert uploads/evictions. The following decode still showed 11,268 small PLE demand misses (about 12 MiB) and about 117 s route-plan join time. Sums of overlapping GPU/IO/planner durations must not be added as wall time.

## Recovery protocol

- Large writes: start a private draft, append small complete chunks at the receipt's exact byte offset, commit with an empty content field only when complete (or discard).
- A strictly recognized truncated Hermes write may recover complete source lines into the draft; no partial tool call executes. Other truncations request a smaller edit with a bounded output limit.
- Drafts live in the existing private task JSON; source stays untouched until a permission-authorized commit. The original hash is checked to prevent replacing a file modified while paused. An existing complete draft must not be reported finished.
- Resume compacts abandoned output, keeps the task, recent actual tool results and draft offset/tail. Action-first auto mode avoids repeating long thinking; explicit thinking settings remain supported.
- Failed shell checks must not be reported as success. Requested functional verification requires a post-change successful shell check, or an honest blocked report. This does not prove that an arbitrary check is comprehensive.
- Ctrl-C pauses the task without executing the interrupted reply.

## Planner

Adaptive warm scoring was already enabled by default (set LIGHTLLAMA_ADAPTIVE_PREDICTION=0 to compare). This patch extends the existing sampling from 16/32 layers to 32/64 when measured cost reaches 4/6 ms and recent demand hit rate remains at least 99%/99.7%; fewer full predictor evaluations are made; actual routed expert choices still train the learner, and a cold miss burst exits the fast mode. This changes neither tensor values nor model routing. Compare against the opt-out under equal prompts and cache state.

## Validation

Tests cover truncation rejection/recovery, byte offsets, containment, external changes, explicit commit, and agent end-to-end draft continuation. Run `go test ./cmd/lightllama -run 'TestAgent|TestRecoverTruncated' -count=1`; native correctness and harness smoke CI are also required. Hardware throughput and deterministic token-identity must be measured on Metal hardware, not inferred from CPU tests.

## Next experiments toward 5 tok/s

1. Measure decode and prefill separately, including network demand latency and PLE request count; verify cache-key equivalence before page coalescing.
2. Share resident immutable weight buffers, and prioritize actual impending demand over stale predictions; score usefulness by wait time saved, not number of guesses.
3. Reuse an exact token-prefix checkpoint, including recurrent state; test prefix divergence/rollback rather than approximate hidden-state reuse.
4. Batch exact draft-token verification and output projection, with rollback of rejected KV/SSM state; never accept an early-layer prediction without the full verifier.
5. Compare long coding prompts and short chat, with completed verified file tasks as the main agent metric. 5 tok/s is an objective, not yet a measured result.
