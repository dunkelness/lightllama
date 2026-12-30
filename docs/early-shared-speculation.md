# Experimental exact self-speculation and prefill improvements

## Why

LayerSkip (https://arxiv.org/abs/2404.16710) shares early layer calculations
between proposals and verification, but its early exits were trained.
Draft & Verify (https://aclanthology.org/2024.acl-long.607/) shows full
target verification can preserve greedy output without an auxiliary model.
Neither result establishes the same speedup for Qwen4's hybrid SSM/QSA
architecture. Intermediate predictions alone are never trusted.

## Implementation

- `LIGHTLLAMA_SPECULATIVE=auto LIGHTLLAMA_SPEC_EARLY_LAYER=auto` enables
  the new two-token shared-compute experiment. A numeric exit selects a
  one-based intermediate layer. It runs only for greedy sampling, only
  when a useful n-gram proposal was not attempted, and only with a
  healthy memory budget and a two-forward normal cost baseline.
- Early layers process the known first token, preserving its residual;
  a second token is proposed by a bounded online sign-sketch learner or
  the intermediate output head. Process the candidate through those
  early layers, then batch the remaining layers for both residuals.
  Verify the candidate with the full first-token logits. If it differs,
  restore the exact first-token SSM/PLE/QSA checkpoint; never emit it.
  If execution fails or no exact checkpoint exists, restore the original
  state and fall back. The target's own greedy sampler remains authoritative.
- The small session-local learner stores at most about 8192 contextual
  sketch votes, trained only on full-target outcomes. It requires two
  agreeing bands with repeated, majority evidence and can abstain.
  It is not a new model or a replacement for the target output head.
  Set `LIGHTLLAMA_SPEC_EARLY_HEAD=0` for the learned-only alternative.
- Separate adaptive cost control counts accepted tokens per trial and
  periodically returns to ordinary decode. The early path is opt-in
  until real Metal token-identity/throughput measurements are available.
  Optional existing multi-position output head is still numerically gated.
- PLE next-chunk prefetch now works with chunk autotuning: retain the
  correctly aligned prefix of a prior future even when the new chunk
  size differs, calculating only the missing tail. No guessed PLE row
  keys. Pressure suppresses new futures; errors fall back to demand.
- Agent pre-reads one explicitly named small text file in the granted
  workspace (default max 2048 bytes); the actual source is available to
  the model immediately instead of requiring a separate read step.
  Large or ambiguous input remains metadata-only. Set
  `LIGHTLLAMA_AGENT_NAMED_READ_BYTES=0` to disable; no write or shell
  is executed by pre-inspection.

## Validation

CPU tests compare the exact accepted and rejected paths with complete
sequential forwards and then compare the following token; also test abstention
on conflicting learned predictions, changed prefill chunk size and small-file
pre-read containment. Run all native and agent regressions. Real M1 Metal
token ID identity remains mandatory before enabling early drafting by default.

    lightllama benchtest qwen4:35b-a3b --backend metal --profiles auto,spec-auto,spec-early,spec-early-learned --repeat 3 --max-new 128
    lightllama benchtest qwen4:35b-a3b --backend metal --prefill-long --profiles auto,ple-pipeline-off,prefill-tune --repeat 2 --max-new 16 --timeout 3600

Perf/JSON include early_spec_trials, early_spec_drafted, early_spec_accepted,
early_spec_reused_layer_positions, learned and head proposal counts. Layer
positions are reused activations, not measured seconds saved. Separate
end-to-end throughput, acceptance, cost, RAM footprint and token hashes.
The goal is 5 tok/s, not a result yet.
