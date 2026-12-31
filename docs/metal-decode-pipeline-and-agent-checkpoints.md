# Decode: fewer encoders, predictor work, agent suffix replay

These changes keep the same target model, weight quantization, router and
sampler. All speculative output still requires the existing exact greedy
verification. Host tests do not establish native Metal performance.

## Mixed MoE

The shared/routed heterogeneous and independent-position FFN commands
already use contiguous intermediate buffer slices. Run their SiLU
multiplication as one flat elementwise dispatch rather than one dispatch
per expert. A concurrent encoder with two explicit buffer barriers
orders gate/up -> activation -> down. If this encoder fails, retry the
existing three-encoder concurrent command, then ordered mode (unless
parallel mode is explicitly forced). Failures of the independent-input
layout do not poison the normal decode layout. Existing GPU self-tests
cover the mixed quantization/width and independent input offsets.

For nine FFNs the activation count drops from nine dispatches to one;
the concurrent encoder count drops from three to one. These are counts,
not measured GPU execution times. A/B flags:
- LIGHTLLAMA_METAL_MIXED_SINGLE_ENCODER=0
- LIGHTLLAMA_METAL_MOE_ACTIVATION_BATCH=0

## Trunk prefetch

Check all known GPU identities in a single opportunistic cache-lock
acquisition; if busy, defer advisory warming of those projections to
normal demand. Unregistered/non-GPU tensors can still warm. The RAM
cache promotes an already present layer in one lock pass, scheduling
workers only for genuinely missing names. Demand reads remain unchanged.
Metrics: trunk_prefetch_hot_skipped and trunk_prefetch_busy_skipped.
A/B: LIGHTLLAMA_TRUNK_PREFETCH_NONBLOCK=0 and
LIGHTLLAMA_TRUNK_PREFETCH_HOT_SKIP=0.

## Predictor and exact speculative draft lookup

Build the whole learned cross-layer candidate set before applying
negative evidence: experts introduced by later router rows must not
escape earlier rows' absence penalties. No guessed route is used in
actual computation.

Find the same longest, most-recent ngram draft in a single backward
scan. Randomized parity test against the previous algorithm covers
2,000 histories, including histories beyond the 4,096-token search
window. Linux synthetic benchmark: roughly 16.3 us -> 3.3 us per
lookup; not a measurement of model tokens/s.

## Agent prefix checkpoints

Retain one additional rolling checkpoint after every 64 committed
decode tokens, only inside the existing prompt-checkpoint budget
and with no memory pressure. KV is not duplicated. When a subsequent
prompt diverges near the end of generated output, rewind to the
longest matching available checkpoint and feed only its suffix.
Neither prompt nor pre-template checkpoints are displaced to create it.
The test compares revised-prompt output with a fresh model, and checks
the actual number of reused tokens. Metric: decode_checkpoint_hits.
A/B: LIGHTLLAMA_PROMPT_DECODE_CHECKPOINT=0;
LIGHTLLAMA_PROMPT_DECODE_CHECKPOINT_TOKENS controls the interval (8–512).

Run gpu-selftest and benchmark on the real M1 with identical prompt,
flags, sampling and model. Compare warm decode rate, TTFT, CPU/GPU
wait metrics, speculative acceptance and prefill reused tokens.
No 5 tokens/s claim without hardware measurement.
