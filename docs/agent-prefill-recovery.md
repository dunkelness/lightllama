# Agent recovery and the 5 tokens/s target (M1 16 GiB)

## Reproduction from a user trace (2026-12-30)

Qwen4 35B-A3B, 40 trunk layers, Metal, resumed calculator task:
- Step 7: 5,877 prompt tokens, 2,187.324 s prefill (2.69 input tokens/s), zero reused prompt tokens, first token after 2,188.681 s.
- 845,739 GPU commands, 919,542 uploads, 906,875 evictions, 2,648.65 MiB demanded expert CDN bytes; actual decode 1.43 tokens/s.
- Step 8: 6,050 prompt tokens, 2,136.146 s prefill, zero reused tokens, then 2,048 generated tokens without a complete tool call. This is a separate failure from the prefill stall.
- Step 9: first token in 112 s, suggesting some prefix reuse or reduced work; the incomplete log cannot prove the cause.

The target is 200 ms per generated token, versus 435 ms at 2.30 tokens/s measured on the short weekday example. A throughput target alone does not fix a 36-minute first-token delay. Measure prefill, decode, and useful agent completion independently.

## Prior art and guardrails

- [ProMoE](https://arxiv.org/abs/2410.22134): use intermediary routing signals to forecast later experts. Prediction may optimize transfers, never replace real routing.
- [MoE-Infinity](https://arxiv.org/abs/2401.14361): request-level activation traces and cache reuse. Host→GPU locality is useful, but a CDN tier needs its own latency and deadline model.
- [LLM in a Flash](https://machinelearning.apple.com/research/efficient-large-language): reuse recently activated neurons and bundle contiguous reads; local flash, not CDN. Apply the idea only when bytes are mathematically needed or speculation is bounded.
- [Speculative decoding](https://proceedings.mlr.press/v202/leviathan23a.html): draft cheaply and verify against the exact target. Distinguish greedy token identity from exact stochastic sampling; do not claim a heuristic preserves both.
- [LayerSkip](https://arxiv.org/abs/2404.16710): trained early exits can draft and verify later layers. Directly averaging/skipping arbitrary layers is **not** an exact transform; do not enable by default.
- All speedups in those papers use their own hardware, models and baselines. They are inspiration, not LightLlama measured results.

MoE activates a subset of experts but still needs all trunk layers and selected expert matrices. Dense models generally use every layer's dense weights; the same IO/cache coordination applies, but MoE predictor benefits do not. Existing model quantization stays unchanged.

## Measurements

```sh
lightllama benchtest qwen4:35b-a3b --profiles auto --repeat 3 --max-new 130
lightllama benchtest qwen4:35b-a3b --prefill-long --prefill-rows 128 --profiles auto,prefill-128 --max-new 8 --timeout 3600
```

Synthetic HTML never writes to the user workspace. The second benchmark is deliberately expensive; start with 32 rows when diagnosing first. Cost summary prints prompt size, actual prefill rate (if available) and decode milliseconds/token next to the 200 ms target. Compare with same prompts, model, build, cache temperature and unchanged generated token IDs. Do not equate parallel summed times with elapsed wall time. Report CPU tests separately from Metal execution on M1. Agent completion must additionally be validated by real file writes/reads and recovery after interruption in a disposable directory.

## Future work

1. Preserve exact immutable state checkpoints across stable agent prompt prefixes; bounded snapshots of mutable recurrent state, no unsafe restoration after model/tokenizer changes.
2. Avoid storing host/GPU duplicates when another durable source is present; never discard the sole fetched copy simply because a prediction says it is cold.
3. Learn per-expert reuse, IO cost and deadline; cap optional CDN traffic when demand is waiting. Evaluate against real routes and useful prefetch bytes, not raw prediction precision.
4. Batch exact prefill with fewer launches and uploads; profile each chunk separately.
5. Experiment with draft verification or trained early exits in isolated profiles, after exactness tests. Do not trade quality for an unsupported throughput headline.
