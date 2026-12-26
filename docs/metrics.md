# Validation & metrics harness

`lightllama metrics` (alias `validate`) answers two questions generically,
for any architecture the native engine can run:

1. **Correctness** — does native produce the same tokens (and, when
   captured, the same logits/top-k/logprobs) as a reference, llama.cpp
   when available?
2. **Cost** — TTFT, tok/s, RAM/RSS, SSD and CDN bytes, MiB/token, cache
   hit rate, and repeat determinism.

It never downloads a model and never starts a server. A bench runs exactly
the native generation asked for; `--llama-url` only talks to a
`llama-server` the user already runs.

## Bench

```sh
# Greedy (temperature 0, no penalties, fixed seed) — validation needs argmax.
lightllama metrics bench qwen2.5:0.5b --raw --prompt "hello" \
    --max-new 16 --repeat 2 --logits topk --trace-out native.json

# Same, compared live against llama.cpp serving the same GGUF:
llama-server -m Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --port 9931 &
lightllama metrics bench qwen2.5:0.5b --raw --prompt "hello" \
    --max-new 16 --repeat 2 --llama-url http://127.0.0.1:9931 --json

# Or against a saved reference trace:
lightllama metrics bench <model> --ref ref.json
```

Defaults: `--prompt hello`, `--max-new 16`, `--repeat 2`, `--logits topk`,
`--topk 10`. `--raw` encodes the prompt verbatim (no chat template) — use
it for reference comparisons, since the reference must see the **same
prompt token ids**; the harness sends those exact ids to llama-server.

Per run it reports: load time (once), TTFT (first sampled non-EOS token,
prefill included; absent if the first sample is EOS), total time, decode
tok/s (`(n-1)/(last-first)`) and overall tok/s (`n/total`), inter-token
latency p50/p95, peak RSS (sampled `VmRSS` on Linux, plus `VmHWM`; Go
heap always, labelled as heap), fetch-cache deltas (hits/misses/deduped,
hit rate = (hits+deduped)/demand), CDN bytes, served bytes, SSD stored
delta and on-disk cache-dir delta, and MiB/token for CDN / served / SSD.
Repetitions must be token-identical (and logit-identical when full logits
are captured) or `deterministic=false` with the first divergence index.

`--logits topk|full` captures per-step logits by driving the generic
`archModel` forward directly (`engine_path=arch-forward-logits`; note this
bypasses batched prefill, so TTFT is the sequential-prefill number).
Architectures without a session-level logits path (qwen4exp, deepseek41)
fall back to `engine_path=generate-stream` and the trace carries tokens
only — the report says which happened; nothing is fabricated.

Cold vs warm cache differ by orders of magnitude: record which one a
number is (CDN bytes > 0 means cold slices were pulled). `--repeat` runs
share the session and the SSD cache, so run 1 may be cold and run 2 warm;
that contrast is itself the cache measurement.

## Trace format

Both sides use one JSON format; any external tool can produce a reference:

```json
{
  "model": "qwen2.5:0.5b",
  "source": "native | llama.cpp | fixture | ...",
  "prompt_tokens": [9707],
  "steps": [
    {"token": 11, "logprob": -0.42,
     "topk": [{"id": 11, "logit": 12.3, "logprob": -0.42}],
     "logits": [0.1, -2.0]}
  ]
}
```

`logprob`/`topk`/`logits` are optional per step. llama-server exposes
probabilities (`n_probs`), not raw logits, so llama.cpp traces carry
logprobs (`ln p`) and top-k ids; full-logit metrics need a reference that
dumps logits (e.g. a small llama.cpp program using `llama_get_logits`).

## Compare (offline, CI gate)

```sh
lightllama metrics compare --native native.json --ref ref.json \
    --min-token-agreement 1 --max-logit-mae 0.05 [--json]
```

Reports prompt match, token agreement and first divergence, top-1
agreement, top-k overlap, logprob MAE over common top-k ids, mean
reference logprob of the native-chosen token, and — when both sides carry
full logits — MAE/RMSE/max-abs/cosine and KL(softmax(ref)‖softmax(native))
in nats. Logit/top-k metrics cover only steps up to and including the
first token divergence (`comparable_steps`): after it the two sides
condition on different histories, so per-step logits are not comparable
without teacher forcing. Prompt-id mismatch, or a breached threshold,
exits non-zero.

## Reading the numbers honestly

- Token agreement 1.0 with large logit MAE means argmax survives but the
  distribution is off — check KL/top-k overlap before trusting sampling.
- Small logit MAE with a token divergence usually means a near-tie flipped
  (quantization/kernel order); check the diverging step's top-2 gap.
- `cdn_mib_per_token` is the HormigaAI cost metric: warm it should tend to
  0; `served_mib_per_token` is the working set actually read per token.
- RSS is the whole process (weights streamed, KV, caches), sampled every
  20 ms; very short runs can miss spikes between samples — `VmHWM` is the
  process-lifetime peak and bounds them.
