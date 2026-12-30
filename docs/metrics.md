# Validation & metrics harness

> **Development update (2026-12-30):** Report decode tok/s and TTFT separately from total time and tool completion. Use a fixed prompt, deterministic output check, repeated warm runs, memory pressure, predictor join and network requests. Single chat examples are not publishable medians. See [current status and roadmap](current-status.md) and [source map](source-map.md).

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
heap always, labelled as heap), fetch-cache deltas (hits/misses/deduped/
mem/local, hit rate = (hits+deduped)/demand), CDN bytes and leader
fetches, served bytes, SSD stored delta and on-disk cache-dir delta, and
MiB/token for CDN / served / SSD. Repetitions must be token-identical
(and logit-identical when full logits are captured) or
`deterministic=false` with the first divergence index. The median
carries its min/max range and scope; n<3 warm runs warn.

Phase accounting: fetch-cache counters are snapshotted before resolve,
after session load, after prompt encode, at the first generated token
and at the end, giving per-phase seconds, CDN bytes/fetches, cache
hits/misses/local hits and hit rate for `resolve`, `session_load`
(GGUF header + tokenizer + trunk assembly — inseparable through
`openNativeSession`), `prompt_encode`, `prefill_first_token` (trunk +
routed experts + lm-head + compute — inseparable through the session
generate API) and `decode_rest`. Run 0's `ttft_incl_load_s` is
resolve+load+encode+prefill, and its incl-load CDN total is the phase
sum (generation-only `cdn_bytes` keeps its old meaning). Load-phase
peak RSS is sampled separately (`load_peak_rss_bytes`). The report
records every `LIGHTLLAMA_*` knob present, prompt token ids,
architecture, mapped header size, local-model path (set = not a
CDN-cold run, with a warning), loadavg start/end and GOMAXPROCS.
Honest limits: header Range reads bypass the chunk cache, so their
CDN bytes are not in `cdn_bytes` (`header_bytes_mapped` is reported
instead); `cdn_fetches` (demand misses + prefetch fetches) is a lower
bound on HTTP requests under parallel subrange fetching; prefetches
in flight at a snapshot appear as `prefetch_inflight_bytes_at_end`.

`--logits topk|full` captures per-step logits by driving the generic
`archModel` forward directly (`engine_path=arch-forward-logits`; note this
bypasses batched prefill, so TTFT is the sequential-prefill number).
Architectures without a session-level logits path (qwen4exp, deepseek41)
fall back to `engine_path=generate-stream` and the trace carries tokens
only — the report says which happened; nothing is fabricated.

Cold vs warm cache differ by orders of magnitude: record which one a
number is (CDN bytes > 0 means cold slices were pulled). `--repeat` runs
share the session and the SSD cache, so run 1 may be cold and run 2 warm;
that contrast is itself the cache measurement. For a truly cold number
use `lightllama benchmark` (fresh process, isolated empty home,
sanitized env, `cold_valid` check) — see `docs/benchmark.md`;
`metrics bench` alone inherits the caller's env and cache home as
found, and warns when a local GGUF or `LIGHTLLAMA_LOCAL_MODELS` /
`LIGHTLLAMA_EXPERT_TRACE_PRIOR` may have warmed it.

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
