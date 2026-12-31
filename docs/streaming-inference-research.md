# Streaming inference: preserve the entire model, move only what is needed

The target is not a smaller model or lower precision than the supplied
GGUF. Keep all original tensors discoverable by index and let the exact
router, attention, SSM, output projection and sampler decide what executes.
A speculative cache hit is a performance event, never a routing decision.

## New experiments

- `LIGHTLLAMA_TOKEN_ROUTE_HINT=1`: bounded online (token, prior token) and
  token-only backoff learning. Eight upcoming layers, at most eight
  candidates total. Both entries require repeated real observations.
  Learns from at most sixteen evenly spaced positions per completed
  ordinary prefill chunk, ordinary successful forward passes and accepted
  speculative positions. Early speculation exposes only its final step.
  Unverified drafts do not train. The learned token IDs live in the model
  instance, never on disk.
- `LIGHTLLAMA_TOKEN_ROUTE_CDN=1`: opt-in addition to the prior flag.
  One background coordinator per model, no inference join, skips if
  busy or under memory pressure. Network candidates start at layer 2;
  no speculative network submission if a CDN transfer or demand is
  already active at the check. Maximum 2 MiB of planned new slices per
  coordinator invocation, further constrained by the existing prefetch
  budget. Uses the same exact range keys, demand-priority fetch scheduler
  and duplicate suppression. Priority checks are snapshots, not a
  guarantee that subsequent real demand cannot arrive during a request.
- HC grouped normalization writes directly into its final vector:
  identical reduction/multiplication order; four fewer temporary arrays
  per 4-stream mixer. At 81 mixers per token this avoids ~2.53 MiB of
  temporary allocations, not GPU weight traffic.

Both prediction flags are off by default until measured on target devices.
The normalization change is unconditional and covered by exact synthetic
model tests. The `token_route` report measures predictions vs actual
routes, sampled prefill positions, learned observations, stage candidates,
planned CDN MiB (not transferred bytes), and skipped busy workers.
Do not infer cache effectiveness from predictor precision alone.

## Measure a 20–100 GB model before loading any weights

```sh
python3 scripts/route-budget.py indices/qwen4-35b-a3b.index.json.gz.b64 --layers 40 --top-k 8
LIGHTLLAMA_EXPERT_TRACE=/tmp/routes.jsonl lightllama run qwen4:35b-a3b
python3 scripts/route-budget.py indices/qwen4-35b-a3b.index.json.gz.b64 --layers 40 --top-k 8 --trace /tmp/routes.jsonl --cache-mib 256 512 1024 2048 4096
```

The audit counts per-expert slices, not duplicate aggregate entries,
excludes MTP with explicit layer count, and reports minimum/maximum
active routed bytes by top-k per layer. Global tensors are reported
separately because an embedding lookup and full vocabulary projection
have very different access patterns. The replay is a cold, expert-only
LRU baseline, not a simulation of Metal, SSD, concurrent fetch or actual
RAM use. Runtime trace records sampled prefill routes; use decode-heavy
workloads for meaningful comparison. The script does not read prompt
text or download GGUF data. Existing trace files append on each run.

## Research and next experiments

- [Fate, cross-layer gate prediction](https://arxiv.org/abs/2502.12224):
  investigate feeding an already-computed vector into later routers for
  I/O hints; measure extra projections and compare to route-history
  predictors. Do not copy its precision-changing strategy.
- [ExpertFlow](https://arxiv.org/abs/2510.26730): tune lead distance and
  cache retention by measured cost. Only borrow scheduling ideas:
  changing routing to fit available experts violates our exact mode.
- [SP-MoE](https://arxiv.org/abs/2510.10302): derive expert prefetch
  windows from draft/target correlations and limit verification depth
  by transfer latency. LightLlama must retain original target verification.
- [ProMoE](https://arxiv.org/abs/2410.22134): compare dynamic layer
  predictions and exact demand priority.
- Continue device-resident HC/SSM/router chains, multi-position FFN
  verification and exact agent prefix reuse. Native Metal execution
  must be validated on macOS, not inferred from Linux tests.
- Consider certified vocabulary pruning for greedy output only: bound
  the maximum remaining score for discarded rows, otherwise compute
  the full head. Sampling needs a separate exact distribution proof.
  No vocabulary pruning is enabled by this change.

## Performance limits

For raw referenced weights W bytes/token and sustainable bandwidth B
bytes/s, B/W is only an optimistic memory-streaming bound, assuming
one weight read per step and no extra work. Batching verification may
amortize weight reads. Qwen4 index gives ~1.80 GB raw referenced weight
bytes per ordinary token; 20 t/s would imply ~36 GB/s and 50 t/s
~90 GB/s of effective raw-weight throughput under that assumption.
A 100 GB dense model may require almost all weights per token; a sparse
MoE or row-addressable embedding table can be far cheaper. The 100 GB
model must be audited by actual architecture, not total size or an
assumption that every model has Qwen's sparsity. None of these figures
is a measured target-device speed or guarantee.
