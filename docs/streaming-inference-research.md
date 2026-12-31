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

## Persistent learning and queue calibration

The token-first hint cache now has 1024 direct-mapped context slots plus
1024 token-only backoff slots. When token hinting is enabled, it saves a
bounded (4 MiB maximum) local versioned sidecar at generation completion.
It loads on the next model instance, checks vocabulary/layer/expert/top-k
geometry, validates each record, and uses the model/revision identity
plus indexed shard fingerprint metadata where available. It contains token
IDs and predecessor IDs and observed expert IDs (not full prompt text,
weights, or hidden states); these token pairs may still reveal fragments
of input text. The file is local, permission 0600, and opt-out is
`LIGHTLLAMA_TOKEN_ROUTE_PERSIST=0`. Last writer wins if separate processes
use the same model concurrently. No sidecar is required for inference.
This is a statistical table, not a second trained neural network.
Other existing persistent learners use their own model-specific files.

To limit Metal lock contention, the multi-position expert pipeline now
uses at most two compute submitters, with independent IO workers.
`LIGHTLLAMA_METAL_PREFILL_COMPUTE_SLOTS=0` restores the previous behavior;
`=1` tests a single submitter. Auto speculative decoding takes two ordinary
forward measurements per generation and refreshes the baseline after 24
emitted tokens without an ordinary forward. This fixes the starvation of
cost observations when every learned draft is accepted. Set
`LIGHTLLAMA_SPEC_CALIBRATE=0` for the older behavior. Neither mechanism
changes routing, target verification or weights.

Benchtest deliberately strips inherited LIGHTLLAMA variables. Use explicit
profiles to test the learner:
`lightllama benchtest qwen4:35b-a3b --backend metal --profiles route-memory,route-persist,route-cdn --repeat 3 --max-new 130`.
For queue/calibration A/B use `--profiles auto,queue-wide,queue-one,spec-calibrate-off`.
The queue and token-route counters now appear in JSON pipeline output.
Because cache and learning state persist and evolve, these runs are
as-found comparisons, not controlled pristine-cache measurements.

Observed M1 run (user log): 1.61 tokens/s, 8.481 s TTFT, 49/63 token
hint hits, zero demand expert CDN misses, 14 demand PLE requests,
40.703 s summed GPU command queue waits, 32.062 s GPU device time.
The 50.613 s speculative trial sum is not wasted time: it includes
successful target computation. Earlier benchtest medians 1.498, 1.473,
1.565 tokens/s (decode-172, decode-3ts, decode-memory). All nine outputs
matched token hash; this one prompt does not prove general equivalence.
The objective is to get all required weights into a device-usable buffer
just before computation, not maximize speculative bytes or worker counts.

## Deadline-based GPU residency coordinator (experimental)

Enable `LIGHTLLAMA_METAL_RESIDENCY_PLAN=1`. The Qwen4 expert staging
workers share one per-dispatcher GPU queue, including token-route hints
from persisted observations and proposed speculative batches. Only
immutable, locally available quantized expert matrices are eligible.
A layer-time EWMA supplies deadlines up to eight layers ahead; queue
admission deduplicates identity and bounds pending work to 16 experts
and 8 MiB. The worker selects the earliest deadline and skips busy
dispatcher/backend locks, stale jobs and memory pressure. It never
downloads weights itself or evicts actual-demand entries to make room.
The speculative tier is at most 8 MiB (or 1/64 of device budget), reduced
when observed use is low. Actual demand reuses and promotes eligible
buffers through normal acquisition; unverified uploads never become
verified expert shortcuts. Demand eviction removes speculative entries
first. An upload already underway can briefly contend for the device
lock; this is not fully asynchronous hardware DMA.

This is the first GPU-residency phase for locally staged experts, not yet
a unified deadline policy for all trunk/head/CDN work. Token-route
learning remains model-specific, persistent and based on real accepted
tokens. No new logits, router substitutions or weight changes are made.
Compare `route-persist,residency-plan` with repeated prompts and novel
prompts. The new `residency_*` counters report enqueue, uploaded and
actually acquired matrices, unused evictions, bytes, busy/expired/budget
skips and draft hints. Some admitted buffers remain alive at the end of
a run, so uploaded minus used is not necessarily wasted.

Latest supplied M1 log: 1.77 average tokens/s, 3.01 recent tokens/s,
9.622 s TTFT, 85.134 s total, 28,426 commands, 10.497 s summed command
queue waits, 30.750 s device time. 56 demand misses fetched 14.68 MiB
of expert weights; total CDN traffic was 28.47 MiB. The end-of-run
idle snapshot cannot establish GPU saturation during inference.


### Residency experiment: measured regression and contention guard

The December 31 matched short prompt dropped from 1.77 to 1.56 decode
tok/s (130 tokens; total 85.134 to 95.644 s). Device work stayed almost
constant (30.750 to 30.928 s); summed GPU calls rose from 77.078 to 88.896 s,
and queue waits from 10.497 to 12.186 s. Speculative target trials accounted
for 77.977 s versus 67.305 s previously, with the same 90 context extras
and no sampled replays. Times overlap, so they cannot be added or used to
assign the entire regression to one cause. The new residency work had a
poor admission yield: 1,865 queued jobs, 76 matrices uploaded, 58 acquired,
18 evicted unused, 468 busy skips. Next conversational turn was 1.21 tok/s
with very different context and output length; 943 queued jobs and only
3 matrices uploaded, 4 sampled replays, 0.78 MiB total CDN.

The experiment now uses atomic probe admission (50 ms minimum spacing);
after four or twelve consecutive unproductive jobs the interval increases
to 250 ms or 1 s. Successful upload restores normal probe frequency.
This bounds background worker creation without changing actual router
decisions. A draft-related union of route hints costs extra CPU and now
requires `LIGHTLLAMA_METAL_RESIDENCY_DRAFTS=1`; accepted-token learning
continues normally. New metrics: `throttled`, `already_ready`. Compare
`--profiles route-persist,residency-plan,residency-drafts` with repeated
fresh sessions and independent novel prompts; not yet measured on M1.

When local staging utility falls below 20% after at least 32 resolved
observations, speculative host-cache reclaim also stops scanning confirmed
entries except on sparse recovery probes (every 128 gate calls). Actual
demand and ordinary free-space staging are unchanged.


### Decode budget: isolate the remaining critical path

Third matched prompt: 1.47 tok/s, 9.504 s TTFT, 100.188 s total.
30.956 s GPU device time (whole request), 28,229 commands, 94.187 s
summed GPU calls, 11.710 s summed command-queue waits. 31 speculative
trials still accepted 90 context extras and one learned extra without
replays. Trial elapsed sum increased to 81.466 s. Residency admitted
24 jobs, throttled 1,758, had 16 busy and eight already-ready cases:
zero uploads. Therefore speculative residency upload work cannot explain
this particular regression. I/O wall fell to 4.974 s. 173/183 token-route
hints hit. These are as-found conditions, not controlled causality.

From the rounded reported rate, 130 tokens require about 88.44 s decode;
2 tok/s needs 65 s (23.44 s removed), 3 needs 43.33 s, 5 needs 26 s.
Device time includes prefill and sum counters overlap: no direct
subtraction of summed waits or calls from wall time.

The short verification MoE path now snapshots all resident candidates in
one lock and acquires all actual resident assignments and cold matrices
in bulk, preserving output slot order and reference counts. An opt-in
`LIGHTLLAMA_METAL_SPEC_GROUP_JOBS=16` allows 10–16 independent expert/position
jobs per command (normal single-input groups retain nine). Wide failure
disables only wide submission; numeric mismatches retain the established
verification failure policy. The fake/reference backend test checks
four positions x four experts: two commands at nine vs one at sixteen,
no host reads and bitwise-identical results. This is not a GPU benchmark.
A real Metal selftest for 16 jobs is gated by the same flag.

The latest 25,594 speculative jobs in 2,905 groups average 8.81 jobs/group.
The optimistic aggregate packing bound for 16 jobs is 1,600 groups,
at most 1,305 removed (4.62% of total commands), ignoring layer boundaries
and readiness. Even if each removed command saved 2 ms of non-overlapping
wall time, the sensitivity model only reaches about 1.515 tok/s.
This shows grouping alone is not enough; exclusive host/driver and
device time must be measured to locate additional savings.
Run `python3 scripts/decode-budget.py --log perf.txt` or without args
for the recorded example.

New metrics: exclusive native queue lock hold time by command/maintenance
(not summed overlapping waits); speculative prepare/snapshot, forward,
sampling, rollback, post and committed counts; normal forward time/count.
Use one-variable diagnostics:
`lightllama benchtest qwen4:35b-a3b --backend metal --profiles diagnose-base,diagnose-wide,diagnose-no-res --repeat 2 --max-new 130`.
Additional profiles isolate speculation off, context off, context maximum
two positions, route hints off and extended shared budget. Repeat and
compare matching target token hashes. No throughput improvement is
claimed until measured on M1.
