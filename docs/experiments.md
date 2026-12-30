# LightLlama experiments: falsifiable hypotheses and A/B protocol

> **Development update (2026-12-30):** Add matched A/B tests for SIMD row groups 2/4/8 and extended formats, short chat versus long coding prompts, local range coalescing and predictor cost. Keep raw tokens, reference output and memory-pressure checks; speculative candidates are not counted as generated tokens. See [current status and roadmap](current-status.md) and [source map](source-map.md).

**Idea: Santos** — RAM for context/operations, weights on SSD/CDN, fetch
only the useful ranges. This document is the scientific-method layer
over that idea: every optimisation is a hypothesis that can lose, with
a pre-registered A/B, a metric, a success threshold and a kill switch.
Synthetic arms live in `cmd/lightllama/experiment_test.go`
(`TestExperimentH1..H8`, deterministic, no network); real arms run
through `lightllama benchmark` (docs/benchmark.md). A synthetic pass
proves the *planning function* behaves as claimed on a known trace —
it never proves a TTFT claim on a real model.

Status labels, used strictly:

- **supported (synthetic)** — A/B in `experiment_test.go` passes at the
  pre-registered threshold.
- **supported (measured)** — end-to-end VM run in docs/benchmark.md.
- **refuted** — the A/B or the construction itself kills the claim as
  stated; the honest replacement claim is written next to it.
- **pending** — no arm has run yet; the exact run that would decide it
  is specified.

## Method (applies to every hypothesis)

1. **One variable.** Arms differ only in the mechanism under test:
   same model+quant+revision, same prompt(s), same `LIGHTLLAMA_HOME`
   cache state class, same pinned env except the kill switch.
2. **Cold/warm never mixed.** Cold = isolated empty home (benchmark
   enforces it and sanitises inherited `LIGHTLLAMA_*`); prewarmed =
   trunk/head cached, experts cold, labelled as such; warm = cache as
   found. A result without its cache class is not a result.
3. **Interleave ABAB**, don't run all A then all B: CDN throughput and
   VM neighbours drift (this VM: ~2.3 MB/s aggregate, shared/noisy).
   Report median + range, n ≥ 3 per arm for warm, n ≥ 2 for cold
   giants (each cold giant run is minutes); n=1 is labelled anecdote.
4. **Exactness gate first.** Greedy decode, fixed prompt: output token
   ids/text must be identical across arms (and vs the reference where
   one exists). Any arm that changes tokens is not "faster", it is a
   different computation — it leaves the exact table (see H5).
5. **Metrics, always the same set** (benchmark JSON names):
   TTFT incl. load (`ttft_incl_load_s`) and generation TTFT, total s,
   decode tok/s, CDN bytes incl. load (`cdn_bytes_incl_load`) and
   MB/token, CDN requests (`cdn_fetches_incl_load`, a lower bound when
   a fetch splits into subranges), cache hit rate incl. load, peak RSS
   (`peak_rss_best_bytes`), SSD delta, exact output tokens. Header
   Range bytes bypass the chunk cache: report `header_bytes_mapped`
   alongside, never inside, `cdn_bytes`.
6. **Pre-register the threshold** in this file before running the real
   arm. Moving a threshold after seeing data converts the experiment
   into marketing; if a threshold was wrong, say so and re-run.
7. **Kill switch per mechanism**, env-only, no rebuild, so any
   regression on a real model can be bisected and any A/B is one
   `--env` flag (benchmark pins `LIGHTLLAMA_*` explicitly).

Real-arm template:

```bash
# A (control) and B (treatment), interleaved, same isolated homes class
lightllama benchmark qwen4:35b-a3b --mode cold-warm --repeat 3 --max-new 16 \
  --env LIGHTLLAMA_PREFETCH=0 --json > exp-H4-A.json
lightllama benchmark qwen4:35b-a3b --mode cold-warm --repeat 3 --max-new 16 \
  --json > exp-H4-B.json
```

## Scoreboard (2026-12-26)

| # | Hypothesis (short) | Synthetic | Measured VM | Verdict |
|---|---|---|---|---|
| H1 | Persistent index/usage beats cold restart | recall@4 0.125 → 1.000 | index built/probed; no TTFT A/B yet | supported (synthetic), real pending |
| H2 | Transition/topic/coactivation signals beat history-only; top-N recall monotone | 0.125 → 1.000; topic 0.500 → 1.000 | no router-trace precision published yet | supported (synthetic), real pending |
| H3 | Coalescing wins slow/high-RTT, loses fast/far | 8→1 req, model 3.31→1.41 s; refused when gap/RTT crossover | not isolated in a run | supported (synthetic), real pending |
| H4 | EV admission wastes ≪ admit-all, keeps most hits | waste −83%, hits 85/113 (75%) | cold guess suppression in code; no prefetch-precision run | supported (synthetic), real pending |
| H5 | Progressive precision buys exact TTFT on GGUF | every exact option = full active bytes | — | **refuted** as stated (see below) |
| H6 | Coactivation packs cut read spans, byte-exact | spans 640→160, control 600; +69% alignment overhead at 4 KiB | LLXP not wired into decode | supported (synthetic, format only) |
| H7 | Overlap/deep-prefetch schedule beats serial | fast link 17.3→9.0 s; slow link gain 0.9 s of 724 s | prewarm+cache move cost offline (measured) | regime-dependent; slow-link claim **refuted** |
| H8 | Kill switches restore control behaviour | spellings pinned | — | supported (synthetic) |

Measured end-to-end facts these hypotheses must stay consistent with
(docs/benchmark.md, VM 4 vCPU ~1.5 quota, 7.8 GiB, CDN ~2.3 MB/s):
Qwen4-35B-A3B cold raw `hello`: 4 tokens, 497.7 s, 925 MB fetched of
21.27 GB, RSS ~295 MB. Muse Glimmer 30B prewarmed (730/730,
~9.45 GiB): first token 488.7 s, RSS ~996 MiB. DeepSeek V4.1 Flash
prewarmed: first token 666.7 s, RSS ~1.78 GiB, 232.98 GB never
downloaded. Warm qwen2.5:0.5b: TTFT incl. load median 3.337 s (n=2),
cache hit 100%, CDN 0. These prove generation-without-download and
bounded RSS; none of them isolates H1–H7, so none is cited as
support for them.

## H1 — Persistent index

**Hypothesis.** A persistent per-model index (tensor/expert ranges,
heat, use counts, coactivation, topic) plus persisted usage stats make
run N+1 start where run N ended: next-layer recall@topK ≥ 0.9 on
repeated workload and cold-start header cost paid once, vs a fresh
process re-mapping headers and guessing.

**A/B.** A: empty `LIGHTLLAMA_HOME`, no index/stats. B: same home
after one training run (index + usage sidecar saved), process
restarted. Synthetic arm: train on 8 deterministic contexts
(marginals uniform by construction), save/load the sidecar, score
recall@4 — cold 0.125, persistent 1.000; index learned layer ranks
recorded experts top-4 with exact byte costs (3 parts × 1000 B).
**Success (real):** B cold-class TTFT and `cdn_bytes_incl_load` below
A by ≥ the header bytes + predicted-expert waste A spends, exact
tokens identical, index file size and load time reported (an index
that costs more RAM/time than it saves refutes itself).
**Failure:** recall gain < 0.5 synthetic, or real B not faster/cheaper
outside run-to-run range.
**Kill switch:** none exists yet for the index — **gap**. Proposed
`LIGHTLLAMA_INDEX=0` (ignore index+sidecar, plan from headers).
Until it exists, the real A/B is two homes, which benchmark already
supports; do not claim an env switch that is not in the code.

## H2 — Predictor signals and top-N width

**Hypothesis.** Cross-layer transition, same-layer coactivation and
topic each carry signal beyond marginal history; widening top-N
monotonically raises recall and monotonically costs bytes, so the
budget (H4), not the ranking, should cap N.

**A/B (ablation, one trace, marginals uniform so history is chance):**
history-only recall@4 = 0.125; full predictor = 1.000. Topic arm:
same prev expert, topic decides the set — topic-blind 0.500,
topic-aware 1.000. Coactivation: top companions of a fired expert are
exactly its cluster. Top-N sweep recall@2/4/6/8/12 = 0.5/1/1/1/1
(non-decreasing; precision falls as N grows past topK by arithmetic).
**Success (real):** on a recorded router trace
(`LIGHTLLAMA_EXPERT_TRACE`, replayed held-out: train on first half,
score second), full predictor precision@topK+2 and Brier score beat
history-only and the constant-p baseline
(`predictorStats.Precision/Brier/CalibrationRatio`), per rank.
**Failure:** any signal whose ablation does not hurt held-out
precision is dead weight — remove its weight, don't keep it for the
story. Topic labels come from the caller; a topic signal that only
works with oracle labels is refuted for production until a classifier
exists.
**Kill switches:** weights are code-level today (`indexPredictWeights`,
zero field disables a component); env gap: proposed
`LIGHTLLAMA_PREDICT_WEIGHTS=history,transition,coactive,topic`.
`LIGHTLLAMA_PREFETCH_EXTRA` (default 2) caps speculative width and
`LIGHTLLAMA_PREFETCH_MIN_PROB` (default 0.05) floors it — both real.

## H3 — Range coalescing

**Hypothesis.** Merging nearby wanted ranges into one Range request
wins iff gapBytes/bandwidth < RTT (and gap not absurd vs wanted
bytes); the planner must refuse merges on the other side of the
crossover.

**A/B.** Same 8 × 256 KiB slices, 64 KiB gaps. Slow link
(2.3 MB/s, 300 ms RTT): 8→1 requests, gap 458,752 B, model time
requests·RTT + bytes/BW 3.312 → 1.411 s. Fast link (1 GB/s, 1 ms)
with 5 MiB gaps: merge refused, 8→8, gap 0. Index planner and cold
coalescer agree on the same layout; gap threshold 0 = overlap-only.
**Success (real):** requests down, CDN bytes up by exactly the gap
accounting, TTFT down outside noise, exact tokens unchanged; gap
bytes that later route are credited (they were prefetch, not waste).
**Failure:** TTFT unchanged/worse while CDN bytes rise — coalescing
is then just downloading the gaps.
**Kill switch:** planner-level (`GapThreshold`, `maxGapRatio`) today;
env gap: proposed `LIGHTLLAMA_COALESCE_GAP_KB=0` for overlap-only.

## H4 — Prefetch admission by expected value

**Hypothesis.** Admitting speculative experts by EV (p·stall saved vs
(1−p)·wasted bandwidth, congestion-priced, deadline-decayed) wastes
≥ 40% fewer CDN bytes than admit-all top-N while keeping ≥ 70% of
realised hits; no-evidence (cold) guesses spend zero bytes without an
explicit measured budget.

**A/B.** 25 layer-batches × 8 candidates, known probabilities
0.03…0.95, outcomes drawn once (fixed seed), 1 MiB slices, slow
congested link (2.3 MB/s, slack 2 s, congestion 0.8). Admit-all:
113 hits, 91,226,112 B wasted. EV: 100/200 admitted, 85 hits (75%),
15,728,640 B wasted (−83%), expected hits 82.5 vs 85 realised
(calibration sane). Congestion ↑ ⇒ admitted bytes never ↑. Cold
candidate refused without budget and by the evidence gate on an
unmeasured link. Note the unit matters: pooling all 200 candidates
under one 2 s deadline admits only ~5 — that first version of this
experiment "failed" because the deadline, not EV, decided; per-layer
batches are the honest unit.
**Success (real):** `LIGHTLLAMA_PREFETCH=1` vs `=0` interleaved:
prefetch precision (used/(used+wasted) bytes) ≥ 0.5, TTFT/decode not
worse, CDN MB/token not higher; `distMeasuredCachePolicy` already
disables prefetch below precision 0.35 with ≥ 30 outcomes — that
guard firing on a real model is data, not embarrassment.
**Failure:** precision < 0.35 sustained, or TTFT worse with prefetch
on: prediction is then queueing speculation ahead of demand.
**Kill switches (real):** `LIGHTLLAMA_PREFETCH=0`,
`LIGHTLLAMA_PREFETCH_COLD=1` (opt-in cold speculation, default off),
`LIGHTLLAMA_PREFETCH_MIN_PROB`, `LIGHTLLAMA_PREFETCH_BUDGET_MB`,
`LIGHTLLAMA_PREFETCH_INFLIGHT_MB`, `LIGHTLLAMA_PREFETCH_CONCURRENT`,
`LIGHTLLAMA_LAYER_PREFETCH=0`.

## H5 — Progressive precision

**Hypothesis as stated:** fetch a lower-precision copy first, get the
exact first token sooner. **Refuted by construction on GGUF:** the
format has no bit-plane/residual layout, so no prefix of the bytes
decodes to a lower-precision weight. `evaluateColdQuantOptions`
pins the guardrail: every exact option costs the full active bytes
(1.68 GB/token Qwen4-class); the only cheaper option
(alternate-quant file, −50% bytes in the synthetic arm) is labelled
non-exact and can never sort first under `exactRequired`.
**Replacement claim (testable):** an explicitly-chosen alternate
quant is a different model choice with its own quality/TTFT row —
never a silent speed trick. Draft-then-verify is exact only after
target verification, so it cannot improve first-exact-token TTFT;
its hypothesis belongs to decode tok/s, measured separately.
**Kill switch:** none needed — non-exact paths are opt-in by
construction; any future progressive format needs its own exactness
gate before it enters this table.

## H6 — Coactivation packs (LLXP)

**Hypothesis.** Repacking expert slices in coactivation order turns
one token's expert set into few sequential spans (SSD reads / CDN
Ranges), byte-exact.

**A/B.** 32 experts, clusters stride-interleaved in id order, 160
trace events. Id order: 640 spans, adjacency cost 12,800.
Coactivation order: 160 spans (−75%), cost 1,600, every part
round-trips byte-exact through `packExpertBundle`/`openExpertBundle`.
Permutation control (same marginals, shuffled companions): 600 spans
on the clustered trace — the win is the signal, not the packing.
**Cost that must not be hidden:** 4 KiB alignment made the bundle
135,364 B for 80,000 B payload (+69%) at 2,500 B/expert; alignment
must scale with slice size or the pack eats its own win on SSD.
**Success (real):** decode path reading bundles (not wired today —
format/plan only) cuts expert-fetch requests and warm decode s/token
vs chunk cache, RSS not higher, exact tokens identical.
**Failure:** span win survives but wall time doesn't (SSD random read
was never the bottleneck), or alignment overhead exceeds the cache
budget saving.
**Kill switch:** none — LLXP is not in the decode path; proposed
`LIGHTLLAMA_PACK=0` when it is wired, default off until H6-real passes.

## H7 — Cold schedule: overlap, deep prefetch, warm cache

**Hypothesis.** Overlapping head/trunk fetch with compute and
deep-prefetching deterministic bytes beats the serial schedule.
**Regime split (estimator A/B, labelled extrapolation):** identical
geometry (40 layers, ~1.66 GB fetched): slow VM link (2.3 MB/s)
current 724.2 s vs planner 723.2 s — a 0.9 s gain, because
bytes/bandwidth is the floor and overlap cannot beat physics; the
slow-link version of this hypothesis is **refuted**. Fast link
(200 MB/s, same RTT): 17.26 → 9.03 s (−48%) — serial barriers were
the cost there. Warm cache (all fractions cached): 0.10 s estimator
vs 723.2 s cold — consistent with the measured fact that prewarm +
persistent cache move the cost offline, they do not remove it
(Glimmer/DeepSeek first tokens 488.7/666.7 s *after* prewarm).
Expert-prediction waste is reported by the estimator, never hidden
(hit prob 0.5 ⇒ waste > 0 asserted).
**Success (real):** schedule change wins on the link regime it claims,
with CDN bytes unchanged (same bytes, better order) — a "win" that
fetches more bytes is H4, not H7.
**Kill switches (real):** `LIGHTLLAMA_LAYER_PREFETCH=0`,
`LIGHTLLAMA_PREFETCH=0`, `LIGHTLLAMA_RANGE_PARALLEL`,
`LIGHTLLAMA_RANGE_CONCURRENT`, `LIGHTLLAMA_FETCH_PARALLEL`.

## H8 — Kill switches

Pinned spellings (`speedEnvEnabled`): `0/off/false/no` (any case,
trimmed) disable; unset/`1/true/yes` enable — for
`LIGHTLLAMA_PREFETCH`, `LIGHTLLAMA_LOCAL_FIRST`,
`LIGHTLLAMA_LAYER_PREFETCH`, `LIGHTLLAMA_PREFILL_BATCH`,
`LIGHTLLAMA_SIMD`. Inverse default: `LIGHTLLAMA_PREFETCH_COLD` is
opt-in (`1/true` only). `LIGHTLLAMA_PREFETCH_MIN_PROB` default 0.05,
invalid values fall back to default. Gaps (proposed, not implemented):
`LIGHTLLAMA_INDEX=0`, `LIGHTLLAMA_COALESCE_GAP_KB`,
`LIGHTLLAMA_PREDICT_WEIGHTS`, `LIGHTLLAMA_PACK=0`. Each gap is a
small, named piece of work; until it lands, its A/B uses homes/code
weights and says so.

## What would change our minds (pending real arms, in order)

1. **H4-real** (cheapest, highest value): interleaved
   `LIGHTLLAMA_PREFETCH=0/1` on Qwen4 prewarmed, 16 tokens, report
   precision + TTFT + CDN MB/token. Refutation disables prefetch by
   default on slow links.
2. **H2-real**: record one real router trace, held-out replay,
   precision@topK+2 + Brier per ablation. Kills or keeps topic.
3. **H1-real**: two-home A/B, index on second run; report index size,
   load ms, header bytes saved.
4. **H3-real**: coalescing on/off once the env gap lands; requests +
   gap bytes + TTFT.
5. **H6-real**: only after LLXP is wired into decode behind
   `LIGHTLLAMA_PACK`; warm decode s/token is the metric, spans are
   the mechanism check.
6. **H7-real**: schedule A/B on a fast link (M1/local) where the
   estimator says the win lives; do not re-litigate it on the slow
   CDN, where H7-slow is already refuted.

No hypothesis graduates from synthetic to claimed on the basis of
this document. It graduates when its real arm runs, interleaved,
exact tokens identical, and the numbers land in docs/benchmark.md
with their cache class.
