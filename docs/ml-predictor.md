# LightLlama ML expert predictor: online learning per layer/token/topic/conversation

> **Development update (2026-12-30):** The current warm short run recorded 23.225 s plan sum and 0.977 s join, but the long coding turn reported 305.737 s plan sum and 110.156 s join. Optimize cost-aware asynchronous planning with exact demand fallback; precision/recall alone do not measure throughput. Preserve authoritative expert selection. See [current status and roadmap](current-status.md) and [source map](source-map.md).

**Status: wired as an opt-in replacement learner.**
`LIGHTLLAMA_ML_PREDICTOR=1` makes this predictor the ML learner of
the single prediction route in `index_wiring.go` (see "Integration
decision" below); unset, the route uses index_wiring's built-in
index ML and this component is not constructed. Nothing here claims
a measured speedup on a real model: accuracy so far is measured on
synthetic routing with known ground truth (see Tests).

## Why a learned model on top of the heuristic predictor

`hybrid.go`/`predictor.go` already predict experts from hand-built
statistics (last set, EMA, marginals, cross-layer lift) with
calibrated probabilities and expected-value prefetch admission. What
they cannot do is *learn interactions*: that topic "code" routes
differently from topic "legal", that this conversation has settled
into its own expert profile, that a given token id implies a given
expert set at layer 17. The ML predictor is a logistic regression
trained online — one AdaGrad step per observed routing, positives =
chosen experts, negatives = the rest of the layer — so it tracks the
current model + workload + conversation instead of a fixed formula.
It blends with the heuristic predictor rather than replacing it
(`predictBlended`): the heuristic keeps exact last-set knowledge, the
ML model adds context.

## Features

For `P(expert e fires at layer L)`, all weights learned per expert
and hashed into a bounded table (`1<<HashBits`, default 2^18 ≈ 4 MiB
of weights + accumulators), so memory is capped no matter how many
topics/conversations/tokens are seen:

| feature | key | value |
|---|---|---|
| expert bias | (layer, expert) | 1 |
| transition | (expert routed at L-1, layer, expert) | router weight, avg vote = 1 |
| persistence | (expert routed at L last token, layer, expert) | router weight, avg vote = 1 |
| oscillation | (expert routed at L two tokens ago, layer, expert) | 0.5 × vote |
| topic | (normalised topic label, layer, expert) | 1 |
| conversation | (conversation id, layer, expert) | 0.7 |
| token | (token id, layer, expert) | 0.7 |
| position | (log2 token-position bucket, layer, expert) | 0.3 |
| prompt/decode | (prompt flag, layer, expert) | 0.5 |
| global + layer bias | shared | 1 (mean gradient) |

Topic/conversation/token are caller-supplied context (`mlContext`);
this component does not classify text. Absent context simply drops
that feature. Raw logits are calibrated with `predictor.go`'s
`calibrateProbs`, so probabilities over a layer sum to the expected
topK. A layer with zero observations is **cold**: uniform
`topK/numExperts`, flagged `Cold`, and download admission refuses to
spend CDN bytes on it unless speculation is explicitly budgeted —
the same rule as the heuristic predictor.

Training is exact (all non-chosen experts as negatives; 256 experts
is cheap) or sampled (`NegativeSamples > 0`: sampled + hard
negatives — prev-layer/prev-token experts that did not fire — for
very wide layers; raw probabilities then bias upward and only the
calibrated ranking should be trusted). Weights fade slowly
(forgetting: ×0.99 every 8192 observations by default) so a changed
workload is relearned instead of fought.

## Download expected value

`planDownloads(ctx, candidates, budget)` prices each candidate by
**P(used within the horizon)** — the learned reuse probability (see
below), not just next-token probability — and admits through
`predictor.go`'s `selectPrefetchEV`, so there is exactly one EV rule
in the codebase: value-density order, slack decay, congestion shadow
price, byte cap, probability floor, cold suppression. Residents
(RAM/SSD) are admitted free. Every decision carries its reason
(`download`, `already_ram`, `already_ssd`, `cold`, `min_prob`,
`budget`, `ev`), expected saved seconds, expected wasted bytes and
net EV. Exact candidate byte costs come from the model index
(`downloadCandidatesFromModelIndex`).

## RAM/SSD retention and eviction by probable reuse

The predictor learns recurrence per (layer, expert): firing count,
EMA gap between firings, and age since last firing. `reuseProb`
blends the model probability over the horizon (`1-(1-p)^H`) with the
measured recurrence (exponential with the learned mean gap,
discounted when overdue), weighted by recurrence evidence.

`planRetention(ctx, residents, budget)` then decides per tier by
expected saved seconds per byte:

- **RAM** (default horizon 16 tokens): keeping avoids an SSD read —
  or a CDN refetch for RAM-only residents.
- **SSD** (default horizon 512 tokens): keeping avoids a CDN refetch.
- Each tier keeps its highest-density residents above a reuse
  threshold (`MinReuseRAM` 0.02, `MinReuseSSD` 0.005) until its byte
  budget fills (0 = unlimited; thresholds still evict the truly
  improbable). The rest demote (`demote_ssd`) or evict, and
  `plan.Evictions` is worst-first — the order to actually drop them.

Actions: `keep_ram`, `promote_ram`, `demote_ssd`, `keep_ssd`,
`evict`, plus `DropSSDCopy` for RAM-kept experts whose SSD copy is
not worth its slot. Unmeasured link/disk speeds fall back to
planning defaults (CDN 25 MB/s, SSD read 500 MB/s) that only set the
tier exchange rate; pass measured values when available.

## Metrics: hit and waste, measured

Everything the predictor advises is scored against routing that
actually happens (`mlMetrics`, one-line `String()` for logs):

- prediction: precision, recall, Brier, log-loss, calibration ratio;
- downloads: hit rate, useful vs **wasted bytes**, waste ratio —
  including notes that expire unscored (fetched for a window that
  provably passed count as waste, via replacement or `close()`);
- retention: RAM-keep hits/misses and waste bytes scored on the next
  observation; **eviction regret** (evicted expert needed again
  within its SSD horizon) and regret bytes;
- persistence saves/errors.

Register plans with `noteDownloadPlan` / `noteRetentionPlan` (or raw
predictions with `notePrediction`) for scoring to happen.

## Continuous persistence

With `PersistPath` set, sparse weights + metrics + recurrence stats
are written atomically (tmp + rename, `0600`) every
`PersistEveryObs` observations (default 1024) or `PersistInterval`
(default 60 s), checked on `observe` — no background goroutine, no
shutdown hook required (`flush()` forces a write, `close()` also
expires pending notes as waste). The profile is keyed by `ModelKey`:
a foreign-model or wrong-hash-size profile is refused, never
silently applied. Weights decay with a 30-day half-life on load.
Persist failures are counted in metrics and never break generation;
a missing file is a fresh start, a corrupt one is an error the
caller may log and ignore.

Environment: `LIGHTLLAMA_ML_PREDICTOR=1` enables,
`LIGHTLLAMA_ML_PREDICTOR_PATH` overrides the profile path (default
`home()/ml-predictor/<sha256(modelKey)>.json`),
`LIGHTLLAMA_ML_PREDICTOR_HASH_BITS` and
`LIGHTLLAMA_ML_PREDICTOR_PERSIST_EVERY` tune. See
`mlPredictorConfigFromEnv`.

## Integration decision (2026-12-26): one route, replacement not addition

There is exactly one prediction route feeding prefetch:
`fetch_cache.go prefetchNextLayer` -> `index_wiring.go
predictNextExperts` (blend) -> `applyIndexRetention` ->
`evFilterExperts` (the only EV gate, exact index byte costs).
Three learned components exist in tree (index_wiring's index ML,
this predictor, the deep index's Hedge mixer); the decision is
that they never train in parallel on the same routing:

- **Default:** index ML is the ML learner of the route.
- **`LIGHTLLAMA_ML_PREDICTOR=1`:** this predictor *replaces* index
  ML in the same slot and at the same blend weight (0.55, or 0.50
  when deep evidence is also present). `recordIndexChoices` calls
  `observe` *instead of* index-ML `train`; `predictNextExperts`
  calls `predict` *instead of* `predictProbsML`. Index ML then
  only carries the shared metrics ledger (pending-prediction
  scoring, EV and retention counters). Construction is lazy (first
  generation/record/predict, never on pull), keyed by the index
  stats key, with `NumExperts` from the index; a corrupt/foreign
  profile falls back to index ML rather than starting fresh.
  `flush()` at generation end forces the profile durable, on top
  of the continuous persistence above. Stderr shows
  `ml_route=index|mlpredictor` (summary + metrics line).
- **Context actually supplied:** layer, numExperts, topK, token
  position, topic label, conversation hash, previous-layer,
  previous-token and prev-prev-token routings. Token id is not
  threaded to the wiring layer, so the token feature is off in
  this route (and unallocated in the deep profile), and
  prompt-vs-decode is not distinguished.
- **Cold rule preserved:** a layer with zero observations in this
  predictor contributes no ML evidence, so cold suppression (no
  speculative bytes on a guess) is unchanged.

### Experimental, disabled adapters

The `mlpredictor_plan.go` adapters — `predictBlended`,
`observeBoth`, `planDownloads`, `planRetention`,
`applyToModelIndex`, `downloadCandidatesFromModelIndex`,
`residentsFromModelIndex` — are **experimental and not called by
the route**. The route already blends (with usage stats, the
index learned layer, default-on deep counts and the global
predictor), already prices downloads (`evFilterExperts` /
`decideIndexDownloads`) and already retains/evicts
(`applyIndexRetention`); wiring a second blend/EV/retention rule
would double-count bytes and split the hit/waste ledger. They
stay as tested library code for a future A/B that replaces the
route's gate wholesale, not as a parallel path. Same rule for
the deep index planners (`docs/model-index-deep.md`).

## Limits, honestly

- Wired only as the opt-in replacement above; no real-model
  accuracy or speedup is claimed, and the default route is still
  index ML until a real-trace A/B says otherwise. Synthetic tests show the feature families are
  learnable online (top-2 probability ≈ 0.88–0.97 after 300
  observations per regime, calibrated sums = topK), nothing more.
- Hashed features collide (bounded table): rare topic/conversation
  weights can share slots with unrelated features. 2^18 slots makes
  this a noise floor, not a correctness issue, for realistic
  vocabularies.
- Pending predictions/keeps are keyed by (layer, conversation);
  interleaving two conversations with the same id, or noting twice
  without observing, expires the earlier note as waste by design.
- Reuse probability assumes roughly stationary recurrence within the
  horizon; abrupt topic changes are handled by the topic/conversation
  features and forgetting, not by the recurrence term.
- `NumExperts` should be set from the architecture/model index;
  without it the candidate universe is only experts seen firing,
  which biases probabilities toward the known set.

## Tests

`go test ./cmd/lightllama/ -run TestMLPredictor -v` (also `-race`):
per-feature learning (topic, conversation, token, transition,
prev-token, layer), sampled negatives, cold suppression + download
EV/budget/min-prob, hit/waste/Brier metrics incl. expiry, retention
tiers + worst-first eviction + regret/keep scoring + age discount,
continuous persistence (count + interval triggers, reload fidelity,
foreign/corrupt refusal, age decay, 0600), blend/model-index
integration, env config and concurrent observe/predict/plan.
