# LightLlama deep model index: dense, learned, optional — up to ~200 MB RAM

**Idea: Santos.** The shallow index (`docs/model-index.md`,
`modelindex.go`) maps every tensor/expert/row range on SSD and derives
the rest by arithmetic. The deep index is the optional opposite trade:
spend a bounded, user-granted slice of RAM (hard ceiling 200 MiB) to
*materialise* what the shallow index derives or caps — per-row usage,
per-quant-block heat/presence, dense coactivation and transition
matrices, topic/token/conversation profiles — and learn online which
experts a token will fire, so prefetch, retention and eviction become
priced decisions (expected value) instead of heuristics.

**Status: wired opt-in as dense-count evidence in the single
prediction route** (`index_wiring.go`; see "Integration decision"
below). It is opt-in and kill-switched (below), reads
`*modelIndex` without modifying it, and every method is a no-op on
a nil/disabled index, so enabling/disabling can never change model
output — only which bytes are fetched speculatively and which are
kept resident. Policy hint, never correctness input.

## Integration decision (2026-12-26): counts evidence, not a second ML

There is exactly one prediction route feeding prefetch
(`fetch_cache.go prefetchNextLayer` -> `index_wiring.go
predictNextExperts` -> `applyIndexRetention` -> `evFilterExperts`,
the only EV gate). With `LIGHTLLAMA_DEEP_INDEX=1`:

- The deep index is built **lazily** on first
  generation/record/predict (never on pull or the offline
  fallback), seeded from the shallow index's learned layer, then
  loaded from `deepIndexPathFor` if a valid state file exists; a
  stale/corrupt file is rejected and the seeded counts are kept.
  `LIGHTLLAMA_INDEX=0` disables the whole wiring, deep included.
- It is fed **counts only**: `recordIndexChoices` accumulates each
  token's route and folds it with `recordRoute` when the token
  completes (a repeated layer, generation end, or flush), so
  dense transitions link consecutive layers and the current token
  is never in the counts when it is being predicted
  (prequential). State is saved on generation-end `flush()` only,
  not on the throttled mid-decode save; a crash loses at most one
  generation of dense counts, which the index learned layer
  reseeds.
- `predictExperts` joins the route's blend as one bounded
  evidence term (weight 0.15, funded by trimming the ML/stats/
  index terms; probabilities renormalised to the call's topK),
  and only when the layer has real counts (seeded, loaded or
  recorded) — a prior-shaped distribution never defeats cold
  suppression. Context supplied: previous-layer experts + topic.
  Token id is not threaded to the wiring layer and the
  conversation EMA is only fed by `recordObservation`, so the
  token/conversation features are off in this route.
- **`recordObservation` (Hedge mixer training) is not called.**
  The route already has exactly one ML learner (index ML, or the
  opt-in `LIGHTLLAMA_ML_PREDICTOR=1` predictor replacing it —
  `docs/ml-predictor.md`); training the Hedge mixer on the same
  routings would be a second ML learner and a second hit/waste
  ledger. The mixing weights therefore stay at their defaults
  and the deep term is a fixed mixture of dense count
  distributions. `Metrics().Tokens`/`learnSteps` staying zero is
  asserted by the wiring tests.
- **Experimental, disabled:** the deep planners and pricers
  (`planPrefetchEV`, `retentionPlan`, `evictionCandidates`,
  `layerPlan`, `topicPlan`, `deterministicPlan`, hot-row and
  missing-block ranges, `recordRows`/`recordBlockRange` feeding)
  are not called by the route. It already prices EV on exact
  index bytes and retains/evicts by predicted reuse; a second
  EV/retention rule would double-count. They remain tested
  library code for a future wholesale replacement, not a
  parallel path. Row/block materialisation still costs its
  budgeted RAM when enabled, even though only the expert-count
  components feed the route today — set
  `LIGHTLLAMA_DEEP_INDEX_MB` accordingly.
- Stderr shows `deep=off|opt-in,pending|on bytes=… routes=…`
  (index summary + metrics line).

## Kill switch and budget

| Env | Meaning |
|---|---|
| `LIGHTLLAMA_DEEP_INDEX` | unset/`0`/`off`/`false`/`no` = **disabled** (default). `1`/`on`/`true`/`yes` = enabled. Anything else = disabled (fail closed). |
| `LIGHTLLAMA_DEEP_INDEX_MB` | RAM budget in MiB, default 200, clamped to `[0,200]`. `0` = kill switch. Invalid = disabled. |
| `LIGHTLLAMA_DEEP_INDEX_TOPICS` | Topic buckets, default 32, `0` disables topic profiles. |
| `LIGHTLLAMA_DEEP_INDEX_TOKEN_BUCKETS` | Hashed token-id buckets, default 1024, `0` disables token learning. |
| `LIGHTLLAMA_DEEP_INDEX_ALL_ROWS` | Also materialise rows of every matrix tensor, not only row-addressable tables. |

Runtime kill switch: `(*deepIndex).Disable()` frees every dense array
and turns all methods into no-ops. Accounting counts slice
capacities, allocation is planned before it happens, and a component
that does not fit is degraded or dropped (recorded in the build
report) — never allocated over budget. RAM is for context/KV first:
the index only spends what is granted, and only what the model shape
needs (a small model is not padded up to the budget).

Allocation priority = value density, degradation in reverse order:

1. fire counts + expert geometry + last-used epochs (irreducible core;
   below this, build refuses and returns nil)
2. dense transitions, then dense coactivation
3. topic profiles (bucket count halved before dropping)
4. online-learning state (mixing weights/metrics), token counts
   (capped at 25% of budget, buckets halved before dropping),
   conversation EMA reserve
5. rows of row-addressable tables (full 9 B/row → slim 4 B/row → drop)
6. plan cache reserve (10% of budget, max 4 MiB, capped by entry count)
7. all-matrix rows (opt-in only)
8. quant blocks last, capped at 40% of budget, granularity coarsened
   (1 unit = 1, 2, 4, … quant blocks) to fit. Block heat is the least
   valuable byte in the index and is sacrificed first.

## What is materialised

| Component | Shape | Cost | What it buys |
|---|---|---|---|
| Fire + geometry | per layer×expert | 16 B/expert | exact expert bytes, use counts, recency age |
| Transitions | per adjacent MoE layer pair, E×E uint16 | 2 B/cell | P(expert in L+1 \| experts in L), dense — shallow index has none |
| Coactivation | per layer, E×E uint16 | 2 B/cell | within-layer co-firing, uncapped (shallow caps 32/part, duplicated ×3) |
| Topics | buckets×layer×expert uint16 | 2 B/cell | per-topic expert profile |
| Token | buckets×layer×expert uint8 | 1 B/cell | hashed token-id → expert counts (collisions blur by design; full vocab×layer×expert is gigabytes) |
| Conversation | ≤8 sessions × layer×expert float32 EMA | reserve | this chat's recent routing, LRU-evicted, never persisted |
| Rows | per row of embed/head/PLE | 9 B/row (4 slim) | hot-row pin/prefetch sets, row recency |
| Blocks | per tensor, 2-bit heat + 1-bit present per unit | 3 bit/unit | exact partial-fetch (missing ranges) and presence fraction |
| Plans | cached coalesced range sets | reserve | deterministic / layer / topic fetch plans, generation-invalidated |
| Learn+metrics | per layer | ~200 B/layer | mixing weights, feature loss, hit/waste ledger |

Counts saturate safely: uint16 matrices halve on saturation (decay —
recent behaviour outweighs ancient), token uint8 halves per
bucket-layer slice, fire is uint32.

## Online ML: layer / token / topic / conversation

`recordObservation` is the learning step for one token, prequential
(predict → score → update, per layer in order):

- **Features** each emit an expert distribution for layer L: fire
  prior, transitions from L−1's actual experts, coactivation from
  already-known experts of L, topic profile, hashed token counts,
  conversation EMA. Smoothing keeps unseen experts at small nonzero
  probability.
- **Mixing** is per layer: Hedge (exponentiated-gradient) weights
  follow each feature's measured log-loss on that layer, with a floor
  so a feature useless today (new topic, new conversation) can come
  back. A model where transitions don't help learns to ignore them.
- **Probability** = mixed distribution × the layer's learned mean
  top-k, clipped. `predictExperts(layer, ctx, k)` ranks experts with
  exact byte costs attached.
- **Metrics** are scored before the update, never on folded data:
  precision/recall@k (k = actual route width), log-loss, Brier, per
  layer and global. `LayerMetrics` also exposes the learned mixing
  weights — which feature each layer trusts is inspectable.
- Seeding: the shallow index's `UseCount`/`Coactive`/`Topic` fold in
  at build (max over gate/up/down parts, not sum — they are
  duplicated there). Cold start is still cold: first tokens pay full
  demand latency and predictions are prior-shaped.

`recordRoute` remains the counts-only fast path (no scoring, no
mixing update) for callers that cannot supply token/conversation.

## Expected value, retention, eviction

Prefetch is priced, not vibes (`planPrefetchEV`): on a declared link
(bandwidth + RTT; no bandwidth ⇒ no decisions, it refuses to guess),
a hit saves the demand stall (RTT + fetch time), a miss wastes fetch
bandwidth × `WasteFactor` (>1 under contention/eviction pressure), a
deadline discounts probability by the fraction that can land in time,
and resident bytes are excluded via present-fraction. Positive-EV
experts are selected greedy by EV per fetched byte under a byte cap.
`breakEvenProb` gives the probability floor for a typical expert on
that link. Outcomes close the loop via `recordPrefetchOutcome`:
issued/hit/wasted bytes, predicted vs realised EV, waste ratio —
the number that should keep or kill speculation per model/link.

Retention (`retentionPlan` / `evictionCandidates`) scores every
expert by context probability (topic/token/conversation) aged by
recency (half-life ~10k routed tokens) per MiB. Keep highest value
density under a capacity; evict lowest first. Hot-row ranges and
missing-block ranges give the same treatment at row/block grain.

Plans: `deterministicPlan` (critical+hot trunk, row-addressable
excluded — the prewarm set, coalesced with gap bytes counted
honestly), `layerPlan` (top-k predicted experts of one layer),
`topicPlan` (chained across layers: each layer's predicted top-k
feeds the next layer's transition feature).

## Persistence

Learned state (counts, matrices, token/topic profiles, mixing
weights, metrics, row usage, block heat) persists in one compact
binary file next to the shallow index (`deepIndexPathFor`), atomic
tmp+rename, CRC32, model fingerprint + shape validation; any
mismatch errors and leaves the index untouched. Deliberately not
persisted: conversation EMA (session state) and block presence bits
(advisory cache state, re-earned from the chunk cache, never trusted
from disk).

**Privacy:** topic/token/coactivation counts describe what the user
asks about, indirectly but really. Local only, never uploaded,
deleting the file deletes them. Same rule as the shallow index.

## Cost / benefit

`deepIndexCostBenefit(idx, cfg, link)` estimates without allocating
(analytic sizing, test-asserted equal to build bytes) and recommends
or not, with reasons. The shape of the answer:

- **Routed MoE:** the full learning state is small next to the model.
  Transitions+coactivation+topics+token+conversation+rows+plans for
  a 40-layer/256-expert model are tens of MiB; blocks fill toward the
  cap only because they can, and are the first thing to cut. Benefit
  is structural — prediction, EV prefetch and retention become
  priceable per expert — and realised benefit is whatever
  `Metrics()` measures (precision@k, waste ratio), never a promised
  speedup.
- **Dense model:** no routed experts ⇒ transitions/coactivation/
  topic/token/conversation have nothing to predict. Only hot rows,
  block presence and the deterministic plan remain — usually worth a
  small budget, not 200 MiB; RAM is better spent on KV/resident
  trunk. Recommended only when row-addressable tables are huge.
- **Opportunity cost is real:** every deep-index byte is not
  KV/context. Enable where measured prediction quality pays; the
  waste ratio is the kill criterion, and the kill switch is one env
  var.

Measured on synthetic shapes (this VM, 2026-12-26, `go test -run
TestDeepIndex -v` / `-bench DeepIndex`; synthetic geometry, no
weights, no CDN — real-model numbers require a built shallow index
for that model, none was on this VM's disk at implementation time):

| Shape | Accounted RAM | of which blocks | Learning core* | Heap delta |
|---|---|---|---|---|
| Qwen-like 40L×256E, vocab 248k | 73.0 MiB | 45.6 MiB | ~27 MiB | 72.6 MiB |
| DeepSeek-like 40L×384E, vocab 129k | 109.2 MiB | 64.9 MiB | ~44 MiB | 107.9 MiB |
| Dense-like 40L, vocab 200k | 51.5 MiB | 47.8 MiB | — (recommend=false) | 55.0 MiB |

*transitions+coactivation+topics+token+conversation+rows+plans+learn.
Qwen-like detail: transitions 4.9 MiB, coactivation 5.0, token 10.0,
rows 4.3, topics 0.6, conversation 0.3, plans reserve 2.1. At a
64 MiB budget the same shape fits at 50.2 MiB with blocks coarsened
×2; at 16 MiB it fits degraded (token 256 buckets, slim rows, no
blocks). Estimate == build bytes is test-asserted on all shapes.

Online learning on structured synthetic routes (topic cluster +
token shift + deterministic layer offsets, 6L×32E): precision@k
0.840 over the first 20 tokens → 0.921 over the next 400, mean
log-loss 0.188; layer-3 mixing weights learned transition=0.747,
coactivation=0.213, the rest at the 0.01 floor. That is a learnability
check on synthetic structure, not a claim about real router traces.

Costs (Qwen-like, this VM): build ~22 ms; `recordObservation`
~1.0 ms/token (7 KB alloc) — negligible when decode is CDN-fetch-bound,
material for fast local decode, where sampling observations or the
counts-only `recordRoute` (~35 µs/token) is the right trade;
`predictExperts` one layer ~25 µs; `topicPlan` ~1.5 ms;
`retentionPlan` ~2.3 ms (per prompt/cache-pressure event, not per
token). EV example: a 1.5 MiB expert on a 50 MiB/s, 80 ms RTT link
breaks even at firing probability 0.214.

## Honest limits

- The router still decides during the forward pass. The deep index
  makes speculation priced and measured; it does not remove the
  route-then-fetch dependency, and wrong predictions waste bytes —
  bounded by EV selection and audited by the waste ledger.
- Token buckets collide; topics are caller-supplied tags hashed into
  few buckets; conversation EMA is 8 sessions of float32. All blur by
  design to fit the budget.
- Per-block state differentiates little inside a fetched expert slice
  (blocks fire together); its real value is presence/partial-fetch
  accounting, which is why it is capped and coarsened first.
- Presence bits are advisory: they reflect what the integrator
  recorded, not proof bytes are on SSD.
- Learned state describes the past. Topic shift, new conversation or
  a different workload makes profiles stale until decay/Hedge catch
  up; the mixing floor and halving bound how long that takes.
- Wired only as the opt-in counts-evidence term above. Until a
  real-trace A/B measures the blend with and without it, it is a
  proven component in the route, not a proven speedup; the waste
  ratio in the route's metrics ledger is the kill criterion.
