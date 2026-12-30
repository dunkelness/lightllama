# LightLlama deep model index: dense, learned, default-on adaptive — up to 200 MiB RAM ceiling

> **Development update (2026-12-30):** Keep persisted byte-range identity tied to the exact model and revision. For new predictor scheduling, validate hot/cold behavior, bounded RAM and reuse rather than expanding the index without measured benefit. See [current status and roadmap](current-status.md) and [source map](source-map.md).

**Idea: Santos.** The shallow index (`docs/model-index.md`,
`modelindex.go`) maps every tensor/expert/row range on SSD and derives
the rest by arithmetic. The deep index spends a bounded slice of RAM
(hard ceiling 200 MiB) to *materialise* dense learned state the shallow
index caps or lacks — layer→layer expert transitions, previous-token
persistence, per-topic expert profiles, per-conversation expert EMA —
so prediction, prefetch EV and retention become priced decisions
instead of heuristics.

**Status: default ON, adaptive, wired into the single prediction
route** (`index_wiring.go`). Santos's rule (2026-12-26): useful by
default up to 200 MiB *if the benefit is measured*, not a poor opt-in,
and no filler bytes. `LIGHTLLAMA_DEEP_INDEX=0` is the kill switch;
`LIGHTLLAMA_INDEX=0` disables the whole index wiring. It is a policy
hint only: a wrong prediction wastes prefetch bytes, it can never
change model output (test-asserted).

## Integration: one route, counts evidence, no double counting

There is exactly one prediction route feeding prefetch
(`fetch_cache.go prefetchNextLayer` → `index_wiring.go
predictNextExperts` → `applyIndexRetention` → `evFilterExperts`, the
only EV gate and the only hit/waste/EV ledger):

- The deep index is built **lazily** on first
  generation/record/predict (never on pull or the offline fallback),
  seeded from the shallow index's learned layer, then loaded from
  `deepIndexPathFor` if a valid state file exists; a stale/corrupt/
  old-version file is rejected and the seeded counts are kept.
- It is fed **counts only**: `recordIndexChoices` accumulates each
  token's route and folds it with `recordRouteCtx` when the token
  completes — with the prompt **topic**, the **conversation** id
  (EMA) and the **previous token's route** (persistence). The current
  token is never in the counts when it is being predicted
  (prequential). State is saved on generation-end `flush()` only.
- `predictExperts` joins the blend as one bounded evidence term
  (weight 0.15, funded by trimming the ML/stats/index terms;
  renormalised to the call's topK), only when the layer has real
  counts — a prior-shaped distribution never defeats cold
  suppression. Context supplied: previous-layer experts
  (transitions), previous-token experts of the target layer
  (persistence), topic, conversation.
- **`recordObservation` (Hedge mixer training) is not called.** The
  route already has exactly one ML learner (index ML, or the opt-in
  `LIGHTLLAMA_ML_PREDICTOR=1` predictor replacing it —
  `docs/ml-predictor.md`). Mixing weights stay at their priors;
  `Metrics().Tokens`/`learnSteps` staying zero is asserted by tests.
- **Prompt plan at `beginGeneration`**: deterministic trunk
  (critical/hot, row-addressable excluded) + topic/conversation
  expert plan (`promptPlan`, chained across layers), priced **only on
  bytes absent** from a local file or the RAM/SSD chunk cache.
  Absent expert bytes get an EV price (`planPrefetchEV` on measured
  CDN throughput; no measured throughput ⇒ no price, never guessed).
  The plan fetches nothing — fetching stays with the per-layer EV
  gate — and its per-layer probabilities merge into the single
  retention pass **by max, once per layer**, never summed. No byte
  is fetched or counted twice.
- **No Prob feedback**: the route does not write its blended
  probabilities back into the index learned layer and does not read
  `Prob` as evidence (that loop self-reinforced and persisted).
  Index evidence is `UseCount` only; stale `Prob` in old index files
  is ignored.
- **Stats transitions fixed**: `indexUseStats.Transitions` was empty
  because the wiring recorded per layer with `recordWithTopic`
  (only `recordRoute` fills transitions, and calling it would
  double-count). The wiring now records the consecutive-layer
  transition directly (test-asserted, including no spurious
  last→first wrap transition).
- Prev-prev-token routing is threaded to the mlPredictor context.
  Token id and prompt-vs-decode phase are **not** threaded to the
  wiring layer (decode/fetch call sites are outside
  `index_wiring.go`), so token features stay off — and unallocated.

## Adaptive budget and useful bytes only

| Env | Meaning |
|---|---|
| `LIGHTLLAMA_DEEP_INDEX` | unset/`1`/`on`/`true`/`yes` = **enabled (default)**. `0`/`off`/`false`/`no` = kill switch. Anything else = disabled (fail closed). |
| `LIGHTLLAMA_DEEP_INDEX_MB` | RAM ceiling in MiB, default 200, clamped to `[0,200]`. `0` = kill switch. Invalid = disabled. |
| `LIGHTLLAMA_DEEP_INDEX_TOPICS` | Topic buckets, default 32, `0` disables topic profiles. |
| `LIGHTLLAMA_DEEP_INDEX_PERSIST` | `0` disables the persistence matrix. |
| `LIGHTLLAMA_DEEP_INDEX_COACT` / `_ROWS` / `_ALL_ROWS` / `_BLOCKS` / `_PLANS` | Explicit library materialisation opt-ins (below). |
| `LIGHTLLAMA_DEEP_INDEX_TOKEN_BUCKETS` | Hashed token buckets; default **0** (token id not threaded). |

Adaptation (`adaptDeepIndexConfig`, applied at build):

- **RAM**: budget capped at RAM/32 where RAM is known (KV may use
  RAM/4; deep gets an eighth of that), floored at 1 MiB, never above
  200 MiB. 16 GiB ⇒ 200 MiB ceiling; 6 GiB ⇒ 192 MiB; 2 GiB ⇒ 64 MiB.
  Unknown RAM (non-Linux) keeps the configured ceiling.
- **Model**: dense models (no routed experts) get **no** deep index
  by default — no route-fed component could earn its bytes, RAM stays
  with KV. Explicit library opt-ins re-enable it.
- **Ceiling ≠ target**: accounting counts slice capacities,
  allocation is planned before it happens, components that don't fit
  degrade/drop in reverse value order, and nothing is padded. The
  route profile on a Qwen-like 40L×256E shape is **12.1 MiB**
  (transitions 4.9, persistence 5.0, fire/geometry 0.6, topics 0.6,
  conversation 0.3, mixer 0.03), versus 73 MiB for the old opt-in
  profile that spent 45.6 MiB on block heat the route never read.
  Huge MoE shapes scale naturally toward the ceiling
  (transitions+persistence are O(layers·experts²)).

Default route profile — only components the route feeds and reads:

| Component | Shape | Feeds |
|---|---|---|
| Fire + geometry | per layer×expert | prior, exact expert bytes, recency |
| Transitions | adjacent layer pairs, E×E uint16 | P(expert in L+1 \| experts in L) |
| Persistence | per layer, E×E uint16 | P(expert in L \| same layer previous token) |
| Topics | 32 buckets×layer×expert uint16 | per-topic expert profile |
| Conversation | ≤8 sessions × layer×expert float32 EMA | this chat's recent routing (LRU, not persisted) |
| Mixer state | per layer | feature mixing weights (priors; Hedge untrained in route) |

**Zero bytes by default** (listed as `skipped:` in the build report,
each an explicit opt-in for library use): quant-block heat/presence
(`_BLOCKS=1`), row tables (`_ROWS=1`, `_ALL_ROWS=1`), coactivation
(`_COACT=1`; needs already-known target-layer experts the route
doesn't have), hashed token counts (`_TOKEN_BUCKETS=n`), plan-cache
reserve (`_PLANS=1`; the prompt plan is transient). The library
components remain tested (`deepTestCfg` full profile) for a future
caller that actually feeds them.

Counts saturate safely: uint16 matrices halve on saturation (decay —
recent behaviour outweighs ancient), fire is uint32.

## Metrics and summary state

Stderr summary: `deep=default-on,pending` before first generation,
`deep=on bytes=… ram_bytes=… budget=… routes=… components=… skipped=…`
when live, `deep=off(<reason>)` for kill switch / invalid env / dense
model. The metrics line adds the single route ledger
(precision/recall, `route_coverage`, `route_waste_ratio`,
prefetch/wasted/saved bytes, EV accepted/rejected, retention
counters) plus `deep_ram_bytes`, `deep_budget_bytes`,
`deep_ssd_state_bytes`, `deep_evidence_layers`,
`prompt_plan_bytes/absent/expected_hit/coverage/requests/ev_bytes/
ev_ms`, `cdn_throughput_bps`, and a chunk-cache residency snapshot
(`cache_ram_bytes/budget`, `cache_ssd_bytes/budget`,
`cache_cdn_bytes`, `cache_prefetch_bytes/wasted_bytes`,
`cache_inflight_bytes` — shared cache, labelled `cache_*` so it is
never summed with deep RAM).

## Measured benefit (synthetic, this VM, 2026-12-26)

Structured trace (4L×64E, topK=4, topic halves + persistent clusters
with drift, 500 scored tokens, prequential): route profile
**recall@k 0.641 vs 0.237** for the same deep index without
persistence/topic/conversation evidence, **wasted prefetch bytes
282 MB vs 601 MB** on the same trace
(`TestDeepIndexSyntheticTraceBenefit`). That is a learnability/
benefit check on synthetic structure, not a real-router claim: the
kill criterion on real traces is the route ledger's
precision/coverage/waste ratio, and the switch is one env var.

Library online learning (`recordObservation`, not in the route) on
structured routes: precision@k 0.840 → 0.922 over 420 tokens.
EV example: a 1.5 MiB expert on a 50 MiB/s, 80 ms RTT link breaks
even at firing probability 0.214.

## Persistence

Learned state (counts, matrices incl. persistence, topic profiles,
mixing weights, metrics, and — when enabled — row usage/block heat)
persists in one compact binary file next to the shallow index
(`deepIndexPathFor`), atomic tmp+rename, CRC32, model fingerprint +
shape validation; any mismatch errors and leaves the index
untouched. Format **v2** (persistence matrices + route-profile
shape): v1 files are rejected, seeded counts kept, next flush
overwrites. Not persisted: conversation EMA (session state) and
block presence bits (advisory, re-earned from the chunk cache).

**Privacy:** topic/conversation/coactivation counts describe what the
user asks about, indirectly but really. Local only, never uploaded,
deleting the file deletes them. Same rule as the shallow index.

## Honest limits

- The router still decides during the forward pass. The deep index
  makes speculation priced and measured; it does not remove the
  route-then-fetch dependency, and wrong predictions waste bytes —
  bounded by the single EV gate and audited by the waste ledger.
- Token-id evidence is absent until a token id reaches the wiring
  layer; topics are a small ES/EN lexicon hashed into 32 buckets;
  conversation EMA is 8 sessions. All blur by design to fit the
  budget, and unconnected tables are not allocated at all.
- Learned state describes the past. Topic shift or a new
  conversation makes profiles stale until decay catches up.
- No real-trace A/B yet: default-on is justified by the synthetic
  benefit above, the bounded blend weight, cold suppression and the
  kill switch — not by a proven speedup. If the route waste ratio
  says otherwise on a real model, `LIGHTLLAMA_DEEP_INDEX=0` restores
  exactly the no-deep route.
