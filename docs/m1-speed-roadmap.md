# M1 speed roadmap: 5 tok/s first, 10–15 only if the gates hold

Status: planning/audit document, 2026-12-31. No code in this document is
implemented by virtue of being written here, and no speed below is a measured
result. It exists so the in-flight M1 work (fetch cache, GPU dispatch,
predictor, speculative cost, Metal residency) converges on one set of
experiments instead of several overlapping ones.

Reference machine/model: Mac mini M1, 16 GiB unified memory, Qwen4 35B-A3B
GGUF as in [current status](current-status.md). Measured anchors from that
document, single interactive runs, not medians:

| Anchor | Decode tok/s | ms/token |
|---|---:|---:|
| Best warm short run | 2.48 | ~403 |
| Residency-experiment regression | 1.47–1.56 | ~640–680 |
| Long coding runs | 1.30–1.57 | ~640–770 |
| **Objective 1** | **5** | **200** |
| Stretch | 10 | 100 |
| Stretch | 15 | ~67 |

5 tok/s needs roughly half the critical-path time of the best warm run.
10–15 tok/s needs a further 2–3x on top of that. Those are different
problems: 5 is mostly "stop wasting the budget we already spend"
(evictions, duplicate residency, predictor joins, command count, demand
misses); 10–15 additionally needs amortisation across tokens (batched
verification of long drafts) and/or a much larger effective resident set,
because a single-token forward pass has a floor set by active-weight bytes
read per token divided by achievable unified-memory bandwidth. Any claim of
10–15 must show which of those two multipliers produced it.

## Audit findings this roadmap is built on

From [current status](current-status.md),
[prefetch research](prefetch-research.md) and
[M1 performance report](m1-performance-report.md):

1. **Residency churn, not residency size, was the regression.** 1,865
   residency jobs produced 76 uploaded matrices, 58 acquired, 18 evicted
   unused; evictions roughly doubled (940 vs 454) and queue-wait sums rose.
   Speculative uploads that are evicted unused are pure loss. Admission
   quality matters more than budget size until unused-eviction rate is low.
2. **Host/GPU double charging distorts the budget.** Metal residency is
   charged host slice + device copy, so "4 GiB resident" can be ~2 GiB of
   device buffers, while fetch RAM (4 GiB ceiling), routed experts (2 GiB)
   and trunk/head (1.5 GiB) ceilings overlap the same physical pages.
   Summed ceilings (11,776 MiB) are not a physical footprint; macOS physical
   footprint and pressure/swap are the ground truth.
3. **Predictor cost has been on the critical path.** Route-plan join reached
   110 s in the long run; later runs cut it to ~0 with warm planning. Any new
   prefetch work must keep join time near zero on warm caches — recall is
   worthless if the plan itself stalls decode.
4. **Command count is large:** ~55,581 commands / 130 tokens ≈ 428
   commands/token in the 2.48 tok/s run. Even at tens of microseconds of
   launch/queue overhead each, this is a first-order term at 200 ms/token
   and dominant at 67–100 ms/token.
5. **Tiny demand I/O hurt more than volume:** 7,277 PLE requests totalling
   ~0.50 MiB. Request count and latency, not bytes, were the cost. The same
   logic applies to expert demand misses: count and deadline first, bytes
   second.
6. **Speculation today is short and opt-in:** `LIGHTLLAMA_SPECULATIVE=auto`
   drafts 2–4 tokens, greedy only, full-model verification, measured
   cost/cooldown controller. Nothing yet measures whether much longer
   drafts (K=16–24) pay on this hardware; that is an open experiment below,
   not an assumption.

## External context, filtered

External numbers are hypotheses about mechanisms, never M1 baselines:

- **SPECMOE / SP-MoE / SPICE-style results are GPU+PCIe results.** Their
  central cost — moving experts across PCIe to a discrete GPU with its own
  VRAM — does not exist on an M1, where CPU, GPU, SSD cache and fetch RAM
  share one memory pool and the scarce resources are bandwidth, footprint
  and launch overhead. Port the *scheduling idea* (predict, stage early,
  verify exactly), not the speedups, cache sizes or thresholds. Any
  threshold imported from a PCIe paper must be re-derived from M1 traces.
- **NunSpark figures (Qwen3-30B-A3B, M4, 16 GB: ~6.9 tok/s live, 7.8–8 in
  probes, speculative factor ~1.54 pre-fix)** are a different model
  (30B-A3B vs 35B-A3B, different quant/working set), a newer chip with more
  bandwidth, and probe numbers above live numbers. They show a 16 GB
  Apple-silicon MoE in this class can exceed 5 tok/s; they do not show
  LightLlama's Qwen4 on M1 will, and the 1.54 speculative factor is
  explicitly pre-fix, so do not use it to size K.
- **Fork `semsturgut` (and any external fork): do not adopt, vendor or
  cherry-pick without an audit first** — licence and provenance of every
  file taken, diff against upstream, new dependencies, unsafe/FFI surface,
  telemetry/network behaviour, and whether its tests actually exercise the
  claimed path on Apple silicon. Until that audit exists, treat it as
  reading material only. No external code is copied by this roadmap.

## Workstream 1 — Optimal wired/resident budget (measure, don't guess)

There is no known-optimal number yet; the deliverable is the sweep that
finds it, plus accounting that makes the sweep interpretable.

- **Fix accounting first.** Report, per run: physical footprint, pressure
  level, swap delta, resident device bytes, host bytes pinned for residency,
  fetch-RAM bytes, and bytes counted in two tiers at once. Budget decisions
  made on double-charged numbers will undersize the device cache.
- **Sweep resident budget, not ceilings in isolation.** On the 16 GiB M1,
  vary the Metal resident budget in steps (e.g. charged 2/3/4/5/6 GiB)
  crossed with fetch-RAM ceiling (e.g. 2/4 GiB), same binary, model digest,
  prompt set (short chat + long coding), warm cache, ≥3 repeats after
  warm-up, rotated order. Objective: median decode tok/s subject to
  pressure staying normal and swap delta ≈ 0. Expect an interior optimum:
  too small thrashes experts; too large starves OS/KV/filesystem cache and
  induces pressure that costs more than the hits save.
- **Wired limit is an experiment, not a default.** Raising the macOS GPU
  wired limit only helps if residency is actually being capped by it while
  pressure is normal; it can also convert graceful pressure into swap or
  OOM. If tested: user-approved, reversible, one variable at a time, record
  footprint/pressure/swap and revert after. The app must not raise it
  silently, and no roadmap number may assume a raised limit.
- **Reserve headroom explicitly:** OS + KV/state at target context + scratch
  + filesystem cache for the SSD tier. A budget that wins at 130 tokens but
  swaps at long context is not optimal.
- **Persist the winner** keyed to device, RAM tier, model/quant and kernel
  revision, with rollback to the conservative profile on pressure — same
  pattern as SIMD autotuning in [current status](current-status.md).

Gate: a budget is "optimal" only with median + range, pressure/swap clean,
on both workloads. A single fastest run proves nothing.

## Workstream 2 — Two-region expert cache

Split routed-expert residency into two regions with different admission
rules, instead of one LRU that speculative uploads can pollute (finding 1):

- **Region A — protected, demand-proven.** Experts admitted only after an
  actual router demand (ideally second demand within a decay window, or
  demand + ghost-heat above threshold). Eviction: coldest by decayed real
  use; in-flight/pinned entries never evictable. Trunk/head/shared FFN stay
  in their existing protected class, accounted separately.
- **Region B — probationary, speculative/transient.** Predictor-staged and
  first-touch experts land here. Bounded share (sweep ~25–40% of expert
  budget; Region A gets the rest). Eviction is aggressive (LRU/clock);
  evicting an unused Region B entry is cheap and expected, and must never
  evict Region A.
- **Promotion/demotion:** Region B hit by real demand → promote to A
  (subject to A admission, demoting A's coldest to B rather than dropping
  it outright). A entries idle past decay → demote to B. Ghost metadata
  (heat after eviction) survives in bounded form so re-admission is fast.
- **Per-layer fairness caps** so one hot layer cannot monopolise Region A
  and starve the other 39; caps are soft (borrow unused share).
- **Metrics that decide:** unused-eviction rate per region, demand hit rate
  split A/B, promotions that are used again vs churn, evictions/token.
  Success = unused evictions concentrated in B, A hit rate high and stable,
  total evictions/token down at equal budget.

This generalises the existing protected/transient LRU split; the change is
admission by proof, not just eviction order.

## Workstream 3 — Persistent scatter for grouped/verify compute

"Persistent" = buffers and index structures allocated once and reused across
layers/tokens, not rebuilt per dispatch (finding 4):

- Expert-major scatter/gather: for a batch of positions (prefill chunk or
  verification), build once the mapping position→expert slots, per-expert
  position lists, and output scatter indices; reuse capacity across calls,
  grow geometrically to a bounded cap, shrink/clear on pressure.
- Deterministic reduction order must be preserved or explicitly re-verified:
  scatter changes summation order if implemented naively. Token-identity
  gate (greedy hash vs CPU/reference) before default-on, per existing
  practice.
- Pin the union of expert matrices for the whole grouped command; one
  command buffer per phase (gate/up, activation, down) with barriers, as
  today, but with index buffers resident instead of re-uploaded.
- Metrics: commands/token, index-build time, buffer reallocations, GPU
  device time vs call-sum. Success = commands/token and reallocations down
  at identical token hash.

## Workstream 4 — JIT prefetch with a hard cutoff

Prefetch just-in-time against a deadline, and *stop* when it cannot arrive
in time — late speculation still consumes bandwidth, cache and predictor
CPU (findings 1, 3, 5):

- For each candidate, estimate ready time = queue wait + bytes/bandwidth
  (measured per tier: RAM/SSD/CDN) + latency + upload. Deadline = predicted
  router time for that layer minus a safety margin. Admit only if
  ready ≤ deadline; rank admitted work by P(use) × stall-avoided − cost.
- **Cutoff rules:** do not start work whose estimate already misses the
  deadline; drop queued (not started) work when its deadline passes or the
  router decision makes it stale; never cancel in-flight work that exact
  demand has joined (singleflight authority unchanged). Demand lanes are
  reserved; speculation never blocks demand admission.
- **Late-join rule:** if demand arrives while a speculative fetch is in
  flight, join only if expected remaining wait < fresh demand fetch cost.
- Adapt horizon (layers ahead) from measured slack and tier latency, not a
  fixed layer count; far horizons stay shadow-scored until precision earns
  bandwidth, as today.
- Metrics: on-time / late / wasted bytes and requests, cutoff drops,
  route-plan join p50/p95 (must stay ~0 warm), demand miss stall time.
  Success = wasted+late bytes down, demand stall down, join still ~0 —
  recall alone is not success.

## Workstream 5 — Dedupe experts across verification positions

Verification of K draft positions routes each position independently; the
union of experts per layer is what must be resident, and each expert should
be loaded and computed once for all positions that chose it:

- Key: (layer, expert, tensor/quant identity). Build the per-layer union
  across positions before dispatch; refcount/pin union members for the
  grouped command; load misses once (demand priority, singleflight).
- Compute expert-major over its positions (workstream 3 scatter), applying
  each position's own router weight; preserve per-position output order.
- Fallback: if union size or memory exceeds the grouped path's bounds, fall
  back to the existing per-position path — correctness never depends on
  dedupe succeeding.
- Metrics: union size vs K×topK (the dedupe ratio), bytes loaded per verify
  round, verify ms per accepted token. This ratio is the input that decides
  whether deep K (next) can possibly pay.

## Workstream 6 — Deep-K (16–24) A/B: union, acceptance, bytes

Current speculation drafts 2–4. Deep-K asks whether drafting 16–24 tokens
and verifying in one layer-major batch amortises expert loading enough to
beat single-token decode — the main candidate multiplier for 10–15 tok/s.
It is an experiment with explicit kill criteria, not a feature commitment:

- **Arms:** K ∈ {0 (off), 4, 8, 12, 16, 20, 24}, same draft source, greedy,
  exact full-model verification, identical prompt/seed/cache state, warm,
  ≥3 repeats, rotated order. Draft cost (history/ngram/learned context, or
  any future draft model) is charged to the arm that uses it.
- **Report per arm, per layer aggregated:** union expert count U(K) and
  bytes loaded, dedupe ratio U(K)/(K·topK), acceptance (accepted/drafted,
  and distribution of accepted run length — mean alone hides bimodality),
  verify wall time, rollback/checkpoint cost for recurrent state, net
  tok/s, bytes per *accepted* token.
- **Why it might fail:** U(K) grows toward all experts per layer as K
  rises, so bytes/round saturates at "load everything" while acceptance
  per round grows sublinearly; recurrent-state checkpoint/rollback cost
  grows with K; a single early mismatch wastes the whole round. The A/B
  exists to find where the curves cross on M1, if anywhere.
- **Kill criteria:** if bytes/accepted-token at K=16–24 is not below the
  K=4 arm, or net tok/s does not beat the best short-K arm outside noise,
  deep-K stops; do not compensate by weakening verification.
- **Exactness gate:** token hash identical to non-speculative greedy on the
  same prompt; sampled (nonzero-temperature) speculation stays off until
  RNG-replay equivalence is proven on hardware, as today.

## Workstream 7 — SPICE-style surrogate: opt-in, labelled non-exact

A surrogate (small/approximate model or approximate expert computation in
the spirit of SPICE) has two very different uses; never blur them:

- **Surrogate as proposer/prefetcher only** — drafts tokens or predicts
  experts, full model verifies/routes exactly. Exactness preserved; this
  is just another draft/predictor source and is judged by workstreams 4/6
  metrics. Preferred.
- **Surrogate in the final forward pass** — replaces or approximates expert
  computation that reaches the logits. **This is not exact**, changes
  outputs, and must be: opt-in only (explicit flag, default off), labelled
  non-exact in CLI output, logs and benchmark reports, excluded from exact
  token-identity comparisons, and gated on a quality suite (perplexity on
  held-out text, task/tool-call success, long-form coherence) reported
  alongside any speed number. Speed from this mode must never be quoted as
  LightLlama's exact speed, and it must never silently activate under
  memory pressure or "auto" profiles.

Given SPECMOE/SP-MoE/SPICE evidence is GPU/PCIe (above), assume surrogate
quality/speed trade-offs must be re-measured on M1 from zero.

## Route: 5, then conditionally 10–15

Multipliers compound; each row must be measured before the next is claimed.
Illustrative arithmetic from the 2.48 tok/s anchor (403 ms/token), not a
forecast:

| Step | Mechanism | Needed effect | Cumulative |
|---|---|---|---|
| 0 | Anchor (best warm run) | — | 2.48 tok/s |
| 1 | Two-region cache + budget sweep + JIT cutoff: demand misses and unused evictions near zero warm | −25–35% critical path | ~3.3–3.8 |
| 2 | Persistent scatter + wider grouping: commands/token down, GPU gaps closed | −15–25% | ~3.9–5.0 |
| 3 | Predictor join ~0 held, PLE/request-count costs removed | remainder to 200 ms | **5 (objective)** |
| 4 | Deep-K verification *iff* union/acceptance/bytes A/B wins (e.g. effective 1.5–2x amortisation) | ×1.5–2 | ~7.5–10 |
| 5 | Larger effective resident set / bandwidth headroom found by sweep + surrogate-as-proposer improving acceptance | ×1.2–1.5 | ~9–15 |

Conditions and honesty rules:

- Steps 1–3 are the 5 tok/s programme; they need no new mathematics and no
  quality trade-off. If they land at 4, report 4.
- Steps 4–5 are conditional: 10–15 is reachable only if deep-K's measured
  bytes/accepted-token actually falls *and* acceptance run-lengths are long
  on real prompts (coding/agent text, not only repetitive chat), or an
  equivalent amortisation is demonstrated. On high-entropy text with short
  acceptance runs, expect to stay near the step-3 rate.
- Surrogate-in-forward-pass speed (workstream 7, second mode) is never
  counted toward the 10–15 exact route.
- Every step: same-binary A/B with kill switch, token-identity hash,
  median+range over ≥3 warm repeats, pressure/swap/footprint recorded,
  cold and warm reported separately. No step is "done" from VM/Linux tests
  alone; M1 hardware runs decide.

## Sequencing and ownership notes

1. Accounting + budget sweep (WS1) and two-region admission (WS2) first —
   they make every later measurement interpretable and directly attack the
   observed regression.
2. JIT cutoff (WS4) next; it protects WS2's Region B from wasting the
   bandwidth WS1 just budgeted.
3. Persistent scatter (WS3) + verify dedupe (WS5) together — dedupe defines
   the union, scatter executes it.
4. Deep-K A/B (WS6) only after WS5 metrics exist; without union/bytes data
   the experiment cannot be interpreted.
5. Surrogate (WS7) last, proposer mode first; non-exact mode only behind
   its labelling/quality gates.

Files under active modification by other work (fetch cache, GPU dispatch,
predictor, speculative cost, Metal residency) are exactly where WS1–WS6
land; this document deliberately changes no code so those changes can be
reviewed against the gates above rather than against a competing edit.
