# LightLlama model index: a persistent SSD map of every useful byte range

> **Development update (2026-12-30):** Active model catalogs and indexes are not proof of correct end-to-end inference. Verify exact ranges, revisions, checksums and cache behavior; the new PLE optimization target is to coalesce tiny requests without changing requested tensor bytes. See [current status and roadmap](current-status.md) and [source map](source-map.md).

**Idea: Santos.** RAM is for context and operations; weights live on SSD or
on the CDN. Before fetching a single weight byte, walk the model's GGUF
headers once, build a persistent index on SSD of exactly where every useful
piece of the model sits — tensor, layer, expert, row, block — and from then
on fetch *only the useful part*, by HTTP Range, coalesced and prefetched
using what previous tokens actually used. The model itself is never
downloaded whole.

**Status: implemented and wired** (2026-12-26). The persistent index
exists (`modelindex.go`, `index_usage.go`, `index_cli.go`,
`index_bundle.go`), the `lightllama index` command exists, and
`index_wiring.go` makes the index the principal source of
tensor/expert/row byte ranges and expert prediction for pull / run /
serve / native decode: one ML learner (index ML, or the opt-in
`LIGHTLLAMA_ML_PREDICTOR=1` replacement), usage stats with
cross-layer transitions, and the **default-on adaptive deep index**
(`docs/model-index-deep.md`, kill switch `LIGHTLLAMA_DEEP_INDEX=0`)
as bounded counts evidence, all feeding a single EV download gate
and retention pass with one hit/waste ledger. `LIGHTLLAMA_INDEX=0`
restores header-derived ranges/predictor. Sections below that read
as design rationale are kept for the why; where they say "should",
the code is the authority. Measured index sizes are at the end.

## The idea in one paragraph

A GGUF file is self-describing: its header carries the metadata and a
tensor table (name, dims, type, offset) for every tensor, and the tensor
data blob follows at a known alignment. So the complete map of a model —
including models of 20 GB, 200 GB, or more, split across shards — can be
learned by fetching only the headers, a few megabytes, without touching
the weights. Santos's idea is to make that map a first-class, persistent
artifact: one index per model/CDN URL, stored on SSD next to the chunk
cache, recording multilevel byte ranges (model → shard → layer → tensor →
expert → row → quant block), the identity of the exact file revision it
describes (URL, revision, ETag), a critical/hot/cold classification of
every entry, and local usage statistics (how often each expert fired, and
which experts tend to fire together). Every later run then plans its
fetches from the index: demand fetches pull exactly the ranges the forward
pass needs, adjacent ranges are coalesced into fewer Range requests, and
prefetch spends spare bandwidth on the ranges history says are likely —
never on the whole file.

## Building the index: walk headers, never weights

For each shard of the model:

1. Fetch the header with Range requests, growing the window until the
   metadata KV block and the full tensor table parse. The header size is
   not known up front, so this is an incremental walk, not one fixed-size
   read. No tensor data is fetched; the walk stops at the data-blob
   offset (header end rounded up to `general.alignment`, default 32).
2. Record per tensor: name, dims, GGML type, offset relative to the data
   blob, and derived byte length from the type geometry (`ggmlTypes` in
   `dequant.go`: `elements / blockElems * blockBytes`). An unknown type
   fails the build for that tensor — its size must never be guessed,
   because every range after it would be wrong.
3. Derive the multilevel structure (below) from tensor names and dims:
   layer number (`blk.<L>.*`), role (attention, norms, router, shared
   expert, routed experts, embedding, LM head), and, for expert tensors,
   the per-expert slices.
4. Persist atomically (temp file + rename, like chunk-cache writes) under
   `~/.lightllama/index/` (i.e. `home()/index`), keyed by a hash of the
   canonical model URL set, with a format version and a checksum so a
   torn or stale-format index is detected and rebuilt, never trusted.

Split GGUFs are indexed shard by shard; each shard keeps its own URL,
ETag, and data offset, and tensor offsets are always interpreted inside
their own shard. A local GGUF file gets the same index, keyed by path,
with size/mtime (and, if cheap, a header hash) as its identity instead of
URL/ETag; its ranges are then served by local reads with zero CDN bytes.

## Multilevel ranges

The index is a tree; each level is a contiguous byte range in one shard
file, and finer levels are *computed* from stored geometry rather than
stored one by one:

| Level | Range | Stored or derived |
|---|---|---|
| Model | set of shard files | stored (URLs, revision, ETags, sizes) |
| Shard | one GGUF file | stored |
| Layer | the tensors of `blk.<L>.*` | derived (grouping; not necessarily contiguous) |
| Tensor | `dataOffset + offset`, length from type geometry | stored |
| Expert | slice `E` of an expert tensor | stored as entries, or derived from stride |
| Row | one output row: `dims[0]` contiguous elements | derived |
| Block | one quant block: `blockElems` elements, `blockBytes` bytes | derived |

Why these levels are contiguous in GGUF: `dims[0]` is the innermost
dimension, so a row of `dims[0]` elements is one contiguous run, and
routed-expert tensors are laid out with the expert as the outermost
dimension (`[in, out, n_expert]` for `ffn_gate_exps` / `ffn_up_exps` /
`ffn_down_exps`), so one expert's slice of one tensor is one contiguous
range — the property `fetchExpertSlice` already relies on. An expert's
full working set is normally three ranges (gate, up, down), in three
different tensors, not one.

Only tensor-level and expert-level entries are stored explicitly. Row and
block ranges are arithmetic: given a tensor's base offset, dims, and type
geometry, the range of row `r` or block `b` is a multiply-add. Storing
them would multiply the index size for zero information (see size
estimate below).

## Identity, revision, and invalidation

An index is only valid for the exact bytes it describes. Each shard entry
records:

- the **canonical URL** (the stable resolve URL, never a signed/redirect
  target — those expire; the redirect is re-resolved at fetch time, as
  the fetch cache already does);
- the **revision** when the host exposes one (e.g. a Hugging Face commit
  hash in the URL), so `main` moving is a different index, not a silent
  mutation;
- the **ETag** and **Content-Length** (and Last-Modified when present)
  observed while walking the header.

Revalidation is one conditional request per shard (`If-None-Match` /
`If-Range`), not a re-walk: if the ETag still matches, the index stands.
If it changed, the index is rebuilt *and* cached chunks fetched under the
old revision must not be served for the new one — chunk-cache keys should
therefore incorporate the revision/ETag hash, so stale slices become
unreachable garbage for the LRU instead of silently wrong weights. Weak
ETags (`W/"..."`) and hosts that rotate ETags per CDN edge are a real
hazard: where the ETag is weak or unstable, fall back to
revision + Content-Length + a header checksum, and say so in the index
output rather than pretending the identity is strong. `--refresh` forces
the re-walk unconditionally.

## Classification: critical / hot / cold

Every entry carries a class, used for fetch ordering, prefetch priority,
and cache-eviction protection. Class is a policy hint, never a
correctness input — a cold expert that routes is fetched on demand exactly
like a hot one.

- **Critical** — needed by (almost) every token, deterministically:
  norms, attention/SSM trunk, routers, shared experts, final norm, LM
  head. Embedding is critical as a tensor but only one row is read per
  token (see limits). Critical ranges are what `prewarm` should fetch
  first and what eviction should protect last.
- **Hot** — routed experts that local usage statistics show firing often
  for this user's traffic, plus anything the predictor currently rates
  likely. Hot is earned from observed use, not assumed from the model
  card.
- **Cold** — routed experts rarely or never observed. Cold ranges are
  fetched only on demand (or with genuinely spare bandwidth), and are the
  first eviction candidates.

Classification starts from structure (trunk = critical, routed = cold
until observed) and is then driven by the usage statistics below, with
decay so last month's workload does not pin this month's cache.

## Usage statistics and coactivation

The index is also where per-model usage lives, updated as tokens route:

- per expert: fire count, last-used token/time, and a decayed rate, so
  hot/cold reflects recent traffic;
- **coactivation**: which experts fire together — within a layer (the
  other members of a top-k set) and across layers (expert `E` in layer
  `L` predicting experts in layer `L+1`). Stored sparsely and capped
  (top-N neighbours per expert), because the full pair matrix is
  quadratic and mostly zeros;
- per tensor/range: demand hits vs. prefetch hits vs. wasted prefetches,
  feeding the same accounting `fetch_cache.go` already keeps.

These statistics drive prefetch: when the router fires a set of experts,
coactivation says what is likely to be needed next, and the predictor's
existing expected-value admission decides whether fetching it speculatively
is worth the bytes before the deadline. Statistics are a cold-start
problem by construction: a fresh index knows structure, not behaviour,
and the first tokens pay full demand latency.

**Privacy: usage statistics are local only.** They describe what the user
asks the model about, indirectly but really. They live in the index file
on the user's SSD, are never uploaded, never attached to telemetry, and
deleting the index deletes them. Any future sharing would need explicit
opt-in and aggregation; the design assumes none.

## Fetch planning: only the useful part

Given a set of needed ranges (demand) or likely ranges (prefetch), the
planner:

1. drops ranges already in the SSD chunk cache or the local model file;
2. sorts the rest by (shard, offset) and **coalesces** ranges that are
   adjacent or separated by a small gap into one Range request, when the
   gap bytes cost less than an extra request's latency — a tunable
   threshold, because on a slow link gap bytes are real money and on a
   fast, high-RTT link requests are;
3. issues the coalesced requests with bounded parallelism, demand strictly
   ahead of prefetch, singleflight-deduped against anything already in
   flight (the fetch cache's existing rule);
4. stores fetched bytes in the chunk cache under revision-scoped keys,
   with prefetch admission still forbidden from evicting demanded data.

Coalescing reduces *requests*, not bytes — except that it may deliberately
fetch gap bytes to save a round trip. The planner must account those gap
bytes honestly in its metrics, as wasted-or-useful, not hide them.

## Command specification

```
lightllama index <model> [--refresh] [--json] [--layer N]
                         [--expert L:E] [--class critical|hot|cold]
                         [--plan]
```

- `lightllama index <model>` — build the index if absent (header walk
  only), revalidate it if present, and print a summary: shards, URL /
  revision / ETag per shard, header bytes fetched, tensor / layer /
  expert entry counts, bytes by class, index file size and location,
  and how much of the critical set is already in the SSD cache.
- `--refresh` — force a full header re-walk and rebuild, ignoring the
  stored ETag; report what changed (revision, sizes, entry counts).
- `--json` — machine-readable output of whatever the other flags select;
  the schema mirrors the stored index (versioned).
- `--layer N` — restrict the listing to layer `N`: its tensors, ranges,
  classes, and cache state.
- `--expert L:E` — one expert: its gate/up/down (or architecture
  equivalent) ranges per shard, class, fire count, decayed rate, top
  coactivation neighbours, and whether each range is cached.
- `--class critical|hot|cold` — list entries of that class with totals;
  the quick answer to "what would prewarm fetch" and "what is pinning my
  cache".
- `--plan` — dry run: print the fetch plan the index implies for a cold
  start (critical set) — ranges before and after coalescing, requests,
  bytes, gap bytes, already-cached bytes — **without fetching any
  weights**. Revalidation requests are allowed; weight bytes are not.

Flags compose (`--layer 12 --class cold --json`). Unknown model, unknown
layer/expert, or a header that fails to parse are errors with the reason,
never a partial index presented as complete.

## Index size: the 30k-expert case

Take a large MoE with ~30,000 expert entries (experts × layers; e.g.
384 experts over ~60–80 layers, before counting gate/up/down separately).
Stored compactly — offset, length, class, counters, capped coactivation
neighbours — an entry is on the order of 48–64 bytes binary, so the expert
table is roughly **1.5–2 MB**; as JSON at ~200–300 bytes per entry it
would be **6–9 MB**, which is why the stored form should be compact even
if `--json` output is verbose. Capped coactivation (say 8 neighbours ×
8 bytes per expert) adds ~2 MB. Total: a few megabytes on SSD —
negligible next to the weights and the chunk cache, but not zero, and it
is exactly why row/block ranges are derived by arithmetic instead of
stored: per-block entries would be hundreds of millions.

## Honest limits

- **The router decides during the forward pass, not before it.** Which
  experts a token needs is unknown until that layer's router runs on that
  token's hidden state. The index cannot know the experts pre-token; it
  can only make the fetch, once known, immediate and minimal, and feed
  probabilistic prefetch (coactivation + predictor) that sometimes
  guesses wrong and wastes bytes. No index removes the
  route-then-fetch dependency.
- **Dense models need essentially all their tensors, every token.** For a
  dense model the index saves no weight bytes in steady state; it helps
  with ordering, cache management, resumability, and pipelining fetches
  ahead of compute, and with the two genuine exceptions — the embedding
  row for the current token and, at prefill, fetching each layer once for
  the whole prompt. Anyone expecting a dense 30B to stream like an MoE
  will be disappointed; the active-bytes floor is the model.
- **Row/block granularity only where the quant geometry aligns.** A row
  is fetchable as one range only if `dims[0]` is a multiple of the type's
  `blockElems` (256 for K-quants and IQ types, 32 for Q4_0-family) so
  rows start on block boundaries; a block is the smallest fetchable unit
  because scales/mins live inside it — there is no fetching half a block,
  and no fetching a *column* slice, which is strided across the whole
  tensor and would need thousands of tiny ranges, strictly worse than
  fetching the rows. Where geometry does not align, the index falls back
  to whole-tensor ranges and says so.
- **The header itself is megabytes.** Tokenizer vocab and merges live in
  GGUF metadata, so "headers only" still means fetching and storing a few
  MB per shard before the first token, and re-fetching them on
  `--refresh`. Small against the model, not free on a slow link.
- **ETag/revision invalidation is only as good as the host.** Weak or
  rotating ETags, a `main` revision that moves under the same URL, or a
  host that ignores conditional requests can force full re-walks or,
  worse, tempt serving stale chunks. Revision-scoped cache keys and
  header checksums mitigate; they do not make an uncooperative CDN
  trustworthy. Range support itself is assumed: a host that answers 200
  instead of 206 to a Range request breaks the whole approach for that
  model, and the index build must detect and report that, not download
  the file "to be safe".
- **Index size grows with experts × layers**, a few MB at 30k entries
  (above), plus statistics. Fine on SSD; it still has to be loaded,
  kept consistent under concurrent runs, and migrated across format
  versions.
- **The CDN latency/bytes floor is unchanged.** The index removes
  *unnecessary* bytes and *unnecessary* requests. It does not reduce the
  active bytes per token (trunk + routed experts + LM head), the round
  trip per coalesced request, or the link's bandwidth. On the slow links
  LightLlama is measured on, cold decode remains fetch-bound; the index
  makes it fetch-bound on the minimum possible bytes, which is the whole
  point — and also the ceiling.
- **Structure parsing is heuristic for unknown architectures.** Layer,
  role, and expert derivation reads tensor names and dims; a new
  architecture with different naming degrades to tensor-level entries
  (still correct ranges, worse classification and no expert slices) until
  it is taught. The index must mark such entries unclassified rather
  than guess.
- **Statistics describe the past.** Coactivation reflects the user's
  previous prompts; a topic shift makes hot cold and prefetches wasteful
  until decay catches up. Prefetch admission must keep pricing that risk
  instead of trusting the index blindly.

## How it composes with what exists

The index is the persistent map; the existing pieces stay the mechanism:
`fetch_cache.go` remains the budgeted SSD chunk store and singleflight
layer, `predictor.go` remains the probabilistic brain (the index gives it
durable coactivation data instead of only a route profile), `prewarm`
becomes "fetch the critical class, then hot, in plan order", and
`analyze`/`plan` read the same index instead of re-walking headers.
That composition is what landed: build/revalidate and the `index`
command, planner coalescing, statistics-driven classification and
prediction, each covered by tests in `cmd/lightllama/*_test.go`
(index wiring, deep index default/adaptive/benefit, EV gate,
retention). No speed claim is made from the index alone: the route
ledger (precision/coverage/wasted bytes in the metrics line) is the
measured evidence, per model and link.

## Measured on the test VM (2026-12-26)

Built from headers only (header chunk cache warm), then loaded from
SSD; no weight bytes downloaded by `index`:

| Model | Tensors | Entries (expert slices) | Index size | Critical+hot plan fetch | Row-addressed tables excluded | Requests coalesced |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | 912 | 32,400 (31,488) | 5.7 MiB | 1.20 GiB | 11.26 GiB | 759 -> 2 |
| DeepSeek V4.1 Flash | 1,043 | 47,123 (46,080) | 8.5 MiB | 5.41 GiB | 104.25 GiB | 918 -> 124 |
| Muse Glimmer 1.5 30B (dense) | 731 | 731 (0) | 239.9 KiB | 8.91 GiB | 1.08 GiB | 729 -> 2 |

Reading: the index itself is tiny next to the model; the useful-part
plan is the deterministic trunk, while embed/PLE/head tables stay
row-addressed (only touched rows fetched) and routed experts stay
cold on the CDN until the router/predictor names them. Dense
Glimmer has no cold experts: essentially everything is useful.
