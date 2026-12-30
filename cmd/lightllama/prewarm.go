package main

// Offline cache prewarming (fase 6): `lightllama prewarm <model>`.
//
// Why: a cold DeepSeek-V4.1-Flash token pays the whole deterministic
// trunk (~5.78 GB: attention, indexer, hyper-connections, routers,
// shared experts, norms — everything except routed experts) plus the
// LM head (~0.52 GB) over the CDN before it can answer, 1.5-2.5 h on
// a slow link (docs/native-engine.md). That set is router-independent:
// it is fetched for every token, in the same order, under the same
// cache keys. So it can be warmed ahead of time, resumably, with a
// byte budget per run — after which decode only pays routed experts
// (and per-token embedding/engram rows) on first use.
//
// The plan is built from the shard-merged tensor directory and uses
// the exact cache keys decode uses, or warming would store duplicates
// decode never hits:
//   - deterministic tensors: whole-tensor chunk, key as in
//     shardSet.fetchTensorRaw ("%s/%s:%s:%d:%d" repo/file:name:start:len);
//   - LM head (output.weight, or token_embd.weight when tied): the
//     row chunks of lmhead.go (lmHeadChunks: same ranges, geometry
//     and cache keys every decode path requests, 1-padded GGUF dims
//     included). Warming output.weight whole would be hundreds of
//     MB decode never reads (Glimmer: 577857280 bytes vs the 198
//     row chunks decode actually asks for).
//   - routed experts (blk.N.ffn_{gate,up,down}_exps.weight) are
//     excluded by default: router-dependent and ~200 GB of the
//     model. With --expert-trace (router choices recorded via
//     LIGHTLLAMA_EXPERT_TRACE, speed.go) the most-routed experts per
//     layer join the plan as exact expert-slice items (key as in
//     expertCacheKey), capped by --experts-per-layer; warming
//     arbitrary expert ids without routing data would spend CDN
//     bytes for a ~topK/nExpert hit chance per slice.
//   - token_embd / per_layer_token_embd are row-addressed per token /
//     per engram hash; whole-tensor warming would use a key decode
//     never requests (and PLE is 768M rows), so they are reported as
//     skipped, not warmed.
//
// Resumable: chunks land in the budgeted SSD fetch cache (atomic
// writes, exact-size validation), so an interrupted run loses at most
// the in-flight items. A manifest under home()/cache/prewarm/ records
// the plan itself (items, scope, fingerprint) and per-item completion,
// so a resumed or --offline run does not even re-fetch shard headers
// from the CDN; --refresh re-inspects. The manifest is progress
// bookkeeping, never truth: every item is re-verified against the SSD
// (stat, exact size) before it counts as done, so evicted or deleted
// chunks are simply re-fetched. Ctrl-C stops scheduling new fetches,
// lets in-flight ones land, saves the manifest and prints the summary.
//
// Bounded by design: --max-bytes caps CDN bytes fetched this run
// (already-cached bytes are free), --max-items caps fetches,
// --layers/--only narrow the plan, --dry-run prints the plan with
// zero weight traffic and --offline verifies without fetching. A plan
// that cannot fit the SSD cache budget is refused before fetching
// (it would evict its own head) unless --force. Fetches use demand
// semantics (Get), so warmed trunk is protected from prefetch
// eviction; the price is that warming may evict cold expert slices.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"os/signal"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// decodeLMHeadChunkRows is decode's LM-head row-chunk size, shared
// from lmhead.go: cache keys embed start+count, so warming any other
// size stores chunks decode never reads.
const decodeLMHeadChunkRows = lmHeadChunkRows

// prewarmManifestVersion is bumped whenever plan construction changes
// in a way a stored manifest would otherwise keep serving stale
// items. v2: LM-head items come from the shared lmhead.go chunking
// (1-padded dims); v1 manifests could hold a whole-tensor head item
// (Glimmer output.weight, 577857280 bytes) that decode never reads,
// and resuming from one would re-warm the wrong key forever. A v1
// manifest is rejected and the plan rebuilt from shard headers; the
// SSD chunks themselves stay valid and are re-verified, not refetched.
const prewarmManifestVersion = 2

const (
	prewarmKindDeterministic = "deterministic"
	prewarmKindLMHead        = "lm-head"
	prewarmKindExpert        = "expert"
)

// prewarmItem is one cache chunk to warm: a whole deterministic tensor
// or one LM-head row chunk, addressed in its owning shard.
type prewarmItem struct {
	Key      string `json:"key"`
	Name     string `json:"name"`
	Kind     string `json:"kind"`
	Shard    int    `json:"shard"`
	File     string `json:"file"`
	Start    int64  `json:"start"` // byte offset inside File
	Bytes    int64  `json:"bytes"`
	RowStart int    `json:"row_start,omitempty"` // lm-head chunks only
	RowCount int    `json:"row_count,omitempty"`
	Expert   int    `json:"expert,omitempty"` // expert slices only

	model Model // owning shard's Model (repo+file), for hfURL; not stored
	// expertRank is the trace rank of this expert in its layer
	// (0 = most routed); not stored — manifest item order carries it.
	expertRank int
}

type prewarmPlan struct {
	Model           Model
	Scope           string // normalized only/layers/chunk-rows, manifest key
	Items           []prewarmItem
	TotalBytes      int64
	DetBytes        int64
	HeadBytes       int64
	DetItems        int
	HeadItems       int
	ExpertItems     int
	ExpertBytes     int64
	SkippedExpN     int   // routed expert tensors excluded
	SkippedExpB     int64 // their bytes (never warmed)
	SkippedRowN     int   // row-addressed tensors excluded (embd/PLE)
	SkippedRowB     int64
	SkippedUnknownN int    // tensors whose GGML type cannot be sized (never guessed)
	Fingerprint     string // sha256 over item keys+sizes, hex
}

type prewarmOptions struct {
	Only        string // all | deterministic | lm-head
	LayerLo     int    // -1 = all layers
	LayerHi     int
	ChunkRows   int   // 0 = decodeLMHeadChunkRows
	MaxBytes    int64 // CDN bytes this run; 0 = unlimited
	MaxItems    int   // fetches this run; 0 = unlimited
	Concurrency int   // 0 = 4
	// InflightBytes caps total item bytes being fetched at once
	// (RAM: every fetch holds the whole item, and parallel subrange
	// assembly roughly doubles that). 0 = defaultPrewarmInflightBytes.
	// A single item larger than the cap still fetches, alone.
	InflightBytes int64
	// ExpertIDs maps layer -> probable expert ids (from a router
	// trace, most-routed first). Empty = no expert warming.
	ExpertIDs map[int][]int
	// ExpertScope identifies the trace+cap in the manifest scope, so
	// a changed trace never resumes a stale expert plan.
	ExpertScope string
	// ExpertProb maps "layer:expert" to the traced use probability
	// (share of that layer's routing records naming the expert).
	// Cold ordering/budget selection use it; absent = unknown (0.5).
	ExpertProb map[string]float64
	// Order is the plan fetch order: "cold" (default, coldplan.go:
	// certain trunk+head before traced experts, substage/LPT order)
	// or "forward" (legacy globals/layers/experts/head alphabetical).
	Order string
	// BandwidthMbps, when > 0, adds a cold-TTFT estimate for the
	// missing set to the summary (estimate only, no behaviour change
	// beyond budget-selection density).
	BandwidthMbps float64
	// BandwidthMeasured labels BandwidthMbps as measured on this
	// link (vs assumed); only affects estimate labelling.
	BandwidthMeasured bool
	// CoalesceGapBytes > 0 merges scheduled items in one file whose
	// gap is at most this into single Range fetches (sliced into the
	// exact per-item cache keys). Opt-in: gap bytes are extra CDN
	// bytes, counted in FetchedBytes and in the MaxBytes reservation.
	CoalesceGapBytes int64
	// fetchSpan fetches one coalesced span; injectable for tests.
	// nil + default fetch = fetchModelRangeSourced. Coalescing is
	// disabled when a per-item fetch is injected without fetchSpan.
	fetchSpan func(it prewarmItem, start, length int64) ([]byte, bool, error)
	DryRun    bool
	Offline   bool // verify only, fetch nothing
	Force     bool // fetch even if plan exceeds cache budget
}

// validatePrewarmOnly is the single --only check, shared by the CLI
// parser (which must reject a bad value before resolving the model,
// reading a manifest or touching the CDN) and buildPrewarmPlan.
func validatePrewarmOrder(order string) error {
	switch order {
	case "", "cold", "forward":
		return nil
	}
	return fmt.Errorf("prewarm: --order %q, want cold|forward", order)
}

// expertProbFunc adapts ExpertProb to the coldplan callback shape.
func (o prewarmOptions) expertProbFunc() func(prewarmItem) float64 {
	if len(o.ExpertProb) == 0 {
		return nil
	}
	return func(it prewarmItem) float64 {
		if p, ok := o.ExpertProb[fmt.Sprintf("%d:%d", tensorLayer(it.Name), it.Expert)]; ok {
			return p
		}
		return 0.5
	}
}

func validatePrewarmOnly(only string) error {
	switch only {
	case "", "all", prewarmKindDeterministic, prewarmKindLMHead, "experts":
		return nil
	}
	return fmt.Errorf("prewarm: --only %q, want all|deterministic|lm-head|experts", only)
}

func (o prewarmOptions) scope() string {
	only := o.Only
	if only == "" {
		only = "all"
	}
	rows := o.ChunkRows
	if rows <= 0 {
		rows = decodeLMHeadChunkRows
	}
	layers := "all"
	if o.LayerLo >= 0 {
		layers = fmt.Sprintf("%d-%d", o.LayerLo, o.LayerHi)
	}
	order := o.Order
	if order == "" {
		order = "cold"
	}
	scope := fmt.Sprintf("only=%s layers=%s rows=%d order=%s", only, layers, rows, order)
	if o.ExpertScope != "" {
		scope += " experts=" + o.ExpertScope
	}
	return scope
}

var blkLayerRe = regexp.MustCompile(`^blk\.(\d+)\.`)

func tensorLayer(name string) int {
	m := blkLayerRe.FindStringSubmatch(name)
	if m == nil {
		return -1
	}
	n, _ := strconv.Atoi(m[1])
	return n
}

// Routed-expert tensor layouts across GGUF writers: the llama.cpp
// ffn_{gate,up,down}_exps form, fused ffn_gate_up_exps and friends
// (any *_exps.weight in a block), and per-expert ffn_gate.<id>.weight.
// Shared experts (ffn_*_shexp.weight) are deterministic and must warm.
var (
	routedExpsRe      = regexp.MustCompile(`^blk\.\d+\..*_exps\.weight$`)
	routedPerExpertRe = regexp.MustCompile(`^blk\.\d+\.ffn_(gate|up|down)\.\d+\.weight$`)
)

func isRoutedExpertTensor(name string) bool {
	return expertRe.MatchString(name) || routedExpsRe.MatchString(name) ||
		routedPerExpertRe.MatchString(name)
}

// Embedding tensors are row-addressed per token: warming them whole
// would store a chunk decode never requests. Names vary by writer.
var embeddingTensors = map[string]bool{
	"token_embd.weight": true, "per_layer_token_embd.weight": true,
	"embed_tokens.weight": true, "wte.weight": true,
}

// lmHeadTensorName picks the LM head of any GGUF layout: output.weight,
// else lm_head.weight, else the (tied) embedding. "" = no head at all
// (embedding/vision/mmproj files prewarm their deterministic trunk only).
func lmHeadTensorName(set *shardSet) string {
	for _, name := range []string{"output.weight", "lm_head.weight",
		"token_embd.weight", "embed_tokens.weight", "wte.weight"} {
		if _, ok := set.tensor(name); ok {
			return name
		}
	}
	return ""
}

// buildPrewarmPlan derives the deterministic + LM-head chunk plan from
// a shard-merged tensor directory. Pure: no I/O. Default order is the
// cold first-token order (coldplan.go orderColdPrewarmItems): certain
// bytes (trunk substages layer-ascending, final norm, LM-head chunks)
// before probabilistic traced experts (trace-rank order), so a
// byte-capped partial run spends on bytes that certainly save fetch
// time. --order forward restores the legacy globals/layers/experts/
// head alphabetical order.
func buildPrewarmPlan(set *shardSet, opts prewarmOptions) (*prewarmPlan, error) {
	if set == nil || len(set.Tensors) == 0 {
		return nil, fmt.Errorf("prewarm: empty shard set")
	}
	if err := validatePrewarmOnly(opts.Only); err != nil {
		return nil, err
	}
	if err := validatePrewarmOrder(opts.Order); err != nil {
		return nil, err
	}
	only := opts.Only
	if only == "" {
		only = "all"
	}
	chunkRows := opts.ChunkRows
	if chunkRows <= 0 {
		chunkRows = decodeLMHeadChunkRows
	}
	plan := &prewarmPlan{Model: set.Model, Scope: opts.scope()}

	headName := lmHeadTensorName(set)

	type ranked struct {
		item prewarmItem
		rank int // 0 globals, 1 layers, 2 experts, 3 lm-head
	}
	var rankedItems []ranked
	for _, st := range set.Tensors {
		name := st.Tensor.Name
		size := int64(tensorBytes(st.Tensor))
		sm := set.shardModel(st.Shard)
		switch {
		case isRoutedExpertTensor(name):
			layer := tensorLayer(name)
			ids := opts.ExpertIDs[layer]
			if only == prewarmKindDeterministic || only == prewarmKindLMHead ||
				len(ids) == 0 || (opts.LayerLo >= 0 && (layer < opts.LayerLo || layer > opts.LayerHi)) {
				plan.SkippedExpN++
				plan.SkippedExpB += size
				continue
			}
			if size <= 0 {
				plan.SkippedUnknownN++
				continue
			}
			for rank, expert := range ids {
				start, slice, err := expertSliceGeometry(set.Shards[st.Shard], st.Tensor, expert)
				if err != nil {
					return nil, fmt.Errorf("prewarm: %w (expert trace does not match this model?)", err)
				}
				rankedItems = append(rankedItems, ranked{prewarmItem{
					Key:    expertCacheKey(sm, st.Tensor, expert, start, slice),
					Name:   name,
					Kind:   prewarmKindExpert,
					Shard:  st.Shard,
					File:   st.File,
					Start:  start,
					Bytes:  slice,
					Expert: expert,
					model:  sm, expertRank: rank,
				}, 2})
			}
			continue
		case headName != "" && name == headName:
			if only == prewarmKindDeterministic || only == "experts" {
				continue
			}
			if size <= 0 {
				// Unsizable head type: skip and report, never guess
				// a byte length (a wrong chunk poisons the cache).
				plan.SkippedUnknownN++
				continue
			}
			items, err := lmHeadItems(sm, st, chunkRows)
			if err != nil {
				return nil, err
			}
			for _, it := range items {
				rankedItems = append(rankedItems, ranked{it, 3})
			}
			continue
		case embeddingTensors[name]:
			plan.SkippedRowN++
			plan.SkippedRowB += size
			continue
		}
		if only == prewarmKindLMHead || only == "experts" {
			continue
		}
		if layer := tensorLayer(name); layer >= 0 && opts.LayerLo >= 0 &&
			(layer < opts.LayerLo || layer > opts.LayerHi) {
			continue
		}
		if size <= 0 {
			// One exotic tensor must not block warming the rest of
			// an arbitrary GGUF: skip it, count it, report it.
			plan.SkippedUnknownN++
			continue
		}
		start := st.absOffset()
		rank := 0
		if tensorLayer(name) >= 0 {
			rank = 1
		}
		rankedItems = append(rankedItems, ranked{prewarmItem{
			Key:   fmt.Sprintf("%s/%s:%s:%d:%d", sm.cacheID(), sm.File, name, start, size),
			Name:  name,
			Kind:  prewarmKindDeterministic,
			Shard: st.Shard,
			File:  st.File,
			Start: start,
			Bytes: size,
			model: sm,
		}, rank})
	}
	if len(rankedItems) == 0 {
		return nil, fmt.Errorf("prewarm: plan is empty for %s (only=%s layers=%d-%d)", set.Model.Name, only, opts.LayerLo, opts.LayerHi)
	}
	if opts.Order == "forward" {
		sort.SliceStable(rankedItems, func(i, j int) bool {
			a, b := rankedItems[i], rankedItems[j]
			if a.rank != b.rank {
				return a.rank < b.rank
			}
			if a.rank == 1 || a.rank == 2 {
				if la, lb := tensorLayer(a.item.Name), tensorLayer(b.item.Name); la != lb {
					return la < lb
				}
			}
			if a.item.Expert != b.item.Expert {
				return a.item.Expert < b.item.Expert
			}
			if a.item.Name != b.item.Name {
				return a.item.Name < b.item.Name
			}
			return a.item.RowStart < b.item.RowStart
		})
	} else {
		// Cold order (coldplan.go): certain trunk+final+head before
		// probabilistic traced experts; substage dependency order
		// and largest-first inside a substage; experts by trace rank.
		flat := make([]prewarmItem, len(rankedItems))
		for i, r := range rankedItems {
			flat[i] = r.item
		}
		flat = orderColdPrewarmItems(flat, opts.expertProbFunc())
		for i := range rankedItems {
			rankedItems[i].item = flat[i]
		}
	}
	h := sha256.New()
	for _, r := range rankedItems {
		plan.Items = append(plan.Items, r.item)
		plan.TotalBytes += r.item.Bytes
		if r.item.Kind == prewarmKindLMHead {
			plan.HeadBytes += r.item.Bytes
			plan.HeadItems++
		} else if r.item.Kind == prewarmKindExpert {
			plan.ExpertBytes += r.item.Bytes
			plan.ExpertItems++
		} else {
			plan.DetBytes += r.item.Bytes
			plan.DetItems++
		}
		fmt.Fprintf(h, "%s %d\n", r.item.Key, r.item.Bytes)
	}
	plan.Fingerprint = hex.EncodeToString(h.Sum(nil))
	return plan, nil
}

// lmHeadItems splits the head tensor into the row chunks decode
// requests, via the shared lmHeadChunks geometry (lmhead.go):
// 1-padded dims ([hidden vocab 1 1], Glimmer) chunk exactly like
// [hidden vocab]. Only a head whose rows are not independently
// fetchable (unaligned quant blocks, non-matrix shape) falls back
// to one whole-tensor item, matching tensorRowFetcher's
// whole-tensor fallback key.
func lmHeadItems(sm Model, st shardTensor, chunkRows int) ([]prewarmItem, error) {
	t := st.Tensor
	size := int64(tensorBytes(t))
	if size <= 0 {
		return nil, fmt.Errorf("prewarm: %s: unknown GGUF tensor type %d, cannot size chunk", t.Name, t.Type)
	}
	start := st.absOffset()
	chunks, ok := lmHeadChunks(sm, t, start, chunkRows)
	if !ok {
		return []prewarmItem{{
			Key:   fmt.Sprintf("%s/%s:%s:%d:%d", sm.cacheID(), sm.File, t.Name, start, size),
			Name:  t.Name,
			Kind:  prewarmKindLMHead,
			Shard: st.Shard,
			File:  st.File,
			Start: start,
			Bytes: size,
			model: sm,
		}}, nil
	}
	items := make([]prewarmItem, 0, len(chunks))
	for _, c := range chunks {
		items = append(items, prewarmItem{
			Key:      c.Key,
			Name:     t.Name,
			Kind:     prewarmKindLMHead,
			Shard:    st.Shard,
			File:     st.File,
			Start:    c.ByteStart,
			Bytes:    c.Bytes,
			RowStart: c.RowStart,
			RowCount: c.RowCount,
			model:    sm,
		})
	}
	return items, nil
}

// --- Manifest (resumable progress) -----------------------------------------

type prewarmManifest struct {
	Version         int              `json:"version"`
	Model           string           `json:"model"`
	Repo            string           `json:"repo"`
	File            string           `json:"file"`
	Revision        string           `json:"revision,omitempty"`
	URL             string           `json:"url,omitempty"`
	Scope           string           `json:"scope"`
	Fingerprint     string           `json:"fingerprint"`
	PlanItems       int              `json:"plan_items"`
	PlanBytes       int64            `json:"plan_bytes"`
	SkippedExpN     int              `json:"skipped_expert_tensors"`
	SkippedExpB     int64            `json:"skipped_expert_bytes"`
	SkippedRowN     int              `json:"skipped_row_addressed_tensors"`
	SkippedRowB     int64            `json:"skipped_row_addressed_bytes"`
	SkippedUnknownN int              `json:"skipped_unknown_type_tensors,omitempty"`
	Items           []prewarmItem    `json:"items"` // the plan, so resume needs no header fetch
	Done            map[string]int64 `json:"done"`  // key -> bytes, verified on disk at save time
	Complete        bool             `json:"complete"`
	UpdatedAt       string           `json:"updated_at"`
}

func prewarmManifestPath(m Model, scope string) string {
	sum := sha256.Sum256([]byte(m.cacheID() + "/" + m.File + " " + scope))
	return filepath.Join(home(), "cache", "prewarm", hex.EncodeToString(sum[:])+".json")
}

func loadPrewarmManifest(path string) (*prewarmManifest, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var man prewarmManifest
	if err := json.Unmarshal(data, &man); err != nil {
		return nil, fmt.Errorf("prewarm manifest %s corrupt: %w (rerun with --refresh)", path, err)
	}
	// Fingerprint is printed truncated to 12 chars and item sizes feed
	// byte totals/caps: a hand-edited or truncated manifest must be
	// rejected here, never panic or plan negative-byte fetches later.
	if man.Version != prewarmManifestVersion || len(man.Items) == 0 || len(man.Fingerprint) < 12 {
		return nil, fmt.Errorf("prewarm manifest %s unusable (version=%d items=%d); rerun with --refresh", path, man.Version, len(man.Items))
	}
	for _, it := range man.Items {
		if it.Key == "" || it.Bytes <= 0 {
			return nil, fmt.Errorf("prewarm manifest %s unusable (item %q bytes=%d); rerun with --refresh", path, it.Name, it.Bytes)
		}
	}
	return &man, nil
}

func savePrewarmManifest(path string, man *prewarmManifest) error {
	man.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	// Compact JSON: the manifest embeds the whole plan (thousands of
	// expert items) and is rewritten as progress lands; indenting it
	// roughly doubled marshal+write cost for a file only machines read.
	data, err := json.Marshal(man)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".prewarm-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(append(data, '\n')); err != nil {
		tmp.Close()
		os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmpName)
		return err
	}
	return os.Rename(tmpName, path)
}

// planFromManifest rebuilds a plan without touching the CDN. Item
// models are reconstructed from repo+file.
func planFromManifest(man *prewarmManifest) *prewarmPlan {
	plan := &prewarmPlan{
		Model:       Model{Name: man.Model, Repo: man.Repo, File: man.File, Revision: man.Revision, URL: man.URL},
		Scope:       man.Scope,
		Fingerprint: man.Fingerprint,
		SkippedExpN: man.SkippedExpN, SkippedExpB: man.SkippedExpB,
		SkippedRowN: man.SkippedRowN, SkippedRowB: man.SkippedRowB,
		SkippedUnknownN: man.SkippedUnknownN,
	}
	for _, it := range man.Items {
		it.model = Model{Name: man.Model, Repo: man.Repo, File: it.File, Revision: man.Revision, URL: man.URL}
		plan.Items = append(plan.Items, it)
		plan.TotalBytes += it.Bytes
		if it.Kind == prewarmKindLMHead {
			plan.HeadBytes += it.Bytes
			plan.HeadItems++
		} else if it.Kind == prewarmKindExpert {
			plan.ExpertBytes += it.Bytes
			plan.ExpertItems++
		} else {
			plan.DetBytes += it.Bytes
			plan.DetItems++
		}
	}
	return plan
}

// defaultPrewarmInflightBytes bounds prewarm RAM. Concurrency alone
// does not: DeepSeek deterministic items reach 129 MB (engram_kv), so
// --concurrency 16 held ~730 MB RSS on the VM (measured 2026-12-25)
// while the CDN plateau (~2.3 MB/s) needs nowhere near that much in
// flight. 128 MiB still overlaps several large items, each of which
// already splits into parallel subranges.
const defaultPrewarmInflightBytes = 128 << 20

// byteSem is a weighted semaphore over in-flight fetch bytes.
type byteSem struct {
	mu    sync.Mutex
	cond  *sync.Cond
	avail int64
	cap   int64
}

func newByteSem(capacity int64) *byteSem {
	s := &byteSem{avail: capacity, cap: capacity}
	s.cond = sync.NewCond(&s.mu)
	return s
}

// acquire blocks until n bytes fit; n is clamped to the capacity so
// an oversize item proceeds alone instead of deadlocking. Returns the
// amount to pass to release.
func (s *byteSem) acquire(n int64) int64 {
	if n > s.cap {
		n = s.cap
	}
	if n < 1 {
		n = 1
	}
	s.mu.Lock()
	for s.avail < n {
		s.cond.Wait()
	}
	s.avail -= n
	s.mu.Unlock()
	return n
}

func (s *byteSem) release(n int64) {
	s.mu.Lock()
	s.avail += n
	s.cond.Broadcast()
	s.mu.Unlock()
}

// --- Runner -----------------------------------------------------------------

type prewarmSummary struct {
	Model           string  `json:"model"`
	Scope           string  `json:"scope"`
	Fingerprint     string  `json:"fingerprint"`
	Manifest        string  `json:"manifest"`
	FromManifest    bool    `json:"from_manifest"`
	PlanItems       int     `json:"plan_items"`
	PlanBytes       int64   `json:"plan_bytes"`
	DetItems        int     `json:"deterministic_items"`
	DetBytes        int64   `json:"deterministic_bytes"`
	HeadItems       int     `json:"lm_head_items"`
	HeadBytes       int64   `json:"lm_head_bytes"`
	ExpertItems     int     `json:"expert_items"`
	ExpertBytes     int64   `json:"expert_bytes"`
	SkippedExpN     int     `json:"skipped_expert_tensors"`
	SkippedExpB     int64   `json:"skipped_expert_bytes"`
	SkippedRowN     int     `json:"skipped_row_addressed_tensors"`
	SkippedRowB     int64   `json:"skipped_row_addressed_bytes"`
	SkippedUnknownN int     `json:"skipped_unknown_type_tensors"`
	CachedItems     int     `json:"cached_items"` // already on SSD at scan (chunk cache or local model file)
	CachedBytes     int64   `json:"cached_bytes"`
	LocalItems      int     `json:"local_items,omitempty"` // subset of cached: in local GGUF/.part, no chunk copy needed
	LocalBytes      int64   `json:"local_bytes,omitempty"`
	FetchedItems    int     `json:"fetched_items"`  // fetched+stored this run
	FetchedBytes    int64   `json:"fetched_bytes"`  // CDN bytes this run
	DeferredItems   int     `json:"deferred_items"` // not fetched: cap/offline/dry-run/interrupt
	DeferredBytes   int64   `json:"deferred_bytes"`
	FailedItems     int     `json:"failed_items"`
	BypassedItems   int     `json:"bypassed_items"` // fetched but not stored (over budget)
	EvictedItems    int     `json:"evicted_items"`  // done, then evicted during this run (verified at end)
	EvictedBytes    int64   `json:"evicted_bytes"`
	DoneItems       int     `json:"done_items"` // cached+fetched, verified on SSD
	DoneBytes       int64   `json:"done_bytes"`
	RemainingItems  int     `json:"remaining_items"`
	RemainingBytes  int64   `json:"remaining_bytes"`
	Complete        bool    `json:"complete"`
	Interrupted     bool    `json:"interrupted"`
	DryRun          bool    `json:"dry_run"`
	Offline         bool    `json:"offline"`
	InflightBytes   int64   `json:"inflight_bytes"` // effective RAM cap
	BudgetBytes     int64   `json:"cache_budget_bytes"`
	BudgetOK        bool    `json:"budget_ok"`
	ElapsedSec      float64 `json:"elapsed_sec"`
	RateMBps        float64 `json:"rate_mb_s"` // CDN bytes / elapsed, this run
	ETASeconds      float64 `json:"eta_seconds,omitempty"`
	Concurrency     int     `json:"concurrency,omitempty"` // effective workers
	// Cold-plan reporting (coldplan.go): coalescing actually used,
	// and the missing-set TTFT estimate at --bandwidth-mbps.
	CoalesceRuns       int               `json:"coalesce_runs,omitempty"`
	CoalescedItems     int               `json:"coalesced_items,omitempty"`
	CoalesceWasteBytes int64             `json:"coalesce_waste_bytes,omitempty"`
	RequestsSaved      int               `json:"requests_saved,omitempty"`
	ColdTTFTSeconds    float64           `json:"cold_ttft_est_seconds,omitempty"`
	ColdTTFTBasis      string            `json:"cold_ttft_basis,omitempty"`
	Errors             []string          `json:"errors,omitempty"`
	Cache              fetchCacheMetrics `json:"cache"`
}

type prewarmProgress struct {
	Item         prewarmItem
	Status       string // cached | fetched | failed | bypassed
	DoneItems    int
	DoneBytes    int64
	PlanItems    int
	PlanBytes    int64
	FetchedBytes int64
	Elapsed      time.Duration
}

// verifyPresent stat-checks plan items against the cache in parallel
// (Has stats outside the cache lock), returning presence per item in
// plan order. Resume scans and final verification are otherwise
// thousands of serial stat syscalls before/after any fetching.
// Callers tally sequentially, so progress order stays deterministic.
// Hybrid: an item whose range a local GGUF/.part already covers
// (hybrid.go) is present without a chunk-cache copy — prewarming it
// would duplicate disk for zero network saving. localOnly marks
// those items (present locally, absent from the chunk cache).
func verifyPresent(cache *expertFetchCache, items []prewarmItem, promote bool) []bool {
	present, _ := verifyPresentLocal(cache, items, promote)
	return present
}

func verifyPresentLocal(cache *expertFetchCache, items []prewarmItem, promote bool) (present, localOnly []bool) {
	present = make([]bool, len(items))
	localOnly = make([]bool, len(items))
	check := func(i int) {
		it := items[i]
		if cache.HasPersisted(it.Key, it.Bytes, promote) {
			present[i] = true
			return
		}
		if localRangeAvailable(it.model, it.Start, it.Bytes) {
			present[i] = true
			localOnly[i] = true
		}
	}
	workers := 8
	if len(items) < 64 {
		workers = 1
	}
	if workers == 1 {
		for i := range items {
			check(i)
		}
		return present, localOnly
	}
	var next atomic.Int64
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				i := int(next.Add(1) - 1)
				if i >= len(items) {
					return
				}
				check(i)
			}
		}()
	}
	wg.Wait()
	return present, localOnly
}

// fillColdEstimate adds the missing-set cold TTFT estimate and
// coalescing potential to the summary. Estimate only: header and
// embedding rows are not in the prewarm plan, compute is zero, so
// this is a fetch-bound floor for the missing plan bytes, labelled
// measured-bandwidth vs assumed-bandwidth extrapolation.
func fillColdEstimate(sum *prewarmSummary, plan *prewarmPlan, missing []prewarmItem, opts prewarmOptions) {
	if opts.CoalesceGapBytes > 0 && len(missing) > 0 {
		runs := planColdCoalesce(missing, opts.CoalesceGapBytes, sum.InflightBytes)
		items, waste, saved := coldCoalesceStats(runs)
		sum.CoalesceRuns = len(runs)
		sum.CoalescedItems = items
		sum.CoalesceWasteBytes = waste
		sum.RequestsSaved = saved
	}
	if opts.BandwidthMbps <= 0 || len(missing) == 0 {
		return
	}
	miss := make(map[string]bool, len(missing))
	for _, it := range missing {
		miss[it.Key] = true
	}
	in := coldPlanFromPrewarm(plan, miss)
	in.BandwidthBps = opts.BandwidthMbps * 1e6
	in.PerConnBps = in.BandwidthBps / 4
	in.RTTSec = 0.05
	in.BandwidthMeasured = opts.BandwidthMeasured
	in.BandwidthSource = "prewarm --bandwidth-mbps; plan bytes only, no header/embed/compute"
	est := estimateColdTTFT(in, coldPlannerPolicy())
	sum.ColdTTFTSeconds = est.Seconds
	sum.ColdTTFTBasis = est.Basis
}

// runPrewarm executes a plan against a fetch cache. fetch pulls one
// item's bytes from the CDN (injectable for tests); nil = HTTP Range
// against the item's shard file. stop, when non-nil and set, stops
// scheduling new fetches (Ctrl-C); in-flight fetches land.
func runPrewarm(plan *prewarmPlan, cache *expertFetchCache, opts prewarmOptions,
	manifestPath string, fromManifest bool,
	fetch func(prewarmItem) ([]byte, error),
	stop *atomic.Bool,
	progress func(prewarmProgress)) (prewarmSummary, error) {

	start := time.Now()
	sum := prewarmSummary{
		Model: plan.Model.Name, Scope: plan.Scope, Fingerprint: plan.Fingerprint,
		Manifest: manifestPath, FromManifest: fromManifest,
		PlanItems: len(plan.Items), PlanBytes: plan.TotalBytes,
		DetItems: plan.DetItems, DetBytes: plan.DetBytes,
		HeadItems: plan.HeadItems, HeadBytes: plan.HeadBytes,
		ExpertItems: plan.ExpertItems, ExpertBytes: plan.ExpertBytes,
		SkippedExpN: plan.SkippedExpN, SkippedExpB: plan.SkippedExpB,
		SkippedRowN: plan.SkippedRowN, SkippedRowB: plan.SkippedRowB,
		SkippedUnknownN: plan.SkippedUnknownN,
		DryRun:          opts.DryRun, Offline: opts.Offline,
		InflightBytes: opts.InflightBytes,
	}
	if sum.InflightBytes <= 0 {
		sum.InflightBytes = defaultPrewarmInflightBytes
	}
	defaultFetch := fetch == nil
	if defaultFetch {
		fetch = func(it prewarmItem) ([]byte, error) {
			return fetchModelRange(it.model, it.Start, it.Bytes)
		}
	}
	readOnly := opts.DryRun || opts.Offline

	// Phase 1: verify what is already on SSD. Stat-only (Has), no
	// bytes through RAM. This is the resume: manifest or not, the
	// disk is the truth.
	done := map[string]int64{}
	var missing []prewarmItem
	present, localOnly := verifyPresentLocal(cache, plan.Items, !readOnly)
	for idx, it := range plan.Items {
		if present[idx] {
			done[it.Key] = it.Bytes
			sum.CachedItems++
			sum.CachedBytes += it.Bytes
			if localOnly[idx] {
				sum.LocalItems++
				sum.LocalBytes += it.Bytes
			}
			if progress != nil {
				progress(prewarmProgress{Item: it, Status: "cached",
					DoneItems: len(done), DoneBytes: sum.CachedBytes + sum.FetchedBytes,
					PlanItems: sum.PlanItems, PlanBytes: sum.PlanBytes,
					FetchedBytes: sum.FetchedBytes, Elapsed: time.Since(start)})
			}
		} else {
			missing = append(missing, it)
		}
	}

	// Budget gate: warming a plan that cannot coexist with the rest
	// of the cache evicts its own head (LRU) and never completes.
	metrics := cache.Metrics()
	sum.BudgetBytes = metrics.BudgetBytes
	sum.BudgetOK = metrics.BudgetBytes < 0 ||
		metrics.StoredBytes-sum.CachedBytes+plan.TotalBytes <= metrics.BudgetBytes
	if !readOnly && !sum.BudgetOK && !opts.Force {
		sum.DeferredItems = len(missing)
		for _, it := range missing {
			sum.DeferredBytes += it.Bytes
		}
		fillColdEstimate(&sum, plan, missing, opts)
		finishSummary(&sum, done, start, cache)
		return sum, fmt.Errorf("prewarm: plan %d bytes + %d other cached bytes exceeds effective cache budget %d (configured cap folded with free disk + reserve); free disk (lightllama cache prune), raise LIGHTLLAMA_CACHE_BUDGET_MB, narrow --only/--layers, or pass --force (LRU will evict warmed chunks)",
			plan.TotalBytes, metrics.StoredBytes-sum.CachedBytes, metrics.BudgetBytes)
	}

	man := &prewarmManifest{
		Version: prewarmManifestVersion, Model: plan.Model.Name, Repo: plan.Model.Repo,
		File: plan.Model.File, Revision: plan.Model.Revision, URL: plan.Model.URL,
		Scope: plan.Scope, Fingerprint: plan.Fingerprint,
		PlanItems: len(plan.Items), PlanBytes: plan.TotalBytes,
		SkippedExpN: plan.SkippedExpN, SkippedExpB: plan.SkippedExpB,
		SkippedRowN: plan.SkippedRowN, SkippedRowB: plan.SkippedRowB,
		SkippedUnknownN: plan.SkippedUnknownN,
		Items:           plan.Items,
	}
	var mu sync.Mutex // guards done/sum counters in phase 2
	var manMu sync.Mutex
	lastSave := time.Time{}
	lastSavedDone := -1
	saveManifest := func(force bool) {
		if readOnly || manifestPath == "" {
			return
		}
		manMu.Lock()
		defer manMu.Unlock()
		// The manifest is a progress aid, never truth (resume
		// re-verifies every item on SSD), so saving at most every
		// 2s — and only when completion actually changed — loses
		// nothing on interrupt: the final forced save still runs,
		// and a hard kill just re-stats a few more items. The old
		// 250ms cadence re-marshalled the whole plan 4x/second.
		if !force && time.Since(lastSave) < 2*time.Second {
			return
		}
		mu.Lock()
		if !force && len(done) == lastSavedDone {
			mu.Unlock()
			return
		}
		lastSave = time.Now()
		lastSavedDone = len(done)
		snapshot := make(map[string]int64, len(done))
		for k, v := range done {
			snapshot[k] = v
		}
		mu.Unlock()
		man.Done = snapshot
		man.Complete = len(snapshot) == len(plan.Items)
		_ = savePrewarmManifest(manifestPath, man) // progress aid; disk stays truth
	}
	saveManifest(true) // plan on disk before first fetch: interrupt-safe

	if readOnly {
		sum.DeferredItems = len(missing)
		for _, it := range missing {
			sum.DeferredBytes += it.Bytes
		}
		fillColdEstimate(&sum, plan, missing, opts)
		finishSummary(&sum, done, start, cache)
		return sum, nil
	}

	// Phase 2: fetch missing items in plan order, bounded concurrency
	// and a hard CDN byte cap for this run. Reservation happens before
	// scheduling, so the cap is never overshot by in-flight items; an
	// item that does not fit the remaining cap is deferred (a later,
	// smaller one may still fit), never partially fetched.
	// Adaptive workers: fixed 4 underused the 16-slot Range pool on
	// many-small-item plans; in-flight bytes still bound RAM.
	concurrency := coldPrewarmConcurrency(missing, opts.Concurrency)
	sum.Concurrency = concurrency
	sem := newByteSem(sum.InflightBytes)
	// Scheduling units: single items, or coalesced same-file spans
	// when --coalesce-gap is set and a span fetch is available
	// (default CDN fetch or injected fetchSpan). Reservation counts
	// span bytes (items + gap waste) against MaxBytes, so the cap
	// is never overshot by coalescing. When a cap binds and
	// coalescing is off, selectColdBudget picks by expected saved
	// time per byte (certain before probabilistic) instead of raw
	// plan order; uncapped runs keep plan (cold) order for LRU.
	type unit struct {
		items []prewarmItem
		run   *coldCoalesceRun // non-nil when coalesced span fetch
		cost  int64            // CDN bytes reserved (span or item)
	}
	var units []unit
	coalesce := opts.CoalesceGapBytes > 0 && (defaultFetch || opts.fetchSpan != nil)
	if coalesce {
		runs := planColdCoalesce(missing, opts.CoalesceGapBytes, sum.InflightBytes)
		planIndex := make(map[string]int, len(plan.Items))
		for i, it := range plan.Items {
			planIndex[it.Key] = i
		}
		sort.SliceStable(runs, func(i, j int) bool {
			// Run priority = earliest plan (cold-order) item inside.
			mi, mj := len(plan.Items), len(plan.Items)
			for _, it := range runs[i].Items {
				if planIndex[it.Key] < mi {
					mi = planIndex[it.Key]
				}
			}
			for _, it := range runs[j].Items {
				if planIndex[it.Key] < mj {
					mj = planIndex[it.Key]
				}
			}
			return mi < mj
		})
		var reserved int64
		scheduledItems := 0
		for i := range runs {
			r := &runs[i]
			cost := r.End - r.Start
			if opts.MaxItems > 0 && scheduledItems+len(r.Items) > opts.MaxItems {
				continue
			}
			if opts.MaxBytes > 0 && reserved+cost > opts.MaxBytes {
				continue // a later, smaller run may fit
			}
			units = append(units, unit{items: r.Items, run: r, cost: cost})
			reserved += cost
			scheduledItems += len(r.Items)
		}
	} else {
		var missingBytes int64
		for _, it := range missing {
			missingBytes += it.Bytes
		}
		capBinds := (opts.MaxBytes > 0 && missingBytes > opts.MaxBytes) ||
			(opts.MaxItems > 0 && len(missing) > opts.MaxItems)
		var scheduled []prewarmItem
		if capBinds {
			bw := opts.BandwidthMbps * 1e6
			sel := selectColdBudget(missing, opts.MaxBytes, opts.MaxItems,
				bw, 0.05, opts.expertProbFunc())
			scheduled = sel.Items
		} else {
			scheduled = missing
		}
		for _, it := range scheduled {
			units = append(units, unit{items: []prewarmItem{it}, cost: it.Bytes})
		}
	}
	attempted := map[string]bool{}
	doneBytes := sum.CachedBytes
	record := func(it prewarmItem, status string, err error) {
		mu.Lock()
		attempted[it.Key] = true
		switch status {
		case "fetched":
			done[it.Key] = it.Bytes
			doneBytes += it.Bytes
			sum.FetchedItems++
			sum.FetchedBytes += it.Bytes
		case "cached": // raced with another writer; still done, free
			done[it.Key] = it.Bytes
			doneBytes += it.Bytes
			sum.CachedItems++
			sum.CachedBytes += it.Bytes
		case "bypassed":
			sum.BypassedItems++
			sum.FetchedBytes += it.Bytes // CDN bytes were spent
			if len(sum.Errors) < 10 {
				sum.Errors = append(sum.Errors, fmt.Sprintf("%s: fetched %d bytes but not stored (over cache budget)", it.Name, it.Bytes))
			}
		case "failed":
			sum.FailedItems++
			if len(sum.Errors) < 10 {
				sum.Errors = append(sum.Errors, fmt.Sprintf("%s: %v", it.Name, err))
			}
		}
		p := prewarmProgress{Item: it, Status: status,
			DoneItems: len(done), DoneBytes: doneBytes,
			PlanItems: sum.PlanItems, PlanBytes: sum.PlanBytes,
			FetchedBytes: sum.FetchedBytes, Elapsed: time.Since(start)}
		mu.Unlock()
		if progress != nil {
			progress(p)
		}
		saveManifest(false)
	}
	recordOne := func(item prewarmItem, hit bool, err error) {
		switch {
		case err != nil:
			record(item, "failed", err)
		case hit:
			record(item, "cached", nil)
		case cache.HasPersisted(item.Key, item.Bytes, false) || cache.storePendingKey(item.Key):
			// Async store still writing: fetched, and the final
			// verification below (after FlushStores) is the truth.
			record(item, "fetched", nil)
		default:
			record(item, "bypassed", nil)
		}
	}
	var nextItem atomic.Int64
	var wg sync.WaitGroup
	for w := 0; w < concurrency; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				if stop != nil && stop.Load() {
					return
				}
				i := int(nextItem.Add(1) - 1)
				if i >= len(units) {
					return
				}
				u := units[i]
				held := sem.acquire(u.cost)
				if stop != nil && stop.Load() {
					sem.release(held)
					return // reserved but never attempted: deferred
				}
				if u.run != nil && len(u.items) > 1 {
					// One Range for the span, sliced into exact
					// per-item cache keys. Gap waste was reserved
					// against MaxBytes and is added to FetchedBytes.
					spanFetch := opts.fetchSpan
					if spanFetch == nil {
						spanFetch = func(it prewarmItem, start, length int64) ([]byte, bool, error) {
							return fetchModelRangeSourced(it.model, start, length)
						}
					}
					data, local, err := spanFetch(u.items[0], u.run.Start, u.run.End-u.run.Start)
					if err == nil && int64(len(data)) != u.run.End-u.run.Start {
						err = fmt.Errorf("coalesced span %s [%d,%d): got %d bytes",
							u.run.File, u.run.Start, u.run.End, len(data))
					}
					if err != nil {
						for _, item := range u.items {
							record(item, "failed", err)
						}
					} else {
						if !local && u.run.WasteBytes > 0 {
							mu.Lock()
							sum.FetchedBytes += u.run.WasteBytes
							sum.CoalesceWasteBytes += u.run.WasteBytes
							mu.Unlock()
						}
						mu.Lock()
						sum.CoalesceRuns++
						sum.CoalescedItems += len(u.items)
						sum.RequestsSaved += len(u.items) - 1
						mu.Unlock()
						for _, item := range u.items {
							off := item.Start - u.run.Start
							slice := append([]byte(nil), data[off:off+item.Bytes]...)
							_, hit, gerr := cache.GetSourced(item.Key, item.Bytes,
								func() ([]byte, bool, error) { return slice, local, nil })
							recordOne(item, hit, gerr)
						}
					}
					sem.release(held)
					continue
				}
				item := u.items[0]
				var hit bool
				var err error
				if defaultFetch {
					// Hybrid-sourced: local bytes are a hit and are
					// never duplicated into the chunk cache.
					_, hit, err = cache.GetSourced(item.Key, item.Bytes, func() ([]byte, bool, error) {
						return fetchModelRangeSourced(item.model, item.Start, item.Bytes)
					})
				} else {
					_, hit, err = cache.Get(item.Key, item.Bytes, func() ([]byte, error) {
						return fetch(item)
					})
				}
				sem.release(held)
				recordOne(item, hit, err)
			}
		}()
	}
	wg.Wait()
	cache.FlushStores() // async chunk writes land before verifying
	if stop != nil && stop.Load() {
		sum.Interrupted = true
	}
	// Final verification: an item counted done at fetch time may have
	// been evicted by later fetches (over-budget --force, or another
	// writer). Complete must mean "on SSD now", so re-stat every done
	// item and demote evicted ones before summary/manifest.
	present = verifyPresent(cache, plan.Items, false)
	for idx, it := range plan.Items {
		if _, ok := done[it.Key]; ok && !present[idx] {
			delete(done, it.Key)
			sum.EvictedItems++
			sum.EvictedBytes += it.Bytes
		}
	}
	// Deferred = missing and never attempted this run (cap, max-items
	// or interrupt). Failed/bypassed have their own buckets.
	for _, it := range missing {
		if !attempted[it.Key] {
			sum.DeferredItems++
			sum.DeferredBytes += it.Bytes
		}
	}
	saveManifest(true)
	if opts.BandwidthMbps > 0 {
		runs, items, waste, saved := sum.CoalesceRuns, sum.CoalescedItems,
			sum.CoalesceWasteBytes, sum.RequestsSaved
		fillColdEstimate(&sum, plan, missing, opts)
		if runs > 0 { // actuals beat potential
			sum.CoalesceRuns, sum.CoalescedItems = runs, items
			sum.CoalesceWasteBytes, sum.RequestsSaved = waste, saved
		}
	}
	finishSummary(&sum, done, start, cache)
	if sum.FailedItems > 0 {
		return sum, fmt.Errorf("prewarm: %d item(s) failed (first: %s); rerun to resume", sum.FailedItems, sum.Errors[0])
	}
	return sum, nil
}

func finishSummary(sum *prewarmSummary, done map[string]int64, start time.Time, cache *expertFetchCache) {
	sum.DoneItems = len(done)
	for _, b := range done {
		sum.DoneBytes += b
	}
	sum.RemainingItems = sum.PlanItems - sum.DoneItems
	sum.RemainingBytes = sum.PlanBytes - sum.DoneBytes
	sum.Complete = sum.RemainingItems == 0
	sum.ElapsedSec = time.Since(start).Seconds()
	if sum.ElapsedSec > 0 && sum.FetchedBytes > 0 {
		sum.RateMBps = float64(sum.FetchedBytes) / 1e6 / sum.ElapsedSec
		if sum.RemainingBytes > 0 {
			sum.ETASeconds = float64(sum.RemainingBytes) / (sum.RateMBps * 1e6)
		}
	}
	sum.Cache = cache.Metrics()
}

// loadExpertTrace reads router choices recorded with
// LIGHTLLAMA_EXPERT_TRACE (one JSON object per line:
// {"layer":L,"experts":[...]}; speed.go) and returns, per layer, the
// perLayer most-routed expert ids (recency-weighted frequency desc,
// id asc on ties; perLayer <= 0 keeps all). Later records weigh up
// to 2x the earliest: routing drifts with topic/session, so the
// tail of the trace predicts the next run better than its head.
// The returned scope string hashes the
// trace bytes + cap for the manifest scope, so editing the trace or
// changing the cap rebuilds the plan instead of resuming a stale one.
func loadExpertTrace(path string, perLayer int) (map[int][]int, string, error) {
	ids, _, scope, err := loadExpertTraceProbs(path, perLayer)
	return ids, scope, err
}

// loadExpertTraceProbs is loadExpertTrace plus per-expert use
// probabilities ("layer:expert" -> recency-weighted share of that
// layer's routing records naming the expert), for cold ordering and
// byte-budget selection. Probabilities are trace estimates, not
// guarantees: a new topic routes differently.
func loadExpertTraceProbs(path string, perLayer int) (map[int][]int, map[string]float64, string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, "", fmt.Errorf("prewarm: expert trace: %w", err)
	}
	lines := strings.Split(string(data), "\n")
	nonEmpty := 0
	for _, line := range lines {
		if strings.TrimSpace(line) != "" {
			nonEmpty++
		}
	}
	freq := map[int]map[int]float64{}
	layerWeight := map[int]float64{}
	seen := 0
	for i, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		seen++
		weight := 1.0
		if nonEmpty > 1 {
			weight = 1.0 + float64(seen-1)/float64(nonEmpty-1)
		}
		var rec struct {
			Layer   int   `json:"layer"`
			Experts []int `json:"experts"`
		}
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			return nil, nil, "", fmt.Errorf("prewarm: expert trace %s line %d: %w", path, i+1, err)
		}
		if rec.Layer < 0 {
			return nil, nil, "", fmt.Errorf("prewarm: expert trace %s line %d: layer %d", path, i+1, rec.Layer)
		}
		if freq[rec.Layer] == nil {
			freq[rec.Layer] = map[int]float64{}
		}
		layerWeight[rec.Layer] += weight
		for _, e := range rec.Experts {
			if e < 0 {
				return nil, nil, "", fmt.Errorf("prewarm: expert trace %s line %d: expert %d", path, i+1, e)
			}
			freq[rec.Layer][e] += weight
		}
	}
	if len(freq) == 0 {
		return nil, nil, "", fmt.Errorf("prewarm: expert trace %s has no routing records (run the model with LIGHTLLAMA_EXPERT_TRACE=%s first)", path, path)
	}
	ids := map[int][]int{}
	probs := map[string]float64{}
	for layer, counts := range freq {
		ranked := make([]int, 0, len(counts))
		for e := range counts {
			ranked = append(ranked, e)
		}
		sort.Slice(ranked, func(i, j int) bool {
			if counts[ranked[i]] != counts[ranked[j]] {
				return counts[ranked[i]] > counts[ranked[j]]
			}
			return ranked[i] < ranked[j]
		})
		if perLayer > 0 && len(ranked) > perLayer {
			ranked = ranked[:perLayer]
		}
		ids[layer] = ranked
		for _, e := range ranked {
			if layerWeight[layer] > 0 {
				probs[fmt.Sprintf("%d:%d", layer, e)] = counts[e] / layerWeight[layer]
			}
		}
	}
	sum := sha256.Sum256(data)
	scope := fmt.Sprintf("%s:%d", hex.EncodeToString(sum[:8]), perLayer)
	return ids, probs, scope, nil
}

// --- CLI --------------------------------------------------------------------

func formatBytes(n int64) string {
	switch {
	case n >= 1<<30:
		return fmt.Sprintf("%.2f GiB", float64(n)/(1<<30))
	case n >= 1<<20:
		return fmt.Sprintf("%.1f MiB", float64(n)/(1<<20))
	case n >= 1<<10:
		return fmt.Sprintf("%.1f KiB", float64(n)/(1<<10))
	default:
		return fmt.Sprintf("%d B", n)
	}
}

// parseByteSize accepts plain bytes or a suffix: B, KB/MB/GB (decimal),
// K/M/G and KiB/MiB/GiB (binary).
func parseByteSize(s string) (int64, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, fmt.Errorf("empty size")
	}
	upper := strings.ToUpper(s)
	mult := float64(1)
	for _, suf := range []struct {
		name string
		mult float64
	}{
		{"KIB", 1 << 10}, {"MIB", 1 << 20}, {"GIB", 1 << 30},
		{"KB", 1e3}, {"MB", 1e6}, {"GB", 1e9},
		{"K", 1 << 10}, {"M", 1 << 20}, {"G", 1 << 30}, {"B", 1},
	} {
		if strings.HasSuffix(upper, suf.name) {
			mult = suf.mult
			s = strings.TrimSpace(s[:len(s)-len(suf.name)])
			break
		}
	}
	v, err := strconv.ParseFloat(s, 64)
	// ParseFloat accepts NaN/Inf, and float->int64 conversion of an
	// out-of-range value is implementation-defined: reject both
	// instead of turning them into a bogus byte cap.
	if err != nil || v < 0 || math.IsNaN(v) || math.IsInf(v, 0) || v*mult > math.MaxInt64 {
		return 0, fmt.Errorf("invalid size %q", s)
	}
	return int64(v * mult), nil
}

func parseLayerRange(s string) (lo, hi int, err error) {
	parts := strings.Split(s, "-")
	if len(parts) == 1 {
		lo, err = strconv.Atoi(strings.TrimSpace(parts[0]))
		return lo, lo, err
	}
	if len(parts) != 2 {
		return 0, 0, fmt.Errorf("invalid --layers %q, want A or A-B", s)
	}
	if lo, err = strconv.Atoi(strings.TrimSpace(parts[0])); err != nil {
		return 0, 0, fmt.Errorf("invalid --layers %q", s)
	}
	if hi, err = strconv.Atoi(strings.TrimSpace(parts[1])); err != nil || hi < lo || lo < 0 {
		return 0, 0, fmt.Errorf("invalid --layers %q", s)
	}
	return lo, hi, nil
}

const prewarmUsage = `Usage: lightllama prewarm <model|owner/repo:file.gguf|URL> [flags]
Warm the deterministic trunk + LM-head row chunks into the SSD cache
ahead of time (resumable; routed experts stay on CDN until routed,
unless --expert-trace names the probable ones).
  --only all|deterministic|lm-head|experts   plan scope (default all)
  --expert-trace FILE                router trace (LIGHTLLAMA_EXPERT_TRACE
                                     output); warm its most-routed experts
  --experts-per-layer N              cap traced experts/layer (default 8)
  --layers A-B                       deterministic layers only (globals kept)
  --max-bytes SIZE                   cap CDN bytes this run (e.g. 500MB, 2GiB)
  --max-items N                      cap fetches this run
  --concurrency N                    parallel fetches (default adaptive 8-16
                                     by item size, max 16; RAM bounded by
                                     --inflight-bytes)
  --order cold|forward               fetch order (default cold: certain
                                     trunk+head before traced experts)
  --bandwidth-mbps N                 report missing-set cold TTFT floor
                                     estimate at N MB/s (extrapolation)
  --bandwidth-measured               label --bandwidth-mbps as measured
  --coalesce-gap SIZE                merge same-file items with gap <= SIZE
                                     into one Range fetch (default 64KiB,
                                     0 disables; gap waste counted)
  --inflight-bytes SIZE              cap item bytes fetched at once, i.e.
                                     prewarm RAM (default 128MiB)
  --chunk-rows N                     LM-head rows/chunk (default 1024 = decode)
  --dry-run                          print plan + cached state, fetch nothing
  --offline                          verify cached state, fetch nothing
  --refresh                          re-inspect shard headers (ignore manifest plan)
  --force                            fetch even if plan exceeds cache budget
  --json                             JSON progress (stderr) + summary (stdout)
Rerun the same command to resume; Ctrl-C stops cleanly after in-flight items.`

func runPrewarmCommand(args []string, stdout, stderr io.Writer) error {
	opts := prewarmOptions{Only: "all", LayerLo: -1, LayerHi: -1, CoalesceGapBytes: 64 << 10}
	var modelName string
	var expertTrace string
	expertsPerLayer := 0
	refresh, asJSON := false, false
	for i := 0; i < len(args); i++ {
		a := args[i]
		// Accept --flag=value as well as --flag value.
		flag, inlineVal, hasInline := a, "", false
		if strings.HasPrefix(a, "--") {
			if name, val, ok := strings.Cut(a, "="); ok {
				flag, inlineVal, hasInline = name, val, true
			}
		}
		next := func() (string, error) {
			if hasInline {
				return inlineVal, nil
			}
			if i+1 >= len(args) {
				return "", fmt.Errorf("prewarm: %s needs a value", flag)
			}
			i++
			return args[i], nil
		}
		// boolFlag resolves a boolean flag, honouring --flag=true/false.
		boolFlag := func(dst *bool) error {
			if !hasInline {
				*dst = true
				return nil
			}
			v, err := strconv.ParseBool(inlineVal)
			if err != nil {
				return fmt.Errorf("prewarm: %s %q, want true|false", flag, inlineVal)
			}
			*dst = v
			return nil
		}
		intFlag := func(dst *int) error {
			v, err := next()
			if err != nil {
				return err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return fmt.Errorf("prewarm: %s %q, want an integer >= 0", flag, v)
			}
			if n < 0 {
				return fmt.Errorf("prewarm: %s must be >= 0, got %d", flag, n)
			}
			*dst = n
			return nil
		}
		var err error
		switch flag {
		case "--help", "-h", "help":
			fmt.Fprintln(stdout, prewarmUsage)
			return nil
		case "--only":
			// Validate now, while parsing: a bad --only must fail
			// before the model is resolved, a manifest is read or
			// any shard header is fetched from the CDN.
			if opts.Only, err = next(); err == nil {
				if opts.Only == "" {
					err = fmt.Errorf("prewarm: --only needs a value, want all|deterministic|lm-head|experts")
				} else {
					err = validatePrewarmOnly(opts.Only)
				}
			}
		case "--layers":
			var v string
			if v, err = next(); err == nil {
				opts.LayerLo, opts.LayerHi, err = parseLayerRange(v)
			}
		case "--max-bytes":
			var v string
			if v, err = next(); err == nil {
				if opts.MaxBytes, err = parseByteSize(v); err != nil {
					err = fmt.Errorf("prewarm: --max-bytes %q, want a size like 500MB or 2GiB", v)
				}
			}
		case "--expert-trace":
			expertTrace, err = next()
		case "--experts-per-layer":
			err = intFlag(&expertsPerLayer)
		case "--max-items":
			err = intFlag(&opts.MaxItems)
		case "--concurrency":
			err = intFlag(&opts.Concurrency)
		case "--inflight-bytes":
			var v string
			if v, err = next(); err == nil {
				if opts.InflightBytes, err = parseByteSize(v); err != nil || opts.InflightBytes <= 0 {
					err = fmt.Errorf("prewarm: --inflight-bytes %q, want a positive size like 64MiB", v)
				}
			}
		case "--order":
			if opts.Order, err = next(); err == nil {
				err = validatePrewarmOrder(opts.Order)
				if opts.Order == "" {
					err = fmt.Errorf("prewarm: --order needs a value, want cold|forward")
				}
			}
		case "--bandwidth-mbps":
			var v string
			if v, err = next(); err == nil {
				var f float64
				if f, err = strconv.ParseFloat(v, 64); err != nil || f <= 0 || math.IsNaN(f) || math.IsInf(f, 0) {
					err = fmt.Errorf("prewarm: --bandwidth-mbps %q, want a positive number", v)
				} else {
					opts.BandwidthMbps = f
				}
			}
		case "--bandwidth-measured":
			err = boolFlag(&opts.BandwidthMeasured)
		case "--coalesce-gap":
			var v string
			if v, err = next(); err == nil {
				if opts.CoalesceGapBytes, err = parseByteSize(v); err != nil {
					err = fmt.Errorf("prewarm: --coalesce-gap %q, want a size like 64KiB", v)
				}
			}
		case "--chunk-rows":
			err = intFlag(&opts.ChunkRows)
		case "--dry-run":
			err = boolFlag(&opts.DryRun)
		case "--offline":
			err = boolFlag(&opts.Offline)
		case "--refresh":
			err = boolFlag(&refresh)
		case "--force":
			err = boolFlag(&opts.Force)
		case "--json":
			err = boolFlag(&asJSON)
		default:
			if strings.HasPrefix(a, "-") {
				return fmt.Errorf("prewarm: unknown flag %q\n%s", a, prewarmUsage)
			}
			if modelName != "" {
				return fmt.Errorf("prewarm: one model at a time (%q and %q)", modelName, a)
			}
			modelName = a
		}
		if err != nil {
			return err
		}
	}
	// Probable experts need routing data: refuse to guess ids.
	// Validated before model resolution, like every other flag error.
	if expertTrace == "" && (opts.Only == "experts" || expertsPerLayer > 0) {
		return fmt.Errorf("prewarm: --only \"experts\" / --experts-per-layer need --expert-trace FILE (record one with LIGHTLLAMA_EXPERT_TRACE=FILE lightllama run ...)")
	}
	if modelName == "" {
		return fmt.Errorf("prewarm: model required\n%s", prewarmUsage)
	}
	if expertTrace != "" {
		if expertsPerLayer <= 0 {
			expertsPerLayer = 8
		}
		var terr error
		if opts.ExpertIDs, opts.ExpertProb, opts.ExpertScope, terr = loadExpertTraceProbs(expertTrace, expertsPerLayer); terr != nil {
			return terr
		}
	}
	m, err := resolve(modelName)
	if err != nil {
		return err
	}
	manifestPath := prewarmManifestPath(m, opts.scope())

	// Resume from the manifest plan when present: no shard-header CDN
	// traffic, works fully offline. --refresh forces re-inspection
	// (e.g. the upstream file changed).
	var plan *prewarmPlan
	fromManifest := false
	if !refresh {
		// The path hashes repo+file+scope, but a copied/hand-edited
		// manifest could still describe another model or scope: only
		// resume from one that matches this exact request, otherwise
		// fall through and rebuild the plan from shard headers.
		if man, merr := loadPrewarmManifest(manifestPath); merr == nil &&
			man.Repo == m.Repo && man.File == m.File && man.Revision == m.Revision &&
			man.URL == m.URL && man.Scope == opts.scope() {
			plan = planFromManifest(man)
			plan.Model.Name = m.Name
			fromManifest = true
		}
	}
	if plan == nil {
		set, serr := inspectShardModel(m)
		if serr != nil {
			return serr
		}
		if plan, err = buildPrewarmPlan(set, opts); err != nil {
			return err
		}
	}
	if opts.ChunkRows > 0 && opts.ChunkRows != decodeLMHeadChunkRows && !asJSON {
		fmt.Fprintf(stderr, "warning: --chunk-rows %d != decode's %d; warmed LM-head chunks will not be hit by decode\n",
			opts.ChunkRows, decodeLMHeadChunkRows)
	}
	if !asJSON {
		src := "CDN headers"
		if fromManifest {
			src = "manifest (no header fetch; --refresh re-inspects)"
		}
		fmt.Fprintf(stderr, "prewarm %s scope=%q plan=%d items %s (deterministic %d/%s + experts %d/%s + lm-head %d/%s) skipped experts=%d/%s row-addressed=%d/%s unknown-type=%d source=%s\n",
			m.Name, plan.Scope, len(plan.Items), formatBytes(plan.TotalBytes),
			plan.DetItems, formatBytes(plan.DetBytes), plan.ExpertItems, formatBytes(plan.ExpertBytes),
			plan.HeadItems, formatBytes(plan.HeadBytes),
			plan.SkippedExpN, formatBytes(plan.SkippedExpB),
			plan.SkippedRowN, formatBytes(plan.SkippedRowB), plan.SkippedUnknownN, src)
		if opts.MaxBytes > 0 {
			fmt.Fprintf(stderr, "cap: at most %s CDN this run; rerun to resume\n", formatBytes(opts.MaxBytes))
		}
	}

	var stop atomic.Bool
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt)
	defer signal.Stop(sigCh)
	go func() {
		if _, ok := <-sigCh; ok {
			stop.Store(true)
			if !asJSON {
				fmt.Fprintln(stderr, "\ninterrupt: finishing in-flight items, then stopping (rerun to resume)")
			}
		}
	}()

	var progMu sync.Mutex
	lastPrint := time.Time{}
	progress := func(p prewarmProgress) {
		// Live `lightllama top` progress (bytes + rough ETA at the
		// measured fetch rate; cached bytes make it an upper bound).
		eta := 0.0
		if p.Elapsed > 0 && p.FetchedBytes > 0 && p.PlanBytes > p.DoneBytes {
			eta = float64(p.PlanBytes-p.DoneBytes) /
				(float64(p.FetchedBytes) / p.Elapsed.Seconds())
		}
		telemetrySetModel(plan.Model, "")
		telemetrySetPhase("prewarm")
		telemetrySetProgress(p.DoneBytes, p.PlanBytes, "bytes", eta)
		progMu.Lock()
		defer progMu.Unlock()
		if asJSON {
			data, _ := json.Marshal(map[string]any{
				"event": "progress", "item": p.Item.Name, "kind": p.Item.Kind,
				"status": p.Status, "item_bytes": p.Item.Bytes,
				"done_items": p.DoneItems, "plan_items": p.PlanItems,
				"done_bytes": p.DoneBytes, "plan_bytes": p.PlanBytes,
				"fetched_bytes": p.FetchedBytes,
				"elapsed_sec":   p.Elapsed.Seconds(),
			})
			fmt.Fprintln(stderr, string(data))
			return
		}
		now := time.Now()
		if p.Status == "cached" && now.Sub(lastPrint) < 500*time.Millisecond && p.DoneItems < p.PlanItems {
			return // scan of a warm cache would flood; summary has totals
		}
		lastPrint = now
		pct := 0.0
		if p.PlanBytes > 0 {
			pct = 100 * float64(p.DoneBytes) / float64(p.PlanBytes)
		}
		rate := ""
		if p.Elapsed > 0 && p.FetchedBytes > 0 {
			rate = fmt.Sprintf(" %.2f MB/s", float64(p.FetchedBytes)/1e6/p.Elapsed.Seconds())
		}
		fmt.Fprintf(stderr, "[%d/%d %5.1f%%] %s %s %s%s\n",
			p.DoneItems, p.PlanItems, pct, p.Status, p.Item.Name, formatBytes(p.Item.Bytes), rate)
	}

	sum, runErr := runPrewarm(plan, defaultExpertFetchCache(), opts,
		manifestPath, fromManifest, nil, &stop, progress)
	if asJSON {
		data, _ := json.MarshalIndent(sum, "", "  ")
		fmt.Fprintln(stdout, string(data))
	} else {
		state := "incomplete (rerun to resume)"
		if sum.Complete {
			state = "complete"
		}
		if sum.Interrupted {
			state += ", interrupted"
		}
		fmt.Fprintf(stdout, "prewarm %s: %s done=%d/%d items %s/%s cached=%d/%s fetched=%d/%s deferred=%d/%s failed=%d bypassed=%d elapsed=%.1fs rate=%.2fMB/s",
			sum.Model, state, sum.DoneItems, sum.PlanItems,
			formatBytes(sum.DoneBytes), formatBytes(sum.PlanBytes),
			sum.CachedItems, formatBytes(sum.CachedBytes),
			sum.FetchedItems, formatBytes(sum.FetchedBytes),
			sum.DeferredItems, formatBytes(sum.DeferredBytes),
			sum.FailedItems, sum.BypassedItems+sum.EvictedItems, sum.ElapsedSec, sum.RateMBps)
		if sum.ETASeconds > 0 {
			fmt.Fprintf(stdout, " eta=%.0fs", sum.ETASeconds)
		}
		if sum.ColdTTFTSeconds > 0 {
			fmt.Fprintf(stdout, " cold_ttft_floor_est=%.0fs basis=%q", sum.ColdTTFTSeconds, sum.ColdTTFTBasis)
		}
		if sum.CoalesceRuns > 0 {
			fmt.Fprintf(stdout, " coalesce_runs=%d requests_saved=%d waste=%s",
				sum.CoalesceRuns, sum.RequestsSaved, formatBytes(sum.CoalesceWasteBytes))
		}
		fmt.Fprintf(stdout, "\nmanifest=%s fingerprint=%s budget_ok=%v cache_entries=%d cache_stored=%s cache_cdn_bytes=%d\n",
			sum.Manifest, sum.Fingerprint[:min(12, len(sum.Fingerprint))], sum.BudgetOK,
			sum.Cache.Entries, formatBytes(sum.Cache.StoredBytes), sum.Cache.CDNBytes)
		for _, e := range sum.Errors {
			fmt.Fprintln(stderr, "error:", e)
		}
	}
	return runErr
}
