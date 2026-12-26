package main

// Deep/dense model index: a bounded in-RAM materialisation of what
// the shallow SSD index (modelindex.go) deliberately derives or
// caps — dense expert transition and previous-token persistence
// matrices, per-topic expert profiles and per-conversation expert
// EMA, all learned online from actual routings. Design, cost/benefit
// and honest limits: docs/model-index-deep.md.
//
// Contract (Santos, 2026-12-26: useful by default, not a poor
// opt-in):
//   - DEFAULT ON, adaptive, kill switch first. Unset or
//     1/on/true/yes enables it; 0/off/false/no (or an unparsable
//     value: fail closed) disables it and buildDeepIndex allocates
//     nothing. LIGHTLLAMA_DEEP_INDEX=0 restores exactly the
//     no-deep-evidence route; LIGHTLLAMA_INDEX=0 disables the whole
//     index wiring, deep included. Built lazily on first
//     generation/record/predict, never on pull.
//   - Hard RAM ceiling 200 MiB (LIGHTLLAMA_DEEP_INDEX_MB, clamped to
//     [0,200], 0 = kill switch), further capped adaptively by
//     adaptDeepIndexConfig: at most RAM/32 on machines whose RAM is
//     known, and off entirely for dense models (no routed experts =>
//     deep evidence cannot feed prediction; RAM stays with KV).
//     The ceiling is not a target: accounting counts slice
//     capacities, allocation is planned before it happens, and a
//     component that does not fit is degraded or dropped (recorded
//     in the build report), never allocated over budget. A small
//     model is never padded up to the budget.
//   - Useful bytes only. The default (route) profile materialises
//     only components that feed the single prediction route in
//     index_wiring.go: fire/geometry, transitions, previous-token
//     persistence, topics, conversation EMA and the mixer state.
//     Components the route does not feed — quant-block heat/
//     presence, row tables, coactivation (needs already-known
//     experts of the target layer), hashed token counts (token id
//     is not threaded to the wiring layer), plan-cache reserve and
//     all-matrix rows — consume ZERO bytes by default and are
//     listed as skipped in the report. Each is an explicit opt-in
//     (LIGHTLLAMA_DEEP_INDEX_BLOCKS/ROWS/COACT/PLANS/ALL_ROWS=1,
//     LIGHTLLAMA_DEEP_INDEX_TOKEN_BUCKETS=n) for library use.
//   - Read-only over *modelIndex. Learned data already in the
//     shallow index (UseCount, Coactive, Prob, Topic) seeds the
//     dense matrices at build.
//   - Policy hint only, like heat classes: a wrong prediction
//     wastes prefetch bytes, it can never change output. Presence
//     bits are advisory cache state, not proof bytes are on SSD.

import (
	"fmt"
	"hash/fnv"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
)

// deepIndexMaxBudgetBytes is the hard ceiling whatever the env says:
// ~200 MB of RAM is the whole point of the design point, and KV/context
// keeps the rest.
const deepIndexMaxBudgetBytes = 200 << 20

const deepIndexDefaultTopics = 32

// Token-id buckets for the online token->expert counts when a caller
// explicitly enables them: the token id is hashed into this many
// buckets (collisions blur, by design: a full vocab x layer x expert
// table would be gigabytes). 1024 buckets on a 40-layer/256-expert
// MoE is ~10 MiB of uint8 counts — exactly why the route profile,
// which never receives a token id, allocates none of it.
const deepIndexDefaultTokenBuckets = 1024

// Conversation states kept (LRU): per-session expert EMA per layer.
const deepIndexMaxConversations = 8

// deepIndexConfig is the resolved enable + budget + component
// profile. Enabled=false is the kill switch; Reason says why, for
// logs/doctor-style output. The zero value is disabled with no
// components (library callers opt in explicitly, field by field);
// deepIndexConfigFromEnv resolves the default-on route profile.
type deepIndexConfig struct {
	Enabled      bool
	BudgetBytes  int64 // ceiling, never a target; clamped to 200 MiB
	Topics       int   // topic buckets (hashed); 0 = no topic profiles
	TokenBuckets int   // hashed token-id buckets; 0 = no token learning (route default: token id not threaded)
	Persist      bool  // previous-token same-layer persistence matrix (route-fed)
	Coact        bool  // within-layer coactivation (library opt-in: route has no known target experts)
	Rows         bool  // row-addressable row tables (library opt-in)
	AllRows      bool  // also rows of non-row-addressable matrices (library opt-in)
	Blocks       bool  // quant-block heat/presence (library opt-in)
	PlanCache    bool  // cached-plan reserve (library opt-in; prompt plan is transient)
	Reason       string
}

// deepIndexConfigFromEnv resolves LIGHTLLAMA_DEEP_INDEX (default
// ON; 0/off/false/no is the kill switch) and its budget/component
// overrides. Fail closed: any value we do not recognise disables
// the deep index rather than guessing.
func deepIndexConfigFromEnv() deepIndexConfig {
	return deepIndexConfigFrom(os.Getenv)
}

func deepIndexConfigFrom(getenv func(string) string) deepIndexConfig {
	// Route profile: only components index_wiring.go actually feeds
	// and reads. TokenBuckets stays 0 until a token id reaches the
	// wiring layer; allocating it now would be filler.
	cfg := deepIndexConfig{Enabled: true, BudgetBytes: deepIndexMaxBudgetBytes,
		Topics: deepIndexDefaultTopics, Persist: true,
		Reason: "default-on adaptive (LIGHTLLAMA_DEEP_INDEX=0 to disable)"}
	switch v := strings.ToLower(strings.TrimSpace(getenv("LIGHTLLAMA_DEEP_INDEX"))); v {
	case "", "1", "on", "true", "yes":
	case "0", "off", "false", "no":
		cfg.Enabled = false
		cfg.Reason = "LIGHTLLAMA_DEEP_INDEX=0 (kill switch)"
		return cfg
	default:
		cfg.Enabled = false
		cfg.Reason = fmt.Sprintf("LIGHTLLAMA_DEEP_INDEX=%q not recognised, deep index disabled", v)
		return cfg
	}
	if v := strings.TrimSpace(getenv("LIGHTLLAMA_DEEP_INDEX_MB")); v != "" {
		mb, err := strconv.ParseInt(v, 10, 64)
		if err != nil || mb < 0 {
			cfg.Enabled = false
			cfg.Reason = fmt.Sprintf("LIGHTLLAMA_DEEP_INDEX_MB=%q invalid, deep index disabled", v)
			return cfg
		}
		cfg.BudgetBytes = mb << 20
		if cfg.BudgetBytes > deepIndexMaxBudgetBytes {
			cfg.BudgetBytes = deepIndexMaxBudgetBytes
			cfg.Reason = "budget clamped to 200 MiB ceiling"
		}
		if cfg.BudgetBytes == 0 {
			cfg.Enabled = false
			cfg.Reason = "LIGHTLLAMA_DEEP_INDEX_MB=0 (kill switch)"
			return cfg
		}
	}
	if v := strings.TrimSpace(getenv("LIGHTLLAMA_DEEP_INDEX_TOPICS")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 0 || n > 1024 {
			cfg.Enabled = false
			cfg.Reason = fmt.Sprintf("LIGHTLLAMA_DEEP_INDEX_TOPICS=%q invalid, deep index disabled", v)
			return cfg
		}
		cfg.Topics = n
	}
	if v := strings.TrimSpace(getenv("LIGHTLLAMA_DEEP_INDEX_TOKEN_BUCKETS")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 0 || n > 65536 {
			cfg.Enabled = false
			cfg.Reason = fmt.Sprintf("LIGHTLLAMA_DEEP_INDEX_TOKEN_BUCKETS=%q invalid, deep index disabled", v)
			return cfg
		}
		cfg.TokenBuckets = n
	}
	// Explicit component opt-ins (library materialisation the route
	// does not feed) and the persistence opt-out. Any unrecognised
	// value fails closed, like the master switch.
	for _, opt := range []struct {
		env string
		dst *bool
	}{
		{"LIGHTLLAMA_DEEP_INDEX_PERSIST", &cfg.Persist},
		{"LIGHTLLAMA_DEEP_INDEX_COACT", &cfg.Coact},
		{"LIGHTLLAMA_DEEP_INDEX_ROWS", &cfg.Rows},
		{"LIGHTLLAMA_DEEP_INDEX_ALL_ROWS", &cfg.AllRows},
		{"LIGHTLLAMA_DEEP_INDEX_BLOCKS", &cfg.Blocks},
		{"LIGHTLLAMA_DEEP_INDEX_PLANS", &cfg.PlanCache},
	} {
		switch v := strings.ToLower(strings.TrimSpace(getenv(opt.env))); v {
		case "":
		case "1", "on", "true", "yes":
			*opt.dst = true
		case "0", "off", "false", "no":
			*opt.dst = false
		default:
			cfg.Enabled = false
			cfg.Reason = fmt.Sprintf("%s=%q not recognised, deep index disabled", opt.env, v)
			return cfg
		}
	}
	return cfg
}

// deepLayer is one MoE layer's dense expert state. Matrices are flat
// row-major [from*E+to], saturating uint16 with periodic halving
// (deepIndex.halveLocked) so recent routes outweigh ancient ones.
type deepLayer struct {
	Layer       int
	Experts     int
	Fire        []uint32 // per expert
	LastEpoch   []uint32 // per expert, last routed epoch (retention age)
	Routings    uint64   // tokens routed through this layer
	Coact       []uint16 // Experts*Experts, nil if dropped by budget
	CoactTotals []uint32 // per-expert coactivation row sum
	Trans       []uint16 // Experts(prev layer)*Experts, into this layer; nil for first/dropped
	TransTotals []uint32 // per prev-expert transition row sum
	Persist     []uint16 // Experts*Experts, prev token same layer -> this token; nil if dropped/not enabled
	PersistTot  []uint32 // per prev-token-expert persistence row sum
	ExpertBytes []int64  // exact gate+up+down bytes per expert
	ExpertParts [][]int  // entry indices per expert (plan building)
}

// deepRowTable materialises one tensor's rows. SoA: 9 B/row full
// (uses+lastEpoch+heat), 4 B/row slim (uses only, Last/Heat nil).
type deepRowTable struct {
	Entry     int // index into modelIndex.Entries
	Name      string
	Shard     int
	Start     int64
	Rows      int64
	RowBytes  int64
	Uses      []uint32
	LastEpoch []uint32 // nil in slim mode
	Heat      []uint8  // nil in slim mode
}

// deepBlockTable materialises quant-block state for one tensor entry
// at a (possibly coarsened) granularity: UnitBlocks quant blocks per
// unit, 2 bits heat + 1 bit present per unit, packed in uint64s.
// Unit=1 is true per-block; larger units are the budget degradation.
type deepBlockTable struct {
	Entry      int
	Name       string
	Shard      int
	Start      int64
	Length     int64
	BlockBytes int64
	Blocks     int64 // quant blocks in the entry
	UnitBlocks int64
	Units      int64
	Heat       []uint64 // 2 bits/unit
	Present    []uint64 // 1 bit/unit, advisory cache state
}

// deepIndex is the built dense layer. All methods are safe on a nil
// receiver and after Disable: queries return zero, records no-op. That
// is what makes the kill switch cheap to wire anywhere.
type deepIndex struct {
	mu       sync.RWMutex
	cfg      deepIndexConfig
	idx      *modelIndex // shallow index (already resident; not charged to budget)
	disabled bool
	epoch    uint32 // recordRoute/recordRows tick, for row recency

	layers    []*deepLayer
	layerPos  map[int]int // layer number -> index in layers
	topics    int
	topicFire []uint16 // [topic][layerPos][expert] flattened per layer offsets
	topicOff  []int    // per layerPos offset into topicFire (stride topics*Experts)
	topicTot  []uint64 // routings per topic bucket

	tokenBuckets int
	tokenFire    []uint8 // [layerPos][bucket][expert] uint8 counts
	tokenOff     []int   // per layerPos offset (stride buckets*Experts)
	convs        map[string]*deepConversation
	convOrder    []string                // LRU, oldest first
	mixW         [][deepFeatures]float64 // per-layer online mixing weights
	featLoss     [][deepFeatures]float64 // per-layer feature log-loss EMA
	learnSteps   []uint64
	metrics      deepMetrics
	layerMetrics []deepLayerMetrics
	// Scratch reused under mu (predict/observe are lock-held):
	// feature distributions must not allocate per layer per token.
	scratchDists [deepFeatures][]float64
	scratchProbs []float64
	scratchAcc   []float64
	scratchOrder []int
	scratchValid []int
	scratchPrev  []int
	scratchSeen  []bool

	rowsByEntry   map[int]*deepRowTable
	rowTables     []*deepRowTable
	blocksByEntry map[int]*deepBlockTable
	blockTables   []*deepBlockTable

	plans     map[string]*deepPlan
	planBytes int64
	planCap   int64
	gen       uint64 // bumped on record; cached plans carry their gen

	report deepIndexReport
}

// deepIndexReport is the build accounting: what was allocated, what
// was degraded/dropped and why. Bytes must never exceed BudgetBytes.
type deepIndexReport struct {
	Enabled     bool
	Reason      string
	BudgetBytes int64
	Bytes       int64
	Components  []deepComponentCost
	Degraded    []string
	Skipped     []string // not materialised: does not feed the route (zero bytes)
}

type deepComponentCost struct {
	Name  string
	Units int64 // rows / blocks-units / matrix cells / plan slots
	Bytes int64
	Note  string
}

func (r deepIndexReport) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "deep index enabled=%v bytes=%d budget=%d", r.Enabled, r.Bytes, r.BudgetBytes)
	if r.Reason != "" {
		fmt.Fprintf(&b, " (%s)", r.Reason)
	}
	for _, c := range r.Components {
		fmt.Fprintf(&b, "\n  %-14s units=%d bytes=%d %s", c.Name, c.Units, c.Bytes, c.Note)
	}
	for _, d := range r.Degraded {
		fmt.Fprintf(&b, "\n  degraded: %s", d)
	}
	for _, d := range r.Skipped {
		fmt.Fprintf(&b, "\n  skipped: %s", d)
	}
	return b.String()
}

// deepShape is the pre-allocation census of a modelIndex: everything
// sizing needs, computed without allocating the dense arrays.
type deepShape struct {
	layerNums   []int
	experts     []int // per layerPos
	expertBytes [][]int64
	expertParts [][][]int
	rowEntries  []int // row-addressable tensor entries
	allRowExtra []int // other matrix tensor entries (AllRows only)
	blockEntry  []int // tensor entries with block geometry
	totalBlocks int64
	routed      bool
}

func censusDeepShape(idx *modelIndex) deepShape {
	var sh deepShape
	pos := map[int]int{}
	// Stacked routed tensors (blk.N.ffn_*_exps.weight, Expert=-1)
	// whose per-expert sub-entries were never expanded (expansion
	// cap, non-tiling slice geometry, or an index saved before
	// expansion): collected here and folded in below for layers
	// with no sub-entries, so a MoE model is never censused as
	// dense (which disabled the default-on deep index: deep=off).
	var stacked []indexEntry
	for i, e := range idx.Entries {
		if e.Class == tensorClassExpertRoute && e.Expert == -1 && e.Layer >= 0 &&
			len(e.Dims) == 3 && e.Dims[2] > 0 && e.Dims[2] <= 1<<16 {
			stacked = append(stacked, e)
		}
		if e.Class == tensorClassExpertRoute && e.Expert >= 0 && e.Layer >= 0 {
			sh.routed = true
			p, ok := pos[e.Layer]
			if !ok {
				p = len(sh.layerNums)
				pos[e.Layer] = p
				sh.layerNums = append(sh.layerNums, e.Layer)
				sh.experts = append(sh.experts, 0)
				sh.expertBytes = append(sh.expertBytes, nil)
				sh.expertParts = append(sh.expertParts, nil)
			}
			for len(sh.expertBytes[p]) <= e.Expert {
				sh.expertBytes[p] = append(sh.expertBytes[p], 0)
				sh.expertParts[p] = append(sh.expertParts[p], nil)
			}
			sh.expertBytes[p][e.Expert] = deepSatAdd(sh.expertBytes[p][e.Expert], e.Length)
			sh.expertParts[p][e.Expert] = append(sh.expertParts[p][e.Expert], i)
			if e.Expert+1 > sh.experts[p] {
				sh.experts[p] = e.Expert + 1
			}
			continue
		}
		if e.Expert != -1 || e.Length <= 0 {
			continue // tensor-level entries only below
		}
		if e.Rows > 0 && e.RowBytes > 0 {
			if e.RowAddressable {
				sh.rowEntries = append(sh.rowEntries, i)
			} else {
				sh.allRowExtra = append(sh.allRowExtra, i)
			}
		}
		if e.BlockBytes > 0 && e.Length%int64(e.BlockBytes) == 0 {
			sh.blockEntry = append(sh.blockEntry, i)
			sh.totalBlocks = deepSatAdd(sh.totalBlocks, e.Length/int64(e.BlockBytes))
		}
	}
	// Fold stacked routed tensors into layers that have no
	// per-expert sub-entries: expert count from Dims[2] (the same
	// source indexEntriesLocked uses for numExpert), per-expert
	// bytes = tensor bytes / experts summed over gate/up/down
	// parts. ExpertParts stay empty for these layers: plan ranges
	// cannot address slices the index never expanded, but route
	// counts/prediction (the deep default) work exactly as with
	// sub-entries. Layers already censused from sub-entries are
	// untouched, so nothing is double-counted.
	stackedLayer := map[int]bool{}
	for _, e := range stacked {
		n := int(e.Dims[2])
		p, ok := pos[e.Layer]
		if !ok {
			p = len(sh.layerNums)
			pos[e.Layer] = p
			sh.layerNums = append(sh.layerNums, e.Layer)
			sh.experts = append(sh.experts, n)
			sh.expertBytes = append(sh.expertBytes, make([]int64, n))
			sh.expertParts = append(sh.expertParts, make([][]int, n))
			sh.routed = true
			stackedLayer[e.Layer] = true
		}
		if !stackedLayer[e.Layer] || sh.experts[p] != n {
			continue // sub-entry layer (already counted) or inconsistent part
		}
		if e.Length > 0 {
			per := e.Length / int64(n)
			for x := range sh.expertBytes[p] {
				sh.expertBytes[p][x] = deepSatAdd(sh.expertBytes[p][x], per)
			}
		}
	}
	// Sort layers ascending, carrying per-layer slices.
	order := make([]int, len(sh.layerNums))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(a, b int) bool { return sh.layerNums[order[a]] < sh.layerNums[order[b]] })
	nums := make([]int, len(order))
	exps := make([]int, len(order))
	eb := make([][]int64, len(order))
	ep := make([][][]int, len(order))
	for n, o := range order {
		nums[n], exps[n], eb[n], ep[n] = sh.layerNums[o], sh.experts[o], sh.expertBytes[o], sh.expertParts[o]
	}
	sh.layerNums, sh.experts, sh.expertBytes, sh.expertParts = nums, exps, eb, ep
	return sh
}

// Saturating size arithmetic: a crafted/huge shape (e.g. Rows near
// MaxInt64) must price as "does not fit", never wrap negative and
// slip past the hard budget cap into a giant allocation.
func deepSatAdd(a, b int64) int64 {
	if a < 0 || b < 0 || a > (1<<63-1)-b {
		return 1<<63 - 1
	}
	return a + b
}
func deepSatMul(a, b int64) int64 {
	if a < 0 || b < 0 {
		return 1<<63 - 1
	}
	if a != 0 && b > (1<<63-1)/a {
		return 1<<63 - 1
	}
	return a * b
}

// Component size formulas (bytes), shared by build + cost/benefit so
// the estimate can never drift from the allocator.
func deepFireBytes(sh deepShape) int64 {
	var n int64
	for _, e := range sh.experts {
		// Fire + LastEpoch uint32 + ExpertBytes int64 + ExpertParts
		// slice header (24) and ~3 part indices (3*8).
		n = deepSatAdd(n, deepSatMul(int64(e), 4+4+8+24+24))
	}
	return n
}
func deepCoactBytes(sh deepShape) int64 {
	var n int64
	for _, e := range sh.experts {
		n = deepSatAdd(n, deepSatAdd(deepSatMul(deepSatMul(int64(e), int64(e)), 2), int64(e)*4))
	}
	return n
}

// deepPersistBytes prices the previous-token persistence matrices
// (same shape as coactivation, but route-fed: the wiring layer knows
// the previous token's experts for the target layer).
func deepPersistBytes(sh deepShape) int64 {
	var n int64
	for _, e := range sh.experts {
		n = deepSatAdd(n, deepSatAdd(deepSatMul(deepSatMul(int64(e), int64(e)), 2), int64(e)*4))
	}
	return n
}
func deepTransBytes(sh deepShape) int64 {
	var n int64
	for i := 1; i < len(sh.experts); i++ {
		n = deepSatAdd(n, deepSatAdd(deepSatMul(deepSatMul(int64(sh.experts[i-1]), int64(sh.experts[i])), 2), int64(sh.experts[i-1])*4))
	}
	return n
}
func deepTopicBytes(sh deepShape, topics int) int64 {
	if topics <= 0 {
		return 0
	}
	var cells int64
	for _, e := range sh.experts {
		cells = deepSatAdd(cells, int64(e))
	}
	return deepSatAdd(deepSatMul(deepSatMul(cells, int64(topics)), 2), int64(topics)*8)
}

// deepPlanReserveBytes caps the plan cache reserve by what plans can
// actually contain (ranges are bounded by entry count), not just by
// budget: a dense model must not reserve 16 MiB for a few hundred
// deterministic ranges.
func deepPlanReserveBytes(idx *modelIndex, budget int64) int64 {
	capBytes := budget / 10
	if capBytes > 4<<20 {
		capBytes = 4 << 20
	}
	if byEntries := int64(len(idx.Entries))*64 + 256<<10; capBytes > byEntries {
		capBytes = byEntries
	}
	return capBytes
}
func deepLearnBytes(sh deepShape) int64 {
	maxE := 0
	for _, e := range sh.experts {
		if e > maxE {
			maxE = e
		}
	}
	// Per layer: mix+loss (deepFeatures*16) + steps/metrics/slack.
	// Scratch: 6 dists + probs + acc (8*8 B/expert) + order/valid/
	// prev int slices (3*8) + seen (1) ~= 89 B/expert; 96 covers it.
	return deepSatAdd(deepSatMul(int64(len(sh.layerNums)), deepFeatures*16+8+64),
		deepSatMul(int64(maxE), 96))
}
func deepTokenBytes(sh deepShape, buckets int) int64 {
	if buckets <= 0 {
		return 0
	}
	var cells int64
	for _, e := range sh.experts {
		cells = deepSatAdd(cells, int64(e))
	}
	return deepSatMul(cells, int64(buckets)) // uint8
}
func deepRowBytes(idx *modelIndex, entries []int, slim bool) int64 {
	var rows int64
	for _, i := range entries {
		if idx.Entries[i].Rows < 0 {
			return 1<<63 - 1
		}
		rows = deepSatAdd(rows, idx.Entries[i].Rows)
	}
	if slim {
		return deepSatMul(rows, 4)
	}
	return deepSatMul(rows, 9)
}
func deepBlockBytesFor(units int64) int64 {
	if units < 0 {
		return 1<<63 - 1
	}
	// 2 bits heat + 1 bit present, packed in uint64 words.
	return deepSatMul(deepSatAdd((deepSatMul(units, 2)+63)/64, (units+63)/64), 8)
}

// deepSkippedComponents lists materialisation the profile does not
// pay for because nothing in the route feeds or reads it. Shared by
// build and estimate so the report can never claim filler was free
// or useful bytes were skipped.
func deepSkippedComponents(idx *modelIndex, sh deepShape, cfg deepIndexConfig) []string {
	var out []string
	if !cfg.Coact && len(sh.layerNums) > 0 {
		out = append(out, "coactivation: 0 B (route has no known target-layer experts; LIGHTLLAMA_DEEP_INDEX_COACT=1)")
	}
	if cfg.TokenBuckets <= 0 && len(sh.layerNums) > 0 {
		out = append(out, "token: 0 B (token id not threaded to wiring; LIGHTLLAMA_DEEP_INDEX_TOKEN_BUCKETS=n)")
	}
	if !cfg.Rows && len(sh.rowEntries) > 0 {
		out = append(out, "rows: 0 B (row fetchers do not feed recordRows; LIGHTLLAMA_DEEP_INDEX_ROWS=1)")
	}
	if !cfg.AllRows && len(sh.allRowExtra) > 0 {
		out = append(out, "rows-all: 0 B (LIGHTLLAMA_DEEP_INDEX_ALL_ROWS=1)")
	}
	if !cfg.PlanCache && idx != nil && len(idx.Entries) > 0 {
		out = append(out, "plans: 0 B reserve (prompt plan is transient; LIGHTLLAMA_DEEP_INDEX_PLANS=1)")
	}
	if !cfg.Blocks && sh.totalBlocks > 0 {
		out = append(out, "blocks: 0 B (block heat/presence not fed by route; LIGHTLLAMA_DEEP_INDEX_BLOCKS=1)")
	}
	return out
}

// buildDeepIndex materialises the dense layer for idx under cfg.
// Returns (nil, report) when disabled or when even the irreducible
// core (fire counts + expert geometry) exceeds the budget.
// Allocation priority = value density for the route: fire/geometry,
// transitions, previous-token persistence, topics, mixer state,
// conversation EMA; then only the explicit library opt-ins
// (coactivation, token, rows, plan reserve, all-rows, blocks last
// capped at 40% of budget with granularity coarsened). Components
// the profile does not enable are skipped at zero bytes and listed
// in rep.Skipped — the budget is a ceiling, never filled.
func buildDeepIndex(idx *modelIndex, cfg deepIndexConfig) (*deepIndex, deepIndexReport) {
	rep := deepIndexReport{BudgetBytes: cfg.BudgetBytes, Reason: cfg.Reason}
	if !cfg.Enabled {
		return nil, rep
	}
	if idx == nil || len(idx.Entries) == 0 {
		rep.Reason = "no model index to deepen"
		return nil, rep
	}
	if cfg.BudgetBytes <= 0 {
		rep.Reason = "zero budget (kill switch)"
		return nil, rep
	}
	if cfg.BudgetBytes > deepIndexMaxBudgetBytes {
		cfg.BudgetBytes = deepIndexMaxBudgetBytes
		rep.BudgetBytes = cfg.BudgetBytes
	}
	sh := censusDeepShape(idx)
	rep.Skipped = deepSkippedComponents(idx, sh, cfg)
	d := &deepIndex{
		cfg:           cfg,
		idx:           idx,
		layerPos:      map[int]int{},
		rowsByEntry:   map[int]*deepRowTable{},
		blocksByEntry: map[int]*deepBlockTable{},
		plans:         map[string]*deepPlan{},
	}
	remaining := cfg.BudgetBytes
	spend := func(name string, units, bytes int64, note string) bool {
		// Hard cap: every component is priced (saturating formulas)
		// and charged BEFORE it is allocated; rep.Bytes can never
		// exceed the clamped budget.
		if bytes < 0 || bytes > remaining {
			return false
		}
		remaining -= bytes
		rep.Bytes += bytes
		rep.Components = append(rep.Components, deepComponentCost{name, units, bytes, note})
		return true
	}

	// Layers + fire + expert geometry (irreducible core with
	// transitions): charge first, allocate only if it fits.
	if !spend("fire+geometry", int64(len(sh.layerNums)), deepFireBytes(sh), "per-expert counts and exact bytes") {
		rep.Reason = "budget below irreducible core (fire counts + expert geometry)"
		return nil, rep
	}
	for p, ln := range sh.layerNums {
		d.layerPos[ln] = p
		d.layers = append(d.layers, &deepLayer{
			Layer: ln, Experts: sh.experts[p],
			Fire: make([]uint32, sh.experts[p]), LastEpoch: make([]uint32, sh.experts[p]),
			ExpertBytes: sh.expertBytes[p],
			ExpertParts: sh.expertParts[p],
		})
	}
	// Transitions prev->this layer.
	if tb := deepTransBytes(sh); tb > 0 {
		if spend("transitions", tb/2, tb, "dense layer->layer expert matrix, uint16") {
			for i := 1; i < len(d.layers); i++ {
				prev, cur := d.layers[i-1], d.layers[i]
				cur.Trans = make([]uint16, prev.Experts*cur.Experts)
				cur.TransTotals = make([]uint32, prev.Experts)
			}
		} else {
			rep.Degraded = append(rep.Degraded, "transitions dropped: over budget")
		}
	}
	// Previous-token persistence (route-fed: prev token's experts
	// for this layer are known when predicting it).
	if cfg.Persist {
		if pb := deepPersistBytes(sh); pb > 0 {
			if spend("persistence", pb/2, pb, "dense prev-token same-layer expert matrix, uint16") {
				for _, l := range d.layers {
					l.Persist = make([]uint16, l.Experts*l.Experts)
					l.PersistTot = make([]uint32, l.Experts)
				}
			} else {
				rep.Degraded = append(rep.Degraded, "persistence dropped: over budget")
			}
		}
	}
	// Coactivation within layer (explicit library opt-in only).
	if cb := deepCoactBytes(sh); cfg.Coact && cb > 0 {
		if spend("coactivation", cb/2, cb, "dense within-layer expert matrix, uint16") {
			for _, l := range d.layers {
				l.Coact = make([]uint16, l.Experts*l.Experts)
				l.CoactTotals = make([]uint32, l.Experts)
			}
		} else {
			rep.Degraded = append(rep.Degraded, "coactivation dropped: over budget")
		}
	}
	// Topics: shrink bucket count before dropping.
	topics := cfg.Topics
	for topics > 0 && deepTopicBytes(sh, topics) > remaining {
		topics /= 2
	}
	if topics > 0 && len(d.layers) > 0 {
		if topics < cfg.Topics {
			rep.Degraded = append(rep.Degraded, fmt.Sprintf("topics %d->%d buckets: budget", cfg.Topics, topics))
		}
		if spend("topics", deepTopicBytes(sh, topics)/2, deepTopicBytes(sh, topics), "per-topic expert profile, uint16") {
			d.topics = topics
			d.topicTot = make([]uint64, topics)
			d.topicOff = make([]int, len(d.layers))
			total := 0
			for p, l := range d.layers {
				d.topicOff[p] = total
				total += topics * l.Experts
			}
			d.topicFire = make([]uint16, total)
		} else {
			rep.Degraded = append(rep.Degraded, "topics dropped: over budget")
		}
	} else if cfg.Topics > 0 && len(d.layers) > 0 {
		rep.Degraded = append(rep.Degraded, "topics dropped: over budget")
	}
	// Rows of row-addressable tables (embed/head/PLE): full, else slim, else drop.
	addRows := func(entries []int, name, note string) {
		if len(entries) == 0 {
			return
		}
		slim := false
		if deepRowBytes(idx, entries, false) > remaining {
			slim = true
			if deepRowBytes(idx, entries, true) > remaining {
				rep.Degraded = append(rep.Degraded, name+" dropped: over budget")
				return
			}
			rep.Degraded = append(rep.Degraded, name+" slim (uses only, no recency/heat): budget")
		}
		var rows int64
		for _, ei := range entries {
			rows = deepSatAdd(rows, idx.Entries[ei].Rows)
		}
		if !spend(name, rows, deepRowBytes(idx, entries, slim), note) {
			rep.Degraded = append(rep.Degraded, name+" dropped: over budget")
			return
		}
		for _, ei := range entries {
			e := idx.Entries[ei]
			t := &deepRowTable{Entry: ei, Name: e.Name, Shard: e.Shard, Start: e.Start,
				Rows: e.Rows, RowBytes: e.RowBytes, Uses: make([]uint32, e.Rows)}
			if !slim {
				t.LastEpoch = make([]uint32, e.Rows)
				t.Heat = make([]uint8, e.Rows)
			}
			d.rowsByEntry[ei] = t
			d.rowTables = append(d.rowTables, t)
		}
	}
	// Online-learning state: per-layer mixing weights + metrics (tiny,
	// always), token-bucket counts (shrink buckets before dropping),
	// conversation EMA reserve (bounded sessions).
	if len(d.layers) > 0 {
		learnBytes := deepLearnBytes(sh)
		if spend("learn", int64(len(d.layers)), learnBytes, "per-layer mixing weights, feature loss, metrics") {
			d.mixW = make([][deepFeatures]float64, len(d.layers))
			d.featLoss = make([][deepFeatures]float64, len(d.layers))
			d.learnSteps = make([]uint64, len(d.layers))
			d.layerMetrics = make([]deepLayerMetrics, len(d.layers))
			for i := range d.mixW {
				d.mixW[i] = deepDefaultMix
			}
		} else {
			rep.Degraded = append(rep.Degraded, "online mixing weights dropped: over budget")
		}
		// Token counts are capped at a quarter of the budget: under
		// pressure they must not starve transitions/rows.
		tokenCap := remaining
		if c := cfg.BudgetBytes / 4; tokenCap > c {
			tokenCap = c
		}
		buckets := cfg.TokenBuckets
		for buckets > 0 && deepTokenBytes(sh, buckets) > tokenCap {
			buckets /= 2
		}
		if buckets > 0 {
			if buckets < cfg.TokenBuckets {
				rep.Degraded = append(rep.Degraded, fmt.Sprintf("token buckets %d->%d: budget", cfg.TokenBuckets, buckets))
			}
			if spend("token", deepTokenBytes(sh, buckets), deepTokenBytes(sh, buckets), "hashed token->expert counts, uint8") {
				d.tokenBuckets = buckets
				d.tokenOff = make([]int, len(d.layers))
				total := 0
				for p, l := range d.layers {
					d.tokenOff[p] = total
					total += buckets * l.Experts
				}
				d.tokenFire = make([]uint8, total)
			} else {
				rep.Degraded = append(rep.Degraded, "token learning dropped: over budget")
			}
		} else if cfg.TokenBuckets > 0 {
			rep.Degraded = append(rep.Degraded, "token learning dropped: over budget")
		}
		var convCells int64
		for _, l := range d.layers {
			convCells = deepSatAdd(convCells, int64(l.Experts))
		}
		convBytes := deepSatMul(convCells, 4*deepIndexMaxConversations)
		if spend("conversation", convCells, convBytes, "per-session expert EMA reserve (8 sessions)") {
			d.convs = map[string]*deepConversation{}
		} else {
			rep.Degraded = append(rep.Degraded, "conversation state dropped: over budget")
		}
	}
	if cfg.Rows {
		addRows(sh.rowEntries, "rows", "row-addressable tables, 9 B/row (4 slim)")
	}
	// Plan cache reserve: capped, and only reserved (bytes counted so
	// cached plans can never push the total over budget later).
	if cfg.PlanCache {
		d.planCap = deepPlanReserveBytes(idx, cfg.BudgetBytes)
	}
	if d.planCap > remaining {
		d.planCap = remaining
	}
	if d.planCap > 0 && !spend("plans", d.planCap/32, d.planCap, "cached coalesced fetch plans (reserve)") {
		d.planCap = 0 // no reserve charged => no plan may be cached
	}
	if cfg.AllRows {
		addRows(sh.allRowExtra, "rows-all", "every matrix tensor's rows (opt-in)")
	}
	// Blocks last (explicit opt-in), capped at 40% of budget,
	// granularity coarsened.
	if cfg.Blocks && sh.totalBlocks > 0 {
		capBytes := cfg.BudgetBytes * 2 / 5
		if capBytes > remaining {
			capBytes = remaining
		}
		unit := int64(1)
		for unit <= 1<<20 {
			var units int64
			for _, ei := range sh.blockEntry {
				e := idx.Entries[ei]
				blocks := e.Length / int64(e.BlockBytes)
				units = deepSatAdd(units, (blocks+unit-1)/unit)
			}
			// Per-table word rounding: bound by summing per table.
			var bytes int64
			for _, ei := range sh.blockEntry {
				e := idx.Entries[ei]
				blocks := e.Length / int64(e.BlockBytes)
				bytes = deepSatAdd(bytes, deepBlockBytesFor((blocks+unit-1)/unit))
			}
			if bytes <= capBytes && spend("blocks", units, bytes, "2-bit heat + 1-bit present per unit") {
				if unit > 1 {
					rep.Degraded = append(rep.Degraded, fmt.Sprintf("blocks coarsened: 1 unit = %d quant blocks", unit))
				}
				for _, ei := range sh.blockEntry {
					e := idx.Entries[ei]
					blocks := e.Length / int64(e.BlockBytes)
					units := (blocks + unit - 1) / unit
					t := &deepBlockTable{Entry: ei, Name: e.Name, Shard: e.Shard, Start: e.Start,
						Length: e.Length, BlockBytes: int64(e.BlockBytes), Blocks: blocks,
						UnitBlocks: unit, Units: units,
						Heat: make([]uint64, (units*2+63)/64), Present: make([]uint64, (units+63)/64)}
					d.blocksByEntry[ei] = t
					d.blockTables = append(d.blockTables, t)
				}
				break
			}
			unit *= 2
		}
		if len(d.blockTables) == 0 {
			rep.Degraded = append(rep.Degraded, "blocks dropped: no room under 40% cap")
		}
	}

	d.seedFromModelIndex(idx)
	rep.Enabled = true
	d.report = rep
	return d, rep
}

// seedFromModelIndex folds the shallow index's learned layer in.
// Coactive is duplicated on gate/up/down part entries, so per pair we
// take the max count, not the sum; UseCount likewise max per expert.
func (d *deepIndex) seedFromModelIndex(idx *modelIndex) {
	for _, e := range idx.Entries {
		if e.Class != tensorClassExpertRoute || e.Expert < 0 {
			continue
		}
		p, ok := d.layerPos[e.Layer]
		if !ok {
			continue
		}
		l := d.layers[p]
		if e.Expert >= l.Experts {
			continue
		}
		if uint64(e.UseCount) > uint64(l.Fire[e.Expert]) {
			l.Fire[e.Expert] = sat32(e.UseCount)
		}
		if l.Coact != nil {
			for i, other := range e.Coactive {
				if other < 0 || other >= l.Experts || other == e.Expert {
					continue
				}
				c := 1
				if i < len(e.CoCounts) {
					c = e.CoCounts[i]
				}
				cell := &l.Coact[e.Expert*l.Experts+other]
				if int(*cell) < c {
					l.CoactTotals[e.Expert] += uint32(c - int(*cell))
					*cell = sat16(int64(c))
				}
			}
		}
		if e.Topic != "" && d.topics > 0 && e.UseCount > 0 {
			// Last-topic attribution is weak evidence: seed at most a
			// few counts so real routes quickly dominate.
			t := d.topicBucket(e.Topic)
			cell := &d.topicFire[d.topicOff[p]+t*l.Experts+e.Expert]
			seed := e.UseCount
			if seed > 4 {
				seed = 4
			}
			if int64(*cell) < seed {
				*cell = sat16(seed)
			}
		}
	}
	// Routings stays 0: it counts real routes only (avgK honesty).
}

func sat16(v int64) uint16 {
	if v > 65535 {
		return 65535
	}
	if v < 0 {
		return 0
	}
	return uint16(v)
}
func sat32(v int64) uint32 {
	if v > 1<<32-1 {
		return 1<<32 - 1
	}
	if v < 0 {
		return 0
	}
	return uint32(v)
}

// Enabled reports whether the deep index is live (built and not killed).
func (d *deepIndex) Enabled() bool {
	if d == nil {
		return false
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	return !d.disabled
}

// Bytes is the accounted RAM: component capacities + plan reserve,
// fixed at build (plans live inside their reserve). Never > budget.
func (d *deepIndex) Bytes() int64 {
	if d == nil {
		return 0
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.disabled {
		return 0
	}
	return d.report.Bytes
}

func (d *deepIndex) Report() deepIndexReport {
	if d == nil {
		return deepIndexReport{}
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.report
}

// Disable is the runtime kill switch: frees every dense array and
// turns all methods into no-ops. Idempotent.
func (d *deepIndex) Disable() {
	if d == nil {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.disabled = true
	d.idx = nil
	d.layers, d.topicFire, d.topicTot = nil, nil, nil
	d.tokenFire, d.convs, d.convOrder = nil, nil, nil
	d.scratchProbs, d.scratchAcc, d.scratchOrder = nil, nil, nil
	d.scratchValid, d.scratchPrev, d.scratchSeen = nil, nil, nil
	for i := range d.scratchDists {
		d.scratchDists[i] = nil
	}
	d.mixW, d.featLoss, d.learnSteps, d.layerMetrics = nil, nil, nil, nil
	d.rowTables, d.blockTables = nil, nil
	d.rowsByEntry, d.blocksByEntry, d.plans = nil, nil, nil
	d.planBytes = 0
}

func (d *deepIndex) topicBucket(topic string) int {
	if d.topics <= 0 {
		return -1
	}
	h := fnv.New32a()
	_, _ = h.Write([]byte(strings.ToLower(strings.TrimSpace(topic))))
	return int(h.Sum32() % uint32(d.topics))
}

// recordRoute folds one token's full route (experts per layer
// number) into fire/transition/persistence/topic state. Layers may
// be given in any subset; transitions only link consecutive MoE
// layers present in the map. Cost: O(layers*k^2) saturating
// increments, no allocs.
func (d *deepIndex) recordRoute(route map[int][]int, topic string) {
	d.recordRouteCtx(route, nil, topic, "", -1)
}

// recordRouteCtx is recordRoute with the full context the wiring
// layer actually has: the previous token's route (persistence
// feature), the prompt topic and the conversation id (EMA feature).
// tokenID stays -1 in the route (not threaded there); a caller that
// knows it and enabled token buckets may pass it. Counts only: no
// scoring, no Hedge update — the route already has exactly one ML
// learner, and this must never become a second one.
func (d *deepIndex) recordRouteCtx(route, prevRoute map[int][]int, topic, conversation string, tokenID int64) {
	if d == nil || len(route) == 0 {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.disabled {
		return
	}
	d.epoch++
	d.gen++
	if topic != "" && d.topics > 0 {
		d.topicTot[d.topicBucket(topic)]++
	}
	conv := d.convStateLocked(conversation, true)
	if conv != nil {
		conv.tokens++
	}
	var prevExperts []int
	for p, l := range d.layers {
		experts, ok := route[l.Layer]
		if !ok || len(experts) == 0 {
			prevExperts = nil
			continue
		}
		d.updateLayerCountsLocked(p, experts, prevExperts, prevRoute[l.Layer], topic, tokenID, conv)
		prevExperts = experts
	}
}

// Halving keeps uint16 matrices from saturating into uselessness and
// decays stale behaviour. Rare (only on saturation), O(cells).
func (d *deepIndex) halveCoactLocked(l *deepLayer) {
	for i := range l.Coact {
		l.Coact[i] >>= 1
	}
	for i := range l.CoactTotals {
		l.CoactTotals[i] >>= 1
	}
}
func (d *deepIndex) halveTransLocked(l *deepLayer) {
	for i := range l.Trans {
		l.Trans[i] >>= 1
	}
	for i := range l.TransTotals {
		l.TransTotals[i] >>= 1
	}
}
func (d *deepIndex) halvePersistLocked(l *deepLayer) {
	for i := range l.Persist {
		l.Persist[i] >>= 1
	}
	for i := range l.PersistTot {
		l.PersistTot[i] >>= 1
	}
}
func (d *deepIndex) halveTopicsLocked() {
	for i := range d.topicFire {
		d.topicFire[i] >>= 1
	}
}

// recordRows marks rows of one tensor entry as used (embed token row,
// LM-head row chunk, PLE hash rows). Unknown entry/rows are ignored:
// the deep index must never break decode.
func (d *deepIndex) recordRows(entry int, rows []int64) {
	if d == nil || len(rows) == 0 {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.disabled {
		return
	}
	t := d.rowsByEntry[entry]
	if t == nil {
		return
	}
	d.epoch++
	for _, r := range rows {
		if r < 0 || r >= t.Rows {
			continue
		}
		if t.Uses[r] < 1<<32-1 {
			t.Uses[r]++
		}
		if t.LastEpoch != nil {
			t.LastEpoch[r] = d.epoch
		}
		if t.Heat != nil && t.Heat[r] < 255 {
			t.Heat[r]++
		}
	}
}

// rowUse returns (uses, lastEpoch, heat) for one row; ok=false when
// the entry/row is not materialised.
func (d *deepIndex) rowUse(entry int, row int64) (uses, lastEpoch uint32, heat uint8, ok bool) {
	if d == nil {
		return 0, 0, 0, false
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.disabled {
		return 0, 0, 0, false
	}
	t := d.rowsByEntry[entry]
	if t == nil || row < 0 || row >= t.Rows {
		return 0, 0, 0, false
	}
	uses = t.Uses[row]
	if t.LastEpoch != nil {
		lastEpoch = t.LastEpoch[row]
	}
	if t.Heat != nil {
		heat = t.Heat[row]
	}
	return uses, lastEpoch, heat, true
}

// recordBlockRange updates block heat (use) and/or presence for a byte
// range inside one tensor entry, e.g. after a fetch or an eviction.
// present: -1 leave, 0 clear, 1 set. Heat increments (2-bit saturating)
// only when use=true.
func (d *deepIndex) recordBlockRange(entry int, start, length int64, use bool, present int) {
	if d == nil || length <= 0 {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.disabled {
		return
	}
	t := d.blocksByEntry[entry]
	if t == nil {
		return
	}
	lo, hi, ok := t.unitSpan(start, length)
	if !ok {
		return
	}
	for u := lo; u <= hi; u++ {
		if use {
			h := (t.Heat[u*2/64] >> (u * 2 % 64)) & 3
			if h < 3 {
				t.Heat[u*2/64] &^= 3 << (u * 2 % 64)
				t.Heat[u*2/64] |= (h + 1) << (u * 2 % 64)
			}
		}
		if present == 1 {
			t.Present[u/64] |= 1 << (u % 64)
		} else if present == 0 {
			t.Present[u/64] &^= 1 << (u % 64)
		}
	}
}

// unitSpan maps an absolute byte range to covered unit indices.
func (t *deepBlockTable) unitSpan(start, length int64) (lo, hi int64, ok bool) {
	rel := start - t.Start
	if rel < 0 || rel >= t.Length || length <= 0 {
		return 0, 0, false
	}
	end := rel + length - 1
	if end >= t.Length {
		end = t.Length - 1
	}
	unitBytes := t.BlockBytes * t.UnitBlocks
	return rel / unitBytes, end / unitBytes, true
}

// blockPresentFraction is the share of units covering [start,length)
// marked present; ok=false when not materialised. Advisory only.
func (d *deepIndex) blockPresentFraction(entry int, start, length int64) (float64, bool) {
	if d == nil {
		return 0, false
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.disabled {
		return 0, false
	}
	t := d.blocksByEntry[entry]
	if t == nil {
		return 0, false
	}
	lo, hi, ok := t.unitSpan(start, length)
	if !ok {
		return 0, false
	}
	var present int64
	for u := lo; u <= hi; u++ {
		if t.Present[u/64]>>(u%64)&1 == 1 {
			present++
		}
	}
	return float64(present) / float64(hi-lo+1), true
}
