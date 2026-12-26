package main

// Cold-CDN first-token planner: critical-path ordering, TTFT
// estimation, byte-budget selection, Range coalescing, mirror
// assignment and progressive-quantization guardrails.
//
// Audit of the current first-token path (2026-12-26, read-only outside
// this file's allowed area; integration hooks are listed at the end):
//
//  1. Headers/tokenizer: openNativeSession (decode.go) inspects every
//     shard header (shard.go: concurrent, bounded 4), builds the
//     tokenizer, assembles the model, and only then encodes the prompt
//     and fetches any weight. Nothing overlaps header/tokenizer time:
//     layer-0 trunk, final norm and LM head are all known only after
//     the tensor table lands, but they could start fetching while the
//     tokenizer maps are built and the prompt is encoded. Header fetch
//     itself (engine.go inspectHeader) grows in sequential 4 MiB steps
//     and re-parses the whole buffer per step; each step is internally
//     parallel-subranged (loader.go), so the cost is step barriers +
//     re-parse, not single-connection throughput. A speculative
//     one-shot header Range trades possible overfetch bytes (into the
//     first weights, currently discarded) for those barriers.
//  2. Embedding rows: prefillBatch fetches prompt rows serially, one
//     Range per token, before layer 0; duplicates are not deduped.
//     Rows are tiny and latency-bound: dedupe + parallel fetch, or
//     overlap with layer-0 trunk fetch, removes them from the path.
//  3. Trunk: archLayer.ensureLoaded is a whole-layer barrier (attn +
//     router + shared/dense FFN) before any compute in the layer, and
//     startLayerPrefetch overlaps only layer i+1, only when the
//     current layer is <=384 MiB and the model has >8 layers. On a
//     cold CDN compute per layer is ~free next to fetch time, so
//     one-layer lookahead cannot hide latency: the fetch pipeline
//     must run as deep as the in-flight byte/RAM budget allows, and
//     sublayer splitting (attn -> router -> FFN) lets attn compute
//     start while FFN/router bytes are still in flight.
//  4. Router/experts: expert ids exist only after attn+router compute
//     mid-layer; moeForward then fetches top-k in parallel. That
//     release time is inherent for exact routing. The only exact
//     lever is prediction (previous-token / trace routing prefetched
//     earlier, waste accounted) — never guessing ids silently.
//     Generic prefetchNext fires after the whole layer returns, not
//     as soon as routing is known.
//  5. Final norm + LM head: forward() fetches output_norm serially
//     before embedding/layer 0 although it is needed last, and the
//     generic LM head starts fetching only after the last layer
//     (chunkedLMHeadQuantized is one chunk ahead of its own dots).
//     The head is deterministic and known at header time: on a cold
//     link it is a long pole that must overlap the trunk, bounded by
//     in-flight bytes, not follow it. (deepseek41 already warms head
//     rows in background at first token; generic/qwen4exp do not.)
//  6. Prewarm order was globals (final norm first), layers ascending
//     alphabetical, traced experts, LM head last, and expert trace
//     rank (most-routed first) was discarded by an expert-id sort.
//     Under a byte cap that spends certain bytes after probabilistic
//     ones. orderColdPrewarmItems fixes tier/substage/rank order.
//  7. Sources: hfURL is hardcoded huggingface.co (direct-URL models
//     excepted); there is no mirror choice, hedging, or per-source
//     throughput accounting. assignColdSources plans it; wiring needs
//     catalog/loader hooks (below).
//  8. Progressive/lower precision: GGUF bytes carry no bit-plane or
//     residual structure, so a lower-precision first token cannot be
//     derived from a prefix of the same file. Requantizing after
//     download saves zero CDN bytes and changes values; an alternate
//     quant file is a different model; partial-vocab head / early
//     exit change the sampled token; draft+verify still needs the
//     exact target weights before the first exact token. All are
//     labelled non-exact or no-saving by evaluateColdQuantOptions and
//     must never be selected silently.
//
// Everything here is pure planning/estimation: no I/O, no env, no
// network. Estimates state their assumptions and are lower bounds
// when compute time is supplied as zero.

import (
	"fmt"
	"math"
	"sort"
	"strings"
)

// --- Stage classification ---------------------------------------------------

type coldStage int

const (
	coldStageGlobal coldStage = iota // deterministic, needed before/with layer 0
	coldStageAttn                    // per-layer attention trunk
	coldStageRouter                  // per-layer norm+router (reveals experts)
	coldStageFFN                     // per-layer dense/shared FFN trunk
	coldStageExpert                  // routed expert slice (probabilistic)
	coldStageFinal                   // final norm / hyper-connection mix
	coldStageLMHead                  // LM-head row chunk (deterministic, needed last)
)

func (s coldStage) String() string {
	switch s {
	case coldStageGlobal:
		return "global"
	case coldStageAttn:
		return "attn"
	case coldStageRouter:
		return "router"
	case coldStageFFN:
		return "ffn"
	case coldStageExpert:
		return "expert"
	case coldStageFinal:
		return "final"
	case coldStageLMHead:
		return "lm-head"
	}
	return "unknown"
}

type coldItemInfo struct {
	Stage     coldStage
	Layer     int // -1 for globals/final/head
	Sub       int // order inside the stage (compute dependency order)
	Certainty float64
	// Deadline is a stage ordinal: smaller is needed earlier in the
	// forward. Globals -1, layer i attn/router/ffn = 3i/3i+1/3i+2,
	// expert i = 3i+2 (with its FFN), final/head after the last layer
	// (filled in by orderColdPrewarmItems, which knows the depth).
	Deadline int
}

// classifyColdItem maps a prewarm item to its first-token stage.
// expertProb, when non-nil, supplies the use probability of a traced
// expert item; nil means "unknown", treated as 0.5 for ordering and
// budget purposes (never as certain).
func classifyColdItem(it prewarmItem, expertProb func(prewarmItem) float64) coldItemInfo {
	layer := tensorLayer(it.Name)
	rest := it.Name
	if layer >= 0 {
		rest = strings.TrimPrefix(it.Name, fmt.Sprintf("blk.%d.", layer))
	}
	info := coldItemInfo{Layer: layer, Certainty: 1}
	switch {
	case it.Kind == prewarmKindLMHead:
		info.Stage, info.Layer, info.Sub = coldStageLMHead, -1, it.RowStart
	case it.Kind == prewarmKindExpert || (it.Kind == "" && isRoutedExpertTensor(it.Name)):
		info.Stage = coldStageExpert
		info.Certainty = 0.5
		if expertProb != nil {
			info.Certainty = clampProb(expertProb(it))
		}
		info.Sub = expertSubOrder(rest)
		info.Deadline = 3*layer + 2
	case layer < 0 && isColdFinalTensor(it.Name):
		info.Stage, info.Layer = coldStageFinal, -1
	case layer < 0:
		info.Stage, info.Deadline = coldStageGlobal, -1
	case isColdRouterTensor(rest):
		info.Stage = coldStageRouter
		info.Deadline = 3*layer + 1
		switch {
		case strings.Contains(rest, "ffn_norm") || strings.Contains(rest, "post_attention_norm"):
			info.Sub = 0
		case strings.Contains(rest, "gate_inp") && !strings.Contains(rest, "shexp"):
			info.Sub = 1
		default: // exp_probs_b.bias and friends
			info.Sub = 2
		}
	case isColdFFNTensor(rest):
		info.Stage = coldStageFFN
		info.Deadline = 3*layer + 2
		info.Sub = ffnSubOrder(rest)
	default:
		// Attention trunk and anything else deterministic in a layer
		// (indexer, SSM, MLA, hyper-connections, PLE projections):
		// needed to run the layer's first sub-block, so attn stage.
		info.Stage = coldStageAttn
		info.Deadline = 3 * layer
		info.Sub = attnSubOrder(rest)
	}
	return info
}

func clampProb(p float64) float64 {
	if math.IsNaN(p) || p < 0 {
		return 0
	}
	if p > 1 {
		return 1
	}
	return p
}

func isColdFinalTensor(name string) bool {
	return name == "output_norm.weight" || strings.HasPrefix(name, "output_hc") ||
		strings.Contains(name, "final_norm")
}

func isColdRouterTensor(rest string) bool {
	if strings.Contains(rest, "shexp") {
		return false // shared-expert gate is FFN trunk, not the router
	}
	return strings.Contains(rest, "ffn_gate_inp") || strings.Contains(rest, "exp_probs_b") ||
		strings.Contains(rest, "router") || strings.Contains(rest, "ffn_norm") ||
		strings.Contains(rest, "post_attention_norm")
}

func isColdFFNTensor(rest string) bool {
	return strings.HasPrefix(rest, "ffn_") || strings.Contains(rest, "shared_expert") ||
		strings.Contains(rest, "_shexp")
}

// attnSubOrder: norm, q/k/v (and MLA/SSM projections), attn gate,
// biases/qk-norms, output projection last (it consumes attention).
func attnSubOrder(rest string) int {
	switch {
	case strings.Contains(rest, "attn_norm") && !strings.Contains(rest, "_q_norm") &&
		!strings.Contains(rest, "_k_norm") && !strings.Contains(rest, "_v_norm"):
		return 0
	case strings.Contains(rest, "attn_output") || strings.Contains(rest, "ssm_out"):
		return 4
	case strings.Contains(rest, "attn_gate"):
		return 2
	case strings.HasSuffix(rest, ".bias") || strings.Contains(rest, "_q_norm") ||
		strings.Contains(rest, "_k_norm") || strings.Contains(rest, "_v_norm"):
		return 3
	default:
		return 1
	}
}

func ffnSubOrder(rest string) int {
	if strings.Contains(rest, "down") {
		return 1 // consumes gate/up output
	}
	return 0
}

func expertSubOrder(rest string) int {
	if strings.Contains(rest, "down") {
		return 1
	}
	return 0
}

// orderColdPrewarmItems returns items in cold first-token prewarm
// order. This is the order to *store* bytes ahead of a run:
//
//   - certain bytes before probabilistic bytes: deterministic trunk,
//     final norm and the full LM head all precede traced experts,
//     because under a byte cap/interrupt a certain byte always saves
//     its fetch and a traced expert saves it only with probability p
//     (an expert with p>=0.99 is treated as certain and interleaves
//     at its layer deadline);
//   - inside the certain tier, earliest deadline first (globals,
//     layer attn -> router -> FFN ascending, final, head chunks
//     ascending), which is also LRU-friendly: the head, used last,
//     is fetched last and stays recent, while layer 0 is promoted by
//     its first demand hit;
//   - inside one substage, largest first (LPT): with bounded
//     concurrency/in-flight bytes the long pole starts first and the
//     stage tail is a small tensor, not the biggest matrix;
//   - traced experts by layer, then trace rank (most-routed first,
//     carried in prewarmItem.expertRank), then substage, largest first.
//
// It is NOT the runtime fetch priority for a cold run: there the head
// must start early in parallel (long duration, late deadline). Use
// coldRuntimePriority / estimateColdTTFT for that schedule.
func orderColdPrewarmItems(items []prewarmItem, expertProb func(prewarmItem) float64) []prewarmItem {
	type decorated struct {
		it   prewarmItem
		info coldItemInfo
		idx  int
	}
	maxLayer := -1
	for _, it := range items {
		if l := tensorLayer(it.Name); l > maxLayer {
			maxLayer = l
		}
	}
	dec := make([]decorated, len(items))
	for i, it := range items {
		info := classifyColdItem(it, expertProb)
		if info.Stage == coldStageFinal {
			info.Deadline = 3*(maxLayer+1) + 0
		}
		if info.Stage == coldStageLMHead {
			info.Deadline = 3*(maxLayer+1) + 1
		}
		dec[i] = decorated{it, info, i}
	}
	tier := func(d decorated) int {
		if d.info.Certainty >= 0.99 {
			return 0
		}
		return 1
	}
	sort.SliceStable(dec, func(i, j int) bool {
		a, b := dec[i], dec[j]
		if tier(a) != tier(b) {
			return tier(a) < tier(b)
		}
		if tier(a) == 1 {
			// Probabilistic tier: earlier layer, hotter expert first.
			if a.info.Layer != b.info.Layer {
				return a.info.Layer < b.info.Layer
			}
			if a.it.expertRank != b.it.expertRank {
				return a.it.expertRank < b.it.expertRank
			}
			if a.info.Certainty != b.info.Certainty {
				return a.info.Certainty > b.info.Certainty
			}
		} else if a.info.Deadline != b.info.Deadline {
			return a.info.Deadline < b.info.Deadline
		}
		if a.info.Sub != b.info.Sub {
			return a.info.Sub < b.info.Sub
		}
		if a.it.Bytes != b.it.Bytes {
			return a.it.Bytes > b.it.Bytes // LPT within a substage
		}
		if a.it.Name != b.it.Name {
			return a.it.Name < b.it.Name
		}
		if a.it.RowStart != b.it.RowStart {
			return a.it.RowStart < b.it.RowStart
		}
		return a.idx < b.idx
	})
	out := make([]prewarmItem, len(dec))
	for i, d := range dec {
		out[i] = d.it
	}
	return out
}

// coldRuntimePriority is the fetch-start priority for a cold *run*
// (lower starts first): earliest latest-start time. An item needed
// at deadlineStage but taking bytes/bandwidth seconds must start by
// deadlineTime-duration; the LM head (huge, late deadline) therefore
// starts near t=0 alongside layer 0, while a tiny final norm starts
// late. layerSeconds is the estimated wall time per layer stage
// (fetch+compute); bandwidthBps the aggregate CDN rate. This is the
// priority a runtime scheduler should feed its bounded fetch pool;
// prewarm storage order is orderColdPrewarmItems instead.
func coldRuntimePriority(it prewarmItem, totalLayers int, bandwidthBps, layerSeconds float64,
	expertProb func(prewarmItem) float64) float64 {
	info := classifyColdItem(it, expertProb)
	deadline := info.Deadline
	if info.Stage == coldStageFinal || info.Stage == coldStageLMHead {
		deadline = 3 * totalLayers
	}
	if layerSeconds <= 0 {
		layerSeconds = 1
	}
	dur := 0.0
	if bandwidthBps > 0 {
		dur = float64(it.Bytes) / bandwidthBps
	}
	latestStart := float64(deadline)*layerSeconds/3 - dur
	// Probabilistic items yield to certain ones with the same slack.
	return latestStart + (1-info.Certainty)*layerSeconds
}

// --- Byte-budget selection ----------------------------------------------------

type coldBudgetSelection struct {
	Items              []prewarmItem // in fetch order
	Bytes              int64
	ExpectedSavedBytes float64 // certainty-weighted
	ExpectedSavedSec   float64 // certainty-weighted fetch time avoided
	SkippedItems       int
}

// selectColdBudget picks the subset of items to fetch under a CDN
// byte budget (and optional item cap) maximizing expected first-token
// time saved: greedy by saved-seconds per byte, where an item saves
// certainty*(bytes/bandwidth + rtt) seconds if fetched now. Certain
// tiny tensors (norms/router bias) rank first — they cost a whole
// RTT on the critical path for almost no bytes — then certain trunk/
// head, then traced experts by probability. Ties break by deadline.
// Items that do not fit are skipped, smaller later ones may fit.
// This is a knapsack greedy, not an optimum; it is exact when all
// certainties are 1 and RTT=0 (any full-budget subset saves the same).
func selectColdBudget(items []prewarmItem, budget int64, maxItems int,
	bandwidthBps, rttSec float64, expertProb func(prewarmItem) float64) coldBudgetSelection {
	if bandwidthBps <= 0 {
		bandwidthBps = 3e6 // measured slow-CDN plateau, docs/native-engine.md
	}
	if rttSec < 0 {
		rttSec = 0
	}
	type cand struct {
		it      prewarmItem
		info    coldItemInfo
		density float64
		saved   float64
	}
	cands := make([]cand, 0, len(items))
	for _, it := range items {
		if it.Bytes <= 0 {
			continue
		}
		info := classifyColdItem(it, expertProb)
		saved := info.Certainty * (float64(it.Bytes)/bandwidthBps + rttSec)
		cands = append(cands, cand{it, info, saved / float64(it.Bytes), saved})
	}
	sort.SliceStable(cands, func(i, j int) bool {
		a, b := cands[i], cands[j]
		if a.density != b.density {
			return a.density > b.density
		}
		if a.info.Deadline != b.info.Deadline {
			return a.info.Deadline < b.info.Deadline
		}
		return a.it.Bytes > b.it.Bytes
	})
	var sel coldBudgetSelection
	for _, c := range cands {
		if maxItems > 0 && len(sel.Items) >= maxItems {
			sel.SkippedItems++
			continue
		}
		if budget > 0 && sel.Bytes+c.it.Bytes > budget {
			sel.SkippedItems++
			continue
		}
		sel.Items = append(sel.Items, c.it)
		sel.Bytes += c.it.Bytes
		sel.ExpectedSavedBytes += c.info.Certainty * float64(c.it.Bytes)
		sel.ExpectedSavedSec += c.saved
	}
	return sel
}

// --- Range coalescing ---------------------------------------------------------

type coldCoalesceRun struct {
	File       string
	Start      int64 // span start in File
	End        int64 // span end (exclusive)
	Items      []prewarmItem
	ItemBytes  int64
	WasteBytes int64 // span bytes not belonging to any item (gaps)
}

// planColdCoalesce groups items into single-Range fetch runs: same
// file, sorted by offset, merged while the gap to the next item is
// <= maxGap and the span stays <= maxSpan (RAM bound; 0 = unbounded
// span, still one run per contiguous cluster). GGUF tensors sit
// back-to-back with alignment padding, so a layer's trunk is often
// one run instead of a dozen Range requests; the fetched span is
// sliced and stored under each item's exact cache key, so decode
// keys are unchanged. Waste is the gap bytes paid to save requests:
// coalescing wins when waste/bandwidth < savedRequests*rtt.
// Overlapping items (should not happen in a plan) merge safely.
func planColdCoalesce(items []prewarmItem, maxGap, maxSpan int64) []coldCoalesceRun {
	if maxGap < 0 {
		maxGap = 0
	}
	byFile := map[string][]prewarmItem{}
	var files []string
	for _, it := range items {
		if it.Bytes <= 0 {
			continue
		}
		if _, ok := byFile[it.File]; !ok {
			files = append(files, it.File)
		}
		byFile[it.File] = append(byFile[it.File], it)
	}
	sort.Strings(files)
	var runs []coldCoalesceRun
	for _, file := range files {
		its := byFile[file]
		sort.SliceStable(its, func(i, j int) bool {
			if its[i].Start != its[j].Start {
				return its[i].Start < its[j].Start
			}
			return its[i].Bytes > its[j].Bytes
		})
		var cur *coldCoalesceRun
		flush := func() {
			if cur != nil {
				cur.WasteBytes = (cur.End - cur.Start) - cur.ItemBytes
				if cur.WasteBytes < 0 {
					cur.WasteBytes = 0
				}
				runs = append(runs, *cur)
				cur = nil
			}
		}
		for _, it := range its {
			end := it.Start + it.Bytes
			if cur != nil {
				gap := it.Start - cur.End
				span := end - cur.Start
				if end < cur.End {
					span = cur.End - cur.Start
				}
				if gap > maxGap || (maxSpan > 0 && span > maxSpan && len(cur.Items) > 0) {
					flush()
				}
			}
			if cur == nil {
				cur = &coldCoalesceRun{File: file, Start: it.Start, End: end}
			}
			if end > cur.End {
				cur.End = end
			}
			cur.Items = append(cur.Items, it)
			cur.ItemBytes += it.Bytes
		}
		flush()
	}
	return runs
}

// coldCoalesceStats summarizes runs: requests saved vs one Range per
// item, and gap waste paid for them.
func coldCoalesceStats(runs []coldCoalesceRun) (items int, waste int64, savedRequests int) {
	for _, r := range runs {
		items += len(r.Items)
		waste += r.WasteBytes
		if len(r.Items) > 1 {
			savedRequests += len(r.Items) - 1
		}
	}
	return items, waste, savedRequests
}

// --- TTFT estimator -----------------------------------------------------------

type coldLayerInput struct {
	AttnBytes   int64 // attention/SSM/MLA/indexer trunk
	RouterBytes int64 // ffn norm + router + bias
	FFNBytes    int64 // dense/shared FFN trunk
	ExpertBytes int64 // top-k routed slices actually used
	// Compute seconds; zero = fetch-bound lower bound (stated).
	AttnComputeSec float64
	FFNComputeSec  float64
}

type coldTTFTInput struct {
	HeaderBytes    int64 // shard headers incl. tokenizer metadata
	EmbedBytes     int64 // unique prompt embedding rows
	FinalBytes     int64 // final norm / hc mix
	HeadBytes      int64
	HeadChunks     int // row chunks (request count); 0 = 1
	Layers         []coldLayerInput
	BandwidthBps   float64 // aggregate CDN bytes/sec
	PerConnBps     float64 // per-connection cap; 0 = aggregate
	Concurrency    int     // fetch slots; 0 = 16 (rangeFetchSem default)
	RTTSec         float64 // per Range request latency
	TokenizerSec   float64 // tokenizer build + prompt encode
	HeadComputeSec float64
	// BandwidthMeasured: BandwidthBps came from a measurement of
	// this link/source (vs an assumed scenario). Estimates are
	// labelled accordingly; byte counts from tensor geometry are
	// exact, times are always model extrapolations.
	BandwidthMeasured bool
	BandwidthSource   string // e.g. "verifier floor 2.3MB/s", "user --bandwidth-mbps"

	// CachedFraction by stage name ("attn","router","ffn","expert",
	// "head","final","embed","header"): share already on SSD/local,
	// fetched at infinite speed in the estimate. Missing = 0 (cold).
	CachedFraction map[string]float64
}

type coldPolicy struct {
	Name string
	// OverlapHead: head+final fetch starts right after headers
	// (cold) instead of head after the last layer (current generic).
	OverlapHead bool
	// DeepPrefetch: all deterministic trunk fetchable after headers,
	// bounded only by concurrency/in-flight (cold), instead of
	// next-layer-only lookahead (current startLayerPrefetch).
	DeepPrefetch bool
	// SublayerSplit: attn compute starts when attn bytes land;
	// router/FFN/expert fetch overlaps it. Off = whole-layer barrier
	// (current ensureLoaded).
	SublayerSplit bool
	// PredictExperts: fetch predicted expert candidates after
	// headers; ExpertHitProb is the share of fetched candidate bytes
	// actually routed to. Waste is reported, never hidden.
	PredictExperts bool
	ExpertHitProb  float64
	// HeaderOneShot: one speculative parallel header Range instead
	// of sequential 4 MiB growth steps (barriers + re-parse).
	HeaderOneShot bool
}

// coldCurrentPolicy mirrors the audited generic path; coldPlannerPolicy
// is the proposed schedule. Both exact: same bytes, same routing.
func coldCurrentPolicy() coldPolicy { return coldPolicy{Name: "current"} }
func coldPlannerPolicy() coldPolicy {
	return coldPolicy{Name: "cold-planner", OverlapHead: true, DeepPrefetch: true,
		SublayerSplit: true, HeaderOneShot: true}
}

type coldTTFTEstimate struct {
	Policy           string  `json:"policy"`
	Seconds          float64 `json:"seconds"`
	HeaderSec        float64 `json:"header_sec"`
	BytesFetched     int64   `json:"bytes_fetched"` // CDN bytes incl. prediction waste
	ExpertWasteBytes int64   `json:"expert_waste_bytes,omitempty"`
	Requests         int     `json:"requests"`
	LowerBoundSec    float64 `json:"lower_bound_sec"` // bytes/bandwidth + header
	// Basis labels what is measured vs extrapolated, e.g.
	// "bytes:exact-geometry time:extrapolation@assumed-bandwidth".
	Basis       string   `json:"basis"`
	Assumptions []string `json:"assumptions,omitempty"`
}

type coldJob struct {
	id       string
	bytes    float64 // remaining
	priority float64 // lower first (deadline ordinal)
	release  float64 // earliest start; -1 = not yet released
	started  bool
	rttLeft  float64
	doneAt   float64 // -1 until done
}

// estimateColdTTFT simulates the first-token critical path with a
// fluid fetch pool: up to Concurrency jobs share BandwidthBps equally
// (each capped at PerConnBps), every job pays RTTSec before bytes
// flow, compute stages depend on their stage bytes as described in
// coldPolicy. Expert bytes release only when routing is known
// (attn compute done) unless PredictExperts. Deterministic and
// head/final/embed bytes are known after headers+tokenizer.
func estimateColdTTFT(in coldTTFTInput, pol coldPolicy) coldTTFTEstimate {
	bw := in.BandwidthBps
	if bw <= 0 {
		bw = 3e6
	}
	perConn := in.PerConnBps
	if perConn <= 0 || perConn > bw {
		perConn = bw
	}
	conc := in.Concurrency
	if conc <= 0 {
		conc = 16
	}
	cached := func(stage string, b int64) float64 {
		f := clampProb(in.CachedFraction[stage])
		return float64(b) * (1 - f)
	}
	est := coldTTFTEstimate{Policy: pol.Name}
	if in.Layers == nil {
		est.Assumptions = append(est.Assumptions, "no layers supplied")
	}
	computeAssumed := false
	for _, l := range in.Layers {
		if l.AttnComputeSec > 0 || l.FFNComputeSec > 0 {
			computeAssumed = true
		}
	}
	if !computeAssumed && in.HeadComputeSec == 0 {
		est.Assumptions = append(est.Assumptions,
			"compute time = 0: fetch-bound lower bound, real TTFT adds prefill+head compute")
	}
	est.Assumptions = append(est.Assumptions,
		fmt.Sprintf("aggregate %.2f MB/s, per-conn %.2f MB/s, concurrency %d, RTT %.0fms",
			bw/1e6, perConn/1e6, conc, in.RTTSec*1000))
	if in.BandwidthMeasured {
		est.Basis = "bytes:exact-geometry time:extrapolation@measured-bandwidth"
	} else {
		est.Basis = "bytes:exact-geometry time:extrapolation@assumed-bandwidth"
	}
	if in.BandwidthSource != "" {
		est.Basis += " (" + in.BandwidthSource + ")"
	}

	// Header phase: sequential 4 MiB steps (current) vs one shot.
	headerBytes := cached("header", in.HeaderBytes)
	steps := 1
	if !pol.HeaderOneShot && headerBytes > 0 {
		steps = int(math.Ceil(headerBytes / (4 << 20)))
	}
	// Parallel subranges inside a step: effective rate is the pool's.
	headerSec := float64(steps)*in.RTTSec + headerBytes/bw
	if headerBytes == 0 {
		headerSec = 0
		steps = 0
	}
	est.HeaderSec = headerSec
	est.Requests += steps
	est.BytesFetched += int64(headerBytes)
	t0 := headerSec + in.TokenizerSec // weights known, prompt encoded

	// Build fetch jobs.
	var jobs []*coldJob
	add := func(id string, b float64, priority float64) *coldJob {
		j := &coldJob{id: id, bytes: b, priority: priority, release: -1, doneAt: -1}
		if b <= 0 {
			j.doneAt = t0
			j.release = t0
		}
		jobs = append(jobs, j)
		if b > 0 {
			est.Requests++
			est.BytesFetched += int64(b)
		}
		return j
	}
	embed := add("embed", cached("embed", in.EmbedBytes), -1)
	final := add("final", cached("final", in.FinalBytes), float64(3*len(in.Layers)))
	headChunks := in.HeadChunks
	if headChunks <= 0 {
		headChunks = 1
	}
	var headJobs []*coldJob
	headEach := cached("head", in.HeadBytes) / float64(headChunks)
	for i := 0; i < headChunks; i++ {
		headJobs = append(headJobs, add(fmt.Sprintf("head%d", i), headEach,
			float64(3*len(in.Layers))+float64(i)/float64(headChunks)))
	}
	type layerJobs struct{ attn, router, ffn, expert *coldJob }
	ljs := make([]layerJobs, len(in.Layers))
	hitProb := clampProb(pol.ExpertHitProb)
	for i, l := range in.Layers {
		expertBytes := cached("expert", l.ExpertBytes)
		if pol.PredictExperts && expertBytes > 0 {
			if hitProb <= 0 {
				hitProb = 0.5
			}
			fetched := expertBytes / hitProb
			est.ExpertWasteBytes += int64(fetched - expertBytes)
			expertBytes = fetched
		}
		ljs[i] = layerJobs{
			attn:   add(fmt.Sprintf("attn%d", i), cached("attn", l.AttnBytes), float64(3*i)),
			router: add(fmt.Sprintf("router%d", i), cached("router", l.RouterBytes), float64(3*i+1)),
			ffn:    add(fmt.Sprintf("ffn%d", i), cached("ffn", l.FFNBytes), float64(3*i+2)),
			expert: add(fmt.Sprintf("expert%d", i), expertBytes, float64(3*i+2)),
		}
	}
	est.LowerBoundSec = headerSec + float64(est.BytesFetched-int64(headerBytes))/bw

	// Releases known at t0.
	release := func(j *coldJob, at float64) {
		if j.release < 0 {
			j.release = at
		}
	}
	release(embed, t0)
	release(final, t0) // current fetches it first; cold overlaps it too
	if pol.OverlapHead {
		for _, h := range headJobs {
			release(h, t0)
		}
	}
	if pol.DeepPrefetch {
		for _, lj := range ljs {
			release(lj.attn, t0)
			release(lj.router, t0)
			release(lj.ffn, t0)
		}
	} else if len(ljs) > 0 {
		// Current: layer 0 loads as a barrier; layer i+1 prefetch
		// starts only when layer i compute starts (below).
		release(ljs[0].attn, t0)
		release(ljs[0].router, t0)
		release(ljs[0].ffn, t0)
	}
	if pol.PredictExperts {
		for _, lj := range ljs {
			release(lj.expert, t0)
		}
	}

	// Compute state machine, advanced by the event loop below.
	// stage per layer: 0 waiting attn, 1 attn computing, 2 waiting
	// ffn inputs, 3 ffn computing, 4 done.
	stage := make([]int, len(in.Layers))
	computeEnd := make([]float64, len(in.Layers))
	prevDone := t0 // when previous layer's FFN finished (embed for i=0 handled via job)
	headReleased := pol.OverlapHead
	finish := -1.0

	now := t0
	for iter := 0; iter < 100000; iter++ {
		// Start compute stages whose inputs are ready at `now`.
		progressed := true
		for progressed {
			progressed = false
			for i := range in.Layers {
				lj := ljs[i]
				switch stage[i] {
				case 0:
					ready := lj.attn.doneAt >= 0 && prevDone <= now+1e-12
					if i == 0 {
						ready = ready && embed.doneAt >= 0
					}
					if !pol.SublayerSplit {
						ready = ready && lj.router.doneAt >= 0 && lj.ffn.doneAt >= 0
					}
					if ready {
						stage[i] = 1
						computeEnd[i] = now + in.Layers[i].AttnComputeSec
						// Next-layer lookahead release (current).
						if !pol.DeepPrefetch && i+1 < len(ljs) {
							release(ljs[i+1].attn, now)
							release(ljs[i+1].router, now)
							release(ljs[i+1].ffn, now)
						}
						progressed = true
					}
				case 1:
					if computeEnd[i] <= now+1e-12 {
						stage[i] = 2
						// Routing known now: exact expert release.
						release(lj.expert, now)
						progressed = true
					}
				case 2:
					if lj.router.doneAt >= 0 && lj.ffn.doneAt >= 0 && lj.expert.doneAt >= 0 {
						stage[i] = 3
						computeEnd[i] = now + in.Layers[i].FFNComputeSec
						progressed = true
					}
				case 3:
					if computeEnd[i] <= now+1e-12 {
						stage[i] = 4
						prevDone = now
						progressed = true
					}
				}
			}
			if len(in.Layers) == 0 || stage[len(stage)-1] == 4 {
				if !headReleased {
					for _, h := range headJobs {
						release(h, now)
					}
					headReleased = true
					progressed = true
				}
				headDone := final.doneAt >= 0 && embed.doneAt >= 0
				for _, h := range headJobs {
					headDone = headDone && h.doneAt >= 0
				}
				if headDone && finish < 0 {
					finish = now + in.HeadComputeSec
				}
			}
		}
		if finish >= 0 {
			break
		}
		// Pick active fetch jobs: released, unfinished, by priority.
		var active []*coldJob
		for _, j := range jobs {
			if j.doneAt < 0 && j.release >= 0 && j.release <= now+1e-12 {
				active = append(active, j)
			}
		}
		sort.SliceStable(active, func(i, k int) bool { return active[i].priority < active[k].priority })
		if len(active) > conc {
			active = active[:conc]
		}
		for _, j := range active {
			if !j.started {
				j.started = true
				j.rttLeft = in.RTTSec
			}
		}
		// Next event: compute end, RTT end, job finish, future release.
		next := math.Inf(1)
		for i := range in.Layers {
			if (stage[i] == 1 || stage[i] == 3) && computeEnd[i] > now {
				next = math.Min(next, computeEnd[i])
			}
		}
		rate := 0.0
		flowing := 0
		for _, j := range active {
			if j.rttLeft > 0 {
				next = math.Min(next, now+j.rttLeft)
			} else {
				flowing++
			}
		}
		if flowing > 0 {
			rate = math.Min(perConn, bw/float64(flowing))
			for _, j := range active {
				if j.rttLeft <= 0 && j.bytes > 0 {
					next = math.Min(next, now+j.bytes/rate)
				}
			}
		}
		for _, j := range jobs {
			if j.doneAt < 0 && j.release > now {
				next = math.Min(next, j.release)
			}
		}
		if math.IsInf(next, 1) {
			// Deadlock guard: should not happen; report what we have.
			est.Assumptions = append(est.Assumptions, "simulation stalled: inputs never became ready")
			finish = now
			break
		}
		dt := next - now
		if dt < 0 {
			dt = 0
		}
		for _, j := range active {
			if j.rttLeft > 0 {
				j.rttLeft -= dt
				if j.rttLeft < 1e-12 {
					j.rttLeft = 0
				}
			} else if rate > 0 {
				j.bytes -= rate * dt
				if j.bytes <= 1e-6 {
					j.bytes = 0
					j.doneAt = next
				}
			}
		}
		now = next
		// Zero-byte / zero-RTT jobs finish immediately when active.
		for _, j := range active {
			if j.doneAt < 0 && j.bytes <= 0 && j.rttLeft <= 0 {
				j.doneAt = now
			}
		}
	}
	est.Seconds = finish
	return est
}

// estimateHeaderFetch compares header strategies in isolation:
// sequential growth steps vs one speculative Range of guessBytes
// (overfetch beyond headerBytes is waste unless the extra bytes are
// cached as the first weight chunks, which inspectHeader discards).
func estimateHeaderFetch(headerBytes, guessBytes int64, bandwidthBps, rttSec float64) (stepSec, oneShotSec float64, wasteBytes int64) {
	if bandwidthBps <= 0 {
		bandwidthBps = 3e6
	}
	if headerBytes <= 0 {
		return 0, 0, 0
	}
	steps := math.Ceil(float64(headerBytes) / (4 << 20))
	stepSec = steps*rttSec + float64(headerBytes)/bandwidthBps
	fetch := guessBytes
	if fetch < headerBytes {
		fetch = headerBytes // guess too small: second fetch, extra RTT
		oneShotSec = 2*rttSec + float64(headerBytes)/bandwidthBps
		return stepSec, oneShotSec, 0
	}
	wasteBytes = fetch - headerBytes
	oneShotSec = rttSec + float64(fetch)/bandwidthBps
	return stepSec, oneShotSec, wasteBytes
}

// --- Mirror / source choice ---------------------------------------------------

type coldSource struct {
	Name         string
	Revision     string // must match the model's pinned revision
	Hash         string // content hash, when known; must match if required
	BandwidthBps float64
	RTTSec       float64
	// Exact: source serves byte-identical ranges of the same file.
	// A re-quantized or re-packed copy is not exact, however fast.
	Exact bool
}

type coldSourceAssignment struct {
	Source    string
	Items     []prewarmItem
	Bytes     int64
	FinishSec float64
}

type coldSourcePlan struct {
	Assignments []coldSourceAssignment
	MakespanSec float64
	Rejected    []string // "name: reason"
	Assumptions []string
}

// assignColdSources plans item->source assignment (LPT: largest item
// to the source finishing earliest, each item paying that source's
// RTT + bytes/bandwidth). Sources that are not byte-exact, or whose
// revision/hash do not match the required identity, are rejected
// outright: a faster mirror of different bytes is a different model.
// clientBandwidthBps caps aggregate throughput; when the sources'
// summed bandwidth exceeds it, each source is scaled down
// proportionally (approximation, stated in Assumptions). Hedging
// (duplicate a straggler range on a second source after a delay) is
// safe only under the same identity checks and first-complete-wins
// with exact-size/hash validation; it is not modelled here.
func assignColdSources(items []prewarmItem, sources []coldSource,
	requiredRevision, requiredHash string, clientBandwidthBps float64) coldSourcePlan {
	var plan coldSourcePlan
	var usable []coldSource
	var sumBW float64
	for _, s := range sources {
		switch {
		case !s.Exact:
			plan.Rejected = append(plan.Rejected, s.Name+": not byte-exact (different quant/packing)")
		case s.BandwidthBps <= 0:
			plan.Rejected = append(plan.Rejected, s.Name+": no bandwidth estimate")
		case requiredRevision != "" && s.Revision != requiredRevision:
			plan.Rejected = append(plan.Rejected,
				fmt.Sprintf("%s: revision %q != required %q", s.Name, s.Revision, requiredRevision))
		case requiredHash != "" && s.Hash != requiredHash:
			plan.Rejected = append(plan.Rejected, s.Name+": content hash mismatch")
		default:
			usable = append(usable, s)
			sumBW += s.BandwidthBps
		}
	}
	if len(usable) == 0 {
		plan.Assumptions = append(plan.Assumptions, "no usable exact source: keep current single-source fetch")
		return plan
	}
	scale := 1.0
	if clientBandwidthBps > 0 && sumBW > clientBandwidthBps {
		scale = clientBandwidthBps / sumBW
		plan.Assumptions = append(plan.Assumptions,
			"source bandwidths scaled proportionally to the client aggregate cap")
	}
	plan.Assignments = make([]coldSourceAssignment, len(usable))
	for i, s := range usable {
		plan.Assignments[i].Source = s.Name
	}
	sorted := append([]prewarmItem(nil), items...)
	sort.SliceStable(sorted, func(i, j int) bool { return sorted[i].Bytes > sorted[j].Bytes })
	for _, it := range sorted {
		best := 0
		bestFinish := math.Inf(1)
		for i, s := range usable {
			f := plan.Assignments[i].FinishSec + s.RTTSec +
				float64(it.Bytes)/(s.BandwidthBps*scale)
			if f < bestFinish {
				best, bestFinish = i, f
			}
		}
		a := &plan.Assignments[best]
		a.Items = append(a.Items, it)
		a.Bytes += it.Bytes
		a.FinishSec = bestFinish
		if bestFinish > plan.MakespanSec {
			plan.MakespanSec = bestFinish
		}
	}
	return plan
}

// --- Progressive / lower-precision options ------------------------------------

type coldQuantOption struct {
	Name       string
	Exact      bool // produces the chosen model's exact first token
	Bytes      int64
	EstSeconds float64
	Verdict    string
}

// evaluateColdQuantOptions lays out precision shortcuts honestly.
// altRatio is an alternate quant file's size relative to the chosen
// file (0 = none known). When exactRequired, only exact options are
// returned as selectable; non-exact ones are still listed with
// Exact=false so a caller can show, never silently take, the trade.
func evaluateColdQuantOptions(activeBytes int64, bandwidthBps, altRatio float64,
	exactRequired bool) []coldQuantOption {
	if bandwidthBps <= 0 {
		bandwidthBps = 3e6
	}
	sec := func(b int64) float64 { return float64(b) / bandwidthBps }
	opts := []coldQuantOption{
		{Name: "chosen-quant-exact", Exact: true, Bytes: activeBytes,
			EstSeconds: sec(activeBytes),
			Verdict:    "baseline: overlap/coalesce/predict, never change bytes"},
		{Name: "draft-then-verify", Exact: true, Bytes: activeBytes,
			EstSeconds: sec(activeBytes),
			Verdict:    "exact only after target verification, so no first-exact-token saving; helps later tokens"},
		{Name: "requantize-after-download", Exact: false, Bytes: activeBytes,
			EstSeconds: sec(activeBytes),
			Verdict:    "saves zero CDN bytes (full download first) and changes values: no TTFT win"},
		{Name: "partial-vocab-head/early-exit", Exact: false, Bytes: activeBytes,
			EstSeconds: sec(activeBytes),
			Verdict:    "can change the sampled token: approximate, explicit opt-in only"},
		{Name: "progressive-bitplanes", Exact: false, Bytes: activeBytes,
			EstSeconds: sec(activeBytes),
			Verdict:    "GGUF has no bit-plane/residual layout; needs a new format + server support"},
	}
	if altRatio > 0 && altRatio < 1 {
		b := int64(float64(activeBytes) * altRatio)
		opts = append(opts, coldQuantOption{
			Name: "alternate-quant-file", Exact: false, Bytes: b, EstSeconds: sec(b),
			Verdict: "different model weights: faster cold start only as an explicit user choice, labelled as such",
		})
	}
	if exactRequired {
		// Keep non-exact visible but clearly unselectable via Exact;
		// sort exact first so a naive [0] pick is always exact.
		sort.SliceStable(opts, func(i, j int) bool { return opts[i].Exact && !opts[j].Exact })
	}
	return opts
}

// coldPlanFromPrewarm aggregates a prewarm plan's missing items into
// estimator layers (for --bandwidth-mbps reporting). Expert bytes in
// the plan are traced candidates, counted at face value; header and
// embedding rows are not in the plan and stay zero (stated).
func coldPlanFromPrewarm(plan *prewarmPlan, missing map[string]bool) coldTTFTInput {
	in := coldTTFTInput{Concurrency: 16}
	byLayer := map[int]*coldLayerInput{}
	maxLayer := -1
	layerOf := func(n int) *coldLayerInput {
		l, ok := byLayer[n]
		if !ok {
			l = &coldLayerInput{}
			byLayer[n] = l
		}
		if n > maxLayer {
			maxLayer = n
		}
		return l
	}
	for _, it := range plan.Items {
		if missing != nil && !missing[it.Key] {
			continue
		}
		info := classifyColdItem(it, nil)
		switch info.Stage {
		case coldStageLMHead:
			in.HeadBytes += it.Bytes
			in.HeadChunks++
		case coldStageFinal:
			in.FinalBytes += it.Bytes
		case coldStageGlobal:
			layerOf(0).AttnBytes += it.Bytes
		case coldStageAttn:
			layerOf(info.Layer).AttnBytes += it.Bytes
		case coldStageRouter:
			layerOf(info.Layer).RouterBytes += it.Bytes
		case coldStageFFN:
			layerOf(info.Layer).FFNBytes += it.Bytes
		case coldStageExpert:
			layerOf(info.Layer).ExpertBytes += it.Bytes
		}
	}
	for i := 0; i <= maxLayer; i++ {
		if l, ok := byLayer[i]; ok {
			in.Layers = append(in.Layers, *l)
		} else {
			in.Layers = append(in.Layers, coldLayerInput{})
		}
	}
	return in
}

// --- Verifier floors (measured byte sets, extrapolated times) -----------------

// coldVerifierFloor is a measured cold first-token byte set from the
// verifier runs. Bytes are measured; minutes at a stated bandwidth
// are a floor extrapolation (compute, RTTs, tokenizer and stragglers
// only add). Never present these minutes as measured TTFT.
type coldVerifierFloor struct {
	Model          string
	TrunkHeadBytes int64 // deterministic trunk + LM head
	ExpertBytes    int64 // routed experts touched by the measured chat
	Note           string
}

func coldVerifierFloors() []coldVerifierFloor {
	return []coldVerifierFloor{
		{Model: "qwen4-35b-a3b", TrunkHeadBytes: 1_603_000_000, ExpertBytes: 1_450_000_000,
			Note: "chat experts; 22-28 min at 2.3 MB/s incl. overhead/compute"},
		{Model: "deepseek-v4.1-flash", TrunkHeadBytes: 6_607_000_000, ExpertBytes: 1_580_000_000,
			Note: "~57-59 min floor at 2.3 MB/s"},
		{Model: "muse-glimmer-30b", TrunkHeadBytes: 10_150_000_000, ExpertBytes: 0,
			Note: "dense: ~74 min at 2.3 MB/s plus compute"},
	}
}

// FloorMinutes is the bandwidth-only floor: total measured bytes /
// bandwidth. bandwidthBps <= 0 uses the verifier's 2.3 MB/s plateau.
func (f coldVerifierFloor) FloorMinutes(bandwidthBps float64) float64 {
	if bandwidthBps <= 0 {
		bandwidthBps = 2.3e6
	}
	return float64(f.TrunkHeadBytes+f.ExpertBytes) / bandwidthBps / 60
}

// coldPrewarmConcurrency picks the prewarm worker count. The old
// fixed default 4 underused the 16-slot Range semaphore
// (loader.go rangeFetchSem) on plans of many small tensors, where
// RTT, not bytes, is the cost. RAM stays bounded by the in-flight
// byte cap regardless of worker count, and each large item already
// splits into parallel subranges, so: small-item plans run 16
// workers, large-item plans 8. Explicit opts.Concurrency wins
// (clamped 1..16 by the caller).
func coldPrewarmConcurrency(missing []prewarmItem, requested int) int {
	if requested > 0 {
		if requested > 16 {
			return 16
		}
		return requested
	}
	if len(missing) == 0 {
		return 4
	}
	var total int64
	for _, it := range missing {
		total += it.Bytes
	}
	avg := total / int64(len(missing))
	switch {
	case avg < 1<<20:
		return 16
	case avg < 8<<20:
		return 12
	default:
		return 8
	}
}
