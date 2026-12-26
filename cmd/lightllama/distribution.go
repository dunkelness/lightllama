package main

// Distribution layer: placement / cache / planning ABOVE the executors.
//
// The native engine is the core and the objective — MoE and dense,
// large and small (architecture.go, qwen4exp.go, deepseek41.go, ...):
// exact, expert-slice granularity, weights streamed CDN -> SSD chunk
// cache (fetch_cache.go) -> RAM. CPU SIMD today; NO native GPU kernels
// yet. This distribution layer is a complement to that engine, never a
// downgrade of the objective to "a layer over llama.cpp": in auto mode
// the planner always chooses native when the architecture is supported,
// at every model size.
//
// llama.cpp (chat.go/consensus.go) is only a fallback/complement: for
// architectures native does not support yet, or when explicitly
// requested. It may use a GPU if that build has support, but stock
// llama.cpp consumes a whole GGUF file via mmap and places whole
// layers/tensors — it cannot consume our per-expert chunk cache.
// External engines/analyses are references to learn from (solved
// technology worth reusing: GGUF, quantization formats, mmap, layer
// offload), not ground truth and not the architecture: the planning,
// cache policy and expert format here are LightLlama's own.
//
// The distribution layer is the planner that sits over both: given the
// tensor geometry (analyze_plan.go), the hardware budgets and measured
// cache behaviour, it decides executor, tier placement (GPU VRAM / RAM /
// SSD cache / CDN), llama.cpp layer offload, native expert-cache sizing
// and prefetch policy — and says why. Everything here is pure (no I/O,
// no env, no network) so it is fixture-testable; wiring it into analyze
// output / the llama.cpp launch flags / fetch-cache config is a thin
// adapter at those call sites, deliberately not done from here while
// other agents own those files.
//
// Honesty rules baked into the types:
//   - A GPU tier is only planned when the chosen executor can really
//     execute there: native needs NativeGPUKernels (false today), and
//     llama.cpp needs LlamaGPU = verified GPU support in that build,
//     not mere device detection (backend.go). Otherwise VRAM is
//     reported unused with the reason, never silently claimed.
//   - Granularity is explicit: native places expert slices, llama.cpp
//     places layers. A plan never promises per-expert GPU placement
//     through stock llama.cpp.
//   - Cache policy is measured, not guessed: below a minimum sample it
//     keeps the current settings and says so.

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"math"
	"sort"
)

// ---------------------------------------------------------------------
// Placement planning
// ---------------------------------------------------------------------

const (
	distExecutorNative = "native"
	distExecutorLlama  = "llama.cpp+lightllama-distribution"
	distExecutorNone   = "none"

	distTierGPU = "gpu"
	distTierRAM = "ram"
	distTierSSD = "ssd"
	distTierCDN = "cdn"
)

// distPlanInput is every input to the planner. Byte fields are 0 =
// unknown; the plan states what it assumed instead of inventing values.
type distPlanInput struct {
	Model string
	// Prefer: ""|auto|native|llama. Auto = native core: native whenever
	// supported (MoE and dense, large and small); llama.cpp only as
	// fallback for unsupported architectures or explicit request.
	Prefer string

	NativeSupported  bool
	NativeGPUKernels bool // false today; flip only with real kernels+tests
	LlamaAvailable   bool
	LlamaGPU         bool // verified GPU support in the llama.cpp build

	TotalBytes         int64
	DeterministicBytes int64 // trunk touched every token
	RoutedExpertBytes  int64 // all routed experts in the file
	LMHeadBytes        int64
	KVBytes            int64 // at the planned context
	PerExpertBytes     int64 // one expert slice (gate+up+down)
	Layers             int
	ExpertLayers       int
	TopK               int

	RAMBytes            int64
	VRAMBytes           int64 // 0 = no GPU / unknown
	SSDCacheBudgetBytes int64
	DiskFreeBytes       int64
	FallbackBudgetBytes int64 // max whole-file download for llama.cpp
}

// distPlacement is one component on one tier, at the granularity the
// executor really supports.
type distPlacement struct {
	Component   string `json:"component"` // kv|deterministic_trunk|lm_head|routed_experts|embedding_rows|whole_model
	Tier        string `json:"tier"`      // gpu|ram|ssd|cdn
	Bytes       int64  `json:"bytes"`
	Granularity string `json:"granularity"` // expert_slice|layer|tensor|row_chunk
	Note        string `json:"note,omitempty"`
}

type distPlan struct {
	Model     string          `json:"model,omitempty"`
	Executor  string          `json:"executor"`
	Reasons   []string        `json:"reasons"`
	Warnings  []string        `json:"warnings,omitempty"`
	Placement []distPlacement `json:"placement,omitempty"`

	// Hybrid GPU+SSD summary. GPUBytes is 0 unless the executor can
	// really execute on GPU (see honesty rules above).
	GPUBytes   int64 `json:"gpu_bytes"`
	RAMBytes   int64 `json:"ram_bytes_planned"`
	SSDBytes   int64 `json:"ssd_bytes_planned"`
	GPULayers  int   `json:"gpu_layers,omitempty"` // llama.cpp layer offload
	TotalLayer int   `json:"total_layers,omitempty"`

	// Native expert-cache sizing (0 on the llama.cpp path: stock
	// llama.cpp has no per-expert cache to size).
	ActiveExpertBytesPerToken int64 `json:"active_expert_bytes_per_token,omitempty"`
	ExpertRAMCacheBytes       int64 `json:"expert_ram_cache_bytes,omitempty"`

	// Directives are abstract instructions for the adapter at the call
	// site (launch flags, prewarm scope, cache config). They are not
	// shell commands: the adapter must translate only flags it has
	// verified against the installed llama.cpp build.
	Directives []string `json:"directives,omitempty"`
}

// buildDistributionPlan chooses executor + placement. Pure.
func buildDistributionPlan(in distPlanInput) distPlan {
	p := distPlan{Model: in.Model, TotalLayer: in.Layers}
	if in.PerExpertBytes > 0 && in.TopK > 0 && in.ExpertLayers > 0 {
		p.ActiveExpertBytesPerToken = in.PerExpertBytes * int64(in.TopK) * int64(in.ExpertLayers)
	}
	llamaFits := in.LlamaAvailable && in.TotalBytes > 0 &&
		(in.FallbackBudgetBytes <= 0 || in.TotalBytes <= in.FallbackBudgetBytes)

	switch {
	case in.Prefer == "native" && in.NativeSupported:
		p.Executor = distExecutorNative
		p.Reasons = append(p.Reasons, "native requested and architecture is native-supported")
	case in.Prefer == "llama" && llamaFits:
		p.Executor = distExecutorLlama
		p.Reasons = append(p.Reasons, "llama.cpp requested and whole model fits the fallback budget")
	case in.Prefer == "llama" && !llamaFits && in.NativeSupported:
		p.Executor = distExecutorNative
		p.Warnings = append(p.Warnings, "llama.cpp requested but unavailable or over the whole-download budget; native instead")
		p.Reasons = append(p.Reasons, "native is the only executor that can run this model without a whole download")
	case in.NativeSupported:
		// Native core at every size: MoE streams expert slices
		// CDN->SSD->RAM with no whole download; dense large streams
		// layers; dense small stays resident. llama.cpp is not the
		// default for small models — it is fallback/complement only.
		p.Executor = distExecutorNative
		if in.RoutedExpertBytes > 0 {
			p.Reasons = append(p.Reasons, "native core: routed-expert model streams expert slices CDN->SSD->RAM, no whole download")
		} else {
			p.Reasons = append(p.Reasons, "native core: dense model on the LightLlama engine (resident or layer-streamed by budget)")
		}
	case llamaFits:
		p.Executor = distExecutorLlama
		p.Reasons = append(p.Reasons, "not native-supported yet; llama.cpp fallback within budget (complement, not the core)")
	default:
		p.Executor = distExecutorNone
		p.Reasons = append(p.Reasons, "neither native support nor a llama.cpp path within budget")
		p.Warnings = append(p.Warnings, "blocked: raise the fallback budget, pick a smaller quant, or wait for native support")
		return p
	}

	if p.Executor == distExecutorNative {
		planNativePlacement(&p, in)
	} else {
		planLlamaPlacement(&p, in)
	}
	return p
}

func planNativePlacement(p *distPlan, in distPlanInput) {
	trunk := in.DeterministicBytes + in.LMHeadBytes
	ramReserve := int64(0)
	if in.RAMBytes > 0 {
		ramReserve = in.RAMBytes / 10 // OS + activations + tokenizer
	}
	ramAvail := in.RAMBytes - ramReserve - in.KVBytes
	if ramAvail < 0 {
		ramAvail = 0
	}

	gpuUsable := in.NativeGPUKernels && in.VRAMBytes > 0
	if in.VRAMBytes > 0 && !in.NativeGPUKernels {
		p.Warnings = append(p.Warnings,
			"GPU VRAM present in budget but native GPU kernels do not exist yet: GPU tier unused by the native executor (llama.cpp could use it if built with GPU support)")
	}

	// KV: RAM for context is the HormigaAI rule; GPU only with real
	// native kernels and room after the trunk.
	kvTier, kvNote := distTierRAM, "context/KV in RAM"
	if gpuUsable && in.VRAMBytes >= trunk+in.KVBytes {
		kvTier, kvNote = distTierGPU, "KV on GPU next to resident trunk (native kernels)"
	}
	if in.KVBytes > 0 {
		p.Placement = append(p.Placement, distPlacement{"kv", kvTier, in.KVBytes, "tensor", kvNote})
	}

	switch {
	case gpuUsable && trunk > 0 && trunk <= in.VRAMBytes:
		p.Placement = append(p.Placement, distPlacement{"deterministic_trunk+lm_head", distTierGPU, trunk, "tensor",
			"hot deterministic weights resident in VRAM; routed experts stay on SSD"})
		p.GPUBytes += trunk
		if kvTier == distTierGPU {
			p.GPUBytes += in.KVBytes
		}
	case trunk > 0 && in.RAMBytes > 0 && trunk <= ramAvail:
		p.Placement = append(p.Placement, distPlacement{"deterministic_trunk+lm_head", distTierRAM, trunk, "tensor",
			"deterministic trunk resident quantized in RAM"})
		p.RAMBytes += trunk
	case trunk > 0:
		p.Placement = append(p.Placement, distPlacement{"deterministic_trunk+lm_head", distTierSSD, trunk, "tensor",
			"trunk exceeds resident budget: layer-streamed from SSD cache (prewarm it), CDN on miss"})
		p.SSDBytes += trunk
		p.Directives = append(p.Directives, "prewarm deterministic trunk + LM head into the SSD cache before first chat")
	}
	if kvTier == distTierRAM {
		p.RAMBytes += in.KVBytes
	}

	if in.RoutedExpertBytes > 0 {
		p.Placement = append(p.Placement, distPlacement{"routed_experts", distTierSSD, in.RoutedExpertBytes, "expert_slice",
			"expert slices in budgeted SSD cache, CDN Range fetch on miss; only top-k per layer are touched per token"})
		p.SSDBytes += min64(in.RoutedExpertBytes, max64(in.SSDCacheBudgetBytes-p.SSDBytes, 0))
		if in.SSDCacheBudgetBytes > 0 && in.RoutedExpertBytes > in.SSDCacheBudgetBytes {
			p.Warnings = append(p.Warnings, fmt.Sprintf(
				"routed experts (%d B) exceed SSD cache budget (%d B): cache holds the hot subset, cold experts refetch from CDN; measured policy decides eviction",
				in.RoutedExpertBytes, in.SSDCacheBudgetBytes))
		}
		// RAM expert tier: only from RAM left after KV+trunk, capped at
		// a few tokens of active experts. Default posture stays
		// RAM-for-KV; fetch_cache keeps this tier demand-admitted.
		ramLeft := ramAvail - p.RAMBytes + in.KVBytes // RAMBytes already excl. KV here unless kv in RAM
		if kvTier == distTierRAM {
			ramLeft = in.RAMBytes - ramReserve - p.RAMBytes
		}
		if p.ActiveExpertBytesPerToken > 0 && ramLeft > 0 {
			p.ExpertRAMCacheBytes = min64(4*p.ActiveExpertBytesPerToken, ramLeft/2)
		}
		p.Directives = append(p.Directives,
			"expert fetch via budgeted SSD LRU + singleflight (fetch_cache.go); prefetch next layer from previous routing, admission-controlled")
	}
	p.Placement = append(p.Placement, distPlacement{"embedding_rows", distTierSSD, 0, "row_chunk",
		"row-addressed: only touched rows fetched/cached, never the whole table"})
}

func planLlamaPlacement(p *distPlan, in distPlanInput) {
	// Stock llama.cpp: whole GGUF materialized on SSD, mmap'd; GPU
	// placement is whole layers (tensor overrides at best), never
	// per-expert. The distribution layer's job here is choosing the
	// offload split, the SSD home and the cache budget — not pretending
	// llama.cpp streams our expert slices.
	p.SSDBytes = in.TotalBytes
	p.Placement = append(p.Placement, distPlacement{"whole_model", distTierSSD, in.TotalBytes, "layer",
		"whole GGUF materialized in the SSD cache and mmap'd by llama.cpp; stock llama.cpp cannot consume the per-expert chunk cache"})
	if in.SSDCacheBudgetBytes > 0 && in.TotalBytes > in.SSDCacheBudgetBytes {
		p.Warnings = append(p.Warnings, "whole model exceeds the SSD cache budget: llama.cpp home must live outside the budgeted chunk cache or the budget must grow")
	}
	if in.DiskFreeBytes > 0 && in.TotalBytes > in.DiskFreeBytes {
		p.Warnings = append(p.Warnings, "whole model does not fit free disk: llama.cpp path blocked until space is freed")
	}

	if in.LlamaGPU && in.VRAMBytes > 0 && in.Layers > 0 && in.TotalBytes > 0 {
		perLayer := in.TotalBytes / int64(in.Layers)
		if perLayer > 0 {
			// Reserve 10% VRAM for KV/compute buffers (llama.cpp-managed).
			usable := in.VRAMBytes - in.VRAMBytes/10
			layers := int(usable / perLayer)
			if layers > in.Layers {
				layers = in.Layers
			}
			p.GPULayers = layers
			p.GPUBytes = int64(layers) * perLayer
			p.Placement = append(p.Placement, distPlacement{"deterministic_trunk+lm_head", distTierGPU, p.GPUBytes, "layer",
				fmt.Sprintf("%d/%d layers offloaded to GPU by llama.cpp; remaining layers mmap from SSD (hybrid GPU+SSD)", layers, in.Layers)})
			p.Directives = append(p.Directives,
				fmt.Sprintf("llama.cpp: offload %d layers to GPU (adapter translates to verified flags of the installed build), mmap the rest from SSD", layers))
		}
	} else {
		if in.VRAMBytes > 0 && !in.LlamaGPU {
			p.Warnings = append(p.Warnings,
				"GPU present but llama.cpp GPU support not verified for this build: planning CPU+SSD mmap, no GPU claim")
		}
		p.Directives = append(p.Directives, "llama.cpp: CPU execution, mmap weights from SSD cache home")
	}
	if in.KVBytes > 0 {
		tier, note := distTierRAM, "KV managed by llama.cpp in RAM"
		if p.GPULayers > 0 {
			tier, note = distTierGPU, "KV managed by llama.cpp, expected in reserved VRAM headroom"
		}
		p.Placement = append(p.Placement, distPlacement{"kv", tier, in.KVBytes, "tensor", note})
		if tier == distTierRAM {
			p.RAMBytes += in.KVBytes
		}
	}
	if in.RoutedExpertBytes > 0 {
		p.Warnings = append(p.Warnings,
			"routed experts ride inside llama.cpp layers: no per-expert SSD/GPU placement on this path; native executor is the expert-streaming path")
	}
	p.Directives = append(p.Directives,
		"keep native executor for routed-expert/huge models; this plan does not retire it")
}

func min64(a, b int64) int64 {
	if a < b {
		return a
	}
	return b
}
func max64(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}

// ---------------------------------------------------------------------
// Measured cache policy
// ---------------------------------------------------------------------

// distCacheMeasurements mirrors fetchCacheMetrics (fetch_cache.go) plus
// current settings. Policy decisions cite these numbers in Reasons.
type distCacheMeasurements struct {
	DemandHits, DemandMisses  int64
	HitBytes, CDNBytes        int64
	PrefetchUsedBytes         int64
	PrefetchWastedBytes       int64
	PrefetchSkipped           int64
	Evictions, EvictedBytes   int64
	CurrentPrefetchConcurrent int
	CurrentSSDBudgetBytes     int64
	DiskFreeBytes             int64
	ActiveExpertBytesPerToken int64
	RAMBudgetBytes            int64 // RAM available for an expert tier
}

type distCachePolicy struct {
	SampleSufficient    bool     `json:"sample_sufficient"`
	PrefetchEnabled     bool     `json:"prefetch_enabled"`
	PrefetchConcurrent  int      `json:"prefetch_concurrent"`
	AdmissionMinProb    float64  `json:"admission_min_prob"` // min predicted-use probability to prefetch
	SSDBudgetBytes      int64    `json:"ssd_budget_bytes"`
	ExpertRAMCacheBytes int64    `json:"expert_ram_cache_bytes"`
	HitRate             float64  `json:"hit_rate"`
	PrefetchPrecision   float64  `json:"prefetch_precision"` // used/(used+wasted) bytes; -1 = no data
	Reasons             []string `json:"reasons"`
}

const distMinPolicySample = 100 // demand accesses before adapting

// distMeasuredCachePolicy adapts prefetch/budgets from measurements.
// Below the minimum sample it returns current settings unchanged.
func distMeasuredCachePolicy(m distCacheMeasurements) distCachePolicy {
	cur := m.CurrentPrefetchConcurrent
	if cur <= 0 {
		cur = defaultPrefetchConcurrent
	}
	pol := distCachePolicy{
		PrefetchEnabled: true, PrefetchConcurrent: cur,
		AdmissionMinProb: 0.35, SSDBudgetBytes: m.CurrentSSDBudgetBytes,
		PrefetchPrecision: -1,
	}
	sample := m.DemandHits + m.DemandMisses
	if sample > 0 {
		pol.HitRate = float64(m.DemandHits) / float64(sample)
	}
	if used := m.PrefetchUsedBytes + m.PrefetchWastedBytes; used > 0 {
		pol.PrefetchPrecision = float64(m.PrefetchUsedBytes) / float64(used)
	}
	if sample < distMinPolicySample {
		pol.Reasons = append(pol.Reasons, fmt.Sprintf(
			"only %d demand accesses measured (< %d): keeping current policy, no adaptation on noise", sample, distMinPolicySample))
		return pol
	}
	pol.SampleSufficient = true

	switch {
	case pol.PrefetchPrecision >= 0 && pol.PrefetchPrecision < 0.35:
		pol.PrefetchEnabled = false
		pol.PrefetchConcurrent = 0
		pol.AdmissionMinProb = 0.8
		pol.Reasons = append(pol.Reasons, fmt.Sprintf(
			"prefetch precision %.2f (used %d B, wasted %d B): prefetch disabled until routing prediction improves",
			pol.PrefetchPrecision, m.PrefetchUsedBytes, m.PrefetchWastedBytes))
	case pol.PrefetchPrecision >= 0.7:
		pol.PrefetchConcurrent = cur + 2
		if pol.PrefetchConcurrent > 8 {
			pol.PrefetchConcurrent = 8
		}
		pol.AdmissionMinProb = 0.2
		pol.Reasons = append(pol.Reasons, fmt.Sprintf(
			"prefetch precision %.2f: raising concurrency to %d, admission threshold 0.20",
			pol.PrefetchPrecision, pol.PrefetchConcurrent))
		if m.ActiveExpertBytesPerToken > 0 && m.RAMBudgetBytes > 0 {
			pol.ExpertRAMCacheBytes = min64(2*m.ActiveExpertBytesPerToken, m.RAMBudgetBytes)
			pol.Reasons = append(pol.Reasons, "proven hot experts earn a bounded RAM tier (demand-admitted only)")
		}
	case pol.PrefetchPrecision >= 0:
		pol.AdmissionMinProb = clampFloat(1-pol.PrefetchPrecision, 0.2, 0.6)
		pol.Reasons = append(pol.Reasons, fmt.Sprintf(
			"prefetch precision %.2f: keeping concurrency %d, admission threshold %.2f",
			pol.PrefetchPrecision, pol.PrefetchConcurrent, pol.AdmissionMinProb))
	default:
		pol.Reasons = append(pol.Reasons, "no prefetch outcomes measured yet: keeping current prefetch settings")
	}

	if m.Evictions > 0 && pol.HitRate < 0.5 && m.CurrentSSDBudgetBytes > 0 {
		grown := m.CurrentSSDBudgetBytes + m.CurrentSSDBudgetBytes/2
		if m.DiskFreeBytes > 0 {
			// Grow only into actually-free disk, keep 1 GiB headroom.
			if cap := m.CurrentSSDBudgetBytes + max64(m.DiskFreeBytes-(1<<30), 0); grown > cap {
				grown = cap
			}
		}
		if grown > m.CurrentSSDBudgetBytes {
			pol.SSDBudgetBytes = grown
			pol.Reasons = append(pol.Reasons, fmt.Sprintf(
				"hit rate %.2f with %d evictions: SSD budget %d -> %d B (bounded by free disk)",
				pol.HitRate, m.Evictions, m.CurrentSSDBudgetBytes, grown))
		} else {
			pol.Reasons = append(pol.Reasons, fmt.Sprintf(
				"hit rate %.2f with %d evictions but no free disk to grow the SSD budget: rely on eviction scoring + prefetch admission",
				pol.HitRate, m.Evictions))
		}
	}
	return pol
}

func clampFloat(v, lo, hi float64) float64 {
	return math.Min(hi, math.Max(lo, v))
}

// distPrefetchAdmit is the admission gate: probability threshold AND
// the fetch_cache rule that prefetch may only displace unused
// prefetches (never demanded data), checked before any CDN traffic.
func distPrefetchAdmit(pol distCachePolicy, predictedProb float64, bytes, ssdFreeBytes, evictableUnusedPrefetchBytes int64) (bool, string) {
	if !pol.PrefetchEnabled {
		return false, "prefetch disabled by measured policy"
	}
	if predictedProb < pol.AdmissionMinProb {
		return false, fmt.Sprintf("predicted use %.2f below admission threshold %.2f", predictedProb, pol.AdmissionMinProb)
	}
	if bytes > ssdFreeBytes+evictableUnusedPrefetchBytes {
		return false, "does not fit without evicting demanded data"
	}
	return true, "admitted"
}

// distCacheEntryStat is one cached slice's measured value inputs.
type distCacheEntryStat struct {
	Key              string
	Bytes            int64
	Hits             int64
	AgeSeconds       float64 // since last demand hit
	PrefetchedUnused bool
	RefetchCostMs    float64 // measured CDN/SSD refetch cost
	Pinned           bool    // reader in flight / next layer: never evict
}

// distCacheKeepScore is value density: expected saved refetch cost per
// byte, decayed by age. Unused prefetches are discounted hard — a
// prediction that never paid off is the first thing to go.
func distCacheKeepScore(e distCacheEntryStat) float64 {
	if e.Pinned {
		return math.Inf(1)
	}
	bytes := float64(max64(e.Bytes, 1))
	score := float64(e.Hits+1) * math.Max(e.RefetchCostMs, 1) / bytes
	score /= 1 + math.Max(e.AgeSeconds, 0)/3600 // halved after ~1h idle
	if e.PrefetchedUnused {
		score *= 0.1
	}
	return score
}

// distCacheVictim picks the lowest keep-score unpinned entry.
func distCacheVictim(entries []distCacheEntryStat) (string, float64, bool) {
	bestKey, bestScore, found := "", math.Inf(1), false
	for _, e := range entries {
		if e.Pinned {
			continue
		}
		if s := distCacheKeepScore(e); s < bestScore {
			bestKey, bestScore, found = e.Key, s, true
		}
	}
	return bestKey, bestScore, found
}

// ---------------------------------------------------------------------
// Contiguous expert format ordered by co-activation (LLXP v1)
// ---------------------------------------------------------------------
//
// Routed experts that fire together should sit together on SSD, so one
// token's expert set is a few sequential spans instead of top-k random
// reads (and one CDN Range can warm a co-active cluster). LLXP packs
// each expert's parts (gate/up/down slices) contiguously, experts
// ordered within their layer by greedy co-activation chaining from a
// routing trace, layers sequential. It is a cache-side repacking of
// slices we already fetch — the GGUF on the CDN is untouched, and the
// native engine can read either form. Format (little-endian):
//
//	header 32 B: magic "LLXP", version u16=1, headerLen u16=32,
//	             entryCount u32, alignment u32, indexOffset u64,
//	             totalLen u64
//	payload:     expert blobs at alignment-aligned offsets, parts
//	             concatenated in declared order
//	index:       per entry: layer i32, id i32, partCount u16,
//	             reserved u16, offset u64, length u64, crc32 u32
//	             (of payload), then partCount x partLen u64

type distExpertRef struct {
	Layer int `json:"layer"`
	ID    int `json:"id"`
}

type distExpertBlob struct {
	Ref   distExpertRef
	Parts [][]byte // e.g. gate, up, down slices, in execution order
}

type distBundleEntry struct {
	Ref      distExpertRef `json:"ref"`
	Offset   int64         `json:"offset"`
	Length   int64         `json:"length"`
	PartLens []int64       `json:"part_lens"`
	CRC32    uint32        `json:"crc32"`
}

type distBundleManifest struct {
	Order       []distExpertRef   `json:"order"`
	Entries     []distBundleEntry `json:"entries"`
	Alignment   int               `json:"alignment"`
	CostBefore  float64           `json:"adjacency_cost_before"` // identity order
	CostAfter   float64           `json:"adjacency_cost_after"`  // co-activation order
	SpansBefore int               `json:"read_spans_before"`
	SpansAfter  int               `json:"read_spans_after"`
}

const (
	distBundleMagic   = "LLXP"
	distBundleVersion = 1
	distBundleHeader  = 32
)

// distCoactivationOrder orders refs layer by layer; within a layer a
// greedy chain: start at the highest-degree expert, then repeatedly
// append the unplaced expert most co-active with the last placed one
// (ties: higher degree, then lower id — fully deterministic).
// trace events are routing sets (refs that fired together); only
// same-layer pairs count, experts of different layers never co-fire.
func distCoactivationOrder(refs []distExpertRef, trace [][]distExpertRef) []distExpertRef {
	byLayer := map[int][]distExpertRef{}
	var layers []int
	for _, r := range refs {
		if _, ok := byLayer[r.Layer]; !ok {
			layers = append(layers, r.Layer)
		}
		byLayer[r.Layer] = append(byLayer[r.Layer], r)
	}
	sort.Ints(layers)

	weight := map[[2]distExpertRef]float64{}
	degree := map[distExpertRef]float64{}
	for _, ev := range trace {
		for i := 0; i < len(ev); i++ {
			for j := i + 1; j < len(ev); j++ {
				a, b := ev[i], ev[j]
				if a.Layer != b.Layer || a == b {
					continue
				}
				weight[[2]distExpertRef{a, b}]++
				weight[[2]distExpertRef{b, a}]++
				degree[a]++
				degree[b]++
			}
		}
	}

	var order []distExpertRef
	for _, layer := range layers {
		pool := append([]distExpertRef(nil), byLayer[layer]...)
		sort.Slice(pool, func(i, j int) bool { return pool[i].ID < pool[j].ID })
		placed := map[distExpertRef]bool{}
		var last *distExpertRef
		for len(placed) < len(pool) {
			best, bestKey := distExpertRef{}, [3]float64{-1, -1, 0}
			for _, cand := range pool {
				if placed[cand] {
					continue
				}
				w := 0.0
				if last != nil {
					w = weight[[2]distExpertRef{*last, cand}]
				}
				key := [3]float64{w, degree[cand], -float64(cand.ID)}
				if key[0] > bestKey[0] || (key[0] == bestKey[0] && key[1] > bestKey[1]) ||
					(key[0] == bestKey[0] && key[1] == bestKey[1] && key[2] > bestKey[2]) {
					best, bestKey = cand, key
				}
			}
			placed[best] = true
			order = append(order, best)
			b := best
			last = &b
		}
	}
	return order
}

// distAdjacencyCost is the weighted sum of position distances between
// co-active experts under an order — the locality objective LLXP
// ordering minimises (lower = more sequential reads).
func distAdjacencyCost(order []distExpertRef, trace [][]distExpertRef) float64 {
	pos := map[distExpertRef]int{}
	for i, r := range order {
		pos[r] = i
	}
	cost := 0.0
	for _, ev := range trace {
		for i := 0; i < len(ev); i++ {
			for j := i + 1; j < len(ev); j++ {
				a, b := ev[i], ev[j]
				if a.Layer != b.Layer {
					continue
				}
				pa, oka := pos[a]
				pb, okb := pos[b]
				if oka && okb {
					cost += math.Abs(float64(pa - pb))
				}
			}
		}
	}
	return cost
}

// distReadSpans counts sequential read spans a trace needs under an
// order, merging expert positions at most maxGap apart (one span =
// one pread / one CDN Range).
func distReadSpans(order []distExpertRef, trace [][]distExpertRef, maxGap int) int {
	pos := map[distExpertRef]int{}
	for i, r := range order {
		pos[r] = i
	}
	spans := 0
	for _, ev := range trace {
		seen := map[int]bool{}
		var ps []int
		for _, r := range ev {
			if p, ok := pos[r]; ok && !seen[p] {
				seen[p] = true
				ps = append(ps, p)
			}
		}
		sort.Ints(ps)
		for i, p := range ps {
			if i == 0 || p-ps[i-1] > maxGap {
				spans++
			}
		}
	}
	return spans
}

func alignUp(v, alignment int64) int64 {
	if alignment <= 1 {
		return v
	}
	return (v + alignment - 1) / alignment * alignment
}

// packExpertBundle writes an LLXP bundle: experts in co-activation
// order, each blob contiguous and alignment-aligned, CRC per expert.
func packExpertBundle(blobs []distExpertBlob, trace [][]distExpertRef, alignment int) ([]byte, distBundleManifest, error) {
	if alignment <= 0 {
		alignment = 4096
	}
	byRef := map[distExpertRef]distExpertBlob{}
	var refs []distExpertRef
	for _, b := range blobs {
		if len(b.Parts) == 0 {
			return nil, distBundleManifest{}, fmt.Errorf("expert %v: no parts", b.Ref)
		}
		if _, dup := byRef[b.Ref]; dup {
			return nil, distBundleManifest{}, fmt.Errorf("expert %v: duplicate blob", b.Ref)
		}
		byRef[b.Ref] = b
		refs = append(refs, b.Ref)
	}
	identity := append([]distExpertRef(nil), refs...)
	sort.Slice(identity, func(i, j int) bool {
		if identity[i].Layer != identity[j].Layer {
			return identity[i].Layer < identity[j].Layer
		}
		return identity[i].ID < identity[j].ID
	})
	order := distCoactivationOrder(refs, trace)
	man := distBundleManifest{
		Order: order, Alignment: alignment,
		CostBefore:  distAdjacencyCost(identity, trace),
		CostAfter:   distAdjacencyCost(order, trace),
		SpansBefore: distReadSpans(identity, trace, 1),
		SpansAfter:  distReadSpans(order, trace, 1),
	}

	var buf bytes.Buffer
	buf.Write(make([]byte, distBundleHeader)) // patched at the end
	for _, ref := range order {
		blob := byRef[ref]
		pad := alignUp(int64(buf.Len()), int64(alignment)) - int64(buf.Len())
		buf.Write(make([]byte, pad))
		entry := distBundleEntry{Ref: ref, Offset: int64(buf.Len())}
		h := crc32.NewIEEE()
		for _, part := range blob.Parts {
			buf.Write(part)
			h.Write(part)
			entry.PartLens = append(entry.PartLens, int64(len(part)))
			entry.Length += int64(len(part))
		}
		entry.CRC32 = h.Sum32()
		man.Entries = append(man.Entries, entry)
	}
	indexOffset := int64(buf.Len())
	for _, e := range man.Entries {
		var fixed [32]byte
		binary.LittleEndian.PutUint32(fixed[0:4], uint32(int32(e.Ref.Layer)))
		binary.LittleEndian.PutUint32(fixed[4:8], uint32(int32(e.Ref.ID)))
		binary.LittleEndian.PutUint16(fixed[8:10], uint16(len(e.PartLens)))
		binary.LittleEndian.PutUint64(fixed[12:20], uint64(e.Offset))
		binary.LittleEndian.PutUint64(fixed[20:28], uint64(e.Length))
		binary.LittleEndian.PutUint32(fixed[28:32], e.CRC32)
		buf.Write(fixed[:])
		for _, l := range e.PartLens {
			var b [8]byte
			binary.LittleEndian.PutUint64(b[:], uint64(l))
			buf.Write(b[:])
		}
	}
	out := buf.Bytes()
	copy(out[0:4], distBundleMagic)
	binary.LittleEndian.PutUint16(out[4:6], distBundleVersion)
	binary.LittleEndian.PutUint16(out[6:8], distBundleHeader)
	binary.LittleEndian.PutUint32(out[8:12], uint32(len(man.Entries)))
	binary.LittleEndian.PutUint32(out[12:16], uint32(alignment))
	binary.LittleEndian.PutUint64(out[16:24], uint64(indexOffset))
	binary.LittleEndian.PutUint64(out[24:32], uint64(len(out)))
	return out, man, nil
}

// distExpertBundle is a parsed, CRC-verified LLXP bundle.
type distExpertBundle struct {
	data      []byte
	entries   map[distExpertRef]distBundleEntry
	order     []distExpertRef
	alignment int
}

func openExpertBundle(data []byte) (*distExpertBundle, error) {
	if len(data) < distBundleHeader || string(data[0:4]) != distBundleMagic {
		return nil, fmt.Errorf("not an LLXP bundle")
	}
	if v := binary.LittleEndian.Uint16(data[4:6]); v != distBundleVersion {
		return nil, fmt.Errorf("LLXP version %d, want %d", v, distBundleVersion)
	}
	count := int(binary.LittleEndian.Uint32(data[8:12]))
	alignment := int(binary.LittleEndian.Uint32(data[12:16]))
	indexOffset := int64(binary.LittleEndian.Uint64(data[16:24]))
	totalLen := int64(binary.LittleEndian.Uint64(data[24:32]))
	if totalLen != int64(len(data)) || indexOffset < distBundleHeader || indexOffset > totalLen {
		return nil, fmt.Errorf("LLXP header lengths inconsistent (total %d, file %d, index %d)", totalLen, len(data), indexOffset)
	}
	b := &distExpertBundle{data: data, entries: map[distExpertRef]distBundleEntry{}, alignment: alignment}
	off := indexOffset
	for i := 0; i < count; i++ {
		if off+32 > totalLen {
			return nil, fmt.Errorf("LLXP index truncated at entry %d", i)
		}
		fixed := data[off : off+32]
		e := distBundleEntry{
			Ref: distExpertRef{
				Layer: int(int32(binary.LittleEndian.Uint32(fixed[0:4]))),
				ID:    int(int32(binary.LittleEndian.Uint32(fixed[4:8]))),
			},
			Offset: int64(binary.LittleEndian.Uint64(fixed[12:20])),
			Length: int64(binary.LittleEndian.Uint64(fixed[20:28])),
			CRC32:  binary.LittleEndian.Uint32(fixed[28:32]),
		}
		parts := int(binary.LittleEndian.Uint16(fixed[8:10]))
		off += 32
		var sum int64
		for j := 0; j < parts; j++ {
			if off+8 > totalLen {
				return nil, fmt.Errorf("LLXP index truncated in part lengths")
			}
			l := int64(binary.LittleEndian.Uint64(data[off : off+8]))
			off += 8
			e.PartLens = append(e.PartLens, l)
			sum += l
		}
		if sum != e.Length || e.Offset < distBundleHeader || e.Offset+e.Length > indexOffset {
			return nil, fmt.Errorf("LLXP entry %v out of bounds", e.Ref)
		}
		if alignment > 1 && e.Offset%int64(alignment) != 0 {
			return nil, fmt.Errorf("LLXP entry %v offset %d not %d-aligned", e.Ref, e.Offset, alignment)
		}
		if crc32.ChecksumIEEE(data[e.Offset:e.Offset+e.Length]) != e.CRC32 {
			return nil, fmt.Errorf("LLXP entry %v CRC mismatch", e.Ref)
		}
		if _, dup := b.entries[e.Ref]; dup {
			return nil, fmt.Errorf("LLXP duplicate entry %v", e.Ref)
		}
		b.entries[e.Ref] = e
		b.order = append(b.order, e.Ref)
	}
	return b, nil
}

// Order returns experts in bundle (co-activation) order.
func (b *distExpertBundle) Order() []distExpertRef {
	return append([]distExpertRef(nil), b.order...)
}

// Expert returns copies of the expert's parts (gate/up/down...).
func (b *distExpertBundle) Expert(ref distExpertRef) ([][]byte, error) {
	e, ok := b.entries[ref]
	if !ok {
		return nil, fmt.Errorf("expert %v not in bundle", ref)
	}
	var parts [][]byte
	off := e.Offset
	for _, l := range e.PartLens {
		parts = append(parts, append([]byte(nil), b.data[off:off+l]...))
		off += l
	}
	return parts, nil
}
