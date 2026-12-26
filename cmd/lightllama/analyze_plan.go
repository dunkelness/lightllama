package main

// Deep GGUF analysis / optimization plan: the layer under `analyze`.
//
// consensus.go's analyze answers "does it fit, roughly" from the catalog
// size. This file answers the questions that decide how LightLlama should
// actually run a model of any size, dense or MoE, from the mapped tensor
// table alone (headers only, zero weight bytes downloaded):
//
//   - what every tensor is (embedding, attention, MLA, SSM, dense FFN,
//     routed/shared expert, router, norm, LM head, indexer, PLE/engram,
//     hyper-connections, other), per layer and globally;
//   - bytes per layer, split deterministic (touched every token) vs
//     routed-expert (touched only when the router picks them);
//   - active bytes/params per token: dense = whole trunk, MoE = trunk +
//     top-k expert slices per expert layer + one embedding row + the full
//     LM head (every vocab row is dotted per token, chunked or not);
//   - resident vs streamed under the native engine's real memory shape
//     (architecture.go: deterministic matrices load lazily per layer and
//     stay resident quantized; routed experts, embedding rows and LM-head
//     row chunks stream from SSD/CDN cache), plus the recommended
//     resident cap when the trunk does not fit the RAM budget;
//   - exact KV bytes/token from tensor shapes (attn_k/attn_v rows, MLA
//     latent width, sliding-window caps, SSM constant state) instead of
//     sampler_kv.go's size-tier heuristic, and the largest context that
//     fits a KV budget;
//   - a strategy (native-resident, native-stream, prewarm+native-stream,
//     fallback, native-stream-tight, blocked) with the reasons, warnings
//     and next commands, as text and as JSON-ready structs.
//
// Everything here is pure: buildAnalyzePlanFromTensors takes a mapped
// GGUFInfo plus explicit hardware/policy options and does no I/O, no env
// reads and no network. buildAnalyzePlan is the thin adapter from the
// types analyze already has (Model, shardSet, hardwareProfile).
//
// Hooking into analyze (consensus.go runAnalyzeCommand) is one line in
// each output branch, e.g. after the report map is built:
//
//	report["plan"] = buildAnalyzePlan(m, set, hw)
//
// and in the text branch:
//
//	fmt.Fprint(out, formatAnalyzePlan(buildAnalyzePlan(m, set, hw)))
//
// Assumptions are stated in the plan itself (Assumptions/Warnings), never
// silently baked in: unknown GGML types count as 0 known bytes, a missing
// expert_used_count makes routed-active a 1-expert lower bound, and MTP /
// nextn blocks (not executed by the trunk forward) count toward file size
// but not toward active or resident bytes.

import (
	"fmt"
	"sort"
	"strings"
)

// Tensor classes. Stable strings: they are JSON keys in analyze output.
const (
	tensorClassEmbed       = "embed"
	tensorClassLMHead      = "lm_head"
	tensorClassNorm        = "norm"
	tensorClassAttention   = "attention"
	tensorClassMLA         = "mla"
	tensorClassSSM         = "ssm"
	tensorClassFFNDense    = "ffn_dense"
	tensorClassExpertRoute = "expert_routed"
	tensorClassExpertShare = "expert_shared"
	tensorClassRouter      = "router"
	tensorClassIndexer     = "indexer"
	tensorClassPLE         = "ple_engram"
	tensorClassHyperConn   = "hyper_connection"
	tensorClassOther       = "other"
)

// analyzePlanOptions is every non-tensor input to the plan. Zero values
// mean "unknown / default", and the plan says so in Assumptions.
type analyzePlanOptions struct {
	ModelName string
	SizeGB    float64 // catalog size; 0 = derive from tensor bytes

	RAMBytes         int64 // 0 = unknown
	DiskFreeBytes    int64 // 0 = unknown
	CacheBudgetBytes int64 // SSD fetch-cache budget; 0 = unknown
	CPUs             int

	// Hybrid local/remote (hybrid.go): model bytes already on local
	// disk (complete GGUF or .part prefixes, headers included).
	LocalBytes         int64
	LocalShardsPresent int
	LocalShardsTotal   int

	ContextTokens int    // KV sizing context; 0 = 8192
	KVQuant       string // "" = f16 | f32 | f16 | q8_0 | q4_0

	// Policy inputs from the caller (consensus.go owns the policy).
	FallbackEligible    bool
	FallbackKnown       bool // false = eligibility not evaluated
	FallbackBudgetBytes int64
	NativeUnsupported   []string // tensors the native engine refuses
	NativeEngine        string   // generic|qwen4exp|deepseek41, informational
}

// analyzeClassStat aggregates one tensor class (globally or in a layer).
type analyzeClassStat struct {
	Class               string `json:"class"`
	Tensors             int    `json:"tensors"`
	Bytes               int64  `json:"bytes"`
	Elements            int64  `json:"elements"`
	ActiveBytesPerToken int64  `json:"active_bytes_per_token"`
	ResidentBytes       int64  `json:"resident_bytes"`
	StreamedBytes       int64  `json:"streamed_bytes"`
}

type analyzeLayerPlan struct {
	Layer               int                `json:"layer"`
	Kind                string             `json:"kind"` // dense|moe|ssm+moe|mla+moe|mtp|...
	Tensors             int                `json:"tensors"`
	Bytes               int64              `json:"bytes"`
	DeterministicBytes  int64              `json:"deterministic_bytes"`
	RoutedExpertBytes   int64              `json:"routed_expert_bytes"`
	ActiveBytesPerToken int64              `json:"active_bytes_per_token"`
	ResidentBytes       int64              `json:"resident_bytes"`
	StreamedBytes       int64              `json:"streamed_bytes"`
	ExpertCount         int                `json:"expert_count,omitempty"`
	PerExpertBytes      int64              `json:"per_expert_bytes,omitempty"` // gate+up+down slice, one expert
	ByClass             []analyzeClassStat `json:"by_class,omitempty"`
}

type analyzeKVPlan struct {
	Mode                string `json:"mode"` // gqa|mla-latent|ssm|hybrid|unknown
	KVQuant             string `json:"kv_quant"`
	AttentionLayers     int    `json:"attention_layers"`
	SSMLayers           int    `json:"ssm_layers"`
	SlidingLayers       int    `json:"sliding_layers"`
	SlidingWindow       int    `json:"sliding_window,omitempty"`
	BytesPerToken       int64  `json:"bytes_per_token"` // uncapped: every attention layer grows
	ContextTokens       int    `json:"context_tokens"`
	BytesAtContext      int64  `json:"bytes_at_context"` // sliding layers capped at the window
	ModelContextTokens  int    `json:"model_context_tokens,omitempty"`
	BytesAtModelContext int64  `json:"bytes_at_model_context,omitempty"`
	SSMStateBytes       int64  `json:"ssm_state_bytes,omitempty"` // constant, not per token
	MaxContextForBudget int    `json:"max_context_for_kv_budget,omitempty"`
	KVBudgetBytes       int64  `json:"kv_budget_bytes,omitempty"`
	Note                string `json:"note,omitempty"`
}

type analyzeRAMPlan struct {
	RAMBytes               int64 `json:"ram_bytes,omitempty"`
	ResidentBytes          int64 `json:"resident_bytes"` // native shape: deterministic trunk stays resident
	RecommendedResidentCap int64 `json:"recommended_resident_cap_bytes,omitempty"`
	LayerStreamBytes       int64 `json:"layer_stream_bytes,omitempty"` // trunk bytes above the cap
	KVBytesAtContext       int64 `json:"kv_bytes_at_context"`
	HeadroomBytes          int64 `json:"headroom_bytes,omitempty"` // RAM - resident - KV - 10% reserve; may be < 0
	Fits                   bool  `json:"fits"`
	CacheBudgetBytes       int64 `json:"cache_budget_bytes,omitempty"`
	PrewarmFitsCache       bool  `json:"prewarm_fits_cache,omitempty"`
	RoutedFitsCache        bool  `json:"routed_fits_cache,omitempty"`
	DiskFreeBytes          int64 `json:"disk_free_bytes,omitempty"`
	TotalFitsDisk          bool  `json:"total_fits_disk,omitempty"`
}

// analyzeHybridPlan is the local-first accounting: what the CDN
// still has to supply vs what SSD already holds, and the budgets
// governing the discretionary part (prefetch network, disk reserve).
type analyzeHybridPlan struct {
	LocalBytes            int64 `json:"local_bytes,omitempty"`
	LocalShardsPresent    int   `json:"local_shards_present,omitempty"`
	LocalShardsTotal      int   `json:"local_shards_total,omitempty"`
	RemoteBytesApprox     int64 `json:"remote_bytes_approx"` // total - local (headers make this approximate)
	FullyLocal            bool  `json:"fully_local,omitempty"`
	CacheBudgetBytes      int64 `json:"cache_budget_bytes,omitempty"`
	DiskReserveBytes      int64 `json:"disk_reserve_bytes,omitempty"`
	PrefetchInflightBytes int64 `json:"prefetch_inflight_bytes,omitempty"` // -1 = unlimited
	PrefetchCallBytes     int64 `json:"prefetch_call_budget_bytes,omitempty"`
}

type analyzePlan struct {
	Model        string `json:"model,omitempty"`
	Architecture string `json:"architecture,omitempty"`
	Kind         string `json:"kind"` // dense|moe|mixed|unknown
	NativeEngine string `json:"native_engine,omitempty"`

	Tensors       int  `json:"tensors"`
	Layers        int  `json:"layers"`
	TrunkLayers   int  `json:"trunk_layers"`
	MTPLayers     int  `json:"mtp_layers,omitempty"`
	ExpertLayers  int  `json:"expert_layers"`
	DenseLayers   int  `json:"dense_layers"`
	SSMLayers     int  `json:"ssm_layers,omitempty"`
	MLALayers     int  `json:"mla_layers,omitempty"`
	Hidden        int  `json:"hidden,omitempty"`
	Vocab         int  `json:"vocab,omitempty"`
	ExpertCount   int  `json:"expert_count,omitempty"`
	ExpertTopK    int  `json:"expert_top_k,omitempty"`
	SharedExperts int  `json:"shared_experts,omitempty"`
	TiedLMHead    bool `json:"tied_lm_head,omitempty"`

	TotalBytes          int64   `json:"total_bytes"` // known bytes from tensor geometry
	TotalElements       int64   `json:"total_elements"`
	UnknownTypeTensors  int     `json:"unknown_type_tensors,omitempty"`
	DeterministicBytes  int64   `json:"deterministic_bytes"` // touched every token, excl. embed row/head
	RoutedExpertBytes   int64   `json:"routed_expert_bytes"` // trunk only: what decode may fetch
	MTPBytes            int64   `json:"mtp_bytes,omitempty"` // nextn blocks: in file, never fetched
	EmbedBytes          int64   `json:"embed_bytes"`
	LMHeadBytes         int64   `json:"lm_head_bytes"`
	ActiveBytesPerToken int64   `json:"active_bytes_per_token"`
	ActiveElements      int64   `json:"active_elements_per_token"`
	ActiveRatio         float64 `json:"active_ratio"` // active bytes / total bytes
	ResidentBytes       int64   `json:"resident_bytes"`
	StreamedBytes       int64   `json:"streamed_bytes"` // routed + embed rows + LM-head chunks (per-token fetch set)
	PrewarmBytes        int64   `json:"prewarm_bytes"`  // deterministic + LM head, as prewarm.go warms
	PerExpertBytes      int64   `json:"per_expert_bytes,omitempty"`

	Cold       analyzeColdPlan    `json:"cold"`
	Classes    []analyzeClassStat `json:"classes"`
	LayerPlans []analyzeLayerPlan `json:"layers_detail,omitempty"`
	KV         analyzeKVPlan      `json:"kv"`
	RAM        analyzeRAMPlan     `json:"ram"`
	Hybrid     analyzeHybridPlan  `json:"hybrid"`

	Strategy    string   `json:"strategy"`
	Reasons     []string `json:"reasons"`
	Warnings    []string `json:"warnings,omitempty"`
	Assumptions []string `json:"assumptions,omitempty"`
	Next        []string `json:"next,omitempty"`
}

// classifyAnalyzeTensor maps a GGUF tensor name to (class, layer, expertID).
// layer is -1 for globals; expertID is -1 unless the per-expert layout
// blk.N.ffn_gate.<id>.weight names one. Name-driven only: shapes are the
// caller's business. Order matters — indexer/PLE/SSM fragments also contain
// "attn"/"ffn", the shared-expert gate also contains "_shexp", and MLA
// norms are norms, not latent projections.
func classifyAnalyzeTensor(name string) (class string, layer, expertID int) {
	layer, expertID = -1, -1
	rest := name
	if n := tensorLayer(name); n >= 0 {
		layer = n
		rest = strings.TrimPrefix(name, fmt.Sprintf("blk.%d.", n))
	}
	switch {
	case layer < 0 && (embeddingTensors[name] || strings.HasSuffix(name, "token_embd.weight")):
		return tensorClassEmbed, layer, expertID
	case layer < 0 && (name == "output.weight" || name == "lm_head.weight"):
		return tensorClassLMHead, layer, expertID
	case strings.Contains(rest, "indexer"):
		return tensorClassIndexer, layer, expertID
	case strings.Contains(rest, "engram") || strings.HasPrefix(rest, "ple_"):
		return tensorClassPLE, layer, expertID
	case strings.HasPrefix(rest, "hc_") || strings.Contains(rest, "_hc_") ||
		strings.HasPrefix(rest, "output_hc"):
		return tensorClassHyperConn, layer, expertID
	case strings.HasPrefix(rest, "ssm_") || strings.Contains(rest, "shortconv"):
		return tensorClassSSM, layer, expertID
	case isRoutedExpertTensor(name):
		if m := routedPerExpertRe.FindStringSubmatch(name); m != nil {
			parts := strings.Split(name, ".")
			if len(parts) > 3 {
				fmt.Sscanf(parts[3], "%d", &expertID)
			}
		}
		return tensorClassExpertRoute, layer, expertID
	case strings.Contains(rest, "ffn_gate_inp") || strings.Contains(rest, "exp_probs_b") ||
		strings.Contains(rest, "router"):
		return tensorClassRouter, layer, expertID
	case strings.Contains(rest, "_shexp") || strings.Contains(rest, "shared_expert"):
		return tensorClassExpertShare, layer, expertID
	case strings.Contains(rest, "_norm") || strings.HasSuffix(rest, "norm.weight") ||
		rest == "output_norm.weight":
		return tensorClassNorm, layer, expertID
	case strings.Contains(rest, "attn_kv_a_mqa") || strings.Contains(rest, "attn_kv_b") ||
		strings.Contains(rest, "attn_q_a") || strings.Contains(rest, "attn_q_b") ||
		rest == "attn_kv.weight":
		return tensorClassMLA, layer, expertID
	case strings.HasPrefix(rest, "attn_") || strings.Contains(rest, "attn_"):
		return tensorClassAttention, layer, expertID
	case strings.HasPrefix(rest, "ffn_"):
		return tensorClassFFNDense, layer, expertID
	case layer < 0 && strings.Contains(rest, "norm"):
		return tensorClassNorm, layer, expertID
	default:
		return tensorClassOther, layer, expertID
	}
}

// kvBytesPerValue mirrors KVCache storage (kernels.go/sampler_kv.go):
// quantized KV pays the ggml block geometry, scales included.
func kvBytesPerValue(quant string) float64 {
	switch strings.ToLower(quant) {
	case "f32":
		return 4
	case "q8_0":
		return 34.0 / 32
	case "q4_0":
		return 18.0 / 32
	default: // f16/bf16 and the "" default
		return 2
	}
}

// maxContextForKV solves globalBPT*ctx + slidingBPT*min(ctx,window) <= budget.
// window <= 0 means no sliding cap. Returns 0 when it cannot be solved.
func maxContextForKV(globalBPT, slidingBPT float64, window int, budget int64) int {
	if budget <= 0 || globalBPT+slidingBPT <= 0 {
		return 0
	}
	if window <= 0 || slidingBPT == 0 {
		return int(float64(budget) / (globalBPT + slidingBPT))
	}
	// Region 1: ctx <= window, both terms grow.
	if ctx := int(float64(budget) / (globalBPT + slidingBPT)); ctx <= window {
		return ctx
	}
	// Region 2: sliding term pinned at window*slidingBPT.
	rest := float64(budget) - slidingBPT*float64(window)
	if globalBPT == 0 {
		return 1 << 30 // KV stops growing; context is not KV-bound
	}
	if rest < 0 {
		return window
	}
	return int(rest / globalBPT) // bytes(ctx)=global*ctx+sliding*window
}

// analyzeColdPlan is the cold-CDN first-token estimate (coldplan.go):
// current generic schedule vs cold-planner schedule at assumed
// bandwidths. Byte counts are exact tensor geometry; times are
// extrapolations at assumed bandwidth with zero compute (fetch-bound
// floors), labelled as such in every scenario's Basis. The 2.3 MB/s
// scenario is the verifier-measured CDN plateau; the others are
// assumed. Prompt embedding rows assume 128 unique prompt tokens.
type analyzeColdPlan struct {
	HeaderBytes   int64              `json:"header_bytes,omitempty"`
	EmbedRowBytes int64              `json:"embed_row_bytes,omitempty"`
	PromptTokens  int                `json:"prompt_tokens_assumed"`
	Scenarios     []coldTTFTEstimate `json:"scenarios,omitempty"`
	QuantOptions  []coldQuantOption  `json:"quant_options,omitempty"`
	Notes         []string           `json:"notes,omitempty"`
}

func buildAnalyzeColdPlan(plan analyzePlan, headerBytes int64) analyzeColdPlan {
	cold := analyzeColdPlan{HeaderBytes: headerBytes, PromptTokens: 128}
	if plan.Vocab > 0 && plan.EmbedBytes > 0 {
		cold.EmbedRowBytes = plan.EmbedBytes / int64(plan.Vocab)
	}
	in := coldTTFTInput{
		HeaderBytes: headerBytes,
		EmbedBytes:  cold.EmbedRowBytes * int64(cold.PromptTokens),
		HeadBytes:   plan.LMHeadBytes,
		Concurrency: 16,
		RTTSec:      0.05,
	}
	if plan.Vocab > 0 {
		in.HeadChunks = (plan.Vocab + decodeLMHeadChunkRows - 1) / decodeLMHeadChunkRows
	}
	// Final norm is inside DeterministicBytes but not in any layer;
	// layer deterministic sums exclude globals, so the remainder is
	// final/global bytes.
	var layerDet int64
	for _, lp := range plan.LayerPlans {
		if lp.Kind == "mtp" {
			continue
		}
		layerDet += lp.DeterministicBytes
		l := coldLayerInput{}
		for _, cs := range lp.ByClass {
			switch cs.Class {
			case tensorClassRouter:
				l.RouterBytes += cs.Bytes
			case tensorClassFFNDense, tensorClassExpertShare:
				l.FFNBytes += cs.Bytes
			case tensorClassExpertRoute:
				// handled below from per-expert geometry
			case tensorClassNorm:
				l.AttnBytes += cs.Bytes / 2
				l.RouterBytes += cs.Bytes - cs.Bytes/2
			default:
				l.AttnBytes += cs.ResidentBytes
			}
		}
		if lp.PerExpertBytes > 0 && plan.ExpertTopK > 0 {
			l.ExpertBytes = lp.PerExpertBytes * int64(plan.ExpertTopK)
		}
		in.Layers = append(in.Layers, l)
	}
	if plan.DeterministicBytes > layerDet {
		in.FinalBytes = plan.DeterministicBytes - layerDet
	}
	for _, sc := range []struct {
		mbps     float64
		measured bool
		source   string
	}{
		{2.3, true, "verifier CDN plateau 2.3MB/s"},
		{10, false, "assumed 10MB/s"},
		{50, false, "assumed 50MB/s"},
	} {
		for _, pol := range []coldPolicy{coldCurrentPolicy(), coldPlannerPolicy()} {
			scIn := in
			scIn.BandwidthBps = sc.mbps * 1e6
			scIn.PerConnBps = scIn.BandwidthBps / 4
			scIn.BandwidthMeasured = sc.measured
			scIn.BandwidthSource = sc.source
			cold.Scenarios = append(cold.Scenarios, estimateColdTTFT(scIn, pol))
		}
	}
	cold.QuantOptions = evaluateColdQuantOptions(plan.ActiveBytesPerToken, 2.3e6, 0, true)
	cold.Notes = []string{
		"times are fetch-bound floors (compute=0) extrapolated from exact byte geometry; not measured TTFT",
		"cold-planner = head/final overlap trunk, deep deterministic prefetch, sublayer split, one-shot header; same exact bytes/routing",
		"expert bytes release only after router compute (exact routing); prediction waste is not included",
	}
	return cold
}

// buildAnalyzePlanFromTensors is the pure core. info may be a merged
// shard view (shardSet.Merged) or a single GGUF header.
func buildAnalyzePlanFromTensors(info *GGUFInfo, opts analyzePlanOptions) analyzePlan {
	plan := analyzePlan{Model: opts.ModelName, Kind: "unknown", NativeEngine: opts.NativeEngine}
	if info == nil || len(info.Tensors) == 0 {
		plan.Strategy = "blocked"
		plan.Reasons = []string{"no mapped tensor table: run pull/analyze to map CDN headers first"}
		plan.Warnings = append(plan.Warnings, "empty GGUFInfo: plan has no tensor evidence")
		return plan
	}
	arch := info.Metadata["general.architecture"]
	plan.Architecture = arch
	ctx := opts.ContextTokens
	if ctx <= 0 {
		ctx = 8192
		plan.Assumptions = append(plan.Assumptions, "context_tokens defaulted to 8192 for KV sizing")
	}
	kvQuant := opts.KVQuant
	if kvQuant == "" {
		kvQuant = "f16"
		plan.Assumptions = append(plan.Assumptions, "KV sized as f16 (2 B/value); q8_0 roughly halves it, q4_0 quarters it")
	}
	bpv := kvBytesPerValue(kvQuant)

	// --- metadata scalars (shapes below cross-check them) ---
	metaExperts := archMetaInt(info, arch, ".expert_count", 0)
	topK := archMetaInt(info, arch, ".expert_used_count", 0)
	plan.SharedExperts = archMetaInt(info, arch, ".expert_shared_count", 0)
	blockCount := archMetaInt(info, arch, ".block_count", 0)
	nextN := archMetaInt(info, arch, ".nextn_predict_layers", 0)
	modelCtx := archMetaInt(info, arch, ".context_length", 0)
	slidingWindow := archMetaInt(info, arch, ".attention.sliding_window", 0)
	// Sliding pattern, when typed metadata carries it (Glimmer): 1 = sliding.
	var slidingPattern []bool
	if arr, ok := info.MetadataArrays[arch+".attention.sliding_window_pattern"]; ok && arr.len() > 0 {
		for _, v := range arr.Uints {
			slidingPattern = append(slidingPattern, v != 0)
		}
	}

	// --- first pass: classify, size, find geometry ---
	type entry struct {
		t       TensorInfo
		class   string
		layer   int
		expert  int
		bytes   int64
		elems   int64
		unknown bool
	}
	entries := make([]entry, 0, len(info.Tensors))
	maxLayer := -1
	shapeExperts := 0
	perExpertIDs := map[int]map[int]bool{} // layer -> expert ids (per-expert layout)
	hasLMHead, hasEmbed := false, false
	for _, t := range info.Tensors {
		class, layer, expertID := classifyAnalyzeTensor(t.Name)
		b := int64(tensorBytes(t))
		e := entry{t: t, class: class, layer: layer, expert: expertID,
			bytes: b, elems: int64(tensorElements(t)), unknown: b == 0 && tensorElements(t) > 0}
		entries = append(entries, e)
		if layer > maxLayer {
			maxLayer = layer
		}
		switch class {
		case tensorClassLMHead:
			hasLMHead = true
		case tensorClassEmbed:
			hasEmbed = true
			if dims := matrixDims(t.Dims); t.Name == "token_embd.weight" && len(dims) == 2 {
				// 1-padded GGUF dims ([hidden vocab 1 1], Glimmer)
				// are the same matrix decode/prewarm chunk.
				plan.Hidden, plan.Vocab = int(dims[0]), int(dims[1])
			}
		case tensorClassExpertRoute:
			if len(t.Dims) == 3 && int(t.Dims[2]) > shapeExperts {
				shapeExperts = int(t.Dims[2])
			}
			if expertID >= 0 {
				if perExpertIDs[layer] == nil {
					perExpertIDs[layer] = map[int]bool{}
				}
				perExpertIDs[layer][expertID] = true
			}
		}
	}
	plan.Tensors = len(entries)
	plan.Layers = maxLayer + 1
	plan.TrunkLayers = plan.Layers
	if nextN > 0 && blockCount > nextN && plan.Layers >= blockCount-nextN {
		plan.TrunkLayers = blockCount - nextN
		plan.MTPLayers = plan.Layers - plan.TrunkLayers
		if plan.MTPLayers > 0 {
			plan.Assumptions = append(plan.Assumptions,
				fmt.Sprintf("%d nextn/MTP block(s) at the end are not executed by the trunk forward: counted in total bytes, excluded from active/resident", plan.MTPLayers))
		}
	}
	if blockCount > 0 && blockCount != plan.Layers {
		plan.Warnings = append(plan.Warnings,
			fmt.Sprintf("block_count=%d but %d layers in tensor table (split GGUF not fully mapped?)", blockCount, plan.Layers))
	}
	plan.ExpertCount = metaExperts
	if plan.ExpertCount == 0 {
		plan.ExpertCount = shapeExperts
	} else if shapeExperts > 0 && shapeExperts != metaExperts {
		plan.Warnings = append(plan.Warnings,
			fmt.Sprintf("expert_count metadata=%d but expert tensors carry %d experts; shapes win for byte math", metaExperts, shapeExperts))
		plan.ExpertCount = shapeExperts
	}
	for _, ids := range perExpertIDs {
		if len(ids) > plan.ExpertCount {
			plan.ExpertCount = len(ids)
		}
	}
	plan.ExpertTopK = topK
	if plan.ExpertCount > 0 && topK <= 0 {
		plan.Warnings = append(plan.Warnings,
			"expert_used_count missing: routed active bytes are a 1-expert lower bound, top-k cannot be guessed")
		topK = 1
	}
	if topK > plan.ExpertCount && plan.ExpertCount > 0 {
		plan.Warnings = append(plan.Warnings,
			fmt.Sprintf("expert_used_count=%d exceeds expert_count=%d; capped for byte math", topK, plan.ExpertCount))
		topK = plan.ExpertCount
	}
	plan.TiedLMHead = hasEmbed && !hasLMHead
	if plan.TiedLMHead {
		plan.Assumptions = append(plan.Assumptions,
			"no output.weight: LM head is tied to token_embd, so the full embedding matrix is dotted per token (row-streamed in chunks)")
	}

	// --- second pass: active/resident/streamed per tensor ---
	// Native memory shape: deterministic trunk resident quantized; routed
	// experts, embedding rows and LM-head chunks streamed via SSD/CDN.
	classAgg := map[string]*analyzeClassStat{}
	layerAgg := map[int]*analyzeLayerPlan{}
	layerClass := map[int]map[string]*analyzeClassStat{}
	agg := func(m map[string]*analyzeClassStat, class string) *analyzeClassStat {
		s, ok := m[class]
		if !ok {
			s = &analyzeClassStat{Class: class}
			m[class] = s
		}
		return s
	}
	// KV geometry accumulators, per trunk layer.
	type kvLayer struct {
		kDim, vDim int // GQA rows; MLA: kDim = latent width, vDim = 0
		mla, ssm   bool
	}
	kvLayers := map[int]*kvLayer{}
	kvOf := func(layer int) *kvLayer {
		k, ok := kvLayers[layer]
		if !ok {
			k = &kvLayer{}
			kvLayers[layer] = k
		}
		return k
	}

	for _, e := range entries {
		plan.TotalBytes += e.bytes
		plan.TotalElements += e.elems
		if e.unknown {
			plan.UnknownTypeTensors++
		}
		isMTP := e.layer >= plan.TrunkLayers && plan.MTPLayers > 0
		if isMTP {
			plan.MTPBytes += e.bytes
		}
		var active, activeElems, resident, streamed int64
		if !isMTP {
			switch e.class {
			case tensorClassEmbed:
				plan.EmbedBytes += e.bytes
				row, rowElems := e.bytes, e.elems
				if dims := matrixDims(e.t.Dims); len(dims) == 2 && dims[1] > 0 {
					row = e.bytes / int64(dims[1])
					rowElems = e.elems / int64(dims[1])
				}
				active, activeElems, streamed = row, rowElems, e.bytes
				if plan.TiedLMHead && e.t.Name == "token_embd.weight" {
					// Tied head: full matrix dotted per token on top of the row fetch.
					active += e.bytes
					activeElems += e.elems
					plan.LMHeadBytes += e.bytes
				}
			case tensorClassLMHead:
				plan.LMHeadBytes += e.bytes
				active, activeElems, streamed = e.bytes, e.elems, e.bytes
			case tensorClassExpertRoute:
				plan.RoutedExpertBytes += e.bytes
				experts := plan.ExpertCount
				if len(e.t.Dims) == 3 && e.t.Dims[2] > 0 {
					experts = int(e.t.Dims[2])
				}
				if experts > 0 {
					active = e.bytes * int64(topK) / int64(experts)
					activeElems = e.elems * int64(topK) / int64(experts)
				} else {
					active, activeElems = e.bytes, e.elems
				}
				streamed = e.bytes
			case tensorClassPLE:
				// engram_kv is hash-row-addressed; ple_* projections are dense.
				if strings.Contains(e.t.Name, "engram_kv") && len(e.t.Dims) == 2 && e.t.Dims[1] > 0 {
					active = e.bytes / int64(e.t.Dims[1])
					activeElems = e.elems / int64(e.t.Dims[1])
					streamed = e.bytes
				} else {
					active, activeElems, resident = e.bytes, e.elems, e.bytes
					plan.DeterministicBytes += e.bytes
				}
			default:
				// attention, mla, ssm, dense FFN, shared expert, router,
				// norm, indexer, hyper-connection, other: every token.
				active, activeElems, resident = e.bytes, e.elems, e.bytes
				plan.DeterministicBytes += e.bytes
			}
		}
		plan.ActiveBytesPerToken += active
		plan.ActiveElements += activeElems
		plan.ResidentBytes += resident
		plan.StreamedBytes += streamed

		cs := agg(classAgg, e.class)
		cs.Tensors++
		cs.Bytes += e.bytes
		cs.Elements += e.elems
		cs.ActiveBytesPerToken += active
		cs.ResidentBytes += resident
		cs.StreamedBytes += streamed

		if e.layer >= 0 {
			lp, ok := layerAgg[e.layer]
			if !ok {
				lp = &analyzeLayerPlan{Layer: e.layer}
				layerAgg[e.layer] = lp
				layerClass[e.layer] = map[string]*analyzeClassStat{}
			}
			lp.Tensors++
			lp.Bytes += e.bytes
			lp.ActiveBytesPerToken += active
			lp.ResidentBytes += resident
			lp.StreamedBytes += streamed
			if e.class == tensorClassExpertRoute {
				lp.RoutedExpertBytes += e.bytes
				if len(e.t.Dims) == 3 && int(e.t.Dims[2]) > lp.ExpertCount {
					lp.ExpertCount = int(e.t.Dims[2])
				}
			} else if !isMTP {
				lp.DeterministicBytes += resident
			}
			lcs := agg(layerClass[e.layer], e.class)
			lcs.Tensors++
			lcs.Bytes += e.bytes
			lcs.Elements += e.elems
			lcs.ActiveBytesPerToken += active
			lcs.ResidentBytes += resident
			lcs.StreamedBytes += streamed

			// KV geometry from shapes, trunk layers only.
			if !isMTP {
				rest := strings.TrimPrefix(e.t.Name, fmt.Sprintf("blk.%d.", e.layer))
				switch {
				case rest == "attn_k.weight" && len(e.t.Dims) == 2:
					kvOf(e.layer).kDim = int(e.t.Dims[1])
				case rest == "attn_v.weight" && len(e.t.Dims) == 2:
					kvOf(e.layer).vDim = int(e.t.Dims[1])
				case e.class == tensorClassMLA && (strings.Contains(rest, "attn_kv_a_mqa") || rest == "attn_kv.weight") && len(e.t.Dims) == 2:
					k := kvOf(e.layer)
					k.mla = true
					k.kDim = int(e.t.Dims[1]) // latent + rope width, cached once
				case e.class == tensorClassSSM:
					kvOf(e.layer).ssm = true
				}
			}
		}
	}
	if plan.TotalBytes > 0 {
		plan.ActiveRatio = float64(plan.ActiveBytesPerToken) / float64(plan.TotalBytes)
	}
	plan.PrewarmBytes = plan.DeterministicBytes + plan.LMHeadBytes
	if plan.UnknownTypeTensors > 0 {
		plan.Warnings = append(plan.Warnings,
			fmt.Sprintf("%d tensor(s) have unknown GGML types: counted as 0 bytes, totals are lower bounds", plan.UnknownTypeTensors))
	}
	if other := classAgg[tensorClassOther]; other != nil && plan.TotalBytes > 0 &&
		other.Bytes*20 > plan.TotalBytes {
		plan.Warnings = append(plan.Warnings,
			fmt.Sprintf("unclassified 'other' tensors are %s (>5%% of total): classification gap, treated as deterministic/resident", formatBytes(other.Bytes)))
	}

	// --- per-layer kinds and expert slice size ---
	for layer := 0; layer < plan.Layers; layer++ {
		lp := layerAgg[layer]
		if lp == nil {
			continue
		}
		if lp.ExpertCount == 0 && lp.RoutedExpertBytes > 0 {
			lp.ExpertCount = plan.ExpertCount
		}
		if lp.ExpertCount > 0 && lp.RoutedExpertBytes > 0 {
			lp.PerExpertBytes = lp.RoutedExpertBytes / int64(lp.ExpertCount)
		}
		classes := layerClass[layer]
		var parts []string
		has := func(c string) bool { _, ok := classes[c]; return ok }
		switch {
		case layer >= plan.TrunkLayers && plan.MTPLayers > 0:
			lp.Kind = "mtp"
		default:
			if has(tensorClassSSM) {
				parts = append(parts, "ssm")
				plan.SSMLayers++
			}
			if has(tensorClassMLA) {
				parts = append(parts, "mla")
				plan.MLALayers++
			} else if has(tensorClassAttention) {
				parts = append(parts, "attn")
			}
			if has(tensorClassExpertRoute) {
				parts = append(parts, "moe")
				plan.ExpertLayers++
			} else if has(tensorClassFFNDense) {
				parts = append(parts, "dense")
				plan.DenseLayers++
			}
			lp.Kind = strings.Join(parts, "+")
			if lp.Kind == "" {
				lp.Kind = "other"
			}
		}
		for _, cs := range classes {
			lp.ByClass = append(lp.ByClass, *cs)
		}
		sort.Slice(lp.ByClass, func(i, j int) bool { return lp.ByClass[i].Bytes > lp.ByClass[j].Bytes })
		plan.LayerPlans = append(plan.LayerPlans, *lp)
	}
	if plan.ExpertLayers > 0 && plan.ExpertCount > 0 {
		plan.PerExpertBytes = plan.RoutedExpertBytes / int64(plan.ExpertLayers) / int64(plan.ExpertCount)
	}
	switch {
	case plan.ExpertLayers == 0:
		plan.Kind = "dense"
	case plan.DenseLayers > 0:
		plan.Kind = "mixed"
	default:
		plan.Kind = "moe"
	}
	for _, cs := range classAgg {
		plan.Classes = append(plan.Classes, *cs)
	}
	sort.Slice(plan.Classes, func(i, j int) bool { return plan.Classes[i].Bytes > plan.Classes[j].Bytes })

	// --- KV plan: exact from shapes, sliding-capped ---
	kv := analyzeKVPlan{KVQuant: kvQuant, ContextTokens: ctx,
		ModelContextTokens: modelCtx, SlidingWindow: slidingWindow}
	var globalBPT, slidingBPT float64
	for layer := 0; layer < plan.TrunkLayers; layer++ {
		k := kvLayers[layer]
		if k == nil {
			continue
		}
		if k.ssm && k.kDim == 0 {
			kv.SSMLayers++
			continue
		}
		if k.kDim == 0 {
			continue
		}
		kv.AttentionLayers++
		dim := k.kDim + k.vDim // MLA: vDim=0, latent cached once
		bpt := float64(dim) * bpv
		sliding := slidingWindow > 0 && (slidingPattern == nil ||
			(layer < len(slidingPattern) && slidingPattern[layer]))
		if sliding {
			kv.SlidingLayers++
			slidingBPT += bpt
		} else {
			globalBPT += bpt
		}
	}
	kv.BytesPerToken = int64(globalBPT + slidingBPT)
	kvAt := func(c int) int64 {
		eff := c
		if slidingWindow > 0 && eff > slidingWindow {
			eff = slidingWindow
		}
		return int64(globalBPT*float64(c) + slidingBPT*float64(eff))
	}
	kv.BytesAtContext = kvAt(ctx)
	if modelCtx > 0 {
		kv.BytesAtModelContext = kvAt(modelCtx)
	}
	if kv.SSMLayers > 0 {
		// Constant recurrent state: value_heads * state_size^2 f32 per layer
		// (ssm.go), plus conv history is comparatively tiny.
		state := archMetaInt(info, arch, ".ssm.state_size", 0)
		vHeads := archMetaInt(info, arch, ".ssm.time_step_rank", 0)
		if state > 0 && vHeads > 0 {
			kv.SSMStateBytes = int64(kv.SSMLayers) * int64(vHeads) * int64(state) * int64(state) * 4
		} else {
			kv.Note = "SSM layers present but ssm.state_size/time_step_rank metadata missing: constant state not sized"
		}
	}
	switch {
	case kv.AttentionLayers > 0 && kv.SSMLayers > 0:
		kv.Mode = "hybrid"
	case plan.MLALayers > 0 && kv.AttentionLayers > 0:
		kv.Mode = "mla-latent"
	case kv.AttentionLayers > 0:
		kv.Mode = "gqa"
	case kv.SSMLayers > 0:
		kv.Mode = "ssm"
	default:
		kv.Mode = "unknown"
		plan.Warnings = append(plan.Warnings, "no attn_k/attn_v or MLA latent tensors found: KV bytes unknown, not zero")
	}
	if opts.RAMBytes > 0 {
		kv.KVBudgetBytes = opts.RAMBytes / 4 // same 25% rule as kvBudgetBytes()
		kv.MaxContextForBudget = maxContextForKV(globalBPT, slidingBPT, slidingWindow, kv.KVBudgetBytes)
	}
	plan.KV = kv

	// --- RAM / cache / disk budget ---
	ram := analyzeRAMPlan{RAMBytes: opts.RAMBytes, ResidentBytes: plan.ResidentBytes,
		KVBytesAtContext: kv.BytesAtContext + kv.SSMStateBytes,
		CacheBudgetBytes: opts.CacheBudgetBytes, DiskFreeBytes: opts.DiskFreeBytes}
	if opts.RAMBytes > 0 {
		reserve := opts.RAMBytes / 10
		ram.HeadroomBytes = opts.RAMBytes - plan.ResidentBytes - ram.KVBytesAtContext - reserve
		ram.Fits = ram.HeadroomBytes >= 0
		capBytes := opts.RAMBytes*3/4 - ram.KVBytesAtContext
		if capBytes < 0 {
			capBytes = 0
		}
		ram.RecommendedResidentCap = capBytes
		if plan.ResidentBytes > capBytes {
			ram.LayerStreamBytes = plan.ResidentBytes - capBytes
		}
	} else {
		plan.Assumptions = append(plan.Assumptions, "RAM unknown: resident fit not evaluated")
	}
	if opts.CacheBudgetBytes > 0 {
		ram.PrewarmFitsCache = plan.PrewarmBytes <= opts.CacheBudgetBytes
		ram.RoutedFitsCache = plan.RoutedExpertBytes <= opts.CacheBudgetBytes
	}
	if opts.DiskFreeBytes > 0 {
		ram.TotalFitsDisk = plan.TotalBytes <= opts.DiskFreeBytes
	}
	plan.RAM = ram

	// --- hybrid local/remote ---
	local := opts.LocalBytes
	if local > plan.TotalBytes {
		local = plan.TotalBytes
	}
	if local < 0 {
		local = 0
	}
	plan.Hybrid = analyzeHybridPlan{
		LocalBytes:            opts.LocalBytes,
		LocalShardsPresent:    opts.LocalShardsPresent,
		LocalShardsTotal:      opts.LocalShardsTotal,
		RemoteBytesApprox:     plan.TotalBytes - local,
		CacheBudgetBytes:      opts.CacheBudgetBytes,
		DiskReserveBytes:      diskReserveBytesFor(home()),
		PrefetchInflightBytes: hybridEnvMB("LIGHTLLAMA_PREFETCH_INFLIGHT_MB", defaultPrefetchInflightBytes),
		PrefetchCallBytes:     prefetchCallBudgetBytes(),
	}
	plan.Hybrid.FullyLocal = opts.LocalShardsTotal > 0 &&
		opts.LocalShardsPresent >= opts.LocalShardsTotal && plan.Hybrid.RemoteBytesApprox == 0

	plan.Cold = buildAnalyzeColdPlan(plan, int64(info.HeaderBytes))

	// --- strategy ---
	plan.Strategy, plan.Reasons, plan.Next = analyzeStrategy(plan, opts)
	if kv.MaxContextForBudget > 0 && kv.MaxContextForBudget < ctx {
		plan.Warnings = append(plan.Warnings,
			fmt.Sprintf("context %d needs %s KV, over the 25%%-of-RAM budget %s: cap context at ~%d or use q8_0/q4_0 KV",
				ctx, formatBytes(kv.BytesAtContext), formatBytes(kv.KVBudgetBytes), kv.MaxContextForBudget))
	}
	if opts.CacheBudgetBytes > 0 && plan.PrewarmBytes > opts.CacheBudgetBytes {
		plan.Warnings = append(plan.Warnings,
			fmt.Sprintf("prewarm set %s exceeds SSD cache budget %s: warming would evict itself; raise LIGHTLLAMA_CACHE_BUDGET_MB or prewarm --only deterministic",
				formatBytes(plan.PrewarmBytes), formatBytes(opts.CacheBudgetBytes)))
	}
	return plan
}

// analyzeStrategy picks the execution shape and says why, in the open.
// Native first where exact (consensus policy); llama.cpp fallback only
// within its download budget; never a silent approximate path.
func analyzeStrategy(plan analyzePlan, opts analyzePlanOptions) (string, []string, []string) {
	name := opts.ModelName
	if name == "" {
		name = "<model>"
	}
	var reasons []string
	moe := plan.ExpertLayers > 0
	if moe {
		reasons = append(reasons, fmt.Sprintf(
			"MoE: %s total but ~%s active/token (%.1f%%): trunk %s resident, %d/%d experts per layer streamed (%s/expert/layer)",
			formatBytes(plan.TotalBytes), formatBytes(plan.ActiveBytesPerToken),
			plan.ActiveRatio*100, formatBytes(plan.DeterministicBytes),
			plan.ExpertTopK, plan.ExpertCount, formatBytes(plan.PerExpertBytes)))
	} else {
		reasons = append(reasons, fmt.Sprintf(
			"dense: ~%s active/token, essentially the whole model every token",
			formatBytes(plan.ActiveBytesPerToken)))
	}
	trunkFits := opts.RAMBytes == 0 || plan.RAM.Fits
	if opts.RAMBytes > 0 {
		reasons = append(reasons, fmt.Sprintf(
			"resident trunk %s + KV@%d %s vs RAM %s (headroom %s after 10%% reserve)",
			formatBytes(plan.ResidentBytes), plan.KV.ContextTokens,
			formatBytes(plan.RAM.KVBytesAtContext), formatBytes(opts.RAMBytes),
			formatBytes(plan.RAM.HeadroomBytes)))
	}

	if len(opts.NativeUnsupported) > 0 {
		reasons = append(reasons, fmt.Sprintf(
			"native engine refuses %d tensor(s), first: %s", len(opts.NativeUnsupported), opts.NativeUnsupported[0]))
		if opts.FallbackKnown && opts.FallbackEligible {
			return "fallback", append(reasons,
					"llama.cpp fallback covers this architecture within its download budget"),
				[]string{"lightllama run " + name}
		}
		return "blocked", append(reasons,
				"outside the fallback download budget and not native-runnable: implement the missing layer or raise LIGHTLLAMA_FALLBACK_MAX_GB"),
			[]string{"LIGHTLLAMA_FALLBACK_MAX_GB=<gb> lightllama run " + name}
	}

	switch {
	case !trunkFits && opts.FallbackKnown && opts.FallbackEligible:
		return "fallback", append(reasons,
				"deterministic trunk + KV exceeds the RAM budget; llama.cpp mmap/offload within the fallback budget is the honest fast path"),
			[]string{"lightllama run " + name}
	case !trunkFits:
		return "native-stream-tight", append(reasons,
				fmt.Sprintf("trunk exceeds the recommended resident cap by %s: needs layer streaming/eviction, shorter context and/or q8_0 KV; cold tokens pay CDN/SSD reads",
					formatBytes(plan.RAM.LayerStreamBytes))),
			[]string{"lightllama prewarm " + name + " --dry-run", "lightllama run " + name}
	case moe && plan.RoutedExpertBytes > 0 && opts.CacheBudgetBytes > 0 &&
		plan.TotalBytes <= opts.CacheBudgetBytes && plan.TotalBytes <= opts.RAMBytes:
		return "native-resident", append(reasons,
				"whole model fits RAM and SSD cache: after first touch, expert fetches are cache hits"),
			[]string{"lightllama run " + name}
	case moe && plan.PrewarmBytes >= 512<<20:
		return "prewarm+native-stream", append(reasons,
				fmt.Sprintf("prewarm the router-independent set (%s: trunk + LM head) once, then decode only streams top-%d experts",
					formatBytes(plan.PrewarmBytes), plan.ExpertTopK)),
			[]string{"lightllama prewarm " + name + " --dry-run", "lightllama prewarm " + name, "lightllama run " + name}
	case moe:
		return "native-stream", append(reasons,
				"small deterministic trunk: stream experts from SSD/CDN, RAM stays for context/KV"),
			[]string{"lightllama run " + name}
	default:
		return "native-resident", append(reasons,
				"dense trunk fits RAM quantized; no expert streaming involved"),
			[]string{"lightllama run " + name}
	}
}

// buildAnalyzePlan adapts the types runAnalyzeCommand already holds.
// One-line hook: report["plan"] = buildAnalyzePlan(m, set, hw)
func buildAnalyzePlan(m Model, set *shardSet, hw hardwareProfile) analyzePlan {
	localBytes, localPresent, localTotal := localModelBytes(m)
	opts := analyzePlanOptions{
		ModelName: m.Name, SizeGB: m.SizeGB,
		RAMBytes: hw.RAMBytes, DiskFreeBytes: hw.DiskFree, CPUs: hw.CPUs,
		CacheBudgetBytes:    int64(hw.CacheGB * 1e9),
		FallbackEligible:    fallbackEligible(m),
		FallbackKnown:       true,
		FallbackBudgetBytes: int64(fallbackMaxGB() * 1e9),
		LocalBytes:          localBytes,
		LocalShardsPresent:  localPresent,
		LocalShardsTotal:    localTotal,
	}
	if set == nil || set.Merged == nil {
		return buildAnalyzePlanFromTensors(nil, opts)
	}
	caps := detectModelCapabilities(set.Merged)
	opts.NativeEngine = caps.Engine
	opts.NativeUnsupported = caps.Unsupported
	return buildAnalyzePlanFromTensors(set.Merged, opts)
}

// formatAnalyzePlan renders the plan as compact text for `analyze`.
// One-line hook: fmt.Fprint(out, formatAnalyzePlan(buildAnalyzePlan(m, set, hw)))
func formatAnalyzePlan(p analyzePlan) string {
	var b strings.Builder
	fmt.Fprintf(&b, "plan strategy=%s kind=%s arch=%s layers=%d (expert=%d dense=%d ssm=%d mla=%d mtp=%d) hidden=%d vocab=%d experts=%d topk=%d shared=%d tied=%v\n",
		p.Strategy, p.Kind, p.Architecture, p.Layers, p.ExpertLayers, p.DenseLayers,
		p.SSMLayers, p.MLALayers, p.MTPLayers, p.Hidden, p.Vocab, p.ExpertCount,
		p.ExpertTopK, p.SharedExperts, p.TiedLMHead)
	fmt.Fprintf(&b, "plan bytes total=%s deterministic=%s routed=%s embed=%s lm_head=%s active/token=%s (%.1f%%) resident=%s streamed=%s prewarm=%s per_expert/layer=%s\n",
		formatBytes(p.TotalBytes), formatBytes(p.DeterministicBytes), formatBytes(p.RoutedExpertBytes),
		formatBytes(p.EmbedBytes), formatBytes(p.LMHeadBytes), formatBytes(p.ActiveBytesPerToken),
		p.ActiveRatio*100, formatBytes(p.ResidentBytes), formatBytes(p.StreamedBytes),
		formatBytes(p.PrewarmBytes), formatBytes(p.PerExpertBytes))
	for _, cs := range p.Classes {
		fmt.Fprintf(&b, "plan class %-16s tensors=%-5d bytes=%-12s active/token=%-12s resident=%-12s streamed=%s\n",
			cs.Class, cs.Tensors, formatBytes(cs.Bytes), formatBytes(cs.ActiveBytesPerToken),
			formatBytes(cs.ResidentBytes), formatBytes(cs.StreamedBytes))
	}
	if n := len(p.LayerPlans); n > 0 {
		first, last := p.LayerPlans[0], p.LayerPlans[n-1]
		fmt.Fprintf(&b, "plan layers detail=%d first=blk.%d %s %s active=%s last=blk.%d %s %s active=%s (full per-layer table in --json plan.layers_detail)\n",
			n, first.Layer, first.Kind, formatBytes(first.Bytes), formatBytes(first.ActiveBytesPerToken),
			last.Layer, last.Kind, formatBytes(last.Bytes), formatBytes(last.ActiveBytesPerToken))
	}
	fmt.Fprintf(&b, "plan kv mode=%s quant=%s bytes/token=%s @%d=%s model_ctx=%d @model=%s sliding=%d/%d window=%d ssm_state=%s max_ctx_for_budget=%d\n",
		p.KV.Mode, p.KV.KVQuant, formatBytes(p.KV.BytesPerToken), p.KV.ContextTokens,
		formatBytes(p.KV.BytesAtContext), p.KV.ModelContextTokens, formatBytes(p.KV.BytesAtModelContext),
		p.KV.SlidingLayers, p.KV.AttentionLayers, p.KV.SlidingWindow,
		formatBytes(p.KV.SSMStateBytes), p.KV.MaxContextForBudget)
	fmt.Fprintf(&b, "plan ram=%s resident=%s kv=%s headroom=%s fits=%v resident_cap=%s layer_stream=%s cache_budget=%s prewarm_fits_cache=%v routed_fits_cache=%v\n",
		formatBytes(p.RAM.RAMBytes), formatBytes(p.RAM.ResidentBytes), formatBytes(p.RAM.KVBytesAtContext),
		formatBytes(p.RAM.HeadroomBytes), p.RAM.Fits, formatBytes(p.RAM.RecommendedResidentCap),
		formatBytes(p.RAM.LayerStreamBytes), formatBytes(p.RAM.CacheBudgetBytes),
		p.RAM.PrewarmFitsCache, p.RAM.RoutedFitsCache)
	fmt.Fprintf(&b, "plan hybrid local=%s shards=%d/%d remote_approx=%s fully_local=%v cache_budget=%s disk_reserve=%s prefetch_inflight=%s prefetch_call_budget=%s\n",
		formatBytes(p.Hybrid.LocalBytes), p.Hybrid.LocalShardsPresent, p.Hybrid.LocalShardsTotal,
		formatBytes(p.Hybrid.RemoteBytesApprox), p.Hybrid.FullyLocal,
		formatBytes(p.Hybrid.CacheBudgetBytes), formatBytes(p.Hybrid.DiskReserveBytes),
		formatBytes(p.Hybrid.PrefetchInflightBytes), formatBytes(p.Hybrid.PrefetchCallBytes))
	for _, sc := range p.Cold.Scenarios {
		fmt.Fprintf(&b, "plan cold policy=%s ttft_floor_est=%.1fs header=%.1fs bytes=%s requests=%d basis=%q\n",
			sc.Policy, sc.Seconds, sc.HeaderSec, formatBytes(sc.BytesFetched), sc.Requests, sc.Basis)
	}
	for _, r := range p.Reasons {
		fmt.Fprintf(&b, "plan reason: %s\n", r)
	}
	for _, w := range p.Warnings {
		fmt.Fprintf(&b, "plan warning: %s\n", w)
	}
	for _, a := range p.Assumptions {
		fmt.Fprintf(&b, "plan assumption: %s\n", a)
	}
	for _, n := range p.Next {
		fmt.Fprintf(&b, "plan next: %s\n", n)
	}
	return b.String()
}
