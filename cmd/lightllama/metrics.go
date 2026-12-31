package main

// Validation / metrics harness (`lightllama metrics ...`).
//
// Purpose: one generic, model-agnostic way to answer "is the native
// engine producing the same tokens/logits as a reference (llama.cpp
// when available), and what does a token cost?" without bespoke
// per-architecture bench code:
//
//   metrics bench <model> [--prompt TEXT] [--raw] [--max-new N]
//       [--repeat R] [--logits none|topk|full] [--topk K]
//       [--trace-out FILE] [--ref TRACE.json | --llama-url URL] [--json]
//   metrics compare --native TRACE.json --ref TRACE.json [--json]
//       [--max-logit-mae X] [--min-token-agreement X]
//
// A trace is the interchange format for both sides (see metricsTrace):
// prompt token ids plus, per generated step, the chosen token and
// optionally its logprob, the top-k candidates (logit and/or logprob)
// and the full logit vector. Native traces come from `metrics bench
// --trace-out`; reference traces come from a running llama-server
// (--llama-url, /completion with n_probs: probabilities -> logprobs)
// or from any external tool that writes the same JSON.
//
// Metrics per run: load time, TTFT (first sampled non-EOS token,
// prefill included), total time, decode tok/s (first->last token and
// overall), per-token latency percentiles, peak RSS (sampled VmRSS,
// plus VmHWM), Go heap, fetch-cache deltas (hits/misses/deduped, hit
// rate, CDN bytes, served bytes, SSD stored-bytes delta and on-disk
// cache-dir delta) and MiB/token for CDN / served / SSD-delta.
//
// Phase accounting (cold-TTFT audit): fetch-cache counters are
// snapshotted before resolve, after session load, after prompt
// encode, at the first generated token and at the end, so every CDN
// byte/fetch and cache hit is attributed to resolve / session_load
// (GGUF header + tokenizer + trunk assembly, inseparable through
// openNativeSession) / prompt_encode / prefill_first_token (trunk +
// routed experts + lm-head + compute, inseparable through the
// session generate API) / decode_rest. Generation-only run fields
// keep their old meaning; incl-load totals are the phase sums.
// Two honest limits: header Range reads in inspectModel bypass the
// chunk cache, so their CDN bytes are NOT in cdn_bytes (the mapped
// header size is reported as header_bytes_mapped instead), and
// cdn_fetches counts leader fetches (demand misses + prefetch
// fetches), a lower bound on HTTP requests when a fetch splits into
// parallel subranges. Prefetches still in flight at a snapshot are
// reported as prefetch_inflight_bytes, not silently dropped.
// Repetitions are greedy (temperature 0, no penalties, fixed seed) and
// compared token-for-token (and logit-for-logit when captured) for
// determinism. Nothing here downloads a model or starts a server: a
// bench runs exactly the native generation the user asked for, and
// --llama-url only talks to a server the user already runs.

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ---- trace format ----------------------------------------------------

type metricsTopK struct {
	ID      int      `json:"id"`
	Logit   *float64 `json:"logit,omitempty"`
	Logprob *float64 `json:"logprob,omitempty"`
}

type metricsStep struct {
	Token   int           `json:"token"`
	Logprob *float64      `json:"logprob,omitempty"` // of Token, when known
	TopK    []metricsTopK `json:"topk,omitempty"`
	Logits  []float64     `json:"logits,omitempty"` // full vocab, when captured
}

type metricsTrace struct {
	Model        string        `json:"model,omitempty"`
	Source       string        `json:"source,omitempty"` // native|llama.cpp|fixture|...
	PromptTokens []int         `json:"prompt_tokens"`
	Steps        []metricsStep `json:"steps"`
}

func (t *metricsTrace) tokens() []int {
	out := make([]int, len(t.Steps))
	for i, s := range t.Steps {
		out[i] = s.Token
	}
	return out
}

func readMetricsTrace(path string) (*metricsTrace, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var tr metricsTrace
	if err := json.Unmarshal(data, &tr); err != nil {
		return nil, fmt.Errorf("metrics trace %s: %w", path, err)
	}
	return &tr, nil
}

func writeMetricsTrace(path string, tr *metricsTrace) error {
	data, err := json.MarshalIndent(tr, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(data, '\n'), 0o644)
}

// topKFromLogits returns the k largest logits (ties: lower id first,
// matching greedy argmax) with log-softmax logprobs.
func topKFromLogits(logits []float32, k int) []metricsTopK {
	if k <= 0 || len(logits) == 0 {
		return nil
	}
	if k > len(logits) {
		k = len(logits)
	}
	idx := make([]int, len(logits))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool {
		if logits[idx[a]] != logits[idx[b]] {
			return logits[idx[a]] > logits[idx[b]]
		}
		return idx[a] < idx[b]
	})
	lse := logSumExp32(logits)
	out := make([]metricsTopK, k)
	for i := 0; i < k; i++ {
		id := idx[i]
		lg := float64(logits[id])
		lp := lg - lse
		out[i] = metricsTopK{ID: id, Logit: &lg, Logprob: &lp}
	}
	return out
}

func logSumExp32(logits []float32) float64 {
	max := math.Inf(-1)
	for _, v := range logits {
		if float64(v) > max {
			max = float64(v)
		}
	}
	if math.IsInf(max, -1) {
		return max
	}
	sum := 0.0
	for _, v := range logits {
		sum += math.Exp(float64(v) - max)
	}
	return max + math.Log(sum)
}

// ---- trace comparison (logits/token validation) ----------------------

type metricsCompare struct {
	PromptMatch            bool     `json:"prompt_match"`
	NativeSteps            int      `json:"native_steps"`
	RefSteps               int      `json:"ref_steps"`
	AlignedSteps           int      `json:"aligned_steps"`
	TokenMatches           int      `json:"token_matches"`
	TokenAgreement         float64  `json:"token_agreement"`  // matches / aligned
	FirstDivergence        int      `json:"first_divergence"` // step index, -1 = none in aligned range
	Top1Steps              int      `json:"top1_steps,omitempty"`
	Top1Agreement          float64  `json:"top1_agreement,omitempty"`
	TopKSteps              int      `json:"topk_steps,omitempty"`
	TopKOverlapMean        float64  `json:"topk_overlap_mean,omitempty"` // |intersection|/k per step
	LogprobPairs           int      `json:"logprob_pairs,omitempty"`     // common top-k ids compared
	LogprobMAE             float64  `json:"logprob_mae,omitempty"`
	RefLogprobOfNativeMean *float64 `json:"ref_logprob_of_native_token_mean,omitempty"`
	LogitSteps             int      `json:"logit_steps,omitempty"` // full-logit steps compared
	LogitMAE               float64  `json:"logit_mae,omitempty"`
	LogitRMSE              float64  `json:"logit_rmse,omitempty"`
	LogitMaxAbs            float64  `json:"logit_max_abs,omitempty"`
	LogitCosineMean        float64  `json:"logit_cosine_mean,omitempty"`
	KLRefNativeMean        float64  `json:"kl_ref_native_mean,omitempty"` // KL(softmax(ref)||softmax(native)), nats
	// Logit/top-k metrics are computed only over steps before the
	// first token divergence: after it the two sides condition on
	// different histories, so per-step logits are not comparable
	// (teacher forcing would be needed). ComparableSteps says how
	// many aligned steps that left.
	ComparableSteps int `json:"comparable_steps"`
}

// compareTraces validates native against ref. Both must share the
// prompt token ids for the comparison to mean anything; a mismatch is
// reported (PromptMatch=false), not hidden.
func compareTraces(native, ref *metricsTrace) metricsCompare {
	c := metricsCompare{
		NativeSteps: len(native.Steps), RefSteps: len(ref.Steps),
		FirstDivergence: -1,
	}
	c.PromptMatch = equalInts(native.PromptTokens, ref.PromptTokens)
	c.AlignedSteps = min(len(native.Steps), len(ref.Steps))
	for i := 0; i < c.AlignedSteps; i++ {
		if native.Steps[i].Token == ref.Steps[i].Token {
			c.TokenMatches++
		} else if c.FirstDivergence < 0 {
			c.FirstDivergence = i
		}
	}
	if c.AlignedSteps > 0 {
		c.TokenAgreement = float64(c.TokenMatches) / float64(c.AlignedSteps)
	}
	c.ComparableSteps = c.AlignedSteps
	if c.FirstDivergence >= 0 {
		c.ComparableSteps = c.FirstDivergence + 1 // the diverging step itself still shares history
	}

	var top1Hits, topKSum, lpErrSum, cosSum, klSum float64
	var refLPOfNative []float64
	var logitAbsSum, logitSqSum float64
	var logitCount int64
	for i := 0; i < c.ComparableSteps; i++ {
		ns, rs := native.Steps[i], ref.Steps[i]
		if len(ns.TopK) > 0 && len(rs.TopK) > 0 {
			c.Top1Steps++
			if ns.TopK[0].ID == rs.TopK[0].ID {
				top1Hits++
			}
			k := min(len(ns.TopK), len(rs.TopK))
			refIDs := make(map[int]metricsTopK, len(rs.TopK))
			for _, e := range rs.TopK {
				refIDs[e.ID] = e
			}
			inter := 0
			for _, e := range ns.TopK[:k] {
				re, ok := refIDs[e.ID]
				if !ok {
					continue
				}
				inter++
				if e.Logprob != nil && re.Logprob != nil {
					lpErrSum += math.Abs(*e.Logprob - *re.Logprob)
					c.LogprobPairs++
				}
			}
			c.TopKSteps++
			topKSum += float64(inter) / float64(k)
		}
		// Reference logprob of the token native actually chose
		// (only when it is inside the reference top-k).
		for _, e := range rs.TopK {
			if e.ID == ns.Token && e.Logprob != nil {
				refLPOfNative = append(refLPOfNative, *e.Logprob)
				break
			}
		}
		if len(ns.Logits) > 0 && len(ns.Logits) == len(rs.Logits) {
			c.LogitSteps++
			var dot, na, nb float64
			for j := range ns.Logits {
				d := ns.Logits[j] - rs.Logits[j]
				logitAbsSum += math.Abs(d)
				logitSqSum += d * d
				if math.Abs(d) > c.LogitMaxAbs {
					c.LogitMaxAbs = math.Abs(d)
				}
				dot += ns.Logits[j] * rs.Logits[j]
				na += ns.Logits[j] * ns.Logits[j]
				nb += rs.Logits[j] * rs.Logits[j]
			}
			logitCount += int64(len(ns.Logits))
			if na > 0 && nb > 0 {
				cosSum += dot / (math.Sqrt(na) * math.Sqrt(nb))
			}
			klSum += klFromLogits(rs.Logits, ns.Logits)
		}
	}
	if c.Top1Steps > 0 {
		c.Top1Agreement = top1Hits / float64(c.Top1Steps)
	}
	if c.TopKSteps > 0 {
		c.TopKOverlapMean = topKSum / float64(c.TopKSteps)
	}
	if c.LogprobPairs > 0 {
		c.LogprobMAE = lpErrSum / float64(c.LogprobPairs)
	}
	if len(refLPOfNative) > 0 {
		mean := 0.0
		for _, v := range refLPOfNative {
			mean += v
		}
		mean /= float64(len(refLPOfNative))
		c.RefLogprobOfNativeMean = &mean
	}
	if logitCount > 0 {
		c.LogitMAE = logitAbsSum / float64(logitCount)
		c.LogitRMSE = math.Sqrt(logitSqSum / float64(logitCount))
	}
	if c.LogitSteps > 0 {
		c.LogitCosineMean = cosSum / float64(c.LogitSteps)
		c.KLRefNativeMean = klSum / float64(c.LogitSteps)
	}
	return c
}

func klFromLogits(ref, native []float64) float64 {
	lseR := logSumExp64(ref)
	lseN := logSumExp64(native)
	kl := 0.0
	for i := range ref {
		lpR := ref[i] - lseR
		pR := math.Exp(lpR)
		if pR == 0 {
			continue
		}
		kl += pR * (lpR - (native[i] - lseN))
	}
	return kl
}

func logSumExp64(v []float64) float64 {
	max := math.Inf(-1)
	for _, x := range v {
		if x > max {
			max = x
		}
	}
	if math.IsInf(max, -1) {
		return max
	}
	sum := 0.0
	for _, x := range v {
		sum += math.Exp(x - max)
	}
	return max + math.Log(sum)
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// firstTokenDivergence returns the first index where a and b differ,
// or -1 when one is a prefix of the other (lengths reported by caller).
func firstTokenDivergence(a, b []int) int {
	for i := 0; i < min(len(a), len(b)); i++ {
		if a[i] != b[i] {
			return i
		}
	}
	return -1
}

// ---- RSS / SSD sampling ----------------------------------------------

// processRSSBytes reads VmRSS from /proc/self/status (Linux). Returns
// 0 when unavailable (other OSes): callers fall back to Go heap stats
// and must label them as such, never as RSS.
func processRSSBytes() int64 {
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0
	}
	return parseProcStatusKB(data, "VmRSS:")
}

func processHWMBytes() int64 {
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0
	}
	return parseProcStatusKB(data, "VmHWM:")
}

func parseProcStatusKB(data []byte, key string) int64 {
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(line, key) {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				kb, err := strconv.ParseInt(fields[1], 10, 64)
				if err == nil {
					return kb << 10
				}
			}
		}
	}
	return 0
}

type rssSampler struct {
	mu   sync.Mutex
	peak int64
	stop chan struct{}
	done chan struct{}
}

func startRSSSampler(interval time.Duration) *rssSampler {
	s := &rssSampler{stop: make(chan struct{}), done: make(chan struct{})}
	s.sample()
	go func() {
		defer close(s.done)
		t := time.NewTicker(interval)
		defer t.Stop()
		for {
			select {
			case <-s.stop:
				s.sample()
				return
			case <-t.C:
				s.sample()
			}
		}
	}()
	return s
}

func (s *rssSampler) sample() {
	if rss := processRSSBytes(); rss > 0 {
		s.mu.Lock()
		if rss > s.peak {
			s.peak = rss
		}
		s.mu.Unlock()
	}
}

func (s *rssSampler) Peak() int64 {
	close(s.stop)
	<-s.done
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.peak
}

// cacheDirBytes is the on-disk size of home()/cache (SSD footprint).
// Walk errors are ignored per-file: a chunk being written concurrently
// must not fail a bench.
func cacheDirBytes() int64 {
	var total int64
	_ = filepath.Walk(filepath.Join(home(), "cache"), func(_ string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() {
			total += info.Size()
		}
		return nil
	})
	return total
}

// ---- bench run --------------------------------------------------------

// Pipeline counters are generation-only deltas. IO and GPU times can
// overlap; summed waits are not mutually exclusive wall-clock phases.
type metricsPipeline struct {
 GPUCommandExclusiveS float64 `json:"gpu_command_exclusive_s"`
 GPUMaintenanceExclusiveS float64 `json:"gpu_maintenance_exclusive_s"`
 SpecTimedTrials int64 `json:"spec_timed_trials"`
 SpecCommitted int64 `json:"spec_committed"`
 SpecPrepareS float64 `json:"spec_prepare_s"`
 SpecForwardS float64 `json:"spec_forward_s"`
 SpecSampleS float64 `json:"spec_sample_s"`
 SpecRollbackS float64 `json:"spec_rollback_s"`
 SpecPostS float64 `json:"spec_post_s"`
 NormalForwards int64 `json:"normal_forwards"`
 NormalForwardS float64 `json:"normal_forward_s"`

 ResidencyThrottled int64 `json:"residency_throttled"`
 ResidencyAlreadyReady int64 `json:"residency_already_ready"`
 ResidencyQueued int64 `json:"residency_queued"`
 ResidencyUploaded int64 `json:"residency_uploaded_matrices"`
 ResidencyUsed int64 `json:"residency_used_matrices"`
 ResidencyWasted int64 `json:"residency_unused_evicted"`
 ResidencyBytes int64 `json:"residency_upload_bytes"`
 ResidencyBusy int64 `json:"residency_busy"`
 ResidencyExpired int64 `json:"residency_expired"`
 ResidencyBudgetSkipped int64 `json:"residency_budget_skips"`
 ResidencyDraftHints int64 `json:"residency_draft_hints"`

 GPUQueueCommandS float64 `json:"gpu_queue_command_sum_s"`
 GPUQueueMaintenanceS float64 `json:"gpu_queue_maintenance_sum_s"`
 TokenRouteQueries int64 `json:"token_route_queries"`
 TokenRoutePredicted int64 `json:"token_route_predicted"`
 TokenRouteHits int64 `json:"token_route_hits"`
 TokenRouteStoreLoaded int64 `json:"token_route_store_loaded_process"`
 TokenRouteStoreSaved int64 `json:"token_route_store_saved"`
 SpecCalibrationSkips int64 `json:"spec_calibration_skips"`
 ContextSpecTrials int64 `json:"context_spec_trials"`
 ContextSpecExtraAccepted int64 `json:"context_spec_extra_accepted"`
 SharedJoinGroups int64 `json:"shared_join_groups"`
 SharedJoinTries int64 `json:"shared_join_tries"`
 SharedJoinWaitS float64 `json:"shared_join_wait_s"`
 SpecSharedGroups int64 `json:"spec_shared_groups"`
 SpecSharedPositions int64 `json:"spec_shared_positions"`
 WarmFarScoresSkipped int64 `json:"warm_far_scores_skipped"`
 HCMixMultiGroups int64 `json:"hc_mix_multi_groups"`
 HCMixMultiPositions int64 `json:"hc_mix_multi_positions"`
 CheapSpecTrials int64 `json:"cheap_spec_trials"`
 CheapSpecExtraAccepted int64 `json:"cheap_spec_extra_accepted"`
 LearnedSpecTrials int64 `json:"learned_spec_trials"`
 LearnedSpecExtraAccepted int64 `json:"learned_spec_extra_accepted"`
 ModelEmbeddingHits int64 `json:"model_embedding_row_hits"`
 ModelPLEHits int64 `json:"model_ple_row_hits"`
 QuietWarmPlans int64 `json:"quiet_warm_plans"`
 PartialSharedMoEGroups int64 `json:"partial_shared_moe_groups"`
 SSMCoreS float64 `json:"ssm_core_sum_s"`
 VectorCacheHits int64 `json:"vector_cache_hits"`
 SpecHeadGroups int64 `json:"spec_head_multi_groups"`
 SpecHeadPositions int64 `json:"spec_head_multi_positions"`
 SpecHeadRejects int64 `json:"spec_head_multi_rejects"`
 ResidentPrefillExperts int64 `json:"resident_prefill_experts"`
 ResidentPrefillBytes int64 `json:"resident_prefill_host_weight_bytes_avoided"`
 HeatPromotions int64 `json:"expert_heat_promotions"`
 StageDemandJoined int64 `json:"stage_demand_joined"`
 StageDemandJoinS float64 `json:"stage_demand_join_s"`
 StageDemandJoinTimeout int64 `json:"stage_demand_join_timeout"`
 EarlyCandidates int64 `json:"early_route_stage_candidates"`
 IntermediateHits int64 `json:"intermediate_probe_hits"`
 IntermediateProbes int64 `json:"intermediate_probe_count"`
 EarlySpecTrials int64 `json:"early_spec_trials"`
 EarlySpecDrafted int64 `json:"early_spec_drafted"`
 EarlySpecAccepted int64 `json:"early_spec_accepted"`
 EarlySpecReusedLayers int64 `json:"early_spec_reused_layer_positions"`
 EarlySpecLearned int64 `json:"early_spec_learned"`
 EarlySpecHead int64 `json:"early_spec_head"`
 IntermediateS float64 `json:"intermediate_probe_s"`
 SpecTrialS float64 `json:"spec_auto_trial_s"`
 SpecCooldownSkips int64 `json:"spec_cooldown_skips"`
 LookaheadCloserRetries int64 `json:"lookahead_closer_retries"`
 SpecRounds int64 `json:"spec_rounds"`
 SpecDrafted int64 `json:"spec_drafted"`
 SpecAccepted int64 `json:"spec_accepted"`
 PrefillTokens int64 `json:"prefill_tokens"`
 PrefillChunks int64 `json:"prefill_chunks"`
 PrefillS float64 `json:"prefill_s"`
 PrefillEmbeddingAvoided int64 `json:"prefill_embedding_rows_avoided"`
 PrefillPLEAvoided int64 `json:"prefill_ple_rows_avoided"`
 PrefillTuneUp int64 `json:"prefill_tune_up"`
 PrefillTuneDown int64 `json:"prefill_tune_down"`
 LookaheadLeadChanges int64 `json:"lookahead_lead_changes"`
 LookaheadHits [maxExpertLookahead+1]int64 `json:"lookahead_hits"`
 LookaheadPredicted [maxExpertLookahead+1]int64 `json:"lookahead_predicted"`
 LookaheadScheduled [maxExpertLookahead+1]int64 `json:"lookahead_scheduled"`
	Backend string `json:"backend"`
	GPUDeviceS float64 `json:"gpu_device_s"`
	GPUCommands int64 `json:"gpu_commands"`
	GPUMoEExperts int64 `json:"gpu_moe_experts"`
	GPUFallbacks int64 `json:"gpu_fallbacks"`
	IOWallS float64 `json:"io_wall_s"`
	NetworkSumS float64 `json:"network_sum_s"`
	SSDSumS float64 `json:"ssd_sum_s"`
	GateSumS float64 `json:"gate_sum_s"`
	RouteJoinS float64 `json:"route_join_s"`
	PlanSumS float64 `json:"plan_sum_s"`
	PLEJoinS float64 `json:"ple_join_s"`
	PLEPrefillJoinS float64 `json:"ple_prefill_join_s"`
	LateExpertJoins int64 `json:"late_expert_joins"`
	LateExpertWaitS float64 `json:"late_expert_wait_s"`
	ReadyRAM int64 `json:"ready_ram"`
	ReadySSD int64 `json:"ready_ssd"`
	StalePlans int64 `json:"stale_plans"`
	Predicted int64 `json:"predicted"`
	PredictHits int64 `json:"predict_hits"`
	Routed int64 `json:"routed"`
	PrefetchUsedBytes int64 `json:"prefetch_used_bytes"`
	PrefetchWastedBytes int64 `json:"prefetch_wasted_bytes"`
	CDNRequests int64 `json:"cdn_requests"`
	PLECDNRequests int64 `json:"ple_cdn_requests"`
	ExpertCDNRequests int64 `json:"expert_cdn_requests"`
	RAMOnlyBytes int64 `json:"ram_only_bytes"`
	RAMOnlyUsedBytes int64 `json:"ram_only_used_bytes"`
}
type metricsRun struct {
	Pipeline *metricsPipeline `json:"pipeline,omitempty"`
	CacheState        string         `json:"cache_state,omitempty"` // first-as-found | warm-repeat-same-process
	PromptTokens      int            `json:"prompt_tokens"`
	Generated         int            `json:"generated_tokens"`
	HitEOS            bool           `json:"hit_eos"`
	TTFTSeconds       float64        `json:"ttft_s,omitempty"`           // generation only, session load excluded; 0 = immediate EOS
	TTFTInclLoadSecs  float64        `json:"ttft_incl_load_s,omitempty"` // run 0 only: load_s + ttft_s (cold-process first token)
	TotalSeconds      float64        `json:"total_s"`
	DecodeTokPerS     float64        `json:"decode_tok_s,omitempty"`  // (n-1)/(last-first)
	OverallTokPerS    float64        `json:"overall_tok_s,omitempty"` // n/total
	TokenLatencyP50Ms float64        `json:"token_latency_p50_ms,omitempty"`
	TokenLatencyP95Ms float64        `json:"token_latency_p95_ms,omitempty"`
	PeakRSSBytes      int64          `json:"peak_rss_bytes,omitempty"`
	HWMBytes          int64          `json:"hwm_bytes,omitempty"`
	HeapAllocBytes    uint64         `json:"heap_alloc_bytes"`
	HeapSysBytes      uint64         `json:"heap_sys_bytes"`
	CacheHits         int64          `json:"cache_hits"`
	CacheMisses       int64          `json:"cache_misses"`
	CacheDeduped      int64          `json:"cache_deduped"`
	MemHits           int64          `json:"mem_hits"`   // subset of CacheHits served from RAM tier
	LocalHits         int64          `json:"local_hits"` // subset served from a local GGUF/.part, not SSD cache or CDN
	LocalBytes        int64          `json:"local_bytes"`
	CacheHitRate      float64        `json:"cache_hit_rate"`
	CDNBytes          int64          `json:"cdn_bytes"`
	CDNFetches        int64          `json:"cdn_fetches"` // leader fetches (misses+prefetch); HTTP requests >= this
	PrefetchBytes     int64          `json:"prefetch_bytes"`
	PrefetchFetches   int64          `json:"prefetch_fetches"`
	FetchErrors       int64          `json:"fetch_errors"`
	Phases            []metricsPhase `json:"phases,omitempty"` // prefill_first_token + decode_rest
	ServedBytes       int64          `json:"served_bytes"`
	SSDStoredDelta    int64          `json:"ssd_stored_delta_bytes"`
	SSDDirDelta       int64          `json:"ssd_dir_delta_bytes"`
	CDNMBPerToken     float64        `json:"cdn_mb_per_token,omitempty"` // decimal MB (10^6 B), the headline unit
	ServedMBPerToken  float64        `json:"served_mb_per_token,omitempty"`
	SSDMBPerToken     float64        `json:"ssd_mb_per_token,omitempty"`
	CDNMiBPerToken    float64        `json:"cdn_mib_per_token,omitempty"`
	ServedMiBPerToken float64        `json:"served_mib_per_token,omitempty"`
	SSDMiBPerToken    float64        `json:"ssd_mib_per_token,omitempty"`
	Tokens            []int          `json:"tokens"`
	Text              string         `json:"text,omitempty"`
}

// metricsPhase is one timed segment with its fetch-cache delta.
// Names: resolve, session_load (header+tokenizer+trunk assembly),
// prompt_encode, prefill_first_token (trunk+experts+lm-head+compute
// to the first sampled token), decode_rest, generation_no_token
// (immediate EOS / zero tokens: no TTFT exists to attribute).
type metricsPhase struct {
	Name                  string  `json:"name"`
	Seconds               float64 `json:"seconds"`
	CacheHits             int64   `json:"cache_hits"`
	CacheMisses           int64   `json:"cache_misses"`
	CacheDeduped          int64   `json:"cache_deduped"`
	MemHits               int64   `json:"mem_hits"`
	LocalHits             int64   `json:"local_hits"`
	LocalBytes            int64   `json:"local_bytes"`
	CacheHitRate          float64 `json:"cache_hit_rate"`
	CDNBytes              int64   `json:"cdn_bytes"`
	CDNFetches            int64   `json:"cdn_fetches"`
	PrefetchBytes         int64   `json:"prefetch_bytes"`
	PrefetchFetches       int64   `json:"prefetch_fetches"`
	PrefetchInflightBytes int64   `json:"prefetch_inflight_bytes_at_end"`
	ServedBytes           int64   `json:"served_bytes"`
	HitBytes              int64   `json:"hit_bytes"`
	FetchErrors           int64   `json:"fetch_errors"`
	Evictions             int64   `json:"evictions"`
	BypassedBytes         int64   `json:"bypassed_bytes"`
	RSSBytesAtEnd         int64   `json:"rss_bytes_at_end,omitempty"` // sampled VmRSS, Linux only
}

// metricsPhaseDelta attributes the counter movement between two
// fetch-cache snapshots to one phase. Pure: fixture-tested.
func metricsPhaseDelta(name string, seconds float64, before, after fetchCacheMetrics) metricsPhase {
	p := metricsPhase{
		Name: name, Seconds: seconds,
		CacheHits: after.Hits - before.Hits, CacheMisses: after.Misses - before.Misses,
		CacheDeduped: after.Deduped - before.Deduped, MemHits: after.MemHits - before.MemHits,
		LocalHits: after.LocalHits - before.LocalHits, LocalBytes: after.LocalBytes - before.LocalBytes,
		CDNBytes:              after.CDNBytes - before.CDNBytes,
		PrefetchBytes:         after.PrefetchBytes - before.PrefetchBytes,
		PrefetchFetches:       after.PrefetchFetches - before.PrefetchFetches,
		PrefetchInflightBytes: after.PrefetchInflight,
		ServedBytes:           after.ServedBytes - before.ServedBytes,
		HitBytes:              after.HitBytes - before.HitBytes,
		FetchErrors:           after.Errors - before.Errors,
		Evictions:             after.Evictions - before.Evictions,
		BypassedBytes:         after.BypassedBytes - before.BypassedBytes,
		RSSBytesAtEnd:         processRSSBytes(),
	}
	// Misses and prefetch fetches are disjoint leader fetches
	// (fetch_cache.go counts a fetch as one or the other).
	p.CDNFetches = p.CacheMisses + p.PrefetchFetches
	if denom := p.CacheHits + p.CacheMisses + p.CacheDeduped; denom > 0 {
		p.CacheHitRate = float64(p.CacheHits+p.CacheDeduped) / float64(denom)
	}
	return p
}

// sumMetricsPhases totals phases (e.g. load phases + run phases =
// incl-load cost of the first run). Hit rate is recomputed from the
// summed counts, never averaged.
func sumMetricsPhases(phases []metricsPhase) metricsPhase {
	total := metricsPhase{Name: "total"}
	for _, p := range phases {
		total.Seconds += p.Seconds
		total.CacheHits += p.CacheHits
		total.CacheMisses += p.CacheMisses
		total.CacheDeduped += p.CacheDeduped
		total.MemHits += p.MemHits
		total.LocalHits += p.LocalHits
		total.LocalBytes += p.LocalBytes
		total.CDNBytes += p.CDNBytes
		total.CDNFetches += p.CDNFetches
		total.PrefetchBytes += p.PrefetchBytes
		total.PrefetchFetches += p.PrefetchFetches
		total.ServedBytes += p.ServedBytes
		total.HitBytes += p.HitBytes
		total.FetchErrors += p.FetchErrors
		total.Evictions += p.Evictions
		total.BypassedBytes += p.BypassedBytes
		total.PrefetchInflightBytes = p.PrefetchInflightBytes
		total.RSSBytesAtEnd = p.RSSBytesAtEnd
	}
	if denom := total.CacheHits + total.CacheMisses + total.CacheDeduped; denom > 0 {
		total.CacheHitRate = float64(total.CacheHits+total.CacheDeduped) / float64(denom)
	}
	return total
}

// spreadFloat returns min/max of v (0,0 when empty): repeatability
// is median AND range, never the best run alone.
func spreadFloat(v []float64) (float64, float64) {
	if len(v) == 0 {
		return 0, 0
	}
	lo, hi := v[0], v[0]
	for _, x := range v[1:] {
		if x < lo {
			lo = x
		}
		if x > hi {
			hi = x
		}
	}
	return lo, hi
}

// loadAvg1 reads the 1-minute load average (Linux /proc/loadavg;
// 0 elsewhere = unknown, labelled by absence). Recorded so a
// contended run is visible in the report, not averaged away.
func loadAvg1() float64 {
	data, err := os.ReadFile("/proc/loadavg")
	if err != nil {
		return 0
	}
	return parseLoadAvg1(data)
}

func parseLoadAvg1(data []byte) float64 {
	fields := strings.Fields(string(data))
	if len(fields) == 0 {
		return 0
	}
	v, err := strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return 0
	}
	return v
}

// summarizeRun derives rates/percentiles from raw observations. Pure:
// unit-tested with fixtures, no model needed.
func summarizeRun(r *metricsRun, tokenTimes []time.Duration, total time.Duration) {
	r.TotalSeconds = total.Seconds()
	r.Generated = len(r.Tokens)
	if len(tokenTimes) > 0 {
		r.TTFTSeconds = tokenTimes[0].Seconds()
	}
	if r.Generated > 0 && total > 0 {
		r.OverallTokPerS = float64(r.Generated) / total.Seconds()
	}
	if len(tokenTimes) >= 2 {
		span := tokenTimes[len(tokenTimes)-1] - tokenTimes[0]
		if span > 0 {
			r.DecodeTokPerS = float64(len(tokenTimes)-1) / span.Seconds()
		}
		lat := make([]float64, 0, len(tokenTimes)-1)
		for i := 1; i < len(tokenTimes); i++ {
			lat = append(lat, float64(tokenTimes[i]-tokenTimes[i-1])/float64(time.Millisecond))
		}
		sort.Float64s(lat)
		r.TokenLatencyP50Ms = percentile(lat, 0.50)
		r.TokenLatencyP95Ms = percentile(lat, 0.95)
	}
	if denom := r.CacheHits + r.CacheMisses + r.CacheDeduped; denom > 0 {
		r.CacheHitRate = float64(r.CacheHits+r.CacheDeduped) / float64(denom)
	}
	if r.Generated > 0 {
		const mib = 1024 * 1024
		r.CDNMBPerToken = float64(r.CDNBytes) / 1e6 / float64(r.Generated)
		r.ServedMBPerToken = float64(r.ServedBytes) / 1e6 / float64(r.Generated)
		r.SSDMBPerToken = float64(r.SSDDirDelta) / 1e6 / float64(r.Generated)
		r.CDNMiBPerToken = float64(r.CDNBytes) / mib / float64(r.Generated)
		r.ServedMiBPerToken = float64(r.ServedBytes) / mib / float64(r.Generated)
		r.SSDMiBPerToken = float64(r.SSDDirDelta) / mib / float64(r.Generated)
	}
}

func percentile(sorted []float64, q float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	// Nearest-rank: p95 of 3 samples is the largest, not the middle.
	i := int(math.Ceil(q*float64(len(sorted)))) - 1
	if i < 0 {
		i = 0
	}
	if i >= len(sorted) {
		i = len(sorted) - 1
	}
	return sorted[i]
}

type metricsReport struct {
	Version             string            `json:"version"`
	StartedAt           string            `json:"started_at"` // RFC3339 UTC
	OSArch              string            `json:"os_arch"`
	CPUs                int               `json:"cpus"`
	GOMAXPROCS          int               `json:"gomaxprocs"`
	LoadAvg1Start       float64           `json:"loadavg1_start,omitempty"` // Linux; 0 = unknown
	LoadAvg1End         float64           `json:"loadavg1_end,omitempty"`
	Backend             string            `json:"backend"` // doctor gpu/simd line: route actually used
	CacheHome           string            `json:"cache_home"`
	CacheBytesBefore    int64             `json:"cache_bytes_before"`         // before resolve/load, not after
	Env                 map[string]string `json:"env,omitempty"`              // every LIGHTLLAMA_* knob present
	HFTokenPresent      bool              `json:"hf_token_present,omitempty"` // presence only, never the value
	Model               string            `json:"model"`
	ModelSizeGB         float64           `json:"model_size_gb,omitempty"`
	Architecture        string            `json:"architecture,omitempty"`
	HeaderBytesMapped   int               `json:"header_bytes_mapped,omitempty"` // merged GGUF header; its CDN Range reads bypass cdn_bytes
	TensorCount         uint64            `json:"tensor_count,omitempty"`
	LocalModelPath      string            `json:"local_model_path,omitempty"` // set = weights served locally, not a CDN-cold run
	EnginePath          string            `json:"engine_path"`                // generate-stream | arch-forward-logits
	Prompt              string            `json:"prompt"`
	RawPrompt           bool              `json:"raw_prompt"`
	PromptTokenIDs      []int             `json:"prompt_token_ids,omitempty"`
	MaxNew              int               `json:"max_new"`
	ResolveSeconds      float64           `json:"resolve_s"`
	LoadSeconds         float64           `json:"load_s"`
	EncodeSeconds       float64           `json:"encode_s"`
	LoadPeakRSSBytes    int64             `json:"load_peak_rss_bytes,omitempty"` // sampled during resolve+load+encode
	Phases              []metricsPhase    `json:"phases,omitempty"`              // resolve + session_load + prompt_encode
	Warnings            []string          `json:"warnings,omitempty"`
	Runs                []metricsRun      `json:"runs"`
	Deterministic       bool              `json:"deterministic"`
	Divergence          int               `json:"repeat_first_divergence"` // -1 = identical
	LogitRepeatMaxAbs   *float64          `json:"logit_repeat_max_abs,omitempty"`
	MedianTTFT          float64           `json:"median_ttft_s,omitempty"`
	MedianTTFTMin       float64           `json:"median_ttft_min_s,omitempty"`
	MedianTTFTMax       float64           `json:"median_ttft_max_s,omitempty"`
	MedianDecodeTokPerS float64           `json:"median_decode_tok_s,omitempty"`
	MedianDecodeMin     float64           `json:"median_decode_min_tok_s,omitempty"`
	MedianDecodeMax     float64           `json:"median_decode_max_tok_s,omitempty"`
	MedianScope         string            `json:"median_scope,omitempty"` // warm-repeats | single-run; cold/first never averaged into warm
	Compare             *metricsCompare   `json:"compare_vs_ref,omitempty"`
	RefSource           string            `json:"ref_source,omitempty"`
}

func medianFloat(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	if len(s)%2 == 1 {
		return s[len(s)/2]
	}
	return (s[len(s)/2-1] + s[len(s)/2]) / 2
}

// greedySampler is the validation sampler: argmax, no penalties, fixed
// seed. Anything else makes token/logit comparison meaningless.
func greedySampler() SamplerConfig {
	return SamplerConfig{Temperature: 0, RepeatPenalty: 1, Seed: 1}
}

// runMetricsBenchOnce executes one greedy generation on an open
// session, timing every sampled token. When logitsMode != "none" and
// the session is the generic archModel, it drives Forward directly so
// each step's logits are captured; other architectures (qwen4exp,
// deepseek41) expose no logits through the session, so the run falls
// back to GenerateStream and the trace simply has no logits — the
// report's engine_path says which happened.
func runMetricsBenchOnce(s *nativeSession, ids []int, maxNew int, plan ContextPlan, logitsMode string, topk int) (metricsRun, *metricsTrace, error) {
	var run metricsRun
	run.PromptTokens = len(ids)
	trace := &metricsTrace{Model: s.m.Name, Source: "native", PromptTokens: append([]int(nil), ids...)}
	cacheBefore := expertFetchCacheMetrics()
	perfBefore := capturePerfSnapshot()
 specBefore:=phaseStatsSnapshot()
	ioTrack := startIOWaitTracking()
	defer func(){ if ioTrack!=nil {ioTrack.stop()} }()
	ssdBefore := cacheDirBytes()
	sampler := startRSSSampler(20 * time.Millisecond)
	start := time.Now()
	var tokenTimes []time.Duration
	// First-token snapshot: everything fetched up to here is the
	// prefill cost (trunk+experts+lm-head); the rest is decode.
	var firstTokenCache *fetchCacheMetrics
	markFirstToken := func() {
		if firstTokenCache == nil {
			m := expertFetchCacheMetrics()
			firstTokenCache = &m
		}
	}
	cfg := greedySampler()

	if logitsMode != "none" && s.arch != nil {
		applyContextPlan(s.arch, plan)
		kv := s.arch.NewKV()
		var step archStep
		var err error
		for pos, tok := range ids {
			step, err = s.arch.forward(tok, pos, kv, pos == len(ids)-1)
			if err != nil {
				_ = sampler.Peak()
				return run, trace, fmt.Errorf("metrics bench prefill pos %d: %w", pos, err)
			}
		}
		history := append([]int(nil), ids...)
		pos := len(ids)
		for len(run.Tokens) < maxNew {
			next := sampleLogits(step.Logits, cfg, history, rand.New(rand.NewSource(1)))
			if next < 0 {
				_ = sampler.Peak()
				return run, trace, fmt.Errorf("metrics bench: sampler returned %d", next)
			}
			isEOS := false
			for _, e := range s.stop {
				if next == e {
					isEOS = true
				}
			}
			if isEOS {
				run.HitEOS = true
				break
			}
			tokenTimes = append(tokenTimes, time.Since(start))
			markFirstToken()
			run.Tokens = append(run.Tokens, next)
			ms := metricsStep{Token: next, TopK: topKFromLogits(step.Logits, topk)}
			if lp := logprobOf(step.Logits, next); lp != nil {
				ms.Logprob = lp
			}
			if logitsMode == "full" {
				ms.Logits = make([]float64, len(step.Logits))
				for i, v := range step.Logits {
					ms.Logits[i] = float64(v)
				}
			}
			trace.Steps = append(trace.Steps, ms)
			history = append(history, next)
			if len(run.Tokens) >= maxNew {
				break
			}
			step, err = s.arch.Forward(next, pos, kv)
			if err != nil {
				_ = sampler.Peak()
				return run, trace, fmt.Errorf("metrics bench decode pos %d: %w", pos, err)
			}
			pos++
		}
	} else {
		if s.arch != nil {
			applyContextPlan(s.arch, plan)
		}
		out, _, hitEOS, err := s.generate(ids, maxNew, cfg, s.stop, rand.New(rand.NewSource(1)), func(id int) error {
			tokenTimes = append(tokenTimes, time.Since(start))
			markFirstToken()
			return nil
		})
		run.HitEOS = hitEOS
		run.Tokens = out
		for _, id := range out {
			trace.Steps = append(trace.Steps, metricsStep{Token: id})
		}
		if err != nil {
			_ = sampler.Peak()
			return run, trace, err
		}
	}
	total := time.Since(start)
	ioTrack.stop()
	ioTrack.mu.Lock()
	ioWall, netWait, ssdWait := ioTrack.ioWall, ioTrack.waits[ioNetwork], ioTrack.waits[ioSSD]
	ioTrack.mu.Unlock()
	ioTrack=nil
	perfAfter := capturePerfSnapshot()
 specAfter:=phaseStatsSnapshot()
	run.PeakRSSBytes = sampler.Peak()
	run.HWMBytes = processHWMBytes()
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	run.HeapAllocBytes, run.HeapSysBytes = ms.HeapAlloc, ms.HeapSys
	cacheAfter := expertFetchCacheMetrics()
	a,b:=perfBefore,perfAfter
	run.Pipeline=&metricsPipeline{
  GPUCommandExclusiveS:float64(b.commandHoldNS-a.commandHoldNS)/1e9,GPUMaintenanceExclusiveS:float64(b.maintenanceHoldNS-a.maintenanceHoldNS)/1e9,
  GPUQueueCommandS:float64(b.queueCommandNS-a.queueCommandNS)/1e9,GPUQueueMaintenanceS:float64(b.queueMaintenanceNS-a.queueMaintenanceNS)/1e9,
  SpecTimedTrials:b.specTimedTrials-a.specTimedTrials,SpecCommitted:b.specCommitted-a.specCommitted,SpecPrepareS:float64(b.specPrepNS-a.specPrepNS)/1e9,SpecForwardS:float64(b.specForwardNS-a.specForwardNS)/1e9,SpecSampleS:float64(b.specSampleNS-a.specSampleNS)/1e9,SpecRollbackS:float64(b.specRollbackNS-a.specRollbackNS)/1e9,SpecPostS:float64(b.specPostNS-a.specPostNS)/1e9,NormalForwards:b.normalForwardCount-a.normalForwardCount,NormalForwardS:float64(b.normalForwardNS-a.normalForwardNS)/1e9,
  ResidencyThrottled:b.residencyThrottled-a.residencyThrottled,ResidencyAlreadyReady:b.residencyAlreadyReady-a.residencyAlreadyReady,
  ResidencyQueued:b.residencyQueued-a.residencyQueued,ResidencyUploaded:b.residencyUploaded-a.residencyUploaded,ResidencyUsed:b.residencyUsed-a.residencyUsed,ResidencyWasted:b.residencyWasted-a.residencyWasted,ResidencyBytes:b.residencyBytes-a.residencyBytes,ResidencyBusy:b.residencyBusy-a.residencyBusy,ResidencyExpired:b.residencyExpired-a.residencyExpired,ResidencyBudgetSkipped:b.residencyBudgetSkipped-a.residencyBudgetSkipped,ResidencyDraftHints:b.residencyDraftHints-a.residencyDraftHints,
  TokenRouteQueries:b.tokenRouteQueries-a.tokenRouteQueries,TokenRoutePredicted:b.tokenRoutePredictions-a.tokenRoutePredictions,TokenRouteHits:b.tokenRouteHits-a.tokenRouteHits,TokenRouteStoreLoaded:b.tokenRouteStoreLoaded,TokenRouteStoreSaved:b.tokenRouteStoreSaved-a.tokenRouteStoreSaved,SpecCalibrationSkips:b.specCalibrationSkips-a.specCalibrationSkips,
  ModelEmbeddingHits:b.modelEmbeddingHits-a.modelEmbeddingHits,ModelPLEHits:b.modelPLEHits-a.modelPLEHits,
  QuietWarmPlans:b.quietPlans-a.quietPlans,PartialSharedMoEGroups:b.partialSharedGroups-a.partialSharedGroups,SSMCoreS:float64(b.ssmCoreNS-a.ssmCoreNS)/1e9,VectorCacheHits:b.vectorCacheHits-a.vectorCacheHits,
  SpecHeadGroups:b.headMultiGroups-a.headMultiGroups,SpecHeadPositions:b.headMultiPositions-a.headMultiPositions,SpecHeadRejects:b.headMultiRejects-a.headMultiRejects,
  ResidentPrefillExperts:b.residentPrefillExperts-a.residentPrefillExperts,ResidentPrefillBytes:b.residentPrefillBytes-a.residentPrefillBytes,HeatPromotions:b.heatPromotions-a.heatPromotions,
  StageDemandJoined:b.stageDemandJoined-a.stageDemandJoined,StageDemandJoinS:float64(b.stageDemandJoinNS-a.stageDemandJoinNS)/1e9,StageDemandJoinTimeout:b.stageDemandJoinTimeout-a.stageDemandJoinTimeout,
  EarlySpecTrials:b.earlyTrials-a.earlyTrials,EarlySpecDrafted:b.earlyDrafted-a.earlyDrafted,EarlySpecAccepted:b.earlyAccepted-a.earlyAccepted,EarlySpecReusedLayers:b.earlyLayers-a.earlyLayers,EarlySpecLearned:b.earlyLearned-a.earlyLearned,EarlySpecHead:b.earlyHead-a.earlyHead,
  EarlyCandidates:b.earlyCandidates-a.earlyCandidates,IntermediateHits:b.intermediateHits-a.intermediateHits,IntermediateProbes:b.intermediateProbes-a.intermediateProbes,IntermediateS:float64(b.intermediateNS-a.intermediateNS)/1e9,
  HCMixMultiGroups:b.hcMixMultiGroups-a.hcMixMultiGroups,HCMixMultiPositions:b.hcMixMultiPositions-a.hcMixMultiPositions,CheapSpecTrials:b.cheapTrials-a.cheapTrials,CheapSpecExtraAccepted:b.cheapAccepted-a.cheapAccepted,LearnedSpecTrials:b.learnedTrials-a.learnedTrials,LearnedSpecExtraAccepted:b.learnedAccepted-a.learnedAccepted,
  ContextSpecTrials:b.contextTrials-a.contextTrials,ContextSpecExtraAccepted:b.contextAccepted-a.contextAccepted,SharedJoinGroups:b.sharedJoinGroups-a.sharedJoinGroups,SharedJoinTries:b.sharedJoinTries-a.sharedJoinTries,SharedJoinWaitS:float64(b.sharedJoinWaitNS-a.sharedJoinWaitNS)/1e9,SpecSharedGroups:b.specSharedGroups-a.specSharedGroups,SpecSharedPositions:b.specSharedPositions-a.specSharedPositions,WarmFarScoresSkipped:b.warmScoreSkipped-a.warmScoreSkipped,
  SpecTrialS:float64(b.specTrialNS-a.specTrialNS)/1e9,SpecCooldownSkips:b.specCooldownSkips-a.specCooldownSkips,LookaheadCloserRetries:b.closerRetries-a.closerRetries,
  SpecRounds:specAfter.SpecRounds-specBefore.SpecRounds,SpecDrafted:specAfter.SpecDrafted-specBefore.SpecDrafted,SpecAccepted:specAfter.SpecAccepted-specBefore.SpecAccepted,
  PrefillTokens:b.prefillPositions-a.prefillPositions,PrefillChunks:b.prefillChunks-a.prefillChunks,PrefillS:float64(b.prefillNS-a.prefillNS)/1e9,
  PrefillEmbeddingAvoided:b.embeddingAvoided-a.embeddingAvoided,PrefillPLEAvoided:b.pleAvoided-a.pleAvoided,PrefillTuneUp:b.tuneUps-a.tuneUps,PrefillTuneDown:b.tuneDowns-a.tuneDowns,LookaheadLeadChanges:b.leadChanges-a.leadChanges,
		Backend:b.gpu.Backend,GPUDeviceS:float64(b.gpu.CommandNS-a.gpu.CommandNS)/1e9,
		GPUCommands:b.gpu.Commands-a.gpu.Commands,GPUMoEExperts:b.gpu.MoEExperts-a.gpu.MoEExperts,GPUFallbacks:b.gpu.Fallbacks-a.gpu.Fallbacks,
		IOWallS:ioWall.Seconds(),NetworkSumS:netWait.Seconds(),SSDSumS:ssdWait.Seconds(),
		GateSumS:float64(cacheAfter.CDNGateWaitDemandMs-cacheBefore.CDNGateWaitDemandMs)/1000,
		RouteJoinS:float64(b.routeJoinNS-a.routeJoinNS)/1e9,PlanSumS:float64(b.planNS-a.planNS)/1e9,
		PLEJoinS:float64(b.pleJoinNS-a.pleJoinNS)/1e9,PLEPrefillJoinS:float64(b.plePrefillJoinNS-a.plePrefillJoinNS)/1e9,
		LateExpertJoins:b.expertPrefetchLateJoins-a.expertPrefetchLateJoins,LateExpertWaitS:float64(b.expertPrefetchLateNS-a.expertPrefetchLateNS)/1e9,
		ReadyRAM:b.expertPrefetchReadyRAM-a.expertPrefetchReadyRAM,ReadySSD:b.expertPrefetchReadySSD-a.expertPrefetchReadySSD,
		StalePlans:b.stalePlans-a.stalePlans,Predicted:cacheAfter.PredictTotal-cacheBefore.PredictTotal,
		PredictHits:cacheAfter.PredictHits-cacheBefore.PredictHits,Routed:cacheAfter.PredictActual-cacheBefore.PredictActual,
		PrefetchUsedBytes:cacheAfter.PrefetchUsedBytes-cacheBefore.PrefetchUsedBytes,
		PrefetchWastedBytes:cacheAfter.PrefetchWastedBytes-cacheBefore.PrefetchWastedBytes,
		CDNRequests:cacheAfter.CDNRequests-cacheBefore.CDNRequests,PLECDNRequests:b.cdnClassCount[0]-a.cdnClassCount[0],ExpertCDNRequests:b.cdnClassCount[2]-a.cdnClassCount[2],
		RAMOnlyBytes:b.ramOnlyAdmitted-a.ramOnlyAdmitted,RAMOnlyUsedBytes:b.ramOnlyUsed-a.ramOnlyUsed,
	}
 for d:=2;d<=maxExpertLookahead;d++ {run.Pipeline.LookaheadHits[d]=b.farHits[d]-a.farHits[d];run.Pipeline.LookaheadPredicted[d]=b.farPredicted[d]-a.farPredicted[d];run.Pipeline.LookaheadScheduled[d]=b.farScheduled[d]-a.farScheduled[d]}
	run.CacheHits = cacheAfter.Hits - cacheBefore.Hits
	run.CacheMisses = cacheAfter.Misses - cacheBefore.Misses
	run.CacheDeduped = cacheAfter.Deduped - cacheBefore.Deduped
	run.MemHits = cacheAfter.MemHits - cacheBefore.MemHits
	run.LocalHits = cacheAfter.LocalHits - cacheBefore.LocalHits
	run.LocalBytes = cacheAfter.LocalBytes - cacheBefore.LocalBytes
	run.CDNBytes = cacheAfter.CDNBytes - cacheBefore.CDNBytes
	run.PrefetchBytes = cacheAfter.PrefetchBytes - cacheBefore.PrefetchBytes
	run.PrefetchFetches = cacheAfter.PrefetchFetches - cacheBefore.PrefetchFetches
	run.CDNFetches = run.CacheMisses + run.PrefetchFetches
	run.FetchErrors = cacheAfter.Errors - cacheBefore.Errors
	run.ServedBytes = cacheAfter.ServedBytes - cacheBefore.ServedBytes
	run.SSDStoredDelta = cacheAfter.StoredBytes - cacheBefore.StoredBytes
	run.SSDDirDelta = cacheDirBytes() - ssdBefore
	if firstTokenCache != nil && len(tokenTimes) > 0 {
		ttft := tokenTimes[0].Seconds()
		run.Phases = []metricsPhase{
			metricsPhaseDelta("prefill_first_token", ttft, cacheBefore, *firstTokenCache),
			metricsPhaseDelta("decode_rest", total.Seconds()-ttft, *firstTokenCache, cacheAfter),
		}
	} else {
		// Immediate EOS: generation happened but no TTFT exists.
		run.Phases = []metricsPhase{metricsPhaseDelta("generation_no_token", total.Seconds(), cacheBefore, cacheAfter)}
	}
	if text, err := s.tok.Decode(run.Tokens, true); err == nil {
		run.Text = strings.TrimSpace(text)
	}
	summarizeRun(&run, tokenTimes, total)
	return run, trace, nil
}

func logprobOf(logits []float32, id int) *float64 {
	if id < 0 || id >= len(logits) {
		return nil
	}
	lp := float64(logits[id]) - logSumExp32(logits)
	return &lp
}

// ---- llama.cpp reference (already-running llama-server) ---------------

// fetchLlamaRefTrace asks a running llama-server for a greedy
// completion of the exact prompt token ids, with n_probs top-k
// probabilities per generated token. Probabilities become logprobs;
// llama.cpp does not expose raw logits over this API, so the trace
// carries logprobs only (compare handles that). No server is started
// and no model is downloaded here.
func fetchLlamaRefTrace(baseURL string, promptTokens []int, maxNew, topk int, client *http.Client) (*metricsTrace, error) {
	if client == nil {
		client = &http.Client{Timeout: 0}
	}
	reqBody, _ := json.Marshal(map[string]any{
		"prompt":      promptTokens,
		"n_predict":   maxNew,
		"temperature": 0, "top_k": 0, "top_p": 1, "min_p": 0, "repeat_penalty": 1, "presence_penalty": 0, "frequency_penalty": 0, "seed": 42,
		"n_probs":      topk,
		"cache_prompt": false,
	})
	url := strings.TrimRight(baseURL, "/") + "/completion"
	resp, err := client.Post(url, "application/json", bytes.NewReader(reqBody))
	if err != nil {
		return nil, fmt.Errorf("metrics: llama-server %s: %w", url, err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 64<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("metrics: llama-server %s: status %d: %s", url, resp.StatusCode, strings.TrimSpace(string(body[:min(len(body), 300)])))
	}
	return parseLlamaCompletion(body, promptTokens)
}

// parseLlamaCompletion converts a llama-server /completion response
// (completion_probabilities: [{id, token, probs:[{id,token,prob}]}])
// into a trace. Split out for fixture tests.
func parseLlamaCompletion(body []byte, promptTokens []int) (*metricsTrace, error) {
	var raw struct {
		CompletionProbabilities []struct {
			ID    int `json:"id"`
			Probs []struct {
				ID   int     `json:"id"`
				Prob float64 `json:"prob"`
			} `json:"probs"`
		} `json:"completion_probabilities"`
	}
	if err := json.Unmarshal(body, &raw); err != nil {
		return nil, fmt.Errorf("metrics: parse llama-server response: %w", err)
	}
	if len(raw.CompletionProbabilities) == 0 {
		return nil, fmt.Errorf("metrics: llama-server response has no completion_probabilities (was n_probs honoured?)")
	}
	tr := &metricsTrace{Source: "llama.cpp", PromptTokens: append([]int(nil), promptTokens...)}
	for _, step := range raw.CompletionProbabilities {
		ms := metricsStep{Token: step.ID}
		for _, p := range step.Probs {
			entry := metricsTopK{ID: p.ID}
			if p.Prob > 0 {
				lp := math.Log(p.Prob)
				entry.Logprob = &lp
				if p.ID == step.ID {
					ms.Logprob = &lp
				}
			}
			ms.TopK = append(ms.TopK, entry)
		}
		tr.Steps = append(tr.Steps, ms)
	}
	return tr, nil
}

// ---- CLI ---------------------------------------------------------------

const metricsUsage = `usage:
  lightllama metrics bench <model> [--prompt TEXT] [--raw] [--max-new N] [--repeat R]
      [--logits none|topk|full] [--topk K] [--kv auto|f32|q8_0|q4_0] [--trace-out FILE]
      [--ref TRACE.json | --llama-url URL] [--json]
  lightllama metrics compare --native TRACE.json --ref TRACE.json [--json]
      [--max-logit-mae X] [--min-token-agreement X]
Greedy (temperature 0, no penalties) always: validation needs argmax.
--raw encodes the prompt verbatim (no chat template); reference traces
must use the same prompt token ids. --llama-url points at an already
running llama-server serving the same GGUF; nothing is downloaded or
started. See docs/metrics.md.`

type metricsBenchOptions struct {
	Model, Prompt, LogitsMode, TraceOut, RefPath, LlamaURL, KV string
	Raw, JSON                                                  bool
	MaxNew, Repeat, TopK                                       int
}

func parseMetricsBenchArgs(args []string) (metricsBenchOptions, error) {
	o := metricsBenchOptions{Prompt: "hello", LogitsMode: "topk", MaxNew: 16, Repeat: 2, TopK: 10, KV: "auto"}
	var positional []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		next := func() (string, error) {
			if i+1 >= len(args) {
				return "", fmt.Errorf("metrics bench: %s needs a value\n%s", a, metricsUsage)
			}
			i++
			return args[i], nil
		}
		var err error
		var v string
		switch a {
		case "--raw":
			o.Raw = true
		case "--json":
			o.JSON = true
		case "--prompt":
			if o.Prompt, err = next(); err != nil {
				return o, err
			}
		case "--logits":
			if o.LogitsMode, err = next(); err != nil {
				return o, err
			}
		case "--kv":
			if o.KV, err = next(); err != nil {
				return o, err
			}
		case "--trace-out":
			if o.TraceOut, err = next(); err != nil {
				return o, err
			}
		case "--ref":
			if o.RefPath, err = next(); err != nil {
				return o, err
			}
		case "--llama-url":
			if o.LlamaURL, err = next(); err != nil {
				return o, err
			}
		case "--max-new", "--repeat", "--topk":
			if v, err = next(); err != nil {
				return o, err
			}
			n, cerr := strconv.Atoi(v)
			if cerr != nil || n < 0 {
				return o, fmt.Errorf("metrics bench: %s %q (want non-negative integer)", a, v)
			}
			switch a {
			case "--max-new":
				o.MaxNew = n
			case "--repeat":
				o.Repeat = n
			case "--topk":
				o.TopK = n
			}
		default:
			if strings.HasPrefix(a, "--") {
				return o, fmt.Errorf("metrics bench: unknown flag %s\n%s", a, metricsUsage)
			}
			positional = append(positional, a)
		}
	}
	if len(positional) != 1 {
		return o, fmt.Errorf("metrics bench: want exactly one model\n%s", metricsUsage)
	}
	o.Model = positional[0]
	if o.LogitsMode != "none" && o.LogitsMode != "topk" && o.LogitsMode != "full" {
		return o, fmt.Errorf("metrics bench: --logits %q (want none|topk|full)", o.LogitsMode)
	}
	if o.KV != "auto" && o.KV != "f32" && o.KV != "q8_0" && o.KV != "q4_0" {
		return o, fmt.Errorf("metrics bench: --kv %q (want auto|f32|q8_0|q4_0)", o.KV)
	}
	if o.MaxNew < 1 {
		return o, fmt.Errorf("metrics bench: --max-new %d (want >= 1; a zero-token run has no TTFT to measure)", o.MaxNew)
	}
	if o.Repeat < 1 {
		return o, fmt.Errorf("metrics bench: --repeat %d (want >= 1)", o.Repeat)
	}
	if o.LogitsMode != "none" && o.TopK < 1 {
		return o, fmt.Errorf("metrics bench: --topk %d with --logits %s (want >= 1)", o.TopK, o.LogitsMode)
	}
	if o.RefPath != "" && o.LlamaURL != "" {
		return o, fmt.Errorf("metrics bench: --ref and --llama-url are mutually exclusive")
	}
	return o, nil
}

func runMetricsCommand(args []string, out io.Writer) error {
	if len(args) == 0 {
		return fmt.Errorf("%s", metricsUsage)
	}
	switch args[0] {
	case "bench":
		return runMetricsBench(args[1:], out)
	case "compare":
		return runMetricsCompare(args[1:], out)
	default:
		return fmt.Errorf("metrics: unknown subcommand %q\n%s", args[0], metricsUsage)
	}
}

func runMetricsBench(args []string, out io.Writer) error {
	o, err := parseMetricsBenchArgs(args)
	if err != nil {
		return err
	}
	// Phase accounting starts before resolve: header/tokenizer/trunk
	// fetches during session load are part of cold TTFT and of the
	// CDN bill, and used to be invisible (snapshot was taken inside
	// the first generation run only).
	benchStart := time.Now()
	loadAvgStart := loadAvg1()
	cacheBytesBefore := cacheDirBytes()
	cacheAtStart := expertFetchCacheMetrics()
	loadSampler := startRSSSampler(20 * time.Millisecond)
	loadSamplerStopped := false
	stopLoadSampler := func() int64 {
		if loadSamplerStopped {
			return 0
		}
		loadSamplerStopped = true
		return loadSampler.Peak()
	}
	m, err := resolve(o.Model)
	if err != nil {
		_ = stopLoadSampler()
		return err
	}
	resolveSeconds := time.Since(benchStart).Seconds()
	cacheAfterResolve := expertFetchCacheMetrics()
	loadStart := time.Now()
	s, err := openNativeSession(m)
	if err != nil {
		_ = stopLoadSampler()
		return err
	}
	loadSeconds := time.Since(loadStart).Seconds()
	cacheAfterLoad := expertFetchCacheMetrics()

	encodeStart := time.Now()
	var ids []int
	if o.Raw {
		ids, err = s.tok.Encode(o.Prompt, EncodeOptions{})
	} else {
		ids, err = s.encodeMessages([]ChatMessage{{Role: "user", Content: o.Prompt}})
	}
	if err != nil {
		_ = stopLoadSampler()
		return fmt.Errorf("metrics bench: encode prompt: %w", err)
	}
	encodeSeconds := time.Since(encodeStart).Seconds()
	cacheAfterEncode := expertFetchCacheMetrics()
	loadPeakRSS := stopLoadSampler()
	plan, err := normalizeContextPlan(m, o.Prompt, ContextPlan{})
	if err != nil {
		return err
	}
	if o.KV != "auto" {
		plan.KVType = o.KV // exactness runs: f32 KV removes KV-quant divergence vs llama.cpp
	}
	maxNew, err := fitContextBudget(len(ids), o.MaxNew, plan)
	if err != nil {
		return err
	}

	// Record every LIGHTLLAMA_* knob present, not a hand-picked few:
	// an unrecorded PREFETCH/LOCAL_MODELS/MEM_LIMIT silently changes
	// the numbers and breaks repeatability. HF_TOKEN: presence only.
	env := map[string]string{}
	for _, kv := range os.Environ() {
		if k, v, ok := strings.Cut(kv, "="); ok && strings.HasPrefix(k, "LIGHTLLAMA_") {
			env[k] = v
		}
	}
	localPath, _ := localModelPath(m)
	rep := metricsReport{
		Version: buildVersion(), StartedAt: benchStart.UTC().Format(time.RFC3339),
		OSArch: runtime.GOOS + "/" + runtime.GOARCH, CPUs: runtime.NumCPU(),
		GOMAXPROCS: runtime.GOMAXPROCS(0), LoadAvg1Start: loadAvgStart,
		Backend: gpuInfo(), CacheHome: home(), CacheBytesBefore: cacheBytesBefore, Env: env,
		HFTokenPresent: os.Getenv("HF_TOKEN") != "",
		Model:          m.Name, ModelSizeGB: m.SizeGB, LocalModelPath: localPath,
		Prompt: o.Prompt, RawPrompt: o.Raw, PromptTokenIDs: append([]int(nil), ids...),
		MaxNew: maxNew, ResolveSeconds: resolveSeconds,
		LoadSeconds: loadSeconds, EncodeSeconds: encodeSeconds,
		LoadPeakRSSBytes: loadPeakRSS,
		Phases: []metricsPhase{
			metricsPhaseDelta("resolve", resolveSeconds, cacheAtStart, cacheAfterResolve),
			metricsPhaseDelta("session_load", loadSeconds, cacheAfterResolve, cacheAfterLoad),
			metricsPhaseDelta("prompt_encode", encodeSeconds, cacheAfterLoad, cacheAfterEncode),
		},
		Divergence: -1, Deterministic: true,
		EnginePath: "generate-stream",
	}
	if s.info != nil {
		rep.Architecture = s.info.Metadata["general.architecture"]
		rep.HeaderBytesMapped = s.info.HeaderBytes
		rep.TensorCount = s.info.TensorCount
	}
	if localPath != "" {
		rep.Warnings = append(rep.Warnings, "local GGUF present ("+localPath+"): weights may be served locally; this is not a pure CDN-cold run")
	}
	if v := os.Getenv("LIGHTLLAMA_LOCAL_MODELS"); v != "" {
		rep.Warnings = append(rep.Warnings, "LIGHTLLAMA_LOCAL_MODELS is set: local copies outside the cache home may serve weights")
	}
	if v := os.Getenv("LIGHTLLAMA_EXPERT_TRACE_PRIOR"); v != "" {
		rep.Warnings = append(rep.Warnings, "LIGHTLLAMA_EXPERT_TRACE_PRIOR is set: expert predictor seeded from a previous run")
	}
	if o.LogitsMode != "none" && s.arch != nil {
		rep.EnginePath = "arch-forward-logits"
	}
	var firstTrace *metricsTrace
	for r := 0; r < o.Repeat; r++ {
		run, trace, err := runMetricsBenchOnce(s, ids, maxNew, plan, o.LogitsMode, o.TopK)
		if err != nil {
			return err
		}
		if r == 0 {
			run.CacheState = "first-as-found"
			if run.TTFTSeconds > 0 {
				// Cold-process TTFT = resolve + session load
				// (header/tokenizer/trunk) + prompt encode +
				// prefill to first token. Process start itself
				// is the benchmark parent's wall_s.
				run.TTFTInclLoadSecs = resolveSeconds + loadSeconds + encodeSeconds + run.TTFTSeconds
			}
		} else {
			run.CacheState = "warm-repeat-same-process"
		}
		rep.Runs = append(rep.Runs, run)
		if r == 0 {
			firstTrace = trace
		} else {
			if d := firstTokenDivergence(rep.Runs[0].Tokens, run.Tokens); d >= 0 || len(run.Tokens) != len(rep.Runs[0].Tokens) {
				rep.Deterministic = false
				if rep.Divergence < 0 {
					rep.Divergence = d
				}
			}
			if d := traceLogitMaxAbs(firstTrace, trace); d != nil {
				if rep.LogitRepeatMaxAbs == nil || *d > *rep.LogitRepeatMaxAbs {
					rep.LogitRepeatMaxAbs = d
				}
				if *d > 0 {
					rep.Deterministic = false
				}
			}
		}
	}
	// Median over warm repeats only when there are any: run 0 may be
	// cold and must never be averaged into the warm number (protocol
	// in docs/benchmark.md). Single run: median is that run, labelled.
	medianRuns := rep.Runs
	rep.MedianScope = "single-run"
	if len(rep.Runs) > 1 {
		medianRuns = rep.Runs[1:]
		rep.MedianScope = "warm-repeats"
	}
	var ttfts, decodes []float64
	for _, r := range medianRuns {
		if r.TTFTSeconds > 0 {
			ttfts = append(ttfts, r.TTFTSeconds)
		}
		if r.DecodeTokPerS > 0 {
			decodes = append(decodes, r.DecodeTokPerS)
		}
	}
	rep.MedianTTFT = medianFloat(ttfts)
	rep.MedianTTFTMin, rep.MedianTTFTMax = spreadFloat(ttfts)
	rep.MedianDecodeTokPerS = medianFloat(decodes)
	rep.MedianDecodeMin, rep.MedianDecodeMax = spreadFloat(decodes)
	rep.LoadAvg1End = loadAvg1()
	if len(medianRuns) < 3 {
		rep.Warnings = append(rep.Warnings, fmt.Sprintf("median over n=%d run(s) (%s): use --repeat >= 4 (1 first + >=3 warm) for a publishable median+range", len(medianRuns), rep.MedianScope))
	}

	if o.TraceOut != "" {
		if err := writeMetricsTrace(o.TraceOut, firstTrace); err != nil {
			return err
		}
	}
	var ref *metricsTrace
	switch {
	case o.RefPath != "":
		if ref, err = readMetricsTrace(o.RefPath); err != nil {
			return err
		}
		rep.RefSource = o.RefPath
	case o.LlamaURL != "":
		if ref, err = fetchLlamaRefTrace(o.LlamaURL, ids, maxNew, o.TopK, nil); err != nil {
			return err
		}
		rep.RefSource = o.LlamaURL + " (llama-server)"
	}
	if ref != nil {
		c := compareTraces(firstTrace, ref)
		rep.Compare = &c
	}

	if o.JSON {
		data, _ := json.MarshalIndent(rep, "", "  ")
		fmt.Fprintln(out, string(data))
		return nil
	}
	printMetricsReport(out, &rep)
	return nil
}

// traceLogitMaxAbs is the largest |logit difference| between two
// traces' full-logit steps, nil when either side has none.
func traceLogitMaxAbs(a, b *metricsTrace) *float64 {
	var max float64
	seen := false
	for i := 0; i < min(len(a.Steps), len(b.Steps)); i++ {
		la, lb := a.Steps[i].Logits, b.Steps[i].Logits
		if len(la) == 0 || len(la) != len(lb) {
			continue
		}
		seen = true
		for j := range la {
			if d := math.Abs(la[j] - lb[j]); d > max {
				max = d
			}
		}
	}
	if !seen {
		return nil
	}
	return &max
}

func printMetricsReport(out io.Writer, rep *metricsReport) {
	fmt.Fprintf(out, "metrics model=%s engine_path=%s prompt_tokens=%d max_new=%d load_s=%.3f repeats=%d deterministic=%v repeat_first_divergence=%d version=%s os_arch=%s cpus=%d cache_home=%s cache_bytes_before=%d started_at=%s\n",
		rep.Model, rep.EnginePath, promptTokensOf(rep), rep.MaxNew, rep.LoadSeconds, len(rep.Runs), rep.Deterministic, rep.Divergence, rep.Version, rep.OSArch, rep.CPUs, rep.CacheHome, rep.CacheBytesBefore, rep.StartedAt)
	if rep.LogitRepeatMaxAbs != nil {
		fmt.Fprintf(out, "logit_repeat_max_abs=%g\n", *rep.LogitRepeatMaxAbs)
	}
	for i, r := range rep.Runs {
		fmt.Fprintf(out, "run %d: cache_state=%s generated=%d hit_eos=%v ttft_s=%.3f ttft_incl_load_s=%.3f total_s=%.3f decode_tok_s=%.3f overall_tok_s=%.3f token_latency_p50_ms=%.1f p95_ms=%.1f peak_rss_bytes=%d hwm_bytes=%d heap_alloc=%d heap_sys=%d cache_hits=%d cache_misses=%d cache_deduped=%d mem_hits=%d local_hits=%d local_bytes=%d cache_hit_rate=%.3f cdn_bytes=%d cdn_fetches=%d prefetch_bytes=%d fetch_errors=%d served_bytes=%d ssd_stored_delta=%d ssd_dir_delta=%d cdn_mb_per_token=%.4f served_mb_per_token=%.4f ssd_mb_per_token=%.4f cdn_mib_per_token=%.4f served_mib_per_token=%.4f ssd_mib_per_token=%.4f tokens=%v text=%q\n",
			i, r.CacheState, r.Generated, r.HitEOS, r.TTFTSeconds, r.TTFTInclLoadSecs, r.TotalSeconds, r.DecodeTokPerS, r.OverallTokPerS,
			r.TokenLatencyP50Ms, r.TokenLatencyP95Ms, r.PeakRSSBytes, r.HWMBytes, r.HeapAllocBytes, r.HeapSysBytes,
			r.CacheHits, r.CacheMisses, r.CacheDeduped, r.MemHits, r.LocalHits, r.LocalBytes, r.CacheHitRate, r.CDNBytes, r.CDNFetches, r.PrefetchBytes, r.FetchErrors, r.ServedBytes,
			r.SSDStoredDelta, r.SSDDirDelta, r.CDNMBPerToken, r.ServedMBPerToken, r.SSDMBPerToken, r.CDNMiBPerToken, r.ServedMiBPerToken, r.SSDMiBPerToken, r.Tokens, r.Text)
	}
	for _, p := range rep.Phases {
		printMetricsPhase(out, "load", p)
	}
	for i, r := range rep.Runs {
		for _, p := range r.Phases {
			printMetricsPhase(out, fmt.Sprintf("run %d", i), p)
		}
		if i == 0 {
			tot := sumMetricsPhases(append(append([]metricsPhase(nil), rep.Phases...), r.Phases...))
			printMetricsPhase(out, "run 0 incl-load total", tot)
		}
	}
	for _, w := range rep.Warnings {
		fmt.Fprintf(out, "warning: %s\n", w)
	}
	fmt.Fprintf(out, "median_ttft_s=%.3f median_ttft_range_s=[%.3f,%.3f] median_decode_tok_s=%.3f median_decode_range_tok_s=[%.3f,%.3f] median_scope=%s load_peak_rss_bytes=%d header_bytes_mapped=%d local_model_path=%q loadavg1_start=%.2f loadavg1_end=%.2f\n",
		rep.MedianTTFT, rep.MedianTTFTMin, rep.MedianTTFTMax, rep.MedianDecodeTokPerS, rep.MedianDecodeMin, rep.MedianDecodeMax, rep.MedianScope, rep.LoadPeakRSSBytes, rep.HeaderBytesMapped, rep.LocalModelPath, rep.LoadAvg1Start, rep.LoadAvg1End)
	if rep.Compare != nil {
		fmt.Fprintf(out, "compare_vs_ref source=%s\n", rep.RefSource)
		printMetricsCompare(out, rep.Compare)
	}
}

func printMetricsPhase(out io.Writer, scope string, p metricsPhase) {
	fmt.Fprintf(out, "phase %s %s: seconds=%.3f cdn_bytes=%d cdn_fetches=%d prefetch_bytes=%d prefetch_fetches=%d prefetch_inflight_bytes=%d cache_hits=%d cache_misses=%d cache_deduped=%d mem_hits=%d local_hits=%d local_bytes=%d cache_hit_rate=%.3f served_bytes=%d fetch_errors=%d evictions=%d rss_bytes_at_end=%d\n",
		scope, p.Name, p.Seconds, p.CDNBytes, p.CDNFetches, p.PrefetchBytes, p.PrefetchFetches, p.PrefetchInflightBytes,
		p.CacheHits, p.CacheMisses, p.CacheDeduped, p.MemHits, p.LocalHits, p.LocalBytes, p.CacheHitRate,
		p.ServedBytes, p.FetchErrors, p.Evictions, p.RSSBytesAtEnd)
}

func promptTokensOf(rep *metricsReport) int {
	if len(rep.Runs) > 0 {
		return rep.Runs[0].PromptTokens
	}
	return 0
}

func printMetricsCompare(out io.Writer, c *metricsCompare) {
	fmt.Fprintf(out, "prompt_match=%v native_steps=%d ref_steps=%d aligned=%d token_matches=%d token_agreement=%.4f first_divergence=%d comparable_steps=%d\n",
		c.PromptMatch, c.NativeSteps, c.RefSteps, c.AlignedSteps, c.TokenMatches, c.TokenAgreement, c.FirstDivergence, c.ComparableSteps)
	if c.Top1Steps > 0 {
		fmt.Fprintf(out, "top1_agreement=%.4f (%d steps) topk_overlap_mean=%.4f logprob_mae=%.6f (%d pairs)\n",
			c.Top1Agreement, c.Top1Steps, c.TopKOverlapMean, c.LogprobMAE, c.LogprobPairs)
	}
	if c.RefLogprobOfNativeMean != nil {
		fmt.Fprintf(out, "ref_logprob_of_native_token_mean=%.4f\n", *c.RefLogprobOfNativeMean)
	}
	if c.LogitSteps > 0 {
		fmt.Fprintf(out, "logits steps=%d mae=%.6f rmse=%.6f max_abs=%.6f cosine_mean=%.6f kl_ref_native_mean=%.6f\n",
			c.LogitSteps, c.LogitMAE, c.LogitRMSE, c.LogitMaxAbs, c.LogitCosineMean, c.KLRefNativeMean)
	}
}

func runMetricsCompare(args []string, out io.Writer) error {
	var nativePath, refPath string
	jsonOut := false
	maxLogitMAE, minAgreement := 0.0, 0.0
	maxLogitMAESet, minAgreementSet := false, false
	for i := 0; i < len(args); i++ {
		a := args[i]
		next := func() (string, error) {
			if i+1 >= len(args) {
				return "", fmt.Errorf("metrics compare: %s needs a value\n%s", a, metricsUsage)
			}
			i++
			return args[i], nil
		}
		var err error
		var v string
		switch a {
		case "--json":
			jsonOut = true
		case "--native":
			if nativePath, err = next(); err != nil {
				return err
			}
		case "--ref":
			if refPath, err = next(); err != nil {
				return err
			}
		case "--max-logit-mae", "--min-token-agreement":
			if v, err = next(); err != nil {
				return err
			}
			f, cerr := strconv.ParseFloat(v, 64)
			if cerr != nil {
				return fmt.Errorf("metrics compare: %s %q (want number)", a, v)
			}
			if a == "--max-logit-mae" {
				maxLogitMAE, maxLogitMAESet = f, true
			} else {
				minAgreement, minAgreementSet = f, true
			}
		default:
			return fmt.Errorf("metrics compare: unknown argument %s\n%s", a, metricsUsage)
		}
	}
	if nativePath == "" || refPath == "" {
		return fmt.Errorf("metrics compare: --native and --ref are required\n%s", metricsUsage)
	}
	native, err := readMetricsTrace(nativePath)
	if err != nil {
		return err
	}
	ref, err := readMetricsTrace(refPath)
	if err != nil {
		return err
	}
	c := compareTraces(native, ref)
	if jsonOut {
		data, _ := json.MarshalIndent(c, "", "  ")
		fmt.Fprintln(out, string(data))
	} else {
		printMetricsCompare(out, &c)
	}
	// Thresholds turn compare into a CI gate: non-zero exit via error.
	if !c.PromptMatch {
		return fmt.Errorf("metrics compare: prompt token ids differ; traces are not comparable")
	}
	if minAgreementSet && c.TokenAgreement < minAgreement {
		return fmt.Errorf("metrics compare: token_agreement %.4f < %.4f", c.TokenAgreement, minAgreement)
	}
	if maxLogitMAESet {
		if c.LogitSteps == 0 {
			return fmt.Errorf("metrics compare: --max-logit-mae set but traces carry no comparable full logits")
		}
		if c.LogitMAE > maxLogitMAE {
			return fmt.Errorf("metrics compare: logit_mae %.6f > %.6f", c.LogitMAE, maxLogitMAE)
		}
	}
	return nil
}
