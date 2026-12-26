package main

// Speed knobs for the native path (fase5). All default ON; each is an
// explicit kill switch so a regression on a real model can be bisected
// without a rebuild:
//
//	LIGHTLLAMA_SIMD=0           scalar Go dot/axpy (no AVX/SSE2/NEON)
//	LIGHTLLAMA_BACKEND          auto|cpu|metal|cuda|vulkan request;
//	                            native GPU kernels do not exist yet,
//	                            GPU requests fall back to CPU SIMD
//	                            with an explicit note (backend.go)
//	LIGHTLLAMA_PREFETCH=0       no next-layer expert prefetch
//	LIGHTLLAMA_PREFILL_BATCH=0  token-by-token prefill (old path)
//	LIGHTLLAMA_CACHE_BUDGET_MB  SSD chunk budget (fetch_cache.go)
//	LIGHTLLAMA_EXPERT_RAM_CACHE_MB  RAM tier for demanded slices
//	LIGHTLLAMA_FETCH_PARALLEL   per-layer trunk/expert fetch workers
//	LIGHTLLAMA_RANGE_PARALLEL   subrange workers per large fetch (8)
//	LIGHTLLAMA_RANGE_CONCURRENT global concurrent CDN Range requests (16)
//	LIGHTLLAMA_QWEN4_CACHE_MB   qwen4exp trunk RAM cache (default 128, 0=off)
//	LIGHTLLAMA_QWEN4_EXPERT_CACHE_MB  qwen4exp expert RAM cache (128, 0=off)
//	LIGHTLLAMA_DS41_CACHE_MB / LIGHTLLAMA_DS41_EXPERT_CACHE_MB  deepseek41
//	LIGHTLLAMA_EXPERT_TRACE     append router choices (JSON lines) to this
//	                            file; `prewarm --expert-trace` then warms
//	                            the most-routed experts per layer
//	Hybrid local/remote + prediction (hybrid.go):
//	LIGHTLLAMA_LOCAL_FIRST=0    CDN-only ranges (ignore local GGUF/.part)
//	LIGHTLLAMA_LOCAL_MODELS     extra dirs searched for local GGUFs
//	LIGHTLLAMA_PREFETCH_INFLIGHT_MB  queued+fetching prefetch cap (256)
//	LIGHTLLAMA_PREFETCH_BUDGET_MB    per-layer prefetch CDN cap (unlimited)
//	LIGHTLLAMA_PREFETCH_EXTRA   speculative experts beyond topK (2)
//	LIGHTLLAMA_DISK_RESERVE_MB  free space chunk cache must not eat (64)
//	LIGHTLLAMA_EXPERT_TRACE_PRIOR    seed predictor from a previous trace

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
)

func speedEnvEnabled(name string) bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(name))) {
	case "0", "off", "false", "no":
		return false
	}
	return true
}

// prefetchEnabled gates next-layer expert prefetch. Prefetch is
// admission-controlled (never evicts demanded slices, zero CDN when it
// cannot fit), but a wrong prediction still spends CDN bandwidth that
// demand fetches could have used, so it stays switchable.
func prefetchEnabled() bool { return speedEnvEnabled("LIGHTLLAMA_PREFETCH") }

// prefillBatchEnabled gates layer-major batched prefill in archModel
// and qwen4Model (fase6: matmat projections + expert grouping there).
func prefillBatchEnabled() bool { return speedEnvEnabled("LIGHTLLAMA_PREFILL_BATCH") }

// speedEnvMB reads a MiB budget env var; unset/invalid keeps the
// default, 0 disables that RAM cache.
func speedEnvMB(name string, defMB int64) int64 {
	if v := strings.TrimSpace(os.Getenv(name)); v != "" {
		if mb, err := strconv.ParseInt(v, 10, 64); err == nil && mb >= 0 {
			return mb << 20
		}
	}
	return defMB << 20
}

// --- Router trace (probable-expert prewarm) ---------------------------------
//
// Which experts are "probable" is unknowable without routing data:
// warming arbitrary expert ids spends CDN bytes for a ~topK/nExpert
// hit chance per slice. So probable-expert prewarm is trace-driven:
// with LIGHTLLAMA_EXPERT_TRACE=<file> set, every routed layer appends
// one JSON line {"layer":L,"experts":[...]}; `prewarm
// --expert-trace <file> --experts-per-layer K` later warms the K
// most-routed experts of each layer under the exact cache keys decode
// demands. Opt-in and per-file, so traces never mix models unless the
// user points two models at one file. Append failures are ignored:
// tracing must never break generation.

var expertTraceMu sync.Mutex

func recordExpertTrace(layer int, choices []ExpertChoice) {
	path := strings.TrimSpace(os.Getenv("LIGHTLLAMA_EXPERT_TRACE"))
	if path == "" || len(choices) == 0 {
		return
	}
	ids := make([]int, 0, len(choices))
	seen := map[int]bool{}
	for _, c := range choices {
		if !seen[c.Expert] {
			seen[c.Expert] = true
			ids = append(ids, c.Expert)
		}
	}
	line, err := json.Marshal(struct {
		Layer   int   `json:"layer"`
		Experts []int `json:"experts"`
	}{layer, ids})
	if err != nil {
		return
	}
	expertTraceMu.Lock()
	defer expertTraceMu.Unlock()
	if dir := filepath.Dir(path); dir != "." && dir != "" {
		_ = os.MkdirAll(dir, 0o755)
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return
	}
	_, _ = f.Write(append(line, '\n'))
	_ = f.Close()
}
