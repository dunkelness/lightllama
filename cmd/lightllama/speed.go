package main

// Speed knobs for the native path (fase5). All default ON; each is an
// explicit kill switch so a regression on a real model can be bisected
// without a rebuild:
//
//	LIGHTLLAMA_SIMD=0           scalar Go dot/axpy (no AVX/SSE2/NEON)
//	LIGHTLLAMA_BACKEND          auto|cpu|metal|cuda|vulkan request;
//	                            opt-in native GPU dispatch; Metal currently
//	                            covers F32/Q8_0/Q4_K/Q6_K resident matvec only.
//	                            Unsupported types/ops fall back to CPU SIMD.
//	LIGHTLLAMA_PREFETCH=0       no next-layer expert prefetch
//	LIGHTLLAMA_ASYNC_STORE=0    SSD chunk writes inline on demand path
//	LIGHTLLAMA_PREFILL_BATCH=0  token-by-token prefill (old path)
//	LIGHTLLAMA_CACHE_BUDGET_MB  SSD chunk budget cap (fetch_cache.go;
//	                            effective budget also folds in free
//	                            disk + reserve, cache_disk.go)
//	LIGHTLLAMA_EXPERT_RAM_CACHE_MB  RAM tier for demanded slices
//	LIGHTLLAMA_FETCH_PARALLEL   per-layer trunk/expert fetch workers
//	LIGHTLLAMA_RANGE_PARALLEL   subrange workers per large fetch (8)
//	LIGHTLLAMA_RANGE_CONCURRENT global concurrent CDN Range requests (16)
//	LIGHTLLAMA_WORKERS          compute workers cap (default GOMAXPROCS;
//	                            on M1 try 4 = P-cores only vs 8 = P+E)
//	LIGHTLLAMA_QWEN4_CACHE_MB   qwen4exp trunk RAM cache (0=off; default
//	                            RAM-adaptive, see ramCacheDefaultsMB)
//	LIGHTLLAMA_QWEN4_EXPERT_CACHE_MB  qwen4exp expert RAM cache (idem)
//	LIGHTLLAMA_PROMPT_CACHE=0   no qwen4 prefix state reuse across turns
//	LIGHTLLAMA_SPECULATIVE      off (default) | ngram (greedy-only exact
//	                            draft+verify, qwen4exp.go)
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
//	LIGHTLLAMA_DISK_RESERVE_MB  free space chunk cache must not eat
//	                            (default 1024, scaled to 5% of total
//	                            on small volumes; <=0 disables)
//	LIGHTLLAMA_EXPERT_TRACE_PRIOR    seed predictor from a previous trace

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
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

// --- Compute workers -------------------------------------------------------
//
// computeWorkers is the single compute-parallelism budget every
// matvec/matmat pool draws from: GOMAXPROCS by default (honours CPU
// quotas), LIGHTLLAMA_WORKERS overrides. On an M1 (4 P + 4 E cores)
// GOMAXPROCS=8 mixes both clusters; row scheduling is dynamic
// (qmatvec.go atomic row grabs) so E-cores take less work instead of
// straggling a static chunk, but LIGHTLLAMA_WORKERS=4 (P-cores only)
// is the A/B to run on real hardware — neither is asserted faster
// without that measurement.
func computeWorkers() int {
	if v := strings.TrimSpace(os.Getenv("LIGHTLLAMA_WORKERS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 1 {
			return n
		}
	}
	return runtime.GOMAXPROCS(0)
}

// --- Host RAM profile + adaptive RAM-cache defaults ------------------------
//
// Qwen4-35B-A3B decode touches ~1.81 GB/token (trunk 1.20 GiB +
// lm-head 0.285 GB + routed experts ~0.24 GB). The historical RAM
// defaults (trunk 128 MiB, expert 128 MiB, fetch RAM tier off) meant
// almost every token re-read ~1.5 GB from the SSD chunk cache via
// os.ReadFile — an allocation + copy per slice, every token — even
// on a 16 GB M1 with most of RAM free. Defaults now scale with
// physical RAM wherever it can be probed (darwin sysctl, linux
// /proc/meminfo capped by the cgroup limit — a container's
// MemTotal is the host's, and sizing caches from it OOMs): the
// trunk and head become resident, hot experts stay in RAM, and the
// fetch RAM tier budget exceeds one token's scan so LRU does not
// thrash cyclically. Budgets overlap on shared []byte slices (the
// same backing array is referenced by trunk/expert/fetch caches),
// so distinct live bytes are well under the sum of budgets.
// Every budget stays env-overridable; 0 disables. Unknown-RAM
// hosts (windows: no probe) keep the conservative defaults.
type ramCacheDefaults struct {
	TrunkMB  int64 // LIGHTLLAMA_QWEN4_CACHE_MB default
	ExpertMB int64 // LIGHTLLAMA_QWEN4_EXPERT_CACHE_MB default
	FetchMB  int64 // LIGHTLLAMA_EXPERT_RAM_CACHE_MB default (head+hot slices)
}

// Apple Silicon 16 GiB performance envelope. All budgets remain
// ceilings, not reservations; the shared pressure coordinator shrinks
// auto caches and the fetch controller checks available RAM before growth.
func apple16GiBPerformance(goos, goarch string, memBytes int64) bool {
	return goos == "darwin" && goarch == "arm64" && memBytes >= 15<<30 && memBytes < 24<<30
}

func nativeCacheEnvelopeBytes(goos, goarch string, memBytes int64) int64 {
	if apple16GiBPerformance(goos, goarch, memBytes) {
		return memBytes * 3 / 4 // ~12 GiB charged; at least ~4 GiB unbudgeted
	}
	return memBytes / 2
}

func ramCacheDefaultsMB(goos, goarch string, memBytes int64) ramCacheDefaults {
	// Only hosts hostProfile can actually probe get scaled tiers;
	// memBytes is already cgroup-capped on linux.
	switch goos {
	case "darwin", "linux":
	default:
		return ramCacheDefaults{TrunkMB: 128, ExpertMB: 128, FetchMB: 0}
	}
	if memBytes <= 0 {
		return ramCacheDefaults{TrunkMB: 128, ExpertMB: 128, FetchMB: 0}
	}
	switch {
	case apple16GiBPerformance(goos, goarch, memBytes):
		return ramCacheDefaults{TrunkMB: 1536, ExpertMB: 2048, FetchMB: 4096}
	case memBytes >= 24<<30: // 24 GB+: trunk+head+wide expert hot set
		return ramCacheDefaults{TrunkMB: 1536, ExpertMB: 1536, FetchMB: 3072}
	case memBytes >= 15<<30: // 16 GB (M1): trunk 1.20 GiB + head resident
		return ramCacheDefaults{TrunkMB: 1408, ExpertMB: 768, FetchMB: 2048}
	case memBytes >= 7<<30: // 8 GB: next-layer pipeline + head, modest experts
		return ramCacheDefaults{TrunkMB: 512, ExpertMB: 256, FetchMB: 512}
	default:
		return ramCacheDefaults{TrunkMB: 128, ExpertMB: 128, FetchMB: 0}
	}
}

var hostProfileOnce sync.Once
var hostMemBytes int64
var hostPerfCores int

// parseCgroupMemLimit parses a cgroup memory limit file body
// (v2 memory.max: bytes or "max"; v1 memory.limit_in_bytes: bytes,
// huge sentinel when unlimited). Returns 0 = no usable limit.
func parseCgroupMemLimit(body string) int64 {
	v := strings.TrimSpace(body)
	if v == "" || v == "max" {
		return 0
	}
	n, err := strconv.ParseInt(v, 10, 64)
	if err != nil || n <= 0 || n >= 1<<62 {
		return 0 // v1 unlimited sentinel is ~9.2 EiB
	}
	return n
}

// linuxMemBytes is MemTotal capped by the cgroup limit when one is
// set: inside a container MemTotal reports the host, and cache
// tiers sized from it would OOM against the real limit.
func linuxMemBytes() int64 {
	mem := totalRAMBytes() // /proc/meminfo (sampler_kv.go)
	if mem <= 0 {
		return 0
	}
	for _, path := range []string{
		"/sys/fs/cgroup/memory.max",
		"/sys/fs/cgroup/memory/memory.limit_in_bytes",
	} {
		if data, err := os.ReadFile(path); err == nil {
			if limit := parseCgroupMemLimit(string(data)); limit > 0 && limit < mem {
				return limit
			}
			break // v2 file exists: it is the authority
		}
	}
	return mem
}

// hostProfile probes physical RAM (and Apple P-core count) once.
// Pure Go has no portable total-RAM API; on darwin sysctl is the
// reliable source and one exec at first use is negligible, on
// linux /proc/meminfo + cgroup cap. Any failure leaves zeros =
// conservative defaults, never an error.
func hostProfile() (memBytes int64, perfCores int) {
	hostProfileOnce.Do(func() {
		if runtime.GOOS == "linux" {
			hostMemBytes = linuxMemBytes()
			return
		}
		if runtime.GOOS != "darwin" {
			return
		}
		out, err := exec.Command("/usr/sbin/sysctl", "-n", "hw.memsize", "hw.perflevel0.physicalcpu").Output()
		if err != nil {
			// hw.perflevel0.* is Apple-Silicon-only; retry memsize alone.
			out, err = exec.Command("/usr/sbin/sysctl", "-n", "hw.memsize").Output()
			if err != nil {
				return
			}
		}
		fields := strings.Fields(string(out))
		if len(fields) >= 1 {
			hostMemBytes, _ = strconv.ParseInt(fields[0], 10, 64)
		}
		if len(fields) >= 2 {
			hostPerfCores, _ = strconv.Atoi(fields[1])
		}
	})
	return hostMemBytes, hostPerfCores
}

func defaultRAMCaches() ramCacheDefaults {
	mem, _ := hostProfile()
	return ramCacheDefaultsMB(runtime.GOOS, runtime.GOARCH, mem)
}

// applyMemoryLimitDefaults pairs the larger resident caches with a
// Go soft memory limit so the GC does not double a multi-GB live
// heap into swap (default GOGC=100 targets 2x live). An explicit
// GOMEMLIMIT or LIGHTLLAMA_MEM_LIMIT_MB always wins (decode.go
// applyNativeMemoryLimit handles the latter first). Returns the
// limit applied, 0 = none. Idempotent.
var appleMemLimitOnce sync.Once
var appleMemLimitApplied int64

func applyMemoryLimitDefaults() int64 {
	appleMemLimitOnce.Do(func() {
		if runtime.GOOS != "darwin" && runtime.GOOS != "linux" {
			return
		}
		if os.Getenv("GOMEMLIMIT") != "" || os.Getenv("LIGHTLLAMA_MEM_LIMIT_MB") != "" {
			return
		}
		mem, _ := hostProfile()
		if mem < 15<<30 {
			return
		}
		// 3/8 of RAM (6 GiB on 16 GB): resident caches ~2-2.5 GiB
		// live plus activations/state, with headroom before GC
		// pressure; the rest stays for macOS/apps/page cache.
		appleMemLimitApplied = mem * 3 / 8
		if apple16GiBPerformance(runtime.GOOS, runtime.GOARCH, mem) {
			appleMemLimitApplied = mem * 5 / 8
			if explicitGPURequested() {
				// Device allocations are outside the Go heap. Budget
				// separately for up to ~2 GiB of Metal weight buffers.
				appleMemLimitApplied = mem / 2
			}
		}
		debug.SetMemoryLimit(appleMemLimitApplied)
	})
	return appleMemLimitApplied
}

// --- Phase timing: network vs SSD vs compute -------------------------------
//
// Cumulative wall-time counters so /stats and the decode log can
// separate where a token's time went instead of guessing from byte
// counts. Compute sums matvec/matmat wall time across concurrent
// calls (worker-seconds, can exceed elapsed); network/SSD sum the
// leader fetch / ReadFile durations (also concurrent). Chat /stats
// (chat_stats.go) diffs snapshots around a turn; the field names
// here are the contract.
type phaseStats struct {
	ComputeNs             int64 `json:"compute_ns"`
	ComputeCalls          int64 `json:"compute_calls"`
	ComputeElems          int64 `json:"compute_elems"`
	NetworkNs             int64 `json:"network_ns"`
	NetworkCalls          int64 `json:"network_calls"`
	NetworkBytes          int64 `json:"network_bytes"`
	SSDNs                 int64 `json:"ssd_ns"`
	SSDCalls              int64 `json:"ssd_calls"`
	SSDBytes              int64 `json:"ssd_bytes"`
	StoreNs               int64 `json:"store_ns"` // chunk-cache write (SSD)
	WaitNs                int64 `json:"wait_ns"`  // deduped waiters blocked on a leader
	PromptCacheHits       int64 `json:"prompt_cache_hits"`
	PromptCacheReusedToks int64 `json:"prompt_cache_reused_tokens"`
	SpecDrafted           int64 `json:"spec_drafted"`
	SpecAccepted          int64 `json:"spec_accepted"`
	SpecRounds            int64 `json:"spec_rounds"`
}

var phaseCounters phaseStats // fields accessed only via sync/atomic

func recordCompute(d time.Duration, elems int64) {
	atomic.AddInt64(&phaseCounters.ComputeNs, int64(d))
	atomic.AddInt64(&phaseCounters.ComputeCalls, 1)
	atomic.AddInt64(&phaseCounters.ComputeElems, elems)
}
func recordNetwork(d time.Duration, bytes int64) {
	atomic.AddInt64(&phaseCounters.NetworkNs, int64(d))
	atomic.AddInt64(&phaseCounters.NetworkCalls, 1)
	atomic.AddInt64(&phaseCounters.NetworkBytes, bytes)
}
func recordSSD(d time.Duration, bytes int64) {
	atomic.AddInt64(&phaseCounters.SSDNs, int64(d))
	atomic.AddInt64(&phaseCounters.SSDCalls, 1)
	atomic.AddInt64(&phaseCounters.SSDBytes, bytes)
}
func recordStore(d time.Duration) { atomic.AddInt64(&phaseCounters.StoreNs, int64(d)) }
func recordWait(d time.Duration)  { atomic.AddInt64(&phaseCounters.WaitNs, int64(d)) }
func recordPromptCache(reused int) {
	atomic.AddInt64(&phaseCounters.PromptCacheHits, 1)
	atomic.AddInt64(&phaseCounters.PromptCacheReusedToks, int64(reused))
}
func recordSpeculative(drafted, accepted int) {
	atomic.AddInt64(&phaseCounters.SpecDrafted, int64(drafted))
	atomic.AddInt64(&phaseCounters.SpecAccepted, int64(accepted))
	atomic.AddInt64(&phaseCounters.SpecRounds, 1)
}

// phaseStatsSnapshot reads every counter atomically (not a
// transactional snapshot; deltas around a turn are what matters).
func phaseStatsSnapshot() phaseStats {
	return phaseStats{
		ComputeNs:             atomic.LoadInt64(&phaseCounters.ComputeNs),
		ComputeCalls:          atomic.LoadInt64(&phaseCounters.ComputeCalls),
		ComputeElems:          atomic.LoadInt64(&phaseCounters.ComputeElems),
		NetworkNs:             atomic.LoadInt64(&phaseCounters.NetworkNs),
		NetworkCalls:          atomic.LoadInt64(&phaseCounters.NetworkCalls),
		NetworkBytes:          atomic.LoadInt64(&phaseCounters.NetworkBytes),
		SSDNs:                 atomic.LoadInt64(&phaseCounters.SSDNs),
		SSDCalls:              atomic.LoadInt64(&phaseCounters.SSDCalls),
		SSDBytes:              atomic.LoadInt64(&phaseCounters.SSDBytes),
		StoreNs:               atomic.LoadInt64(&phaseCounters.StoreNs),
		WaitNs:                atomic.LoadInt64(&phaseCounters.WaitNs),
		PromptCacheHits:       atomic.LoadInt64(&phaseCounters.PromptCacheHits),
		PromptCacheReusedToks: atomic.LoadInt64(&phaseCounters.PromptCacheReusedToks),
		SpecDrafted:           atomic.LoadInt64(&phaseCounters.SpecDrafted),
		SpecAccepted:          atomic.LoadInt64(&phaseCounters.SpecAccepted),
		SpecRounds:            atomic.LoadInt64(&phaseCounters.SpecRounds),
	}
}

// diffPhase is the per-turn delta chat /stats renders (chat_stats.go
// owns the rendering; this is the counter contract).
func diffPhase(before, after phaseStats) phaseStats {
	return phaseStats{
		ComputeNs:             after.ComputeNs - before.ComputeNs,
		ComputeCalls:          after.ComputeCalls - before.ComputeCalls,
		ComputeElems:          after.ComputeElems - before.ComputeElems,
		NetworkNs:             after.NetworkNs - before.NetworkNs,
		NetworkCalls:          after.NetworkCalls - before.NetworkCalls,
		NetworkBytes:          after.NetworkBytes - before.NetworkBytes,
		SSDNs:                 after.SSDNs - before.SSDNs,
		SSDCalls:              after.SSDCalls - before.SSDCalls,
		SSDBytes:              after.SSDBytes - before.SSDBytes,
		StoreNs:               after.StoreNs - before.StoreNs,
		WaitNs:                after.WaitNs - before.WaitNs,
		PromptCacheHits:       after.PromptCacheHits - before.PromptCacheHits,
		PromptCacheReusedToks: after.PromptCacheReusedToks - before.PromptCacheReusedToks,
		SpecDrafted:           after.SpecDrafted - before.SpecDrafted,
		SpecAccepted:          after.SpecAccepted - before.SpecAccepted,
		SpecRounds:            after.SpecRounds - before.SpecRounds,
	}
}

func (s phaseStats) String() string {
	sec := func(ns int64) float64 { return float64(ns) / 1e9 }
	return fmt.Sprintf("phase compute_s=%.3f compute_calls=%d compute_gelem=%.2f network_s=%.3f network_calls=%d network_mb=%.1f ssd_s=%.3f ssd_calls=%d ssd_mb=%.1f store_s=%.3f wait_s=%.3f prompt_cache_hits=%d prompt_cache_reused_tokens=%d spec_drafted=%d spec_accepted=%d spec_rounds=%d",
		sec(s.ComputeNs), s.ComputeCalls, float64(s.ComputeElems)/1e9,
		sec(s.NetworkNs), s.NetworkCalls, float64(s.NetworkBytes)/(1<<20),
		sec(s.SSDNs), s.SSDCalls, float64(s.SSDBytes)/(1<<20),
		sec(s.StoreNs), sec(s.WaitNs),
		s.PromptCacheHits, s.PromptCacheReusedToks,
		s.SpecDrafted, s.SpecAccepted, s.SpecRounds)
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
