package main

// `lightllama top`: an htop-like live view of a running LightLlama
// process, from another terminal.
//
// How it works (no daemon, no socket, no extra dependency):
//   - Long-running commands (run, serve, native-run, hello,
//     prewarm, pull, metrics, benchmark, agent, fetch-decode,
//     load-test) publish a small JSON telemetry snapshot once per
//     second to home()/telemetry/<pid>.json (dir 0700, file 0600,
//     written temp+rename so a reader never sees torn JSON).
//     LIGHTLLAMA_TOP=0 disables publishing;
//     LIGHTLLAMA_TOP_INTERVAL_MS tunes the period (250..10000).
//   - `lightllama top` reads every snapshot in that directory,
//     validates it (schema, pid matches the file name, regular
//     file, size cap, control characters stripped before display)
//     and renders it, refreshing in place with plain ANSI escapes.
//     `top --once` prints one frame; `top --once --json` prints
//     one JSON object for scripts; `top --json` streams NDJSON,
//     one object per refresh.
//
// Safety: the snapshot never contains prompt text, generated text,
// token ids or URLs (a pulled URL may carry a signed query string).
// It does carry the current activity (activity.go): the agent tool
// in flight with its file path / exact shell command (control-
// escaped, safely truncated), cwd, child PID/exit, and the weight
// chunk/experts being fetched — the operator's own work, shown to
// the operator, in a 0600 file. Everything else is counters and
// measured resource numbers. Unknown values are
// null in JSON and "n/d" in the TUI, never invented: e.g. RSS and
// system CPU/swap are measured from /proc on Linux, process CPU
// time from getrusage on Unix; on macOS/Windows the fields that
// cannot be measured without extra dependencies stay n/d (Go
// heap is always shown, labelled as heap).
//
// The schema is additive-only within schema 1: new fields are
// omitempty, so an older publisher's snapshot still renders (the
// missing fields show as n/d) and an older reader ignores fields
// it does not know. Per-core CPU, load average and detailed
// meminfo come from /proc on Linux; elsewhere those fields stay
// absent rather than being estimated from the aggregate.
//
// Concurrency honesty: serve can generate concurrently, but the
// snapshot carries one "current activity" (the most recent
// generation to start/update wins the model/phase/layer fields)
// plus active_requests, so the count is exact even when the
// detail line describes one of several in-flight requests.

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/dunkelness/lightllama/internal/gpu"
)

const (
	telemetrySchema       = 1
	telemetryMaxFileBytes = 256 << 10
	// A snapshot older than this is certainly from a dead process
	// (a live one republishes every interval); the reader removes
	// it so the directory does not accumulate corpses. A suspended
	// process that resumes simply recreates its file.
	telemetryCorpseAge = time.Hour
	topUsage           = "lightllama top [--once] [--json] [--interval 1s] [--pid N] [--width N] [--no-color]"
	topHelp            = `Usage: ` + topUsage + `

Live htop-style view of running LightLlama processes (run / serve /
native-run / prewarm / ...), meant for a second terminal:

  terminal 1:  lightllama run qwen4:35b-a3b "Hola"
  terminal 2:  lightllama top

  --once           print one frame and exit (no ANSI escapes)
  --json           JSON instead of the TUI; with --once one object,
                   without it NDJSON, one object per refresh
  --interval DUR   refresh period (default 1s, min 100ms, max 60s;
                   accepts 500ms, 2s, or a plain number of seconds)
  --pid N          only show process N
  --width N        render width in columns (40..300; default: the
                   terminal width, else $COLUMNS, else 100 in the
                   TUI and unbounded for --once text)
  --no-color       disable ANSI colour (also honoured: $NO_COLOR,
                   TERM=dumb; --once/--json are never coloured)

Keys in the TUI (single keypress on Linux/macOS/Windows; on other
systems, or if raw mode fails, the key then Enter):
  q / Ctrl-C  quit        r  refresh now     p / space  pause/resume
  ? / h       help        +  longer interval -  shorter interval
  n / Tab     next process detail            N  previous process
Publishers write ~/.lightllama/telemetry/<pid>.json once a second
(LIGHTLLAMA_HOME honoured; LIGHTLLAMA_TOP=0 disables publishing,
LIGHTLLAMA_TOP_INTERVAL_MS=250..10000 tunes the period). Snapshots
never contain prompt/generated text, token ids or URLs; they do
show the current activity (agent tool + file path / exact shell
command safely truncated, cwd, elapsed, child PID/exit, and the
chunk/expert/CDN being fetched). Fields that cannot be measured
on this OS are n/d.`
)

// ---- snapshot schema ---------------------------------------------------

type telemetryModel struct {
	Name         string `json:"name,omitempty"`
	Kind         string `json:"kind,omitempty"`
	Architecture string `json:"architecture,omitempty"`
	Engine       string `json:"engine,omitempty"`
	SizeBytesEst int64  `json:"size_bytes_est,omitempty"` // catalogue SizeGB, estimate
	Layers       int    `json:"layers,omitempty"`
}

type telemetryActivity struct {
	Phase             string   `json:"phase"` // starting|loading|idle|prefill|decode|generating|prewarm|pull|...
	Layer             int      `json:"layer"` // 0-based current layer, -1 = n/d
	Layers            int      `json:"layers,omitempty"`
	PromptTokens      int      `json:"prompt_tokens,omitempty"`
	PromptPos         int      `json:"prompt_pos,omitempty"`   // prompt positions fully prefilled
	PromptChunk       int      `json:"prompt_chunk,omitempty"` // positions in the running prefill chunk
	GeneratedTokens   int      `json:"generated_tokens"`
	MaxNew            int      `json:"max_new,omitempty"`
	ContextTokens     int      `json:"context_tokens,omitempty"`
	PromptCacheHits int64 `json:"prompt_cache_hits,omitempty"`
	PromptCacheReused int64 `json:"prompt_cache_reused_tokens,omitempty"`
	ActiveRequests    int      `json:"active_requests"`
	PhaseElapsedS     float64  `json:"phase_elapsed_s"`
	GenerationElapsed float64  `json:"generation_elapsed_s,omitempty"`
	TokPerS           *float64 `json:"tok_per_s"`               // mean decode rate, null = n/d
	RecentTokPerS     *float64 `json:"recent_tok_per_s,omitempty"` // recent completed tokens, with waiting time
	TTFTS             *float64 `json:"ttft_s,omitempty"`          // generation start to first token
	ETAS              *float64 `json:"eta_s"`                   // estimated seconds left, null = n/d
	ProgressDone      int64    `json:"progress_done,omitempty"` // prewarm/pull work units
	ProgressTotal     int64    `json:"progress_total,omitempty"`
	ProgressUnit      string   `json:"progress_unit,omitempty"` // e.g. "bytes"
	// Current activity (activity.go, shared with the run/agent
	// status line): agent tool in flight or last finished, chunk
	// being fetched/read or last completed, last routed experts.
	Current     *telemetryCurrentActivity `json:"current,omitempty"`
	Chunk       *telemetryChunkActivity   `json:"chunk,omitempty"`
	ExpertLayer *int                      `json:"expert_layer,omitempty"` // 0-based
	Experts     []int                     `json:"experts,omitempty"`
}

type telemetryCDN struct {
	Bytes              int64   `json:"bytes"`         // chunk-cache CDN bytes (demand+prefetch)
	Requests           int64   `json:"requests"`      // wire HTTP requests issued
	RequestBytes       int64   `json:"request_bytes"` // wire bytes requested
	RateBps            float64 `json:"rate_bps"`      // measured over the last publish interval
	EWMAbps            int64   `json:"ewma_bps"`      // per-request throughput EWMA (loader.go)
	InFlight           int     `json:"inflight"`      // CDN subranges admitted (demand+prefetch)
	InFlightDemand     int     `json:"inflight_demand,omitempty"`
	InFlightPrefetch   int     `json:"inflight_prefetch,omitempty"`
	WaitingDemand      int     `json:"waiting_demand"`
	GateCapacity       int     `json:"gate_capacity"`
	Errors             int64   `json:"errors"`
	GateWaitDemandMs   int64   `json:"gate_wait_demand_ms"`
	GateWaitPrefetchMs int64   `json:"gate_wait_prefetch_ms,omitempty"`
}

type telemetryCache struct {
	Known        bool    `json:"known"` // false until the fetch cache exists in-process
	Hits         int64   `json:"hits"`
	MemHits      int64   `json:"mem_hits"`
	SSDHits      int64   `json:"ssd_hits"`
	LocalHits    int64   `json:"local_hits"`
	Misses       int64   `json:"misses"`
	Deduped      int64   `json:"deduped"`
	HitRate      float64 `json:"hit_rate"` // 0 when no demand yet; check hits+misses
	Entries      int     `json:"entries"`
	StoredBytes  int64   `json:"stored_bytes"`
	BudgetBytes  int64   `json:"budget_bytes"` // <0 = unlimited apart from disk reserve
	MemStored    int64   `json:"mem_stored_bytes"`
	MemBudget    int64   `json:"mem_budget_bytes"`
	ServedBytes  int64   `json:"served_bytes"`
	HitBytes     int64   `json:"hit_bytes,omitempty"`
	Evictions    int64   `json:"evictions"`
	EvictedBytes int64   `json:"evicted_bytes,omitempty"`
	Bypassed     int64   `json:"bypassed,omitempty"`
	MemEntries   int     `json:"mem_entries,omitempty"`
}

type telemetryPrefetch struct {
	Fetches        int64 `json:"fetches"`
	Bytes          int64 `json:"bytes"`
	Used           int64 `json:"used"`
	UsedBytes      int64 `json:"used_bytes"`
	Wasted         int64 `json:"wasted"`
	WastedBytes    int64 `json:"wasted_bytes"`
	InFlightBytes  int64 `json:"inflight_bytes"`                  // queued+fetching, reserved
	InFlightBudget int64 `json:"inflight_budget_bytes,omitempty"` // reservation cap, 0 = n/d
	Queued         int   `json:"queued"`                          // slices waiting for a prefetch slot
	InFlightCalls  int   `json:"inflight_calls"`                  // demand+prefetch leaders in flight
	AlreadyCached  int64 `json:"already_cached,omitempty"`        // prefetches that cost no I/O
	Skipped        int64 `json:"skipped,omitempty"`               // admission refused, zero CDN
}

type telemetryPredictor struct {
	Hits              int64   `json:"predict_hits"`
	Total             int64   `json:"predict_total"`
	Actual            int64   `json:"predict_actual"`
	Precision         float64 `json:"precision"` // hits/total, 0 when total=0
	Recall            float64 `json:"recall"`    // hits/actual, 0 when actual=0
	RetentionPromoted int64   `json:"retention_promoted,omitempty"`
	RetentionDemoted  int64   `json:"retention_demoted,omitempty"`
	RetentionEvicted  int64   `json:"retention_evicted,omitempty"`
}

type telemetryIndex struct {
	Known       bool   `json:"known"`
	Status      string `json:"status,omitempty"` // loaded|built|rebuilt|disabled|unavailable
	Entries     int    `json:"entries,omitempty"`
	FileBytes   int64  `json:"file_bytes,omitempty"`    // index JSON on SSD
	RAMBytesEst int64  `json:"ram_bytes_est,omitempty"` // entries estimate + deep index
	DeepBytes   int64  `json:"deep_bytes,omitempty"`    // deep-index dense arrays (exact)
}

type telemetryProcess struct {
	FootprintBytes int64 `json:"footprint_bytes,omitempty"` // macOS physical footprint incl. unified allocations
	RSSBytes     int64    `json:"rss_bytes,omitempty"`      // Linux /proc; 0 = n/d
	PeakRSSBytes int64    `json:"peak_rss_bytes,omitempty"` // VmHWM or ru_maxrss
	HeapAlloc    uint64   `json:"heap_alloc_bytes"`
	HeapSys      uint64   `json:"heap_sys_bytes"`
	Goroutines   int      `json:"goroutines"`
	Threads      int      `json:"threads,omitempty"`     // Linux /proc/self/status; 0 = n/d
	CPUSeconds   float64  `json:"cpu_seconds,omitempty"` // user+sys, Unix getrusage
	CPUPercent   *float64 `json:"cpu_percent"`           // % of one core; can exceed 100
	SwapBytes    int64    `json:"swap_bytes,omitempty"`  // Linux VmSwap; 0 = none or n/d
}

type telemetrySystem struct {
	CPUs       int      `json:"cpus"`
	CPUPercent *float64 `json:"cpu_percent"` // whole machine, Linux /proc/stat
	// CPUCoresPercent is per-logical-CPU busy %, Linux /proc/stat
	// cpuN lines; absent (not zeros) where it cannot be measured
	// or on the publisher's first sample.
	CPUCoresPercent []float64 `json:"cpu_cores_percent,omitempty"`
	Load1           *float64  `json:"load1,omitempty"` // Linux /proc/loadavg
	Load5           *float64  `json:"load5,omitempty"`
	Load15          *float64  `json:"load15,omitempty"`
	UptimeS         float64   `json:"uptime_s,omitempty"` // Linux /proc/uptime
	MemTotal        int64     `json:"mem_total_bytes,omitempty"`
	MemAvailable    int64     `json:"mem_available_bytes,omitempty"` // Linux only
	MemFree         int64     `json:"mem_free_bytes,omitempty"`      // Linux only
	MemCached       int64     `json:"mem_cached_bytes,omitempty"`    // Linux only (Cached)
	MemBuffers      int64     `json:"mem_buffers_bytes,omitempty"`   // Linux only
	SwapTotal       int64     `json:"swap_total_bytes,omitempty"`    // Linux only
	SwapUsed        int64     `json:"swap_used_bytes,omitempty"`     // Linux only
}

type telemetryGPU struct {
	Requested string `json:"requested,omitempty"`
	Backend string `json:"backend,omitempty"`
	State string `json:"state,omitempty"`
	Commands int64 `json:"commands,omitempty"`
	CommandsPerS *float64 `json:"commands_per_s,omitempty"`
	Fallbacks int64 `json:"fallback_attempts,omitempty"`
	Projections int64 `json:"projections,omitempty"`
	MoEGroups int64 `json:"moe_groups,omitempty"`
	MoEExperts int64 `json:"moe_experts,omitempty"`
	MoEState string `json:"moe_state,omitempty"`
	MoEAttempts int64 `json:"moe_attempts,omitempty"`
	MoESingletons int64 `json:"moe_singletons,omitempty"`
	MoERejectShape,MoERejectType,MoERejectSize,MoERejectCache,MoERejectLaunch int64
	FallbackSmall,FallbackUnsupported,FallbackBudget,FallbackAdmission,FallbackError int64
	ResidentExpertHits,ResidentHeadHits int64
	Uploads int64 `json:"uploads,omitempty"`
	CacheHits int64 `json:"cache_hits,omitempty"`
	Evictions int64 `json:"evictions,omitempty"`
	ResidentKnown bool `json:"resident_known,omitempty"`
	ResidentBytes int64 `json:"resident_charge_bytes,omitempty"`
	BudgetBytes int64 `json:"budget_charge_bytes,omitempty"`
	FrequentBytes int64 `json:"frequent_charge_bytes,omitempty"`
	CommandNS uint64 `json:"command_gpu_ns,omitempty"`
	CommandDuty *float64 `json:"command_duty_percent,omitempty"` // approximate, this process only
}

type telemetryDisk struct {
	Known            bool  `json:"known"`
	FreeBytes        int64 `json:"free_bytes,omitempty"`
	TotalBytes       int64 `json:"total_bytes,omitempty"`
	ReserveBytes     int64 `json:"reserve_bytes,omitempty"`
	CacheStored      int64 `json:"cache_stored_bytes"`
	NeededUpperBound int64 `json:"needed_upper_bound_bytes,omitempty"` // model size - cached, crude upper bound
}

type telemetrySnapshot struct {
	Schema            int                `json:"schema"`
	PID               int                `json:"pid"`
	Command           string             `json:"command"`
	StartedAt         time.Time          `json:"started_at"`
	UpdatedAt         time.Time          `json:"updated_at"`
	PublishIntervalMs int64              `json:"publish_interval_ms"`
	Stale             bool               `json:"stale"` // computed by the reader
	Model             telemetryModel     `json:"model"`
	Activity          telemetryActivity  `json:"activity"`
	CDN               telemetryCDN       `json:"cdn"`
	Cache             telemetryCache     `json:"cache"`
	Prefetch          telemetryPrefetch  `json:"prefetch"`
	Predictor         telemetryPredictor `json:"predictor"`
	Index             telemetryIndex     `json:"index"`
	Process           telemetryProcess   `json:"process"`
	System            telemetrySystem    `json:"system"`
	GPU               telemetryGPU       `json:"gpu,omitempty"`
	Disk              telemetryDisk      `json:"disk"`
}

// ---- in-process activity state (written by generation hooks) -----------

type telemetryState struct {
	mu            sync.Mutex
	command       string
	model         telemetryModel
	phase         string
	phaseStart    time.Time
	layer         int
	layers        int
	promptTokens  int
	promptPos     int
	promptChunk   int // positions in the prefill chunk being processed
	generated     int
	maxNew        int
	context       int
	active        int
	progressDone  int64
	progressTotal int64
	progressUnit  string
	etaOverride   float64 // >0: caller-measured ETA (prewarm)
	genStart      time.Time
	firstToken    time.Time
	lastToken     time.Time
	tokenTimes    [8]time.Time
	lastTokPerS   float64
	index         telemetryIndex
}

var telState = &telemetryState{phase: "starting", phaseStart: time.Now(), layer: -1}

func telemetrySetPhaseLocked(s *telemetryState, phase string) {
	if s.phase != phase {
		s.phase = phase
		s.phaseStart = time.Now()
	}
}

func telemetrySetPhase(phase string) {
	telState.mu.Lock()
	telemetrySetPhaseLocked(telState, phase)
	telState.mu.Unlock()
}

// telemetrySetModel records the model this process is working on.
// Only catalogue facts are kept — never the URL (may be signed).
func telemetrySetModel(m Model, engine string) {
	telState.mu.Lock()
	defer telState.mu.Unlock()
	if m.Name != "" {
		name := m.Name
		// Defence in depth: a name that is really a URL must not
		// carry a signed query string into the snapshot.
		if i := strings.Index(name, "://"); i >= 0 {
			name = name[i+3:]
			if j := strings.LastIndex(name, "/"); j >= 0 {
				name = name[j+1:]
			}
		}
		if i := strings.Index(name, "?"); i >= 0 {
			name = name[:i]
		}
		telState.model.Name = name
	}
	if m.Kind != "" {
		telState.model.Kind = m.Kind
	}
	if m.Architecture != "" {
		telState.model.Architecture = m.Architecture
	}
	if engine != "" {
		telState.model.Engine = engine
	}
	if m.SizeGB > 0 {
		telState.model.SizeBytesEst = int64(m.SizeGB * 1e9)
	}
}

func telemetrySetEngine(engine string) {
	telState.mu.Lock()
	telState.model.Engine = engine
	telState.mu.Unlock()
}

func telemetrySetLayers(layers int) {
	if layers <= 0 {
		return
	}
	telState.mu.Lock()
	telState.layers = layers
	telState.model.Layers = layers
	telState.mu.Unlock()
}

// telemetrySetLayer is called from every architecture's per-layer
// loop (dense and MoE). It is one mutex lock per layer — negligible
// next to a layer forward — and keeps `top` honest about where a
// minutes-long cold token actually is.
func telemetrySetLayer(layer, layers int) {
	telState.mu.Lock()
	telState.layer = layer
	if layers > 0 {
		telState.layers = layers
		telState.model.Layers = layers
	}
	telState.mu.Unlock()
}

// telemetrySetPrefill records prefill progress: pos positions are
// fully done, chunk positions are in the layer-major chunk now
// running (1 for token-by-token prefill).
func telemetrySetPrefill(pos, chunk int) {
	telState.mu.Lock()
	telState.promptPos = pos
	telState.promptChunk = chunk
	telemetrySetPhaseLocked(telState, "prefill")
	telState.mu.Unlock()
}

func telemetrySetIndex(idx telemetryIndex) {
	telState.mu.Lock()
	telState.index = idx
	telState.mu.Unlock()
}

// telemetryBeginGeneration marks a generation starting (native or
// external backend) and returns the finish func. Safe under
// concurrent serve requests: active_requests stays exact, the
// detail fields describe the most recent generation.
func telemetryBeginGeneration(m Model, engine string, promptTokens, maxNew, contextTokens int) func() {
	telemetrySetModel(m, engine)
	telState.mu.Lock()
	telState.active++
	telState.promptTokens = promptTokens
	telState.promptPos = 0
	telState.promptChunk = 0
	telState.generated = 0
	telState.maxNew = maxNew
	telState.context = contextTokens
	telState.layer = -1
	telState.genStart = time.Now()
	telState.firstToken = time.Time{}
	telState.lastToken = time.Time{}
	telState.tokenTimes = [8]time.Time{}
	telState.lastTokPerS = 0
	telemetrySetPhaseLocked(telState, "prefill")
	telState.mu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			telState.mu.Lock()
			defer telState.mu.Unlock()
			if rate, ok := telState.tokPerSLocked(time.Now()); ok {
				telState.lastTokPerS = rate
			}
			if telState.active > 0 {
				telState.active--
			}
			if telState.active == 0 {
				telState.layer = -1
				telemetrySetPhaseLocked(telState, "idle")
			}
		})
	}
}

// telemetryToken counts one generated token (never its id/text).
func telemetryToken() {
	telState.mu.Lock()
	now := time.Now()
	telState.generated++
	telState.lastToken = now
	telState.tokenTimes[(telState.generated-1)%len(telState.tokenTimes)] = now
	if telState.firstToken.IsZero() {
		telState.firstToken = now
	}
	telemetrySetPhaseLocked(telState, "decode")
	telState.mu.Unlock()
}

// telemetrySetProgress records non-generation work progress
// (prewarm bytes, pull mapping). etaSeconds <= 0 = unknown.
func telemetrySetProgress(done, total int64, unit string, etaSeconds float64) {
	telState.mu.Lock()
	telState.progressDone, telState.progressTotal = done, total
	telState.progressUnit = unit
	telState.etaOverride = etaSeconds
	telState.mu.Unlock()
}

// telemetryClearModel drops the resident model (serve unload) when
// nothing is generating.
func telemetryClearModel() {
	telState.mu.Lock()
	defer telState.mu.Unlock()
	if telState.active == 0 {
		telState.model = telemetryModel{}
		telState.layers = 0
		telState.layer = -1
		telState.index = telemetryIndex{}
		telemetrySetPhaseLocked(telState, "idle")
	}
}

func (s *telemetryState) tokPerSLocked(now time.Time) (float64, bool) {
	// Freeze the mean at the most recently completed token, not wall
	// time spent waiting for the next turn or the next token.
	end := s.lastToken
	if end.IsZero() {
		end = now
	}
	if s.generated >= 2 && !s.firstToken.IsZero() && end.After(s.firstToken) {
		return float64(s.generated-1) / end.Sub(s.firstToken).Seconds(), true
	}
	return 0, false
}

// A short rolling window includes an in-flight token's waiting time, so
// stalled CDN/SSD reads are visible immediately instead of hiding in the mean.
func (s *telemetryState) recentTokPerSLocked(now time.Time) (float64, bool) {
	n := min(s.generated, len(s.tokenTimes))
	if n < 2 {
		return 0, false
	}
	start := s.tokenTimes[(s.generated-n)%len(s.tokenTimes)]
	end := s.lastToken
	if s.active > 0 && now.After(end) {
		end = now
	}
	if !start.IsZero() && end.After(start) {
		return float64(n-1) / end.Sub(start).Seconds(), true
	}
	return s.tokPerSLocked(now)
}

func (s *telemetryState) ttftLocked() (float64, bool) {
	if !s.genStart.IsZero() && !s.firstToken.IsZero() && !s.firstToken.Before(s.genStart) {
		return s.firstToken.Sub(s.genStart).Seconds(), true
	}
	return 0, false
}

// etaLocked estimates seconds left in the current phase. Decode:
// remaining tokens at the measured decode rate (EOS can end it
// sooner — it is an upper-bound estimate, labelled ETA). Prefill:
// elapsed scaled by the fraction of prompt positions not yet done,
// where the running chunk counts layer-by-layer. Anything else:
// unknown.
func (s *telemetryState) etaLocked(now time.Time) (float64, bool) {
	if s.etaOverride > 0 && s.phase != "decode" && s.phase != "prefill" {
		return s.etaOverride, true
	}
	switch s.phase {
	case "decode":
		rate, ok := s.recentTokPerSLocked(now)
		if !ok || s.maxNew <= 0 || s.generated >= s.maxNew {
			return 0, false
		}
		return float64(s.maxNew-s.generated) / rate, true
	case "prefill":
		if s.promptTokens <= 0 || s.genStart.IsZero() {
			return 0, false
		}
		done := float64(s.promptPos)
		if s.promptChunk > 0 && s.layers > 0 && s.layer >= 0 {
			done += float64(s.promptChunk) * float64(s.layer) / float64(s.layers)
		}
		frac := done / float64(s.promptTokens)
		elapsed := now.Sub(s.genStart).Seconds()
		if frac < 0.02 || frac >= 1 || elapsed <= 0 {
			return 0, false
		}
		return elapsed * (1 - frac) / frac, true
	}
	return 0, false
}

// ---- publisher ----------------------------------------------------------

func telemetryDir() string { return filepath.Join(home(), "telemetry") }

func telemetryEnabled() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("LIGHTLLAMA_TOP"))) {
	case "0", "off", "false", "no":
		return false
	}
	return true
}

func telemetryInterval() time.Duration {
	if v := strings.TrimSpace(os.Getenv("LIGHTLLAMA_TOP_INTERVAL_MS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			if n < 250 {
				n = 250
			}
			if n > 10000 {
				n = 10000
			}
			return time.Duration(n) * time.Millisecond
		}
	}
	return time.Second
}

// telemetryCommands are the long-running commands that publish.
// Short commands (list, show, ps, top itself, ...) never do.
var telemetryCommands = map[string]bool{
	"run": true, "serve": true, "native-run": true, "hello": true,
	"prewarm": true, "warm-cache": true, "pull": true,
	"metrics": true, "validate": true, "benchmark": true,
	"agent": true, "fetch-decode": true, "load-test": true,
	"inspect": true, "bench": true, "hello-compare": true,
}

type telemetryPublisher struct {
	dir      string
	path     string
	interval time.Duration
	started  time.Time
	stop     chan struct{}
	done     chan struct{}
	// previous sample, for rates
	prevAt       time.Time
	prevCDNBytes int64
	prevCPU      float64
	prevSysTotal uint64
	prevSysIdle  uint64
	prevCores    []procCPU
	prevGPUNS    uint64
	prevGPUCommands int64
	havePrev     bool
}

// startTelemetryPublisher begins publishing for command and returns
// the stop func (removes our snapshot file). Publishing failures
// are silent by design: telemetry must never break generation; a
// stale/missing file is exactly what `top` reports.
func startTelemetryPublisher(command string) func() {
	if !telemetryEnabled() || !telemetryCommands[command] {
		return func() {}
	}
	telState.mu.Lock()
	telState.command = command
	if telState.phase == "starting" {
		telemetrySetPhaseLocked(telState, map[string]string{
			"serve": "idle", "prewarm": "prewarm", "warm-cache": "prewarm",
			"pull": "pull", "run": "loading", "native-run": "loading",
			"hello": "loading",
		}[command])
		if telState.phase == "starting" {
			telemetrySetPhaseLocked(telState, "working")
		}
	}
	telState.mu.Unlock()

	dir := telemetryDir()
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return func() {}
	}
	_ = os.Chmod(dir, 0o700) // tighten a pre-existing loose dir, best effort
	p := &telemetryPublisher{
		dir: dir, interval: telemetryInterval(), started: time.Now(),
		path: filepath.Join(dir, strconv.Itoa(os.Getpid())+".json"),
		stop: make(chan struct{}), done: make(chan struct{}),
	}
	p.publish() // visible immediately, not after the first interval
	go func() {
		defer close(p.done)
		t := time.NewTicker(p.interval)
		defer t.Stop()
		for {
			select {
			case <-p.stop:
				return
			case <-t.C:
				p.publish()
			}
		}
	}()
	var once sync.Once
	return func() {
		once.Do(func() {
			close(p.stop)
			<-p.done
			_ = os.Remove(p.path)
		})
	}
}

func (p *telemetryPublisher) publish() {
	snap := p.snapshot(time.Now())
	data, err := json.Marshal(snap)
	if err != nil {
		return
	}
	tmp, err := os.CreateTemp(p.dir, ".telemetry-*.tmp")
	if err != nil {
		return
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if err := tmp.Chmod(0o600); err != nil {
		tmp.Close()
		return
	}
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return
	}
	if err := tmp.Close(); err != nil {
		return
	}
	_ = os.Rename(tmpName, p.path) // atomic: readers never see torn JSON
}

var telemetryRAMOnce sync.Once
var telemetryRAMBytes int64

func (p *telemetryPublisher) snapshot(now time.Time) telemetrySnapshot {
	// Copy fields under the lock (never the mutex itself).
	telState.mu.Lock()
	st := telemetryState{
		command: telState.command, model: telState.model,
		phase: telState.phase, phaseStart: telState.phaseStart,
		layer: telState.layer, layers: telState.layers,
		promptTokens: telState.promptTokens, promptPos: telState.promptPos,
		promptChunk: telState.promptChunk, generated: telState.generated,
		maxNew: telState.maxNew, context: telState.context,
		active: telState.active, genStart: telState.genStart,
		progressDone: telState.progressDone, progressTotal: telState.progressTotal,
		progressUnit: telState.progressUnit, etaOverride: telState.etaOverride,
		firstToken: telState.firstToken, lastToken: telState.lastToken,
		tokenTimes: telState.tokenTimes, lastTokPerS: telState.lastTokPerS,
		index: telState.index,
	}
	telState.mu.Unlock()

	snap := telemetrySnapshot{
		Schema: telemetrySchema, PID: os.Getpid(), Command: st.command,
		StartedAt: p.started, UpdatedAt: now,
		PublishIntervalMs: p.interval.Milliseconds(),
		Model:             st.model,
		Index:             st.index,
	}
	act := telemetryActivity{
		Phase: st.phase, Layer: st.layer, Layers: st.layers,
		PromptTokens: st.promptTokens, PromptPos: st.promptPos,
		PromptChunk:     st.promptChunk,
		GeneratedTokens: st.generated, MaxNew: st.maxNew,
		ContextTokens: st.context, ActiveRequests: st.active,
		PhaseElapsedS: now.Sub(st.phaseStart).Seconds(),
		ProgressDone:  st.progressDone, ProgressTotal: st.progressTotal,
		ProgressUnit: st.progressUnit,
	}
	if !st.genStart.IsZero() && st.active > 0 {
		act.GenerationElapsed = now.Sub(st.genStart).Seconds()
	}
	if rate, ok := st.tokPerSLocked(now); ok {
		act.TokPerS = &rate
	} else if st.active == 0 && st.lastTokPerS > 0 {
		rate := st.lastTokPerS // last finished generation, phase=idle says so
		act.TokPerS = &rate
	}
	if rate, ok := st.recentTokPerSLocked(now); ok {
		act.RecentTokPerS = &rate
	}
	if ttft, ok := st.ttftLocked(); ok {
		act.TTFTS = &ttft
	}
	if eta, ok := st.etaLocked(now); ok {
		act.ETAS = &eta
	}
	ph := phaseStatsSnapshot()
	act.PromptCacheHits, act.PromptCacheReused = ph.PromptCacheHits, ph.PromptCacheReusedToks
	act.Current, act.Chunk, act.ExpertLayer, act.Experts = sharedActivitySnapshot(now)
	snap.Activity = act

	// Fetch cache + CDN counters. Only an already-built cache is
	// read: telemetry must not force a directory scan (or budget
	// eviction) as a side effect.
	if c := existingDefaultFetchCache(filepath.Join(home(), "cache", "chunks")); c != nil {
		c.mu.Lock()
		m := c.metrics
		snap.Cache = telemetryCache{
			Known: true, Hits: m.Hits, MemHits: m.MemHits, SSDHits: m.SSDHits,
			LocalHits: m.LocalHits, Misses: m.Misses, Deduped: m.Deduped,
			HitRate: m.HitRate(), StoredBytes: c.stored,
			BudgetBytes: c.cfg.BudgetBytes, MemStored: c.memStored,
			MemBudget: c.cfg.MemBudgetBytes, ServedBytes: m.ServedBytes,
			HitBytes: m.HitBytes, Evictions: m.Evictions,
			EvictedBytes: m.EvictedBytes, Bypassed: m.Bypassed,
			MemEntries: len(c.memIndex),
		}
		if c.scanned {
			for _, e := range c.index {
				if e.ready {
					snap.Cache.Entries++
				}
			}
		}
		snap.Prefetch = telemetryPrefetch{
			Fetches: m.PrefetchFetches, Bytes: m.PrefetchBytes,
			Used: m.PrefetchUsed, UsedBytes: m.PrefetchUsedBytes,
			Wasted: m.PrefetchWasted, WastedBytes: m.PrefetchWastedBytes,
			InFlightBytes:  c.prefetchInflight,
			InFlightBudget: c.cfg.PrefetchInflightBytes,
			Queued:         len(c.prefetchQueued),
			InFlightCalls:  len(c.inflight),
			AlreadyCached:  m.PrefetchHits,
			Skipped:        m.PrefetchSkipped,
		}
		snap.Predictor = telemetryPredictor{
			Hits: m.PredictHits, Total: m.PredictTotal, Actual: m.PredictActual,
			RetentionPromoted: m.RetentionPromoted,
			RetentionDemoted:  m.RetentionDemoted,
			RetentionEvicted:  m.RetentionEvicted,
		}
		c.mu.Unlock()
		snap.CDN.Bytes = m.CDNBytes
		snap.CDN.Errors = m.Errors
	}
	if snap.Predictor.Total > 0 {
		snap.Predictor.Precision = float64(snap.Predictor.Hits) / float64(snap.Predictor.Total)
	}
	if snap.Predictor.Actual > 0 {
		snap.Predictor.Recall = float64(snap.Predictor.Hits) / float64(snap.Predictor.Actual)
	}
	cdn := cdnFetchMetricsSnapshot()
	snap.CDN.Requests = cdn.Requests
	snap.CDN.RequestBytes = cdn.RequestBytes
	snap.CDN.EWMAbps = cdn.ThroughputBps
	snap.CDN.GateWaitDemandMs = cdn.GateWaitDemandMs
	snap.CDN.GateWaitPrefetchMs = cdn.GateWaitPrefetchMs
	if gate := globalCDNGate.Load(); gate != nil {
		// Same package: read the demand/prefetch split under the
		// gate's own lock instead of only the aggregate load().
		gate.mu.Lock()
		snap.CDN.InFlightDemand = gate.inDemand
		snap.CDN.InFlightPrefetch = gate.inPrefetch
		snap.CDN.InFlight = gate.inDemand + gate.inPrefetch
		snap.CDN.WaitingDemand = gate.waitDemand
		snap.CDN.GateCapacity = gate.capacity
		gate.mu.Unlock()
	}

	// Process memory/CPU.
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	rss, hwm, swap, threads := procSelfStatus()
	darwinSys, darwinRSS, footprint := readDarwinTelemetry()
	if darwinRSS > 0 { rss = darwinRSS }
	cpuSec, peakRSS := processCPUSeconds()
	if hwm > peakRSS {
		peakRSS = hwm
	}
	snap.Process = telemetryProcess{
		RSSBytes: rss, PeakRSSBytes: peakRSS, FootprintBytes: footprint,
		HeapAlloc: ms.HeapAlloc, HeapSys: ms.HeapSys,
		Goroutines: runtime.NumGoroutine(), Threads: threads,
		CPUSeconds: cpuSec, SwapBytes: swap,
	}

	// System memory/swap/CPU (Linux /proc; RAM total also on macOS
	// via the existing ramBytes helper, cached so sysctl runs once).
	telemetryRAMOnce.Do(func() { telemetryRAMBytes = ramBytes() })
	sys := readProcSystem()
	if runtime.GOOS == "darwin" { sys = darwinSys }
	snap.System = telemetrySystem{
		CPUs: runtime.NumCPU(), MemTotal: telemetryRAMBytes,
		MemAvailable: sys.memAvailable, MemFree: sys.memFree,
		MemCached: sys.memCached, MemBuffers: sys.memBuffers,
		SwapTotal: sys.swapTotal, SwapUsed: sys.swapUsed,
		UptimeS: sys.uptimeS,
	}
	if sys.haveLoad {
		l1, l5, l15 := sys.load1, sys.load5, sys.load15
		snap.System.Load1, snap.System.Load5, snap.System.Load15 = &l1, &l5, &l15
	}
	if sys.memTotal > 0 {
		snap.System.MemTotal = sys.memTotal
	}

	snap.GPU = snapshotGPUDispatch()
	// Rates versus the previous publish.
	if p.havePrev {
		if dt := now.Sub(p.prevAt).Seconds(); dt > 0 {
			if snap.GPU.Commands >= p.prevGPUCommands && snap.GPU.Backend != "n/d" {
				rate := float64(snap.GPU.Commands-p.prevGPUCommands)/dt
				snap.GPU.CommandsPerS = &rate
			}
			if p.prevGPUNS > 0 && snap.GPU.CommandNS >= p.prevGPUNS {
				// Timestamp accounting is completed-command based. A
				// command crossing an interval can overrun one bucket.
				pct := min(100.0, float64(snap.GPU.CommandNS-p.prevGPUNS)/1e9/dt*100)
				snap.GPU.CommandDuty = &pct
			}
			if d := snap.CDN.Bytes - p.prevCDNBytes; d >= 0 {
				snap.CDN.RateBps = float64(d) / dt
			}
			if cpuSec > 0 && p.prevCPU > 0 {
				pct := (cpuSec - p.prevCPU) / dt * 100
				snap.Process.CPUPercent = &pct
			}
			if sys.total > p.prevSysTotal && p.prevSysTotal > 0 {
				total := float64(sys.total - p.prevSysTotal)
				idle := float64(sys.idle - p.prevSysIdle)
				if total > 0 {
					pct := (1 - idle/total) * 100
					snap.System.CPUPercent = &pct
				}
			}
			snap.System.CPUCoresPercent = cpuCoresPercent(p.prevCores, sys.cores)
		}
	}
	p.prevAt, p.prevCDNBytes, p.prevCPU = now, snap.CDN.Bytes, cpuSec
	p.prevSysTotal, p.prevSysIdle = sys.total, sys.idle
	p.prevCores = sys.cores
	p.prevGPUNS = snap.GPU.CommandNS
	p.prevGPUCommands = snap.GPU.Commands
	p.havePrev = true

	// Disk: free/total on the home volume, reserve, cache stored,
	// and a crude upper bound of model bytes not yet cached (the
	// cache may hold other models, and a MoE routes only a subset,
	// so real remaining CDN bytes are <= this, usually far less).
	free, total, known := diskSpaceKnown(home())
	snap.Disk = telemetryDisk{
		Known: known, FreeBytes: free, TotalBytes: total,
		ReserveBytes: diskReserveBytesFor(home()),
		CacheStored:  snap.Cache.StoredBytes,
	}
	if snap.Model.SizeBytesEst > 0 {
		needed := snap.Model.SizeBytesEst - snap.Cache.StoredBytes
		if needed < 0 {
			needed = 0
		}
		snap.Disk.NeededUpperBound = needed
	}
	return snap
}

// procSelfStatus reads VmRSS/VmHWM/VmSwap/Threads from
// /proc/self/status (Linux). Zeros elsewhere: n/d, never heap
// dressed as RSS.
func procSelfStatus() (rss, hwm, swap int64, threads int) {
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0, 0, 0, 0
	}
	return parseProcStatusKB(data, "VmRSS:"),
		parseProcStatusKB(data, "VmHWM:"),
		parseProcStatusKB(data, "VmSwap:"),
		int(parseProcStatusKB(data, "Threads:") >> 10)
}

// procCPU is one /proc/stat cpu/cpuN line reduced to total and
// idle+iowait jiffies.
type procCPU struct{ total, idle uint64 }

type procSystem struct {
	total, idle            uint64 // /proc/stat aggregate jiffies
	cores                  []procCPU
	memTotal, memAvailable int64
	memFree, memCached     int64
	memBuffers             int64
	swapTotal, swapUsed    int64
	load1, load5, load15   float64
	haveLoad               bool
	uptimeS                float64
}

func readProcSystem() procSystem {
	var sys procSystem
	if data, err := os.ReadFile("/proc/stat"); err == nil {
		sys.total, sys.idle = parseProcStatCPU(data)
		sys.cores = parseProcStatCores(data)
	}
	if data, err := os.ReadFile("/proc/meminfo"); err == nil {
		sys.memTotal, sys.memAvailable, sys.swapTotal, sys.swapUsed = parseProcMeminfo(data)
		sys.memFree, sys.memCached, sys.memBuffers = parseProcMeminfoExtra(data)
	}
	if data, err := os.ReadFile("/proc/loadavg"); err == nil {
		sys.load1, sys.load5, sys.load15, sys.haveLoad = parseProcLoadavg(data)
	}
	if data, err := os.ReadFile("/proc/uptime"); err == nil {
		if fields := strings.Fields(string(data)); len(fields) > 0 {
			sys.uptimeS, _ = strconv.ParseFloat(fields[0], 64)
		}
	}
	return sys
}

// parseProcStatCores returns the per-CPU cpuN lines of /proc/stat
// in CPU-number order. A gap or a malformed line stops the list:
// a partial, misaligned core list would attribute one core's
// load to another, which is worse than n/d.
func parseProcStatCores(data []byte) []procCPU {
	byIndex := map[int]procCPU{}
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 5 || !strings.HasPrefix(fields[0], "cpu") || fields[0] == "cpu" {
			continue
		}
		idx, err := strconv.Atoi(fields[0][3:])
		if err != nil || idx < 0 || idx >= 1024 {
			continue
		}
		var c procCPU
		for i, f := range fields[1:] {
			n, err := strconv.ParseUint(f, 10, 64)
			if err != nil {
				continue
			}
			c.total += n
			if i == 3 || i == 4 { // idle, iowait
				c.idle += n
			}
		}
		byIndex[idx] = c
	}
	if len(byIndex) == 0 {
		return nil
	}
	out := make([]procCPU, 0, len(byIndex))
	for i := 0; i < len(byIndex); i++ {
		c, ok := byIndex[i]
		if !ok {
			return nil
		}
		out = append(out, c)
	}
	return out
}

// cpuCoresPercent diffs two per-core samples into busy %. It
// returns nil (n/d) unless both samples cover the same cores and
// time actually advanced on every core.
func cpuCoresPercent(prev, cur []procCPU) []float64 {
	if len(prev) == 0 || len(prev) != len(cur) {
		return nil
	}
	out := make([]float64, len(cur))
	for i := range cur {
		if cur[i].total <= prev[i].total || cur[i].idle < prev[i].idle {
			return nil
		}
		total := float64(cur[i].total - prev[i].total)
		idle := float64(cur[i].idle - prev[i].idle)
		pct := (1 - idle/total) * 100
		if pct < 0 {
			pct = 0
		}
		if pct > 100 {
			pct = 100
		}
		out[i] = pct
	}
	return out
}

func parseProcLoadavg(data []byte) (l1, l5, l15 float64, ok bool) {
	fields := strings.Fields(string(data))
	if len(fields) < 3 {
		return 0, 0, 0, false
	}
	var err error
	if l1, err = strconv.ParseFloat(fields[0], 64); err != nil {
		return 0, 0, 0, false
	}
	if l5, err = strconv.ParseFloat(fields[1], 64); err != nil {
		return 0, 0, 0, false
	}
	if l15, err = strconv.ParseFloat(fields[2], 64); err != nil {
		return 0, 0, 0, false
	}
	return l1, l5, l15, true
}

func parseProcMeminfoExtra(data []byte) (memFree, memCached, memBuffers int64) {
	for _, line := range strings.Split(string(data), "\n") {
		key, rest, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		fields := strings.Fields(rest)
		if len(fields) == 0 {
			continue
		}
		kb, err := strconv.ParseInt(fields[0], 10, 64)
		if err != nil {
			continue
		}
		switch key {
		case "MemFree":
			memFree = kb << 10
		case "Cached":
			memCached = kb << 10
		case "Buffers":
			memBuffers = kb << 10
		}
	}
	return memFree, memCached, memBuffers
}

// parseProcStatCPU sums the aggregate "cpu" line of /proc/stat;
// idle includes iowait, as top/htop count it.
func parseProcStatCPU(data []byte) (total, idle uint64) {
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 5 || fields[0] != "cpu" {
			continue
		}
		for i, f := range fields[1:] {
			n, err := strconv.ParseUint(f, 10, 64)
			if err != nil {
				continue
			}
			total += n
			if i == 3 || i == 4 { // idle, iowait
				idle += n
			}
		}
		return total, idle
	}
	return 0, 0
}

func parseProcMeminfo(data []byte) (memTotal, memAvailable, swapTotal, swapUsed int64) {
	var swapFree int64
	for _, line := range strings.Split(string(data), "\n") {
		key, rest, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		fields := strings.Fields(rest)
		if len(fields) == 0 {
			continue
		}
		kb, err := strconv.ParseInt(fields[0], 10, 64)
		if err != nil {
			continue
		}
		switch key {
		case "MemTotal":
			memTotal = kb << 10
		case "MemAvailable":
			memAvailable = kb << 10
		case "SwapTotal":
			swapTotal = kb << 10
		case "SwapFree":
			swapFree = kb << 10
		}
	}
	if swapTotal > swapFree {
		swapUsed = swapTotal - swapFree
	}
	return memTotal, memAvailable, swapTotal, swapUsed
}

// ---- reader -------------------------------------------------------------

func telemetryStaleAfter(snap telemetrySnapshot) time.Duration {
	after := 5 * time.Second
	if d := 4 * time.Duration(snap.PublishIntervalMs) * time.Millisecond; d > after {
		after = d
	}
	return after
}

// readTelemetrySnapshots loads and validates every snapshot in dir.
// Anything malformed, oversized, symlinked, or whose pid does not
// match its file name is ignored (never trusted for display);
// corpses older than telemetryCorpseAge are removed. Live
// snapshots sort first, most recently updated first.
func readTelemetrySnapshots(dir string, now time.Time) []telemetrySnapshot {
	des, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var out []telemetrySnapshot
	for _, de := range des {
		name := de.Name()
		if !strings.HasSuffix(name, ".json") {
			continue
		}
		pid, err := strconv.Atoi(strings.TrimSuffix(name, ".json"))
		if err != nil || pid <= 0 {
			continue
		}
		path := filepath.Join(dir, name)
		fi, err := os.Lstat(path)
		if err != nil || !fi.Mode().IsRegular() || fi.Size() > telemetryMaxFileBytes {
			continue
		}
		data, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		var snap telemetrySnapshot
		if json.Unmarshal(data, &snap) != nil {
			continue
		}
		if snap.Schema != telemetrySchema || snap.PID != pid {
			continue
		}
		if snap.UpdatedAt.After(now.Add(time.Minute)) {
			continue // clock nonsense: not a live publisher we trust
		}
		if now.Sub(snap.UpdatedAt) > telemetryCorpseAge {
			_ = os.Remove(path)
			continue
		}
		snap.Stale = now.Sub(snap.UpdatedAt) > telemetryStaleAfter(snap)
		sanitizeSnapshot(&snap)
		out = append(out, snap)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Stale != out[j].Stale {
			return !out[i].Stale
		}
		return out[i].UpdatedAt.After(out[j].UpdatedAt)
	})
	return out
}

// sanitizeSnapshot strips control characters (terminal escapes)
// from every string a publisher supplied and clamps nonsense
// numbers, so a hostile or corrupt file cannot inject escapes
// into the operator's terminal or break the bars.
func sanitizeSnapshot(s *telemetrySnapshot) {
	clean := func(v string) string {
		v = terminalSafe(v)
		if r := []rune(v); len(r) > 128 {
			v = string(r[:128])
		}
		return v
	}
	s.Command = clean(s.Command)
	s.Model.Name = clean(s.Model.Name)
	s.Model.Kind = clean(s.Model.Kind)
	s.Model.Architecture = clean(s.Model.Architecture)
	s.Model.Engine = clean(s.Model.Engine)
	s.Activity.Phase = clean(s.Activity.Phase)
	s.Activity.ProgressUnit = clean(s.Activity.ProgressUnit)
	cleanN := func(v string, max int) string {
		v = terminalSafe(v)
		if r := []rune(v); len(r) > max {
			v = string(r[:max])
		}
		return v
	}
	if c := s.Activity.Current; c != nil {
		c.Kind = clean(c.Kind)
		c.Tool = clean(c.Tool)
		c.State = clean(c.State)
		c.Path = cleanN(c.Path, activityPathMaxRunes)
		c.CWD = cleanN(c.CWD, activityPathMaxRunes)
		c.Detail = cleanN(c.Detail, activityDetailMaxRunes)
		// Command arrives control-escaped + truncated by the
		// publisher; cap again so a hostile file cannot flood.
		c.Command = cleanN(c.Command, activityCommandMaxRunes+64)
		if c.ChildPID < 0 {
			c.ChildPID = 0
		}
		if c.ElapsedS < 0 || math.IsNaN(c.ElapsedS) {
			c.ElapsedS = 0
		}
	}
	if c := s.Activity.Chunk; c != nil {
		c.Label = cleanN(c.Label, activityChunkMaxRunes+32)
		c.Tensor = cleanN(c.Tensor, activityChunkMaxRunes)
		c.Source = clean(c.Source)
		c.Mode = clean(c.Mode)
		c.State = clean(c.State)
		if c.InFlight < 0 {
			c.InFlight = 0
		}
		if c.ElapsedS < 0 || math.IsNaN(c.ElapsedS) {
			c.ElapsedS = 0
		}
	}
	if len(s.Activity.Experts) > 64 {
		s.Activity.Experts = s.Activity.Experts[:64]
	}
	s.Index.Status = clean(s.Index.Status)
	s.GPU.Requested = clean(s.GPU.Requested)
	s.GPU.Backend = clean(s.GPU.Backend)
	s.GPU.State = clean(s.GPU.State)
	clampPct := func(p *float64) {
		if p != nil && (math.IsNaN(*p) || *p < 0) {
			*p = 0
		}
	}
	clampPct(s.Process.CPUPercent)
	clampPct(s.System.CPUPercent)
	clampPct(s.Activity.TokPerS)
	clampPct(s.Activity.RecentTokPerS)
	clampPct(s.Activity.TTFTS)
	clampPct(s.Activity.ETAS)
	clampPct(s.GPU.CommandDuty)
	clampPct(s.GPU.CommandsPerS)
	if s.GPU.CommandDuty != nil && *s.GPU.CommandDuty > 100 { *s.GPU.CommandDuty = 100 }
	if s.CDN.RateBps < 0 || math.IsNaN(s.CDN.RateBps) {
		s.CDN.RateBps = 0
	}
	if len(s.System.CPUCoresPercent) > 256 {
		s.System.CPUCoresPercent = s.System.CPUCoresPercent[:256]
	}
	for i, pct := range s.System.CPUCoresPercent {
		if math.IsNaN(pct) || pct < 0 {
			s.System.CPUCoresPercent[i] = 0
		} else if pct > 100 {
			s.System.CPUCoresPercent[i] = 100
		}
	}
	for _, p := range []*float64{s.System.Load1, s.System.Load5, s.System.Load15} {
		clampPct(p)
	}
	if s.System.UptimeS < 0 || math.IsNaN(s.System.UptimeS) {
		s.System.UptimeS = 0
	}
}

// ---- rendering ----------------------------------------------------------

func topBar(frac float64, width int) string {
	if width < 4 {
		width = 4
	}
	if frac < 0 {
		frac = 0
	}
	if frac > 1 {
		frac = 1
	}
	filled := int(frac*float64(width) + 0.5)
	return "[" + strings.Repeat("#", filled) + strings.Repeat("-", width-filled) + "]"
}

func fmtPct(p *float64) string {
	if p == nil {
		return "n/d"
	}
	return fmt.Sprintf("%.0f%%", *p)
}

func fmtRate(bps float64) string {
	switch {
	case bps >= 1e9:
		return fmt.Sprintf("%.2f GB/s", bps/1e9)
	case bps >= 1e6:
		return fmt.Sprintf("%.1f MB/s", bps/1e6)
	case bps >= 1e3:
		return fmt.Sprintf("%.0f kB/s", bps/1e3)
	default:
		return fmt.Sprintf("%.0f B/s", bps)
	}
}

func fmtETA(p *float64) string {
	if p == nil {
		return "n/d"
	}
	s := int64(*p + 0.5)
	switch {
	case s < 60:
		return fmt.Sprintf("%ds", s)
	case s < 3600:
		return fmt.Sprintf("%dm%02ds", s/60, s%60)
	default:
		return fmt.Sprintf("%dh%02dm", s/3600, (s%3600)/60)
	}
}

func fmtBytesOrND(n int64) string {
	if n <= 0 {
		return "n/d"
	}
	return formatBytes(n)
}

// topRenderOptions controls one frame. Width 0 = unbounded
// (--once text compatibility); a positive width wraps every line
// to fit, counting only visible runes. Color is only ever set
// for a real TTY frame: publisher strings are sanitized on read,
// and the only escapes emitted are the fixed codes below.
type topRenderOptions struct {
	width    int
	color    bool
	selected int // index into snaps for the detail block
	paused   bool
	help     bool
	interval time.Duration
	showKeys bool // TUI footer; never for --once/--json
}

const topKeysHelp = `keys:
  q / Ctrl-C  quit
  r           refresh now (also while paused)
  p / space   pause / resume auto-refresh
  ? / h       toggle this help
  + / -       longer / shorter refresh interval (100ms..60s)
  n / Tab     detail: next process
  N           detail: previous process
On Linux/macOS/Windows keys act on a single keypress (raw mode);
elsewhere, or if raw mode is unavailable, press the key then Enter.`

func (o topRenderOptions) paint(code, s string) string {
	if !o.color {
		return s
	}
	return "\x1b[" + code + "m" + s + "\x1b[0m"
}

// bar paints a [###---] bar, green/yellow/red by fill when colour
// is on. The plain text is identical either way.
func (o topRenderOptions) bar(frac float64, width int) string {
	b := topBar(frac, width)
	if !o.color {
		return b
	}
	code := "32"
	if frac >= 0.9 {
		code = "31"
	} else if frac >= 0.7 {
		code = "33"
	}
	return o.paint(code, b)
}

func (o topRenderOptions) barWidth(def int) int {
	switch {
	case o.width <= 0:
		return def
	case o.width < 60:
		return 12
	case o.width < 90:
		if def > 20 {
			return 20
		}
		return def
	default:
		return def
	}
}

// visibleLen counts runes outside ANSI escape sequences.
func visibleLen(s string) int {
	n := 0
	for i := 0; i < len(s); {
		if s[i] == 0x1b {
			for i < len(s) && s[i] != 'm' {
				i++
			}
			i++ // the 'm' (or past the end)
			continue
		}
		_, size := utf8.DecodeRuneInString(s[i:])
		i += size
		n++
	}
	return n
}

// wrapTopLine word-wraps one logical line to width visible
// columns (width<=0: unchanged). Continuation lines are indented
// two spaces. A single word longer than the width is hard-broken
// unless it carries ANSI codes, in which case it is left whole
// rather than splitting an escape sequence.
func wrapTopLine(line string, width int) []string {
	if width <= 0 || visibleLen(line) <= width {
		return []string{line}
	}
	var out []string
	cur := ""
	for _, word := range strings.Fields(line) {
		for visibleLen(word) > width && !strings.Contains(word, "\x1b") {
			if cur != "" {
				out = append(out, cur)
				cur = "  "
			}
			r := []rune(word)
			take := width - visibleLen(cur)
			if take < 1 {
				take = 1
			}
			if take > len(r) {
				take = len(r)
			}
			out = append(out, cur+string(r[:take]))
			word = string(r[take:])
			cur = "  "
		}
		switch {
		case cur == "" || cur == "  ":
			cur += word
		case visibleLen(cur)+1+visibleLen(word) <= width:
			cur += " " + word
		default:
			out = append(out, cur)
			cur = "  " + word
		}
	}
	if strings.TrimSpace(cur) != "" {
		out = append(out, cur)
	}
	if len(out) == 0 {
		return []string{""}
	}
	return out
}

func fracOf(part, total int64) (float64, bool) {
	if total <= 0 || part < 0 {
		return 0, false
	}
	return float64(part) / float64(total), true
}

// renderTopFrame renders one plain, unbounded frame (the --once
// text form). snaps[0] gets the detail block.
func renderTopFrame(snaps []telemetrySnapshot, now time.Time) string {
	return renderTopFrameOpts(snaps, now, topRenderOptions{})
}

// renderTopFrameOpts renders one frame; every process gets a
// summary line and the selected one gets the detail block.
func renderTopFrameOpts(snaps []telemetrySnapshot, now time.Time, o topRenderOptions) string {
	var lines []string
	add := func(format string, args ...any) {
		lines = append(lines, fmt.Sprintf(format, args...))
	}
	activeTotal, rssKnown := 0, 0
	var rssTotal int64
	cpuTotal, cdnTotal := 0.0, 0.0
	cpuKnown := false
	for _, s := range snaps {
		activeTotal += s.Activity.ActiveRequests
		if s.Process.RSSBytes > 0 {
			rssTotal += s.Process.RSSBytes
			rssKnown++
		}
		if s.Process.CPUPercent != nil {
			cpuTotal += *s.Process.CPUPercent
			cpuKnown = true
		}
		cdnTotal += s.CDN.RateBps
	}
	header := fmt.Sprintf("LightLlama top  %s  processes=%d active_requests=%d",
		now.Format("15:04:05"), len(snaps), activeTotal)
	if o.paused {
		header += "  [PAUSED]"
	}
	lines = append(lines, o.paint("1", header))
	if len(snaps) == 0 {
		lines = append(lines,
			"no LightLlama process is publishing telemetry yet.",
			"Start one in another terminal, e.g.:",
			"  lightllama run qwen4:35b-a3b \"Hola\"",
			"  lightllama serve",
			"(publishing is on by default; LIGHTLLAMA_TOP=0 disables it)")
	} else {
		cpuLabel := "n/d"
		if cpuKnown {
			cpuLabel = fmt.Sprintf("%.0f%%", cpuTotal)
		}
		rssLabel := "n/d"
		if rssKnown > 0 {
			rssLabel = formatBytes(rssTotal)
			if rssKnown < len(snaps) {
				rssLabel += fmt.Sprintf(" (%d/%d measured)", rssKnown, len(snaps))
			}
		}
		add("totals rss=%s cpu=%s cdn=%s", rssLabel, cpuLabel, fmtRate(cdnTotal))
	}
	if o.help {
		lines = append(lines, strings.Split(topKeysHelp, "\n")...)
	}
	if len(snaps) == 0 {
		return finishTopFrame(lines, o)
	}
	selected := o.selected
	if selected < 0 || selected >= len(snaps) {
		selected = 0
	}
	for i, s := range snaps {
		stale := ""
		if s.Stale {
			stale = " " + o.paint("31", fmt.Sprintf("STALE(last update %s ago)",
				fmtETA(ptrFloat(now.Sub(s.UpdatedAt).Seconds()))))
		}
		marker := " "
		if i == selected {
			marker = ">"
		}
		actLabel := ""
		if c := s.Activity.Current; c != nil {
			actLabel = " act=" + c.Kind
			if c.Tool != "" {
				actLabel += "/" + c.Tool
			}
			if c.State != "" && c.State != "running" {
				actLabel += "(" + c.State + ")"
			}
		} else if c := s.Activity.Chunk; c != nil && c.State == "running" {
			actLabel = " act=chunk/" + c.Source
		}
		add("%s pid=%d %s cmd=%s model=%s phase=%s layer=%s token=%d/%d active=%d cpu=%s rss=%s cdn=%s%s%s",
			marker, s.PID, topTokenRate(s.Activity.RecentTokPerS, s.Activity.TokPerS), s.Command, orDash(s.Model.Name), s.Activity.Phase,
			layerLabel(s.Activity), s.Activity.GeneratedTokens, s.Activity.MaxNew,
			s.Activity.ActiveRequests,
			fmtPct(s.Process.CPUPercent), fmtBytesOrND(s.Process.RSSBytes),
			fmtRate(s.CDN.RateBps), actLabel, stale)
	}
	s := snaps[selected]
	a := s.Activity
	lines = append(lines, strings.Repeat("-", min(72, max(20, o.widthOr(72)))))
	add("model %s kind=%s arch=%s engine=%s size~%s layers=%d",
		orDash(s.Model.Name), orDash(s.Model.Kind), orDash(s.Model.Architecture),
		orDash(s.Model.Engine), fmtBytesOrND(s.Model.SizeBytesEst), s.Model.Layers)
	tokRate := topTokenRate(a.TokPerS, nil)
	add("speed %s avg | %s recent | TTFT %s", tokRate, topTokenRate(a.RecentTokPerS, nil), fmtETA(a.TTFTS))
	if a.PromptCacheHits > 0 { add("context cache: %d hits | %d tokens reused (session)", a.PromptCacheHits, a.PromptCacheReused) }
	add("phase %s for %s  layer %s  prompt %d/%d  generated %d/%d  context %d  active %d",
		a.Phase, fmtETA(ptrFloat(a.PhaseElapsedS)), layerLabel(a),
		a.PromptPos, a.PromptTokens, a.GeneratedTokens, a.MaxNew,
		a.ContextTokens, a.ActiveRequests)
	// Put hardware metrics above the long cache and activity sections.
	lines = append(lines, o.paint("1", "HARDWARE / EXECUTION"))
	cpuMachine := "n/d"
	if s.Process.CPUPercent != nil && s.System.CPUs > 0 {
		cpuMachine = fmt.Sprintf("%.1f%%", *s.Process.CPUPercent/float64(s.System.CPUs))
	}
	add("CPU  process %s of machine | %s of one core | system %s",
		cpuMachine, fmtPct(s.Process.CPUPercent), fmtPct(s.System.CPUPercent))
	ram := s.Process.FootprintBytes
	ramKind := "footprint"
	if ram <= 0 { ram, ramKind = s.Process.RSSBytes, "RSS" }
	ramPct := "n/d"
	if frac, ok := fracOf(ram, s.System.MemTotal); ok && ram > 0 {
		ramPct = fmt.Sprintf("%.1f%%", frac*100)
	}
	add("RAM  %s %s / %s (%s) | heap %s", ramKind, fmtBytesOrND(ram),
		fmtBytesOrND(s.System.MemTotal), ramPct, formatBytes(int64(s.Process.HeapAlloc)))
	if s.System.MemTotal > 0 && s.System.MemAvailable > 0 && s.System.MemAvailable <= s.System.MemTotal {
		frac := 1-float64(s.System.MemAvailable)/float64(s.System.MemTotal)
		add("RAM  system used~ %s %.0f%% | available~ %s", o.bar(frac, o.barWidth(18)), frac*100,
			formatBytes(s.System.MemAvailable))
	}
	if s.GPU.State != "" {
		add("GPU  %s | command duty~ %s | %s", s.GPU.Backend, fmtPct(s.GPU.CommandDuty), s.GPU.State)
		add("GPU  commands=%d projections=%d MoE groups=%d experts=%d", s.GPU.Commands, s.GPU.Projections, s.GPU.MoEGroups, s.GPU.MoEExperts)
		if s.GPU.MoEState!="" {
			add("GPU  MoE %s | attempts=%d single=%d | resident experts=%d head=%d",s.GPU.MoEState,s.GPU.MoEAttempts,s.GPU.MoESingletons,s.GPU.ResidentExpertHits,s.GPU.ResidentHeadHits)
			add("GPU  MoE refused: shape=%d type=%d small=%d cache=%d launch/check=%d",s.GPU.MoERejectShape,s.GPU.MoERejectType,s.GPU.MoERejectSize,s.GPU.MoERejectCache,s.GPU.MoERejectLaunch)
			add("CPU  fallback: small=%d unsupported=%d budget=%d admission=%d errors=%d",s.GPU.FallbackSmall,s.GPU.FallbackUnsupported,s.GPU.FallbackBudget,s.GPU.FallbackAdmission,s.GPU.FallbackError)
		}
		if s.GPU.ResidentKnown {
			add("GPU  resident charge %s/%s | hot experts %s", formatBytes(s.GPU.ResidentBytes), formatBytes(s.GPU.BudgetBytes), formatBytes(s.GPU.FrequentBytes))
		}
		add("GPU  uploads=%d cache hits=%d evictions=%d", s.GPU.Uploads, s.GPU.CacheHits, s.GPU.Evictions)
		if s.GPU.CommandsPerS != nil {
			add("GPU  %.1f commands/s | CPU fallback attempts=%d", *s.GPU.CommandsPerS, s.GPU.Fallbacks)
		}
	} else {
		add("GPU  n/d (publisher does not report GPU metrics)")
	}
	if a.Layers > 0 && a.Layer >= 0 {
		frac := float64(a.Layer+1) / float64(a.Layers)
		add("  layer   %s %d/%d (%.0f%%)", o.bar(frac, o.barWidth(30)),
			a.Layer+1, a.Layers, frac*100)
	}
	if a.Phase == "prefill" && a.PromptTokens > 0 {
		done := float64(a.PromptPos)
		if a.PromptChunk > 0 && a.Layers > 0 && a.Layer >= 0 {
			done += float64(a.PromptChunk) * float64(a.Layer) / float64(a.Layers)
		}
		frac := done / float64(a.PromptTokens)
		add("  prefill %s %.0f%%", o.bar(frac, o.barWidth(30)), frac*100)
	}
	if a.MaxNew > 0 && a.GeneratedTokens > 0 {
		frac := float64(a.GeneratedTokens) / float64(a.MaxNew)
		add("  decode  %s %d/%d (%.0f%%)", o.bar(frac, o.barWidth(30)),
			a.GeneratedTokens, a.MaxNew, frac*100)
	}
	if a.ContextTokens > 0 && a.PromptTokens+a.GeneratedTokens > 0 {
		used := a.PromptTokens + a.GeneratedTokens
		frac := float64(used) / float64(a.ContextTokens)
		add("  context %s %d/%d (%.0f%%)", o.bar(frac, o.barWidth(30)),
			used, a.ContextTokens, frac*100)
	}
	if a.ProgressTotal > 0 {
		frac := float64(a.ProgressDone) / float64(a.ProgressTotal)
		add("  progress %s %s/%s %s (%.0f%%)",
			o.bar(frac, o.barWidth(30)),
			formatBytes(a.ProgressDone), formatBytes(a.ProgressTotal),
			orDash(a.ProgressUnit), frac*100)
	}
	etaLine := fmt.Sprintf("  eta %s  generation_elapsed %s",
		fmtETA(a.ETAS), fmtETA(ptrFloat(a.GenerationElapsed)))
	if a.ETAS != nil && *a.ETAS > 0 {
		etaLine += " eta_at " + now.Add(time.Duration(*a.ETAS*float64(time.Second))).Format("15:04:05")
	}
	lines = append(lines, etaLine)

	// Current activity: exactly what it is doing now (shared
	// telemetry with the run/agent status line, activity.go).
	if c := a.Current; c != nil {
		add("actividad actual: %s", formatCurrentActivity(c))
	} else {
		lines = append(lines, "actividad actual: n/d (sin herramienta de agente en curso)")
	}
	if c := a.Chunk; c != nil {
		add("  %s cdn_inflight=%d/%d cdn=%s cdn_bytes=%s",
			formatChunkActivity(c), s.CDN.InFlight, s.CDN.GateCapacity,
			fmtRate(s.CDN.RateBps), formatBytes(s.CDN.Bytes))
	} else {
		lines = append(lines, "  chunk n/d (ningún chunk en curso ni completado en este turno)")
	}
	if exp := formatExperts(a.ExpertLayer, a.Experts); exp != "" {
		add("  últimos %s", exp)
	}

	// CDN + its admission queue.
	queueBar := ""
	if frac, ok := fracOf(int64(s.CDN.InFlight), int64(s.CDN.GateCapacity)); ok {
		queueBar = " queue " + o.bar(frac, o.barWidth(16))
	}
	add("cdn %s (ewma %s) bytes=%s requests=%d inflight=%d/%d (demand=%d prefetch=%d) waiting_demand=%d errors=%d gate_wait=%dms gate_wait_prefetch=%dms%s",
		fmtRate(s.CDN.RateBps), fmtRate(float64(s.CDN.EWMAbps)),
		formatBytes(s.CDN.Bytes), s.CDN.Requests, s.CDN.InFlight,
		s.CDN.GateCapacity, s.CDN.InFlightDemand, s.CDN.InFlightPrefetch,
		s.CDN.WaitingDemand, s.CDN.Errors,
		s.CDN.GateWaitDemandMs, s.CDN.GateWaitPrefetchMs, queueBar)
	if s.Cache.Known {
		hitRate := "n/d"
		if s.Cache.Hits+s.Cache.Misses+s.Cache.Deduped > 0 {
			hitRate = fmt.Sprintf("%.1f%%", s.Cache.HitRate*100)
		}
		add("cache hit=%d (ram=%d ssd=%d local=%d) miss=%d deduped=%d hit_rate=%s entries=%d stored=%s budget=%s ram_tier=%s/%s mem_entries=%d served=%s hit_bytes=%s evictions=%d evicted=%s bypassed=%d",
			s.Cache.Hits, s.Cache.MemHits, s.Cache.SSDHits, s.Cache.LocalHits,
			s.Cache.Misses, s.Cache.Deduped, hitRate, s.Cache.Entries,
			formatBytes(s.Cache.StoredBytes), budgetLabel(s.Cache.BudgetBytes),
			formatBytes(s.Cache.MemStored), budgetLabel(s.Cache.MemBudget),
			s.Cache.MemEntries,
			formatBytes(s.Cache.ServedBytes), formatBytes(s.Cache.HitBytes),
			s.Cache.Evictions, formatBytes(s.Cache.EvictedBytes), s.Cache.Bypassed)
		if frac, ok := fracOf(s.Cache.StoredBytes, s.Cache.BudgetBytes); ok {
			add("  ssd_cache %s %s/%s (%.0f%%)", o.bar(frac, o.barWidth(20)),
				formatBytes(s.Cache.StoredBytes), formatBytes(s.Cache.BudgetBytes), frac*100)
		}
		if frac, ok := fracOf(s.Cache.MemStored, s.Cache.MemBudget); ok {
			add("  ram_cache %s %s/%s (%.0f%%)", o.bar(frac, o.barWidth(20)),
				formatBytes(s.Cache.MemStored), formatBytes(s.Cache.MemBudget), frac*100)
		}
	} else {
		lines = append(lines, "cache n/d (fetch cache not built yet in that process)")
	}
	prefetchLine := fmt.Sprintf("prefetch fetches=%d bytes=%s used=%d (%s) wasted=%d (%s) inflight=%s queued=%d calls=%d already_cached=%d skipped=%d",
		s.Prefetch.Fetches, formatBytes(s.Prefetch.Bytes),
		s.Prefetch.Used, formatBytes(s.Prefetch.UsedBytes),
		s.Prefetch.Wasted, formatBytes(s.Prefetch.WastedBytes),
		formatBytes(s.Prefetch.InFlightBytes), s.Prefetch.Queued,
		s.Prefetch.InFlightCalls, s.Prefetch.AlreadyCached, s.Prefetch.Skipped)
	if denom := s.Prefetch.Used + s.Prefetch.Wasted; denom > 0 {
		prefetchLine += fmt.Sprintf(" used_rate=%.0f%%", float64(s.Prefetch.Used)/float64(denom)*100)
	}
	lines = append(lines, prefetchLine)
	if frac, ok := fracOf(s.Prefetch.InFlightBytes, s.Prefetch.InFlightBudget); ok {
		add("  prefetch_queue %s %s/%s reserved (%.0f%%) queued=%d",
			o.bar(frac, o.barWidth(20)), formatBytes(s.Prefetch.InFlightBytes),
			formatBytes(s.Prefetch.InFlightBudget), frac*100, s.Prefetch.Queued)
	}
	if s.Predictor.Total > 0 || s.Predictor.Actual > 0 {
		add("predictor experts routed=%d predicted=%d hits=%d precision=%.1f%% recall=%.1f%% retention promoted=%d demoted=%d evicted=%d",
			s.Predictor.Actual, s.Predictor.Total, s.Predictor.Hits,
			s.Predictor.Precision*100, s.Predictor.Recall*100,
			s.Predictor.RetentionPromoted, s.Predictor.RetentionDemoted,
			s.Predictor.RetentionEvicted)
		add("  precision %s %.0f%%  recall %s %.0f%%",
			o.bar(s.Predictor.Precision, o.barWidth(16)), s.Predictor.Precision*100,
			o.bar(s.Predictor.Recall, o.barWidth(16)), s.Predictor.Recall*100)
	} else {
		lines = append(lines, "predictor n/d (no scored expert predictions yet)")
	}
	if s.Index.Known {
		add("index %s entries=%d file=%s ram~%s deep=%s",
			orDash(s.Index.Status), s.Index.Entries,
			fmtBytesOrND(s.Index.FileBytes), fmtBytesOrND(s.Index.RAMBytesEst),
			fmtBytesOrND(s.Index.DeepBytes))
	} else {
		lines = append(lines, "index n/d (no model index attached yet)")
	}
	threads := "n/d"
	if s.Process.Threads > 0 {
		threads = strconv.Itoa(s.Process.Threads)
	}
	add("process cpu=%s (of 1 core, %d cpus) cpu_time=%.0fs rss=%s peak=%s heap=%s/%s swap=%s goroutines=%d threads=%s",
		fmtPct(s.Process.CPUPercent), s.System.CPUs, s.Process.CPUSeconds,
		fmtBytesOrND(s.Process.RSSBytes), fmtBytesOrND(s.Process.PeakRSSBytes),
		formatBytes(int64(s.Process.HeapAlloc)), formatBytes(int64(s.Process.HeapSys)),
		formatBytes(s.Process.SwapBytes), s.Process.Goroutines, threads)
	if s.Process.CPUPercent != nil && s.System.CPUs > 0 {
		frac := *s.Process.CPUPercent / 100 / float64(s.System.CPUs)
		add("  process_cpu %s %.0f%% of 1 core (%.0f%% of machine)",
			o.bar(frac, o.barWidth(20)), *s.Process.CPUPercent, frac*100)
	}
	if frac, ok := fracOf(int64(s.Process.HeapAlloc), int64(s.Process.HeapSys)); ok {
		add("  heap %s %s/%s (%.0f%%)", o.bar(frac, o.barWidth(20)),
			formatBytes(int64(s.Process.HeapAlloc)),
			formatBytes(int64(s.Process.HeapSys)), frac*100)
	}

	// System: per-core bars first (htop's signature), then RAM/swap.
	if len(s.System.CPUCoresPercent) > 0 {
		barW := 10
		if o.width > 0 && o.width < 70 {
			barW = 6
		}
		cells := make([]string, len(s.System.CPUCoresPercent))
		cellW := 0
		for i, pct := range s.System.CPUCoresPercent {
			cells[i] = fmt.Sprintf("cpu%-2d %s %3.0f%%", i, o.bar(pct/100, barW), pct)
			if w := visibleLen(cells[i]); w > cellW {
				cellW = w
			}
		}
		perRow := 4
		if o.width > 0 {
			perRow = max(1, (o.width+2)/(cellW+2))
		}
		for i := 0; i < len(cells); i += perRow {
			end := min(i+perRow, len(cells))
			lines = append(lines, strings.Join(cells[i:end], "  "))
		}
	} else {
		add("cpu cores n/d (per-core %s; aggregate cpu=%s)",
			"unavailable on this OS/publisher", fmtPct(s.System.CPUPercent))
	}
	sysLine := "system cpu=" + fmtPct(s.System.CPUPercent)
	if s.System.Load1 != nil && s.System.Load5 != nil && s.System.Load15 != nil {
		sysLine += fmt.Sprintf(" load=%.2f/%.2f/%.2f", *s.System.Load1, *s.System.Load5, *s.System.Load15)
	}
	if s.System.UptimeS > 0 {
		sysLine += " uptime=" + fmtETA(ptrFloat(s.System.UptimeS))
	}
	lines = append(lines, sysLine)
	if s.System.MemTotal > 0 && s.System.MemAvailable > 0 {
		used := s.System.MemTotal - s.System.MemAvailable
		frac := float64(used) / float64(s.System.MemTotal)
		memLine := fmt.Sprintf("mem %s %s/%s (%.0f%%) avail=%s",
			o.bar(frac, o.barWidth(20)),
			formatBytes(used), formatBytes(s.System.MemTotal), frac*100,
			formatBytes(s.System.MemAvailable))
		if s.System.MemFree > 0 || s.System.MemCached > 0 || s.System.MemBuffers > 0 {
			memLine += fmt.Sprintf(" free=%s cached=%s buffers=%s",
				formatBytes(s.System.MemFree), formatBytes(s.System.MemCached),
				formatBytes(s.System.MemBuffers))
		}
		lines = append(lines, memLine)
	} else if s.System.MemTotal > 0 {
		lines = append(lines, "mem_total="+formatBytes(s.System.MemTotal)+" avail=n/d")
	} else {
		lines = append(lines, "mem n/d")
	}
	if s.System.SwapTotal > 0 {
		frac := float64(s.System.SwapUsed) / float64(s.System.SwapTotal)
		add("swap %s %s/%s (%.0f%%)", o.bar(frac, o.barWidth(20)),
			formatBytes(s.System.SwapUsed), formatBytes(s.System.SwapTotal), frac*100)
	} else {
		lines = append(lines, "swap n/d-or-none")
	}
	if s.Disk.Known {
		diskLine := fmt.Sprintf("disk free=%s total=%s reserve=%s cache_stored=%s needed<=%s",
			formatBytes(s.Disk.FreeBytes), formatBytes(s.Disk.TotalBytes),
			formatBytes(s.Disk.ReserveBytes), formatBytes(s.Disk.CacheStored),
			fmtBytesOrND(s.Disk.NeededUpperBound))
		if frac, ok := fracOf(s.Disk.TotalBytes-s.Disk.FreeBytes, s.Disk.TotalBytes); ok {
			diskLine += fmt.Sprintf(" used %s %.0f%%", o.bar(frac, o.barWidth(20)), frac*100)
		}
		lines = append(lines, diskLine)
	} else {
		lines = append(lines, "disk n/d (free space not measurable on this platform)")
	}
	return finishTopFrame(lines, o)
}

func (o topRenderOptions) widthOr(def int) int {
	if o.width > 0 {
		return o.width
	}
	return def
}

// formatTopInterval prints a refresh period compactly (500ms, 1s,
// 60s) instead of time.Duration's 1m0s.
func formatTopInterval(d time.Duration) string {
	if d < time.Second {
		return fmt.Sprintf("%dms", d.Milliseconds())
	}
	v := fmt.Sprintf("%.2f", d.Seconds())
	v = strings.TrimSuffix(strings.TrimSuffix(v, "0"), "0")
	v = strings.TrimSuffix(v, ".")
	return v + "s"
}

func finishTopFrame(lines []string, o topRenderOptions) string {
	if o.showKeys {
		footer := "keys q quit | r refresh | p pause/resume | ? help | +/- interval"
		if o.interval > 0 {
			footer += " (now " + formatTopInterval(o.interval) + ")"
		}
		footer += " | n/N process"
		if o.paused {
			footer += " | PAUSED"
		}
		lines = append(lines, footer)
	}
	var b strings.Builder
	for _, line := range lines {
		for _, wrapped := range wrapTopLine(line, o.width) {
			b.WriteString(wrapped)
			b.WriteByte('\n')
		}
	}
	return b.String()
}

func ptrFloat(v float64) *float64 { return &v }

func orDash(s string) string {
	if s == "" {
		return "-"
	}
	return s
}

func layerLabel(a telemetryActivity) string {
	if a.Layer < 0 {
		return "n/d"
	}
	if a.Layers > 0 {
		return fmt.Sprintf("%d/%d", a.Layer+1, a.Layers)
	}
	return strconv.Itoa(a.Layer + 1)
}

// ---- command --------------------------------------------------------------

type topOptions struct {
	once     bool
	json     bool
	interval time.Duration
	pid      int
	width    int // 0 = auto (terminal/$COLUMNS; unbounded for --once text)
	noColor  bool
}

func parseTopArgs(args []string) (topOptions, error) {
	opts := topOptions{interval: time.Second}
	for i := 0; i < len(args); i++ {
		a := args[i]
		flag, inline, hasInline := a, "", false
		if strings.HasPrefix(a, "--") {
			if name, val, ok := strings.Cut(a, "="); ok {
				flag, inline, hasInline = name, val, true
			}
		}
		next := func() (string, error) {
			if hasInline {
				return inline, nil
			}
			if i+1 >= len(args) {
				return "", fmt.Errorf("usage: %s (%s needs a value)", topUsage, flag)
			}
			i++
			return args[i], nil
		}
		switch flag {
		case "--once", "-1":
			opts.once = true
		case "--json":
			opts.json = true
		case "--interval", "-d":
			v, err := next()
			if err != nil {
				return opts, err
			}
			d, err := parseTopInterval(v)
			if err != nil {
				return opts, err
			}
			opts.interval = d
		case "--width":
			v, err := next()
			if err != nil {
				return opts, err
			}
			n, err := strconv.Atoi(v)
			if err != nil || n < 40 || n > 300 {
				return opts, fmt.Errorf("usage: %s (--width %q, want 40..300)", topUsage, v)
			}
			opts.width = n
		case "--no-color":
			opts.noColor = true
		case "--pid", "-p":
			v, err := next()
			if err != nil {
				return opts, err
			}
			n, err := strconv.Atoi(v)
			if err != nil || n <= 0 {
				return opts, fmt.Errorf("usage: %s (--pid %q, want a positive pid)", topUsage, v)
			}
			opts.pid = n
		default:
			return opts, fmt.Errorf("usage: %s (unknown argument %q)", topUsage, a)
		}
	}
	return opts, nil
}

func parseTopInterval(v string) (time.Duration, error) {
	d, err := time.ParseDuration(v)
	if err != nil {
		secs, ferr := strconv.ParseFloat(v, 64)
		if ferr != nil {
			return 0, fmt.Errorf("usage: %s (--interval %q, want e.g. 500ms, 1s or 2)", topUsage, v)
		}
		d = time.Duration(secs * float64(time.Second))
	}
	if d < 100*time.Millisecond || d > 60*time.Second {
		return 0, fmt.Errorf("usage: %s (--interval %s, want 100ms..60s)", topUsage, d)
	}
	return d, nil
}

func filterTopPID(snaps []telemetrySnapshot, pid int) []telemetrySnapshot {
	if pid <= 0 {
		return snaps
	}
	out := snaps[:0]
	for _, s := range snaps {
		if s.PID == pid {
			out = append(out, s)
		}
	}
	return out
}

func writeTopJSON(out io.Writer, snaps []telemetrySnapshot, now time.Time) error {
	if snaps == nil {
		snaps = []telemetrySnapshot{}
	}
	payload := struct {
		Schema      int                 `json:"schema"`
		GeneratedAt time.Time           `json:"generated_at"`
		Processes   []telemetrySnapshot `json:"processes"`
	}{telemetrySchema, now, snaps}
	data, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintln(out, string(data))
	return err
}

// runTopCommand is `lightllama top`. isTTY decides TUI vs one-shot
// text when --once is absent (piping top must not spew ANSI).
func runTopCommand(args []string, out io.Writer, in io.Reader) error {
	if len(args) > 0 && (args[0] == "--help" || args[0] == "-h" || args[0] == "help") {
		fmt.Fprintln(out, topHelp)
		return nil
	}
	opts, err := parseTopArgs(args)
	if err != nil {
		return err
	}
	isTTY := false
	if f, ok := out.(*os.File); ok {
		if st, err := f.Stat(); err == nil && st.Mode()&os.ModeCharDevice != 0 {
			isTTY = true
		}
	}
	return runTop(opts, out, in, isTTY, telemetryDir())
}

// topViewState is the TUI's mutable view state, driven one key
// byte at a time by applyTopKey (pure, so it is unit-testable
// without a terminal).
type topViewState struct {
	interval time.Duration
	paused   bool
	help     bool
	selected int
}

type topKeyAction int

const (
	topKeyNone    topKeyAction = iota
	topKeyQuit                 // q / Ctrl-C
	topKeyRefresh              // r: re-read now (even while paused)
	topKeyRedraw               // state changed; redraw without re-reading
)

// applyTopKey folds one key byte into the view state. processCount
// bounds n/N selection; it may be 0 (selection stays 0).
func applyTopKey(st *topViewState, key byte, processCount int) topKeyAction {
	switch key {
	case 'q', 'Q', 3: // q or Ctrl-C byte
		return topKeyQuit
	case 'r', 'R':
		return topKeyRefresh
	case 'p', 'P', ' ':
		st.paused = !st.paused
		return topKeyRedraw
	case '?', 'h', 'H':
		st.help = !st.help
		return topKeyRedraw
	case '+':
		st.interval = stepTopInterval(st.interval, true)
		return topKeyRedraw
	case '-':
		st.interval = stepTopInterval(st.interval, false)
		return topKeyRedraw
	case 'n', '\t':
		if processCount > 0 {
			st.selected = (st.selected + 1) % processCount
		}
		return topKeyRedraw
	case 'N':
		if processCount > 0 {
			st.selected = (st.selected - 1 + processCount) % processCount
		}
		return topKeyRedraw
	}
	return topKeyNone
}

// stepTopInterval moves the refresh period along a fixed ladder
// (longer=true for '+'), clamped to the --interval range.
func stepTopInterval(d time.Duration, longer bool) time.Duration {
	ladder := []time.Duration{
		100 * time.Millisecond, 250 * time.Millisecond,
		500 * time.Millisecond, time.Second, 2 * time.Second,
		5 * time.Second, 10 * time.Second, 30 * time.Second,
		60 * time.Second,
	}
	if longer {
		for _, step := range ladder {
			if step > d {
				return step
			}
		}
		return ladder[len(ladder)-1]
	}
	for i := len(ladder) - 1; i >= 0; i-- {
		if ladder[i] < d {
			return ladder[i]
		}
	}
	return ladder[0]
}

// topColorEnabled: colour only on a real TTY, never for
// --once/--json, and $NO_COLOR / TERM=dumb / --no-color win.
func topColorEnabled(opts topOptions, isTTY bool) bool {
	if !isTTY || opts.once || opts.json || opts.noColor {
		return false
	}
	if _, set := os.LookupEnv("NO_COLOR"); set {
		return false
	}
	return os.Getenv("TERM") != "dumb"
}

// topRenderWidth resolves the frame width: explicit --width wins;
// the TUI then asks the terminal, then $COLUMNS, then 100.
// --once text stays unbounded unless --width was given, so
// scripts see the same lines as before.
func topRenderWidth(opts topOptions, out io.Writer, isTTY bool) int {
	if opts.width > 0 {
		return opts.width
	}
	if opts.once || opts.json {
		return 0
	}
	if isTTY {
		if f, ok := out.(*os.File); ok {
			if w := terminalWidth(f); w >= 40 {
				return min(w, 300)
			}
		}
	}
	if v := strings.TrimSpace(os.Getenv("COLUMNS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 40 {
			return min(n, 300)
		}
	}
	return 100
}

func runTop(opts topOptions, out io.Writer, in io.Reader, isTTY bool, dir string) error {
	now := time.Now()
	snaps := filterTopPID(readTelemetrySnapshots(dir, now), opts.pid)
	if opts.once || (!isTTY && !opts.json) {
		if opts.json {
			return writeTopJSON(out, snaps, now)
		}
		fmt.Fprint(out, renderTopFrameOpts(snaps, now, topRenderOptions{
			width: topRenderWidth(opts, out, isTTY),
		}))
		if len(snaps) == 0 {
			return fmt.Errorf("top: no LightLlama process is publishing telemetry (start `lightllama run ...` or `lightllama serve` in another terminal; LIGHTLLAMA_TOP=0 disables publishing)")
		}
		return nil
	}

	// Refresh loop (TUI or NDJSON). Keys arrive on a channel so
	// the loop can react between ticks; q/Ctrl-C quits, r
	// refreshes now, p pauses, ? toggles help, +/- steps the
	// interval, n/N moves the detail selection. In NDJSON mode
	// the same keys apply except help/selection (no frame to
	// draw them on); nothing but JSON is ever written there.
	keys := make(chan byte, 16)
	if in != nil {
		// Raw mode (single-keypress) only when stdin is a real
		// terminal; a pipe keeps line/byte semantics as before.
		// Failure is not fatal: keys then need Enter.
		if f, ok := in.(*os.File); ok && isTTY {
			if restore, err := makeTerminalRaw(f); err == nil {
				defer restore()
			}
		}
		go func() {
			buf := make([]byte, 64)
			for {
				n, err := in.Read(buf)
				for _, c := range buf[:n] {
					select {
					case keys <- c:
					default: // drop key spam rather than block
					}
				}
				if err != nil {
					return
				}
			}
		}()
	}
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt)
	defer signal.Stop(sig)

	st := topViewState{interval: opts.interval}
	color := topColorEnabled(opts, isTTY)
	if !opts.json {
		fmt.Fprint(out, "\x1b[?25l") // hide cursor
		defer fmt.Fprint(out, "\x1b[?25h\n")
	}
	draw := func() error {
		if opts.json {
			return writeTopJSON(out, snaps, now)
		}
		fmt.Fprint(out, "\x1b[H\x1b[2J"+renderTopFrameOpts(snaps, now, topRenderOptions{
			width:    topRenderWidth(opts, out, isTTY),
			color:    color,
			selected: st.selected,
			paused:   st.paused,
			help:     st.help,
			interval: st.interval,
			showKeys: true,
		}))
		return nil
	}
	refresh := func() error {
		now = time.Now()
		snaps = filterTopPID(readTelemetrySnapshots(dir, now), opts.pid)
		if st.selected >= len(snaps) {
			st.selected = 0
		}
		return draw()
	}
	if err := draw(); err != nil {
		return err
	}
	for {
		var tick <-chan time.Time
		if !st.paused {
			tick = time.After(st.interval)
		}
		select {
		case <-sig:
			return nil
		case key := <-keys:
			switch applyTopKey(&st, key, len(snaps)) {
			case topKeyQuit:
				return nil
			case topKeyRefresh:
				if err := refresh(); err != nil {
					return err
				}
			case topKeyRedraw:
				// Redraw the same data with the new view state
				// (paused/help/interval/selection). In NDJSON
				// mode a redraw would emit a duplicate object,
				// so only the state changes there.
				if !opts.json {
					if err := draw(); err != nil {
						return err
					}
				}
			}
		case <-tick:
			if err := refresh(); err != nil {
				return err
			}
		}
	}
}

// Prefer a recent rate, with the mean as a compatibility fallback.
// Read counters without initializing Metal, blocking its submission lock
// or claiming that a compiled/detected GPU is executing model kernels.
func snapshotGPUDispatch() telemetryGPU {
	requested := strings.ToLower(strings.TrimSpace(os.Getenv("LIGHTLLAMA_BACKEND")))
	if requested == "" { requested = "auto" }
	g := telemetryGPU{Requested: requested, Backend: "n/d", State: "native GPU not active (requested: " + requested + ")"}
	if d := activeGPUDispatcher.Load(); d != nil {
		g.Backend = string(d.backend.Kind())
		g.State = "ready; no successful projection"
		g.Commands, g.Projections = d.commands.Load(), d.dispatched.Load()
		g.Fallbacks = d.fallbackUnsupported.Load() + d.fallbackSmall.Load() + d.fallbackBudget.Load() + d.fallbackAdmission.Load() + d.fallbackError.Load()
		g.MoEGroups, g.MoEExperts = d.moeGroups.Load(), d.moeExperts.Load()
		g.FallbackSmall,g.FallbackUnsupported,g.FallbackBudget,g.FallbackAdmission,g.FallbackError=d.fallbackSmall.Load(),d.fallbackUnsupported.Load(),d.fallbackBudget.Load(),d.fallbackAdmission.Load(),d.fallbackError.Load()
		g.MoEState="off (backend, switches or GPU disabled)";if d.moeSupported(){g.MoEState="enabled"}
		g.MoEAttempts,g.MoESingletons=d.moeAttempts.Load(),d.moeSingletons.Load()
		g.MoERejectShape,g.MoERejectType,g.MoERejectSize,g.MoERejectCache,g.MoERejectLaunch=d.moeRejectShape.Load(),d.moeRejectType.Load(),d.moeRejectSize.Load(),d.moeRejectCache.Load(),d.moeRejectLaunch.Load()
		g.ResidentExpertHits,g.ResidentHeadHits=d.residentExpertHits.Load(),d.residentHeadHits.Load()
		g.Uploads, g.CacheHits, g.Evictions = d.uploads.Load(), d.cacheHits.Load(), d.evictions.Load()
		if g.Projections > 0 { g.State = "executing with CPU fallback" }
		if d.disabled.Load() { g.State = "disabled; CPU fallback" }
		if d.mu.TryLock() {
			g.ResidentKnown = true
			g.ResidentBytes, g.BudgetBytes, g.FrequentBytes = d.bytes, d.budget, d.frequentBytes
			d.mu.Unlock()
		}
		if t, ok := d.backend.(gpu.GPUCommandTiming); ok {
			g.CommandNS, _ = t.GPUCommandNanoseconds()
		}
	}
	return g
}

func topTokenRate(rate, fallback *float64) string {
	if rate == nil {
		rate = fallback
	}
	if rate == nil {
		return "n/d"
	}
	return fmt.Sprintf("%.2f tok/s", *rate)
}
