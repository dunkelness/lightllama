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
// token ids, URLs (a pulled URL may carry a signed query string)
// or filesystem paths — only the model name, phase/layer/token
// counters and measured resource numbers. Unknown values are
// null in JSON and "n/d" in the TUI, never invented: e.g. RSS and
// system CPU/swap are measured from /proc on Linux, process CPU
// time from getrusage on Unix; on macOS/Windows the fields that
// cannot be measured without extra dependencies stay n/d (Go
// heap is always shown, labelled as heap).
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
)

const (
	telemetrySchema       = 1
	telemetryMaxFileBytes = 256 << 10
	// A snapshot older than this is certainly from a dead process
	// (a live one republishes every interval); the reader removes
	// it so the directory does not accumulate corpses. A suspended
	// process that resumes simply recreates its file.
	telemetryCorpseAge = time.Hour
	topUsage           = "lightllama top [--once] [--json] [--interval 1s] [--pid N]"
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

Keys in the TUI: q then Enter, or Ctrl-C, quits.
Publishers write ~/.lightllama/telemetry/<pid>.json once a second
(LIGHTLLAMA_HOME honoured; LIGHTLLAMA_TOP=0 disables publishing,
LIGHTLLAMA_TOP_INTERVAL_MS=250..10000 tunes the period). Snapshots
contain counters only: never prompt/generated text, token ids,
URLs or paths. Fields that cannot be measured on this OS are n/d.`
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
	ActiveRequests    int      `json:"active_requests"`
	PhaseElapsedS     float64  `json:"phase_elapsed_s"`
	GenerationElapsed float64  `json:"generation_elapsed_s,omitempty"`
	TokPerS           *float64 `json:"tok_per_s"`               // decode rate, null = n/d
	ETAS              *float64 `json:"eta_s"`                   // estimated seconds left, null = n/d
	ProgressDone      int64    `json:"progress_done,omitempty"` // prewarm/pull work units
	ProgressTotal     int64    `json:"progress_total,omitempty"`
	ProgressUnit      string   `json:"progress_unit,omitempty"` // e.g. "bytes"
}

type telemetryCDN struct {
	Bytes            int64   `json:"bytes"`         // chunk-cache CDN bytes (demand+prefetch)
	Requests         int64   `json:"requests"`      // wire HTTP requests issued
	RequestBytes     int64   `json:"request_bytes"` // wire bytes requested
	RateBps          float64 `json:"rate_bps"`      // measured over the last publish interval
	EWMAbps          int64   `json:"ewma_bps"`      // per-request throughput EWMA (loader.go)
	InFlight         int     `json:"inflight"`      // CDN subranges admitted (demand+prefetch)
	WaitingDemand    int     `json:"waiting_demand"`
	GateCapacity     int     `json:"gate_capacity"`
	Errors           int64   `json:"errors"`
	GateWaitDemandMs int64   `json:"gate_wait_demand_ms"`
}

type telemetryCache struct {
	Known       bool    `json:"known"` // false until the fetch cache exists in-process
	Hits        int64   `json:"hits"`
	MemHits     int64   `json:"mem_hits"`
	SSDHits     int64   `json:"ssd_hits"`
	LocalHits   int64   `json:"local_hits"`
	Misses      int64   `json:"misses"`
	Deduped     int64   `json:"deduped"`
	HitRate     float64 `json:"hit_rate"` // 0 when no demand yet; check hits+misses
	Entries     int     `json:"entries"`
	StoredBytes int64   `json:"stored_bytes"`
	BudgetBytes int64   `json:"budget_bytes"` // <0 = unlimited apart from disk reserve
	MemStored   int64   `json:"mem_stored_bytes"`
	MemBudget   int64   `json:"mem_budget_bytes"`
	ServedBytes int64   `json:"served_bytes"`
	Evictions   int64   `json:"evictions"`
}

type telemetryPrefetch struct {
	Fetches       int64 `json:"fetches"`
	Bytes         int64 `json:"bytes"`
	Used          int64 `json:"used"`
	UsedBytes     int64 `json:"used_bytes"`
	Wasted        int64 `json:"wasted"`
	WastedBytes   int64 `json:"wasted_bytes"`
	InFlightBytes int64 `json:"inflight_bytes"` // queued+fetching, reserved
	Queued        int   `json:"queued"`         // slices waiting for a prefetch slot
	InFlightCalls int   `json:"inflight_calls"` // demand+prefetch leaders in flight
}

type telemetryPredictor struct {
	Hits      int64   `json:"predict_hits"`
	Total     int64   `json:"predict_total"`
	Actual    int64   `json:"predict_actual"`
	Precision float64 `json:"precision"` // hits/total, 0 when total=0
	Recall    float64 `json:"recall"`    // hits/actual, 0 when actual=0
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
	RSSBytes     int64    `json:"rss_bytes,omitempty"`      // Linux /proc; 0 = n/d
	PeakRSSBytes int64    `json:"peak_rss_bytes,omitempty"` // VmHWM or ru_maxrss
	HeapAlloc    uint64   `json:"heap_alloc_bytes"`
	HeapSys      uint64   `json:"heap_sys_bytes"`
	Goroutines   int      `json:"goroutines"`
	CPUSeconds   float64  `json:"cpu_seconds,omitempty"` // user+sys, Unix getrusage
	CPUPercent   *float64 `json:"cpu_percent"`           // % of one core; can exceed 100
	SwapBytes    int64    `json:"swap_bytes,omitempty"`  // Linux VmSwap; 0 = none or n/d
}

type telemetrySystem struct {
	CPUs         int      `json:"cpus"`
	CPUPercent   *float64 `json:"cpu_percent"` // whole machine, Linux /proc/stat
	MemTotal     int64    `json:"mem_total_bytes,omitempty"`
	MemAvailable int64    `json:"mem_available_bytes,omitempty"` // Linux only
	SwapTotal    int64    `json:"swap_total_bytes,omitempty"`    // Linux only
	SwapUsed     int64    `json:"swap_used_bytes,omitempty"`     // Linux only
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
	telState.generated++
	if telState.firstToken.IsZero() {
		telState.firstToken = time.Now()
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
	if s.generated >= 2 && !s.firstToken.IsZero() && now.After(s.firstToken) {
		return float64(s.generated-1) / now.Sub(s.firstToken).Seconds(), true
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
		rate, ok := s.tokPerSLocked(now)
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
		firstToken: telState.firstToken, lastTokPerS: telState.lastTokPerS,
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
	if eta, ok := st.etaLocked(now); ok {
		act.ETAS = &eta
	}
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
			Evictions: m.Evictions,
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
			InFlightBytes: c.prefetchInflight,
			Queued:        len(c.prefetchQueued),
			InFlightCalls: len(c.inflight),
		}
		snap.Predictor = telemetryPredictor{
			Hits: m.PredictHits, Total: m.PredictTotal, Actual: m.PredictActual,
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
	if gate := globalCDNGate.Load(); gate != nil {
		snap.CDN.InFlight, snap.CDN.WaitingDemand = gate.load()
		snap.CDN.GateCapacity = gate.capacity
	}

	// Process memory/CPU.
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	rss, hwm, swap := procSelfStatus()
	cpuSec, peakRSS := processCPUSeconds()
	if hwm > peakRSS {
		peakRSS = hwm
	}
	snap.Process = telemetryProcess{
		RSSBytes: rss, PeakRSSBytes: peakRSS,
		HeapAlloc: ms.HeapAlloc, HeapSys: ms.HeapSys,
		Goroutines: runtime.NumGoroutine(),
		CPUSeconds: cpuSec, SwapBytes: swap,
	}

	// System memory/swap/CPU (Linux /proc; RAM total also on macOS
	// via the existing ramBytes helper, cached so sysctl runs once).
	telemetryRAMOnce.Do(func() { telemetryRAMBytes = ramBytes() })
	sys := readProcSystem()
	snap.System = telemetrySystem{
		CPUs: runtime.NumCPU(), MemTotal: telemetryRAMBytes,
		MemAvailable: sys.memAvailable, SwapTotal: sys.swapTotal,
		SwapUsed: sys.swapUsed,
	}
	if sys.memTotal > 0 {
		snap.System.MemTotal = sys.memTotal
	}

	// Rates versus the previous publish.
	if p.havePrev {
		if dt := now.Sub(p.prevAt).Seconds(); dt > 0 {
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
		}
	}
	p.prevAt, p.prevCDNBytes, p.prevCPU = now, snap.CDN.Bytes, cpuSec
	p.prevSysTotal, p.prevSysIdle = sys.total, sys.idle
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

// procSelfStatus reads VmRSS/VmHWM/VmSwap from /proc/self/status
// (Linux). Zeros elsewhere: n/d, never heap dressed as RSS.
func procSelfStatus() (rss, hwm, swap int64) {
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0, 0, 0
	}
	return parseProcStatusKB(data, "VmRSS:"),
		parseProcStatusKB(data, "VmHWM:"),
		parseProcStatusKB(data, "VmSwap:")
}

type procSystem struct {
	total, idle            uint64 // /proc/stat aggregate jiffies
	memTotal, memAvailable int64
	swapTotal, swapUsed    int64
}

func readProcSystem() procSystem {
	var sys procSystem
	if data, err := os.ReadFile("/proc/stat"); err == nil {
		sys.total, sys.idle = parseProcStatCPU(data)
	}
	if data, err := os.ReadFile("/proc/meminfo"); err == nil {
		sys.memTotal, sys.memAvailable, sys.swapTotal, sys.swapUsed = parseProcMeminfo(data)
	}
	return sys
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
	s.Index.Status = clean(s.Index.Status)
	clampPct := func(p *float64) {
		if p != nil && (math.IsNaN(*p) || *p < 0) {
			*p = 0
		}
	}
	clampPct(s.Process.CPUPercent)
	clampPct(s.System.CPUPercent)
	clampPct(s.Activity.TokPerS)
	clampPct(s.Activity.ETAS)
	if s.CDN.RateBps < 0 || math.IsNaN(s.CDN.RateBps) {
		s.CDN.RateBps = 0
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

// renderTopFrame renders one frame (no ANSI; the TUI adds clear/
// home around it). snaps[0] gets the detail block; every process
// gets a summary line.
func renderTopFrame(snaps []telemetrySnapshot, now time.Time) string {
	var b strings.Builder
	fmt.Fprintf(&b, "LightLlama top  %s  processes=%d  (q+Enter or Ctrl-C quits)\n",
		now.Format("15:04:05"), len(snaps))
	if len(snaps) == 0 {
		b.WriteString("no LightLlama process is publishing telemetry yet.\n" +
			"Start one in another terminal, e.g.:\n" +
			"  lightllama run qwen4:35b-a3b \"Hola\"\n" +
			"  lightllama serve\n" +
			"(publishing is on by default; LIGHTLLAMA_TOP=0 disables it)\n")
		return b.String()
	}
	for _, s := range snaps {
		stale := ""
		if s.Stale {
			stale = fmt.Sprintf(" STALE(last update %s ago)", fmtETA(ptrFloat(now.Sub(s.UpdatedAt).Seconds())))
		}
		model := s.Model.Name
		if model == "" {
			model = "-"
		}
		fmt.Fprintf(&b, "pid=%d cmd=%s model=%s phase=%s layer=%s token=%d/%d cpu=%s rss=%s cdn=%s%s\n",
			s.PID, s.Command, model, s.Activity.Phase,
			layerLabel(s.Activity), s.Activity.GeneratedTokens, s.Activity.MaxNew,
			fmtPct(s.Process.CPUPercent), fmtBytesOrND(s.Process.RSSBytes),
			fmtRate(s.CDN.RateBps), stale)
	}
	s := snaps[0]
	a := s.Activity
	b.WriteString(strings.Repeat("-", 72) + "\n")
	fmt.Fprintf(&b, "model %s kind=%s arch=%s engine=%s size~%s layers=%d\n",
		orDash(s.Model.Name), orDash(s.Model.Kind), orDash(s.Model.Architecture),
		orDash(s.Model.Engine), fmtBytesOrND(s.Model.SizeBytesEst), s.Model.Layers)
	tokRate := "n/d"
	if a.TokPerS != nil {
		tokRate = fmt.Sprintf("%.2f tok/s", *a.TokPerS)
	}
	fmt.Fprintf(&b, "phase %s for %s  layer %s  prompt %d/%d  generated %d/%d  context %d  active %d\n",
		a.Phase, fmtETA(ptrFloat(a.PhaseElapsedS)), layerLabel(a),
		a.PromptPos, a.PromptTokens, a.GeneratedTokens, a.MaxNew,
		a.ContextTokens, a.ActiveRequests)
	if a.Phase == "prefill" && a.PromptTokens > 0 {
		done := float64(a.PromptPos)
		if a.PromptChunk > 0 && a.Layers > 0 && a.Layer >= 0 {
			done += float64(a.PromptChunk) * float64(a.Layer) / float64(a.Layers)
		}
		b.WriteString("  prefill " + topBar(done/float64(a.PromptTokens), 30) + "\n")
	}
	if a.MaxNew > 0 && a.GeneratedTokens > 0 {
		b.WriteString("  decode  " + topBar(float64(a.GeneratedTokens)/float64(a.MaxNew), 30) + "\n")
	}
	if a.ProgressTotal > 0 {
		fmt.Fprintf(&b, "  progress %s %s/%s %s\n",
			topBar(float64(a.ProgressDone)/float64(a.ProgressTotal), 30),
			formatBytes(a.ProgressDone), formatBytes(a.ProgressTotal),
			orDash(a.ProgressUnit))
	}
	fmt.Fprintf(&b, "  speed %s  eta %s  generation_elapsed %s\n",
		tokRate, fmtETA(a.ETAS), fmtETA(ptrFloat(a.GenerationElapsed)))
	fmt.Fprintf(&b, "cdn %s (ewma %s) bytes=%s requests=%d inflight=%d/%d waiting_demand=%d errors=%d gate_wait=%dms\n",
		fmtRate(s.CDN.RateBps), fmtRate(float64(s.CDN.EWMAbps)),
		formatBytes(s.CDN.Bytes), s.CDN.Requests, s.CDN.InFlight,
		s.CDN.GateCapacity, s.CDN.WaitingDemand, s.CDN.Errors,
		s.CDN.GateWaitDemandMs)
	if s.Cache.Known {
		hitRate := "n/d"
		if s.Cache.Hits+s.Cache.Misses+s.Cache.Deduped > 0 {
			hitRate = fmt.Sprintf("%.1f%%", s.Cache.HitRate*100)
		}
		fmt.Fprintf(&b, "cache hit=%d (ram=%d ssd=%d local=%d) miss=%d deduped=%d hit_rate=%s entries=%d stored=%s budget=%s ram_tier=%s/%s served=%s evictions=%d\n",
			s.Cache.Hits, s.Cache.MemHits, s.Cache.SSDHits, s.Cache.LocalHits,
			s.Cache.Misses, s.Cache.Deduped, hitRate, s.Cache.Entries,
			formatBytes(s.Cache.StoredBytes), budgetLabel(s.Cache.BudgetBytes),
			formatBytes(s.Cache.MemStored), budgetLabel(s.Cache.MemBudget),
			formatBytes(s.Cache.ServedBytes), s.Cache.Evictions)
	} else {
		b.WriteString("cache n/d (fetch cache not built yet in that process)\n")
	}
	fmt.Fprintf(&b, "prefetch fetches=%d bytes=%s used=%d (%s) wasted=%d (%s) inflight=%s queued=%d calls=%d\n",
		s.Prefetch.Fetches, formatBytes(s.Prefetch.Bytes),
		s.Prefetch.Used, formatBytes(s.Prefetch.UsedBytes),
		s.Prefetch.Wasted, formatBytes(s.Prefetch.WastedBytes),
		formatBytes(s.Prefetch.InFlightBytes), s.Prefetch.Queued,
		s.Prefetch.InFlightCalls)
	if s.Predictor.Total > 0 || s.Predictor.Actual > 0 {
		fmt.Fprintf(&b, "predictor hits=%d/%d predicted, %d routed  precision=%.1f%% recall=%.1f%%\n",
			s.Predictor.Hits, s.Predictor.Total, s.Predictor.Actual,
			s.Predictor.Precision*100, s.Predictor.Recall*100)
	} else {
		b.WriteString("predictor n/d (no scored predictions yet)\n")
	}
	if s.Index.Known {
		fmt.Fprintf(&b, "index %s entries=%d file=%s ram~%s deep=%s\n",
			orDash(s.Index.Status), s.Index.Entries,
			fmtBytesOrND(s.Index.FileBytes), fmtBytesOrND(s.Index.RAMBytesEst),
			fmtBytesOrND(s.Index.DeepBytes))
	} else {
		b.WriteString("index n/d (no model index attached yet)\n")
	}
	fmt.Fprintf(&b, "process cpu=%s (of 1 core, %d cpus) cpu_time=%.0fs rss=%s peak=%s heap=%s/%s swap=%s goroutines=%d\n",
		fmtPct(s.Process.CPUPercent), s.System.CPUs, s.Process.CPUSeconds,
		fmtBytesOrND(s.Process.RSSBytes), fmtBytesOrND(s.Process.PeakRSSBytes),
		formatBytes(int64(s.Process.HeapAlloc)), formatBytes(int64(s.Process.HeapSys)),
		formatBytes(s.Process.SwapBytes), s.Process.Goroutines)
	memLine := "system cpu=" + fmtPct(s.System.CPUPercent)
	if s.System.MemTotal > 0 && s.System.MemAvailable > 0 {
		used := s.System.MemTotal - s.System.MemAvailable
		memLine += fmt.Sprintf(" mem %s %s/%s avail=%s",
			topBar(float64(used)/float64(s.System.MemTotal), 20),
			formatBytes(used), formatBytes(s.System.MemTotal),
			formatBytes(s.System.MemAvailable))
	} else if s.System.MemTotal > 0 {
		memLine += " mem_total=" + formatBytes(s.System.MemTotal) + " avail=n/d"
	} else {
		memLine += " mem=n/d"
	}
	if s.System.SwapTotal > 0 {
		memLine += fmt.Sprintf(" swap %s %s/%s",
			topBar(float64(s.System.SwapUsed)/float64(s.System.SwapTotal), 10),
			formatBytes(s.System.SwapUsed), formatBytes(s.System.SwapTotal))
	} else {
		memLine += " swap=n/d-or-none"
	}
	b.WriteString(memLine + "\n")
	if s.Disk.Known {
		diskLine := fmt.Sprintf("disk free=%s total=%s reserve=%s cache_stored=%s needed<=%s",
			formatBytes(s.Disk.FreeBytes), formatBytes(s.Disk.TotalBytes),
			formatBytes(s.Disk.ReserveBytes), formatBytes(s.Disk.CacheStored),
			fmtBytesOrND(s.Disk.NeededUpperBound))
		if s.Disk.TotalBytes > 0 {
			used := s.Disk.TotalBytes - s.Disk.FreeBytes
			diskLine += " used " + topBar(float64(used)/float64(s.Disk.TotalBytes), 20)
		}
		b.WriteString(diskLine + "\n")
	} else {
		b.WriteString("disk n/d (free space not measurable on this platform)\n")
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

func runTop(opts topOptions, out io.Writer, in io.Reader, isTTY bool, dir string) error {
	now := time.Now()
	snaps := filterTopPID(readTelemetrySnapshots(dir, now), opts.pid)
	if opts.once || (!isTTY && !opts.json) {
		if opts.json {
			return writeTopJSON(out, snaps, now)
		}
		fmt.Fprint(out, renderTopFrame(snaps, now))
		if len(snaps) == 0 {
			return fmt.Errorf("top: no LightLlama process is publishing telemetry (start `lightllama run ...` or `lightllama serve` in another terminal; LIGHTLLAMA_TOP=0 disables publishing)")
		}
		return nil
	}

	// Refresh loop (TUI or NDJSON). Quit on q+Enter / Ctrl-C.
	quit := make(chan struct{})
	var quitOnce sync.Once
	closeQuit := func() { quitOnce.Do(func() { close(quit) }) }
	if in != nil {
		go func() {
			buf := make([]byte, 64)
			for {
				n, err := in.Read(buf)
				for _, c := range buf[:n] {
					if c == 'q' || c == 'Q' || c == 3 { // q or Ctrl-C byte
						closeQuit()
						return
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
	go func() {
		select {
		case <-sig:
			closeQuit()
		case <-quit:
		}
	}()

	if !opts.json {
		fmt.Fprint(out, "\x1b[?25l") // hide cursor
		defer fmt.Fprint(out, "\x1b[?25h\n")
	}
	for {
		now = time.Now()
		snaps = filterTopPID(readTelemetrySnapshots(dir, now), opts.pid)
		if opts.json {
			if err := writeTopJSON(out, snaps, now); err != nil {
				return err
			}
		} else {
			fmt.Fprint(out, "\x1b[H\x1b[2J"+renderTopFrame(snaps, now))
		}
		select {
		case <-quit:
			return nil
		case <-time.After(opts.interval):
		}
	}
}
