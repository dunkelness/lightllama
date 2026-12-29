package main

// Chat UX statistics (`lightllama run`): clean Ollama-style normal
// mode, /debug toggle and /stats in the REPL.
//
// Honesty rules (never invent a metric):
//   - Native turns report real prompt/generated token counts from
//     the session (decode.go nativeGenStats), TTFT to the first
//     streamed text chunk, and fetch-cache deltas measured around
//     the turn (CDN bytes/fetches, RAM/SSD/local hits, prefetch
//     used/wasted, predictor hits).
//   - llama.cpp / MLX turns are not token-streamed here, so TTFT is
//     n/d; token counts and tok/s come from the backend's own
//     timing footer when parseable, otherwise from text-length
//     estimates explicitly labelled "est.".
//   - RSS/peak come from /proc (Linux); elsewhere n/d (Go heap is
//     shown instead, labelled as heap, never as RSS).
//   - Time split: demand weight-IO through the fetch cache is
//     timed where it blocks generation (leader CDN/local fetch,
//     deduped wait, SSD read/write; background prefetch excluded).
//     io_wall is the wall-clock union of those waits, so
//     compute+other = total - io_wall is a residual (compute, RAM
//     hits, local mmap/page faults, tokenizer, printing), never
//     labelled pure compute. Per-source waits are summed across
//     parallel fetches and can exceed the total; labelled as such.
//     External backends (llama.cpp/MLX): split is n/d.
//   - Expert unique/routed counts come from recorded router
//     choices (fetch_cache RecordChoices, the single route every
//     architecture reports through). Batched prefill records the
//     last position per layer, so "routed" is recorded routes, not
//     every prefill position; the label says so.

import (
	"fmt"
	"os"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// ---- technical-log gate ----------------------------------------------

// techLogsSuppressed gates the native-decode:/fallback: diagnostic
// lines. Default false preserves serve/native-run/metrics logging;
// runChat sets it from the session debug state (normal chat = clean)
// and restores it on exit.
var techLogsSuppressed atomic.Bool

func techLogf(format string, args ...any) {
	if !techLogsSuppressed.Load() {
		fmt.Fprintf(os.Stderr, format, args...)
	}
}

func setTechLogs(on bool) { techLogsSuppressed.Store(!on) }

// progressEnabled gates the per-layer/per-token progress lines
// (architecture.go, qwen4exp.go, deepseek41.go). LIGHTLLAMA_PROGRESS
// alone is not enough: in a normal `run` (debug off) progress must
// stay silent even if the variable is set in the user's shell or
// was captured when a model was assembled during a debug turn.
// /debug turns tech logs on, which re-enables it; serve/native-run
// keep the legacy env-only behaviour (never suppressed there).
func progressEnabled() bool {
	return os.Getenv("LIGHTLLAMA_PROGRESS") != "" && !techLogsSuppressed.Load()
}

// ---- per-turn statistics ---------------------------------------------

// nativeGenStats is what one native generation really did, captured
// by nativeSession.generateText (decode.go).
type nativeGenStats struct {
	PromptTokens    int
	GeneratedTokens int
	ContextTokens   int
	KVType          string // actually applied (arch KVQuant or plan)
	Describe        string // architecture summary
}

// backendGenStats is a llama.cpp/MLX timing footer, parsed from the
// backend's own output. Zero fields = not reported (n/d downstream).
type backendGenStats struct {
	PromptTokens    int
	GeneratedTokens int
	PromptTokPerS   float64
	DecodeTokPerS   float64
	PeakMemoryBytes int64 // MLX footer only
}

// cacheDelta is the fetch-cache movement during one turn.
type cacheDelta struct {
	Hits, Misses, Deduped       int64
	MemHits, SSDHits, LocalHits int64
	CDNBytes, CDNFetches        int64 // leader fetches = misses+prefetch
	CDNRequests                 int64 // wire-level HTTP requests
	PrefetchFetches             int64
	PrefetchBytes               int64
	PrefetchUsed                int64
	PrefetchUsedBytes           int64
	PrefetchWasted              int64
	PrefetchWastedBytes         int64
	PrefetchRAMAdmitted         int64
	PrefetchRAMBytes            int64
	PredictHits                 int64
	PredictTotal                int64
	PredictActual               int64
	ServedBytes                 int64
	Errors                      int64
	GateWaitDemandMs            int64 // CDN priority-gate wait, subset of network wait
}

func diffCache(before, after fetchCacheMetrics) cacheDelta {
	return cacheDelta{
		Hits: after.Hits - before.Hits, Misses: after.Misses - before.Misses,
		Deduped: after.Deduped - before.Deduped,
		MemHits: after.MemHits - before.MemHits, SSDHits: after.SSDHits - before.SSDHits,
		LocalHits:           after.LocalHits - before.LocalHits,
		CDNBytes:            after.CDNBytes - before.CDNBytes,
		CDNFetches:          (after.Misses - before.Misses) + (after.PrefetchFetches - before.PrefetchFetches),
		CDNRequests:         after.CDNRequests - before.CDNRequests,
		PrefetchFetches:     after.PrefetchFetches - before.PrefetchFetches,
		PrefetchBytes:       after.PrefetchBytes - before.PrefetchBytes,
		PrefetchUsed:        after.PrefetchUsed - before.PrefetchUsed,
		PrefetchUsedBytes:   after.PrefetchUsedBytes - before.PrefetchUsedBytes,
		PrefetchWasted:      after.PrefetchWasted - before.PrefetchWasted,
		PrefetchWastedBytes: after.PrefetchWastedBytes - before.PrefetchWastedBytes,
		PrefetchRAMAdmitted: after.PrefetchRAMAdmitted - before.PrefetchRAMAdmitted,
		PrefetchRAMBytes:    after.PrefetchRAMBytes - before.PrefetchRAMBytes,
		PredictHits:         after.PredictHits - before.PredictHits,
		PredictTotal:        after.PredictTotal - before.PredictTotal,
		PredictActual:       after.PredictActual - before.PredictActual,
		ServedBytes:         after.ServedBytes - before.ServedBytes,
		Errors:              after.Errors - before.Errors,
		GateWaitDemandMs:    after.CDNGateWaitDemandMs - before.CDNGateWaitDemandMs,
	}
}

func (d cacheDelta) moved() bool {
	return d.Hits+d.Misses+d.Deduped+d.CDNBytes+d.PrefetchFetches != 0
}

func (d cacheDelta) hitRate() (float64, bool) {
	denom := d.Hits + d.Misses + d.Deduped
	if denom == 0 {
		return 0, false
	}
	return float64(d.Hits+d.Deduped) / float64(denom), true
}

// turnStats is one response's measured statistics.
type turnStats struct {
	PerfReport string
	Engine        string // real engine that produced the reply
	Model         string
	ContextTokens int
	KVType        string

	PromptTokens       int
	PromptEstimated    bool
	GeneratedTokens    int
	GeneratedEstimated bool

	TTFT      time.Duration
	TTFTKnown bool // first streamed text chunk (native only)
	Total     time.Duration

	// DecodeTokPerS: native = (gen-1)/(total-TTFT); backend =
	// reported footer value; estimated = est. tokens/total.
	DecodeTokPerS      float64
	DecodeKnown        bool
	DecodeEstimated    bool
	PromptTokPerS      float64 // backend-reported only
	PromptTokPerSKnown bool

	RSSBytes     int64 // 0 = n/d on this OS
	PeakRSSBytes int64
	HeapAlloc    uint64
	// BackendPeakBytes is the MLX footer's peak memory (the mlx-lm
	// process, not this one); labelled as backend-reported.
	BackendPeakBytes int64

	Cache      cacheDelta
	CacheKnown bool // native turn, or counters moved (failed native attempt)

	// Time split (see header): IOWall is the demand-IO wall union;
	// Network/SSD/Local waits are parallel sums.
	IOKnown     bool
	IOWall      time.Duration
	NetworkWait time.Duration
	SSDWait     time.Duration
	LocalWait   time.Duration
	GateWait    time.Duration

	ExpertsUnique int
	ExpertsRouted int64 // recorded routes (see header note)
	ExpertsKnown  bool
	expertSet     map[[2]int]bool // for the session union

	// RouteStatus is the index route state after the turn
	// (ml_route=... deep=on bytes=... / deep=off(reason)), so
	// /stats and the /debug block show whether the default-on
	// deep index is actually live. "" = backend without index.
	RouteStatus string

	Err string // generation error, if the turn failed
}

// computeOther is the residual wall time not blocked on demand
// weight IO: compute plus everything else, labelled as such.
func (t *turnStats) computeOther() time.Duration {
	if t.IOWall >= t.Total {
		return 0
	}
	return t.Total - t.IOWall
}

func (t *turnStats) totalTokPerS() (float64, bool) {
	if t.GeneratedTokens <= 0 || t.Total <= 0 {
		return 0, false
	}
	return float64(t.GeneratedTokens) / t.Total.Seconds(), true
}

// sessionStats aggregates every turn of one `run` session.
type sessionStats struct {
	Turns           int
	Engines         map[string]int
	PromptTokens    int
	GeneratedTokens int
	AnyEstimated    bool
	Total           time.Duration
	TTFTSum         time.Duration
	TTFTCount       int
	PeakRSSBytes    int64
	Cache           cacheDelta
	CacheKnown      bool
	IOKnown         bool
	IOWall          time.Duration
	NetworkWait     time.Duration
	SSDWait         time.Duration
	LocalWait       time.Duration
	GateWait        time.Duration
	ExpertsRouted   int64
	expertSet       map[[2]int]bool
	Last            *turnStats
}

func (s *sessionStats) add(t *turnStats) {
	s.Turns++
	if s.Engines == nil {
		s.Engines = map[string]int{}
	}
	s.Engines[t.Engine]++
	s.PromptTokens += t.PromptTokens
	s.GeneratedTokens += t.GeneratedTokens
	s.AnyEstimated = s.AnyEstimated || t.PromptEstimated || t.GeneratedEstimated
	s.Total += t.Total
	if t.TTFTKnown {
		s.TTFTSum += t.TTFT
		s.TTFTCount++
	}
	if t.PeakRSSBytes > s.PeakRSSBytes {
		s.PeakRSSBytes = t.PeakRSSBytes
	}
	if t.CacheKnown {
		s.CacheKnown = true
		c := &s.Cache
		d := t.Cache
		c.Hits += d.Hits
		c.Misses += d.Misses
		c.Deduped += d.Deduped
		c.MemHits += d.MemHits
		c.SSDHits += d.SSDHits
		c.LocalHits += d.LocalHits
		c.CDNBytes += d.CDNBytes
		c.CDNFetches += d.CDNFetches
		c.CDNRequests += d.CDNRequests
		c.PrefetchFetches += d.PrefetchFetches
		c.PrefetchBytes += d.PrefetchBytes
		c.PrefetchUsed += d.PrefetchUsed
		c.PrefetchUsedBytes += d.PrefetchUsedBytes
		c.PrefetchWasted += d.PrefetchWasted
		c.PrefetchWastedBytes += d.PrefetchWastedBytes
		c.PrefetchRAMAdmitted += d.PrefetchRAMAdmitted
		c.PrefetchRAMBytes += d.PrefetchRAMBytes
		c.PredictHits += d.PredictHits
		c.PredictTotal += d.PredictTotal
		c.PredictActual += d.PredictActual
		c.ServedBytes += d.ServedBytes
		c.Errors += d.Errors
		c.GateWaitDemandMs += d.GateWaitDemandMs
	}
	if t.IOKnown {
		s.IOKnown = true
		s.IOWall += t.IOWall
		s.NetworkWait += t.NetworkWait
		s.SSDWait += t.SSDWait
		s.LocalWait += t.LocalWait
		s.GateWait += t.GateWait
	}
	s.ExpertsRouted += t.ExpertsRouted
	if len(t.expertSet) > 0 {
		if s.expertSet == nil {
			s.expertSet = map[[2]int]bool{}
		}
		for k := range t.expertSet {
			s.expertSet[k] = true
		}
	}
	s.Last = t
}

// ---- demand-IO time tracker (network / SSD / local vs compute) ------

type ioCategory int

const (
	ioNetwork ioCategory = iota
	ioSSD
	ioLocal
)

// ioWaitTracker integrates demand weight-IO waits during one chat
// turn: ioWall is the wall-clock union (parallel fetches counted
// once), waits are per-source parallel sums. Installed only while
// a turn runs; fetch-cache hooks no-op otherwise.
type ioWaitTracker struct {
	mu     sync.Mutex
	active int
	last   time.Time
	ioWall time.Duration
	waits  [3]time.Duration
}

var activeIOWaitTracker atomic.Pointer[ioWaitTracker]

func startIOWaitTracking() *ioWaitTracker {
	tr := &ioWaitTracker{last: time.Now()}
	activeIOWaitTracker.Store(tr)
	return tr
}

func (tr *ioWaitTracker) stop() {
	activeIOWaitTracker.CompareAndSwap(tr, nil)
	tr.mu.Lock()
	tr.integrateLocked(time.Now())
	tr.mu.Unlock()
}

func (tr *ioWaitTracker) integrateLocked(now time.Time) {
	if tr.active > 0 && now.After(tr.last) {
		tr.ioWall += now.Sub(tr.last)
	}
	tr.last = now
}

// ioWaitBegin marks the start of a demand IO wait in fetch_cache;
// the returned func ends it under the category the wait turned out
// to be (a deduped/leader fetch knows local-vs-CDN only at the
// end). No tracker installed = no-op.
func ioWaitBegin() func(ioCategory) {
	tr := activeIOWaitTracker.Load()
	if tr == nil {
		return func(ioCategory) {}
	}
	start := time.Now()
	tr.mu.Lock()
	tr.integrateLocked(start)
	tr.active++
	tr.mu.Unlock()
	return func(cat ioCategory) {
		now := time.Now()
		tr.mu.Lock()
		tr.integrateLocked(now)
		tr.active--
		tr.waits[cat] += now.Sub(start)
		tr.mu.Unlock()
	}
}

func formatTimeSplit(total time.Duration, known bool, ioWall, network, ssd, local, gate time.Duration) string {
	if !known {
		return "  time split: n/d (external backend: network/SSD/compute not measured by LightLlama)\n"
	}
	compute := total - ioWall
	if compute < 0 {
		compute = 0
	}
	pct := func(d time.Duration) string {
		if total <= 0 {
			return "n/d"
		}
		return fmt.Sprintf("%.0f%%", float64(d)/float64(total)*100)
	}
	return fmt.Sprintf("  time split: io_wall=%s (%s) compute+other=%s (%s) [demand weight IO via fetch cache; prefetch excluded]\n"+
		"    waits summed across parallel fetches (can exceed total): network=%s (cdn gate %s) ssd=%s local=%s\n",
		fmtDur(ioWall), pct(ioWall), fmtDur(compute), pct(compute),
		fmtDur(network), fmtDur(gate), fmtDur(ssd), fmtDur(local))
}

// ---- expert route tracker --------------------------------------------

// expertTracker collects recorded router choices during one chat
// turn. Installed only while a turn runs; RecordChoices no-ops
// otherwise, so serve/metrics pay one atomic load per route.
type expertTracker struct {
	mu     sync.Mutex
	set    map[[2]int]bool
	routed int64
	// Last routed layer + expert ids, for the live status line
	// (progress_ux.go): which experts the router just picked.
	lastLayer   int
	lastExperts []int
}

var activeExpertTracker atomic.Pointer[expertTracker]

func startExpertTracking() *expertTracker {
	tr := &expertTracker{set: map[[2]int]bool{}}
	activeExpertTracker.Store(tr)
	return tr
}

func (tr *expertTracker) stop() {
	activeExpertTracker.CompareAndSwap(tr, nil)
}

// noteRoutedExperts is called from expertFetchCache.RecordChoices,
// the single route-recording point for generic/Qwen4/DeepSeek MoE.
func noteRoutedExperts(layer int, choices []ExpertChoice) {
	if len(choices) == 0 {
		return
	}
	// Shared activity telemetry (activity.go): top + status line
	// see the routed experts even with no chat tracker installed
	// (serve / native-run).
	ids := make([]int, len(choices))
	for i, c := range choices {
		ids[i] = c.Expert
	}
	setSharedExperts(layer, ids)
	tr := activeExpertTracker.Load()
	if tr == nil {
		return
	}
	tr.mu.Lock()
	for _, c := range choices {
		tr.set[[2]int{layer, c.Expert}] = true
		tr.routed++
	}
	tr.lastLayer = layer
	tr.lastExperts = tr.lastExperts[:0]
	for _, c := range choices {
		tr.lastExperts = append(tr.lastExperts, c.Expert)
	}
	tr.mu.Unlock()
}

// lastRouted returns a copy of the most recent router choice.
func (tr *expertTracker) lastRouted() (int, []int) {
	tr.mu.Lock()
	defer tr.mu.Unlock()
	return tr.lastLayer, append([]int(nil), tr.lastExperts...)
}

// ---- backend timing-footer parsers -----------------------------------

var (
	// llama-cli single-turn footer: "[ Prompt: 123.4 t/s | Generation: 45.6 t/s ]"
	llamaFooterRe = regexp.MustCompile(`\[\s*Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s\s*\]`)
	// llama.cpp perf lines (when present): "prompt eval time = 123.45 ms / 42 tokens ( 2.94 ms per token, 340.12 tokens per second)"
	llamaPromptPerfRe = regexp.MustCompile(`prompt eval time\s*=\s*[0-9.]+\s*ms\s*/\s*(\d+)\s*tokens.*?([0-9.]+)\s*tokens per second`)
	llamaEvalPerfRe   = regexp.MustCompile(`(?m)(?:^|:\s+)eval time\s*=\s*[0-9.]+\s*ms\s*/\s*(\d+)\s*(?:runs|tokens).*?([0-9.]+)\s*tokens per second`)
	// mlx-lm footer: "Prompt: 12 tokens, 123.456 tokens-per-sec" /
	// "Generation: 34 tokens, 56.789 tokens-per-sec" / "Peak memory: 1.234 GB"
	mlxPromptRe = regexp.MustCompile(`Prompt:\s*(\d+)\s*tokens,\s*([0-9.]+)\s*tokens-per-sec`)
	mlxGenRe    = regexp.MustCompile(`Generation:\s*(\d+)\s*tokens,\s*([0-9.]+)\s*tokens-per-sec`)
	mlxPeakRe   = regexp.MustCompile(`Peak memory:\s*([0-9.]+)\s*GB`)
)

// parseLlamaTiming extracts llama.cpp's own tok/s (and token counts
// when the perf lines are present). ok=false = footer absent, the
// caller falls back to labelled estimates.
func parseLlamaTiming(output string) (backendGenStats, bool) {
	var st backendGenStats
	if m := llamaFooterRe.FindStringSubmatch(output); m != nil {
		st.PromptTokPerS, _ = strconv.ParseFloat(m[1], 64)
		st.DecodeTokPerS, _ = strconv.ParseFloat(m[2], 64)
	}
	if m := llamaPromptPerfRe.FindStringSubmatch(output); m != nil {
		st.PromptTokens, _ = strconv.Atoi(m[1])
		if st.PromptTokPerS == 0 {
			st.PromptTokPerS, _ = strconv.ParseFloat(m[2], 64)
		}
	}
	if m := llamaEvalPerfRe.FindStringSubmatch(output); m != nil {
		st.GeneratedTokens, _ = strconv.Atoi(m[1])
		if st.DecodeTokPerS == 0 {
			st.DecodeTokPerS, _ = strconv.ParseFloat(m[2], 64)
		}
	}
	ok := st.DecodeTokPerS > 0 || st.PromptTokPerS > 0 || st.PromptTokens > 0 || st.GeneratedTokens > 0
	return st, ok
}

// lastLlamaTiming carries the footer runModel (main.go) parsed out
// of the raw llama-cli output to the chat layer, which owns stats.
// Consumed (cleared) by the turn that asked for it.
var lastLlamaTiming atomic.Pointer[backendGenStats]

func recordLlamaTiming(rawOutput string) {
	if st, ok := parseLlamaTiming(rawOutput); ok {
		cp := st
		lastLlamaTiming.Store(&cp)
	} else {
		lastLlamaTiming.Store(nil)
	}
}

func takeLlamaTiming() *backendGenStats {
	return lastLlamaTiming.Swap(nil)
}

// parseMLXTiming extracts the mlx-lm footer; stripMLXFooter removes
// it (and its ===== rules) from the reply text.
func parseMLXTiming(output string) (backendGenStats, bool) {
	var st backendGenStats
	if m := mlxPromptRe.FindStringSubmatch(output); m != nil {
		st.PromptTokens, _ = strconv.Atoi(m[1])
		st.PromptTokPerS, _ = strconv.ParseFloat(m[2], 64)
	}
	if m := mlxGenRe.FindStringSubmatch(output); m != nil {
		st.GeneratedTokens, _ = strconv.Atoi(m[1])
		st.DecodeTokPerS, _ = strconv.ParseFloat(m[2], 64)
	}
	if m := mlxPeakRe.FindStringSubmatch(output); m != nil {
		gb, _ := strconv.ParseFloat(m[1], 64)
		st.PeakMemoryBytes = int64(gb * 1e9)
	}
	ok := st.GeneratedTokens > 0 || st.DecodeTokPerS > 0
	return st, ok
}

func stripMLXFooter(output string) string {
	idx := strings.Index(output, "\nPrompt:")
	if idx < 0 || !mlxPromptRe.MatchString(output[idx:]) {
		return strings.TrimSpace(output)
	}
	text := output[:idx]
	// Drop the ===== rule lines mlx-lm prints around the reply.
	var lines []string
	for _, l := range strings.Split(text, "\n") {
		if strings.Trim(l, "=") == "" && len(strings.TrimSpace(l)) >= 3 {
			continue
		}
		lines = append(lines, l)
	}
	return strings.TrimSpace(strings.Join(lines, "\n"))
}

// ---- formatting --------------------------------------------------------

func fmtBytes(n int64) string {
	switch {
	case n < 1024:
		return fmt.Sprintf("%d B", n)
	case n < 1024*1024:
		return fmt.Sprintf("%.1f KiB", float64(n)/1024)
	case n < 1024*1024*1024:
		return fmt.Sprintf("%.1f MiB", float64(n)/(1024*1024))
	default:
		return fmt.Sprintf("%.2f GiB", float64(n)/(1024*1024*1024))
	}
}

func fmtDur(d time.Duration) string {
	if d < time.Second {
		return fmt.Sprintf("%d ms", d.Milliseconds())
	}
	return fmt.Sprintf("%.2f s", d.Seconds())
}

func estMark(estimated bool) string {
	if estimated {
		return " (est.)"
	}
	return ""
}

// formatTurnStats renders one response's block. Every unknown is
// "n/d", every estimate is labelled.
func formatTurnStats(t *turnStats) string {
	var b strings.Builder
	fmt.Fprintf(&b, "stats: engine=%s model=%s context=%d kv=%s\n", t.Engine, t.Model, t.ContextTokens, t.KVType)
	ttft := "n/d (backend not streamed)"
	if t.TTFTKnown {
		ttft = fmtDur(t.TTFT)
	}
	decode := "n/d"
	if t.DecodeKnown {
		decode = fmt.Sprintf("%.2f tok/s%s", t.DecodeTokPerS, estMark(t.DecodeEstimated))
	}
	totalRate := "n/d"
	if v, ok := t.totalTokPerS(); ok {
		totalRate = fmt.Sprintf("%.2f tok/s%s", v, estMark(t.GeneratedEstimated))
	}
	promptRate := ""
	if t.PromptTokPerSKnown {
		promptRate = fmt.Sprintf(" prompt_rate=%.2f tok/s", t.PromptTokPerS)
	}
	fmt.Fprintf(&b, "  ttft=%s total=%s decode=%s overall=%s%s\n", ttft, fmtDur(t.Total), decode, totalRate, promptRate)
	fmt.Fprintf(&b, "  tokens: prompt=%d%s generated=%d%s\n",
		t.PromptTokens, estMark(t.PromptEstimated), t.GeneratedTokens, estMark(t.GeneratedEstimated))
	b.WriteString(formatTimeSplit(t.Total, t.IOKnown, t.IOWall, t.NetworkWait, t.SSDWait, t.LocalWait, t.GateWait))
	if t.RSSBytes > 0 || t.PeakRSSBytes > 0 {
		fmt.Fprintf(&b, "  ram: rss=%s peak_rss=%s\n", fmtBytes(t.RSSBytes), fmtBytes(t.PeakRSSBytes))
	} else {
		fmt.Fprintf(&b, "  ram: rss=n/d (no /proc on %s) heap_alloc=%s\n", runtime.GOOS, fmtBytes(int64(t.HeapAlloc)))
	}
	if t.BackendPeakBytes > 0 {
		fmt.Fprintf(&b, "  backend peak_memory=%s (reported by mlx-lm)\n", fmtBytes(t.BackendPeakBytes))
	}
	b.WriteString(formatCacheLine(t.Cache, t.CacheKnown, t.GeneratedTokens))
	if t.ExpertsKnown {
		fmt.Fprintf(&b, "  experts: unique=%d routed_recorded=%d\n", t.ExpertsUnique, t.ExpertsRouted)
	} else {
		b.WriteString("  experts: n/d (no MoE routes recorded)\n")
	}
	if t.RouteStatus != "" {
		fmt.Fprintf(&b, "  index: %s\n", t.RouteStatus)
	}
	if t.Err != "" {
		fmt.Fprintf(&b, "  error: %s\n", t.Err)
	}
	b.WriteString(t.PerfReport)
	return b.String()
}

func formatCacheLine(d cacheDelta, known bool, generatedTokens int) string {
	if !known {
		return "  cache/cdn: n/d (weights not served by the LightLlama fetch cache)\n"
	}
	rate := "n/d"
	if v, ok := d.hitRate(); ok {
		rate = fmt.Sprintf("%.1f%%", v*100)
	}
	prefetch := "n/d"
	if d.PrefetchFetches+d.PrefetchUsed+d.PrefetchWasted > 0 {
		prefetch = fmt.Sprintf("fetches=%d bytes=%s used=%d (%s) wasted=%d (%s) ram_admitted=%d (%s)",
			d.PrefetchFetches, fmtBytes(d.PrefetchBytes),
			d.PrefetchUsed, fmtBytes(d.PrefetchUsedBytes),
			d.PrefetchWasted, fmtBytes(d.PrefetchWastedBytes),
			d.PrefetchRAMAdmitted, fmtBytes(d.PrefetchRAMBytes))
	}
	// CDN cost per generated token: the cold/warm discriminator
	// (warm turns trend to 0; cold MoE decode is MBs per token).
	cdnPerToken := "n/d"
	if generatedTokens > 0 {
		cdnPerToken = fmt.Sprintf("%.3f MB/token", float64(d.CDNBytes)/1e6/float64(generatedTokens))
	}
	predict := "n/d"
	if d.PredictTotal > 0 {
		predict = fmt.Sprintf("%d/%d predicted routed", d.PredictHits, d.PredictTotal)
	}
	return fmt.Sprintf("  cache: hit=%d (ram=%d ssd=%d local=%d) miss=%d deduped=%d hit_rate=%s served=%s\n"+
		"  cdn: bytes=%s fetches=%d requests=%d errors=%d %s\n"+
		"  prefetch: %s\n  predictor: %s\n",
		d.Hits, d.MemHits, d.SSDHits, d.LocalHits, d.Misses, d.Deduped, rate, fmtBytes(d.ServedBytes),
		fmtBytes(d.CDNBytes), d.CDNFetches, d.CDNRequests, d.Errors, cdnPerToken,
		prefetch, predict)
}

// formatSessionStats renders the /stats view: last response + the
// whole session aggregate.
func formatSessionStats(s *sessionStats) string {
	if s == nil || s.Turns == 0 || s.Last == nil {
		return "stats: no responses yet in this session (ask something first, then /stats)\n"
	}
	var b strings.Builder
	b.WriteString("last response:\n")
	b.WriteString(formatTurnStats(s.Last))
	engines := make([]string, 0, len(s.Engines))
	for e := range s.Engines {
		engines = append(engines, e)
	}
	sort.Strings(engines)
	parts := make([]string, 0, len(engines))
	for _, e := range engines {
		parts = append(parts, fmt.Sprintf("%s×%d", e, s.Engines[e]))
	}
	ttft := "n/d"
	if s.TTFTCount > 0 {
		ttft = fmtDur(s.TTFTSum/time.Duration(s.TTFTCount)) + " avg"
	}
	overall := "n/d"
	if s.GeneratedTokens > 0 && s.Total > 0 {
		overall = fmt.Sprintf("%.2f tok/s%s", float64(s.GeneratedTokens)/s.Total.Seconds(), estMark(s.AnyEstimated))
	}
	peak := "n/d"
	if s.PeakRSSBytes > 0 {
		peak = fmtBytes(s.PeakRSSBytes)
	}
	fmt.Fprintf(&b, "session: turns=%d engines=[%s] total=%s ttft=%s overall=%s peak_rss=%s\n",
		s.Turns, strings.Join(parts, ", "), fmtDur(s.Total), ttft, overall, peak)
	fmt.Fprintf(&b, "  tokens: prompt=%d generated=%d%s\n",
		s.PromptTokens, s.GeneratedTokens, estMark(s.AnyEstimated))
	b.WriteString(formatTimeSplit(s.Total, s.IOKnown, s.IOWall, s.NetworkWait, s.SSDWait, s.LocalWait, s.GateWait))
	b.WriteString(formatCacheLine(s.Cache, s.CacheKnown, s.GeneratedTokens))
	if len(s.expertSet) > 0 {
		fmt.Fprintf(&b, "  experts: unique=%d routed_recorded=%d\n", len(s.expertSet), s.ExpertsRouted)
	} else {
		b.WriteString("  experts: n/d (no MoE routes recorded)\n")
	}
	return b.String()
}
