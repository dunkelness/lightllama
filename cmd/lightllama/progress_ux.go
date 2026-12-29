package main

// Live one-line progress UX for `run` / agent / `pull` / `update`.
//
// A giant cold MoE can spend minutes before the first token; the
// old UX was either silence (run) or a repeated "waiting first
// token" line every few seconds (agent). This file renders ONE
// terminal line, redrawn in place (\r + clear-to-EOL) a few times
// a second, carrying the real measured state the engine already
// publishes for `lightllama top`: phase (loading / prefill /
// decode, plus whether weight IO is coming from CDN or cache),
// a progress bar, layer x/total, the experts the router just
// picked, the chunk being fetched/read (tensor/expert/source/
// inflight, activity.go — the same shared telemetry `top`
// publishes), token counts, cache hit rate, CDN bytes/rate,
// elapsed, ETA and tok/s. Nothing is invented: unknown values are omitted,
// never faked (same honesty rule as top/chat_stats).
//
// The line only exists on a real terminal. Pipes, redirects and
// tests (io.Writer buffers) get no \r spam and no repeated
// waiting lines at all; permanent lines (agent step/tool/TTFT,
// pull/update summaries) still print normally. Controls:
// LIGHTLLAMA_STATUS=0|off disables it, =1|on forces it (e.g. to
// demo in a pipe), TERM=dumb disables it. Debug mode
// (--verbose//debug) keeps its per-token technical logs instead,
// so the two never fight over stderr.

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

// statusLineEnabled decides whether w gets the in-place line.
func statusLineEnabled(w io.Writer) bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("LIGHTLLAMA_STATUS"))) {
	case "0", "off", "false", "no":
		return false
	case "1", "on", "true", "yes", "force":
		return true
	}
	if os.Getenv("TERM") == "dumb" {
		return false
	}
	f, ok := w.(*os.File)
	if !ok {
		return false
	}
	st, err := f.Stat()
	return err == nil && st.Mode()&os.ModeCharDevice != 0
}

func statusLineWidth(w io.Writer) int {
	if f, ok := w.(*os.File); ok {
		if width := terminalWidth(f); width >= 40 {
			return width
		}
	}
	if v := strings.TrimSpace(os.Getenv("COLUMNS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 40 {
			return n
		}
	}
	return 100
}

// statusLine is the single redrawn terminal line. All methods are
// safe for concurrent use (ticker goroutine + engine callbacks).
type statusLine struct {
	mu    sync.Mutex
	w     io.Writer
	tty   bool
	width int
	shown bool
	last  string
}

func newStatusLine(w io.Writer) *statusLine {
	return &statusLine{w: w, tty: statusLineEnabled(w), width: statusLineWidth(w)}
}

func (s *statusLine) enabled() bool { return s != nil && s.tty }

// render redraws the line in place. Identical consecutive frames
// are dropped so a stalled phase costs no terminal IO.
func (s *statusLine) render(line string) {
	if !s.enabled() {
		return
	}
	line = truncateStatusRunes(line, s.width-1)
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.shown && line == s.last {
		return
	}
	fmt.Fprintf(s.w, "\r\x1b[2K%s", line)
	s.shown, s.last = true, line
}

// clear erases the line, leaving the cursor at column 0.
func (s *statusLine) clear() {
	if !s.enabled() {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.shown {
		fmt.Fprint(s.w, "\r\x1b[2K")
		s.shown, s.last = false, ""
	}
}

// printf prints a permanent line above the live one: clear, print,
// and let the next render redraw below it. On a non-terminal it is
// a plain Fprintf, so logs keep every permanent line exactly once.
func (s *statusLine) printf(format string, args ...any) {
	if s == nil {
		return
	}
	s.clear()
	fmt.Fprintf(s.w, format, args...)
}

func truncateStatusRunes(s string, max int) string {
	if max <= 0 {
		return ""
	}
	r := []rune(s)
	if len(r) <= max {
		return s
	}
	if max == 1 {
		return "…"
	}
	return string(r[:max-1]) + "…"
}

var spinnerFrames = []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}

func spinner(tick int) string {
	return spinnerFrames[((tick%len(spinnerFrames))+len(spinnerFrames))%len(spinnerFrames)]
}

// progressBar renders "[████░░░░]". frac in [0,1] is determinate;
// frac < 0 is indeterminate: a 3-cell window sweeps the bar so a
// phase with no known total (loading, external backend) still
// visibly moves without claiming a percentage.
func progressBar(frac float64, width, tick int) string {
	if width <= 0 {
		width = 16
	}
	cells := make([]rune, width)
	for i := range cells {
		cells[i] = '░'
	}
	if frac < 0 {
		start := ((tick % (width + 2)) + width + 2) % (width + 2)
		for i := 0; i < 3; i++ {
			if pos := start + i - 1; pos >= 0 && pos < width {
				cells[pos] = '█'
			}
		}
	} else {
		if frac > 1 {
			frac = 1
		}
		filled := int(frac*float64(width) + 0.5)
		for i := 0; i < filled; i++ {
			cells[i] = '█'
		}
	}
	return "[" + string(cells) + "]"
}

// formatElapsed is the compact clock for the status line: 3s,
// 1m05s, 1h02m. Sub-second shows 0s (the spinner shows life).
func formatElapsed(d time.Duration) string {
	if d < 0 {
		d = 0
	}
	sec := int(d.Seconds())
	switch {
	case sec < 60:
		return fmt.Sprintf("%ds", sec)
	case sec < 3600:
		return fmt.Sprintf("%dm%02ds", sec/60, sec%60)
	default:
		return fmt.Sprintf("%dh%02dm", sec/3600, (sec%3600)/60)
	}
}

// liveStatus drives one statusLine from a ticker until Stop.
// render(tick) builds the frame; it runs on the ticker goroutine
// and must be cheap and lock-safe (telemetry copies are).
type liveStatus struct {
	line     *statusLine
	stop     chan struct{}
	done     chan struct{}
	stopOnce sync.Once
}

func startLiveStatus(w io.Writer, interval time.Duration, render func(tick int) string) *liveStatus {
	l := &liveStatus{line: newStatusLine(w), stop: make(chan struct{}), done: make(chan struct{})}
	if !l.line.enabled() {
		close(l.done)
		return l
	}
	if interval <= 0 {
		interval = 200 * time.Millisecond
	}
	go func() {
		defer close(l.done)
		tick := 0
		l.line.render(render(tick))
		t := time.NewTicker(interval)
		defer t.Stop()
		for {
			select {
			case <-l.stop:
				return
			case <-t.C:
				tick++
				l.line.render(render(tick))
			}
		}
	}()
	return l
}

// Stop ends the ticker and erases the line. Idempotent.
func (l *liveStatus) Stop() {
	if l == nil {
		return
	}
	l.stopOnce.Do(func() {
		if l.line.enabled() {
			close(l.stop)
		}
		<-l.done
		l.line.clear()
	})
}

// Printf prints a permanent line above the live one (see
// statusLine.printf). Safe after Stop.
func (l *liveStatus) Printf(format string, args ...any) {
	if l == nil {
		return
	}
	l.line.printf(format, args...)
}

func (l *liveStatus) enabled() bool { return l != nil && l.line.enabled() }

// ---- generation status (run / agent) -----------------------------------

// genStatusInput is one frame of generation progress. Zero/-1
// values mean "not measured" and are omitted from the line.
type genStatusInput struct {
	Prefix        string // e.g. "[agent] step 2/20"; "" for plain run
	Model         string
	Phase         string // loading|prefill|decode|generating|idle|...
	IOPhase       string // "CDN" | "cache" | "" (weight IO right now)
	Frac          float64
	Layer         int // 0-based, -1 unknown
	Layers        int
	PromptPos     int
	PromptTokens  int
	Generated     int
	MaxNew        int
	Experts       []int  // last routed expert ids (this layer)
	Chunk         string // current/last chunk, formatChunkActivity (activity.go)
	CacheHits     int64  // this turn
	CacheMisses   int64  // this turn
	CDNBytes      int64  // this turn
	CDNRateBps    float64
	Elapsed       time.Duration
	ETA           time.Duration
	ETAKnown      bool
	TokPerS       float64
	TokKnown      bool
	RecentTokPerS float64
	RecentKnown   bool
}

// formatGenStatus renders one frame, e.g.:
//
//	[agent] step 2/20 ⠹ qwen4:35b-a3b prefill/CDN [█████░░░░░] 42%
//	layer 12/40 prompt 30/72 experts[3,7,9] cache 94% cdn 340MiB
//	@2.1MiB/s elapsed 1m05s ETA 1m20s
//
// (one physical line; wrapped here for the comment).
func formatGenStatus(in genStatusInput, tick int) string {
	var b strings.Builder
	if in.Prefix != "" {
		b.WriteString(in.Prefix)
		b.WriteByte(' ')
	}
	b.WriteString(spinner(tick))
	b.WriteByte(' ')
	if in.RecentKnown && in.RecentTokPerS > 0 {
		fmt.Fprintf(&b, "%.2f tok/s now ", in.RecentTokPerS)
	}
	if in.TokKnown && in.TokPerS > 0 {
		fmt.Fprintf(&b, "%.2f tok/s avg ", in.TokPerS)
	}
	if in.Model != "" {
		b.WriteString(in.Model)
		b.WriteByte(' ')
	}
	phase := in.Phase
	if phase == "" {
		phase = "loading"
	}
	b.WriteString(phase)
	if in.IOPhase != "" {
		b.WriteByte('/')
		b.WriteString(in.IOPhase)
	}
	b.WriteByte(' ')
	b.WriteString(progressBar(in.Frac, 16, tick))
	if in.Frac >= 0 {
		fmt.Fprintf(&b, " %.0f%%", min(in.Frac, 1)*100)
	}
	if in.Layers > 0 && in.Layer >= 0 {
		fmt.Fprintf(&b, " layer %d/%d", in.Layer+1, in.Layers)
	}
	switch phase {
	case "prefill":
		if in.PromptTokens > 0 {
			fmt.Fprintf(&b, " prompt %d/%d", in.PromptPos, in.PromptTokens)
		}
	case "decode", "generating":
		if in.MaxNew > 0 {
			fmt.Fprintf(&b, " token %d/%d", in.Generated, in.MaxNew)
		} else if in.Generated > 0 {
			fmt.Fprintf(&b, " token %d", in.Generated)
		}
	}
	if len(in.Experts) > 0 {
		ids := in.Experts
		if len(ids) > 8 {
			ids = ids[:8]
		}
		parts := make([]string, len(ids))
		for i, id := range ids {
			parts[i] = strconv.Itoa(id)
		}
		fmt.Fprintf(&b, " experts[%s]", strings.Join(parts, ","))
		if len(in.Experts) > len(ids) {
			b.WriteString("+")
		}
	}
	if in.Chunk != "" {
		b.WriteByte(' ')
		b.WriteString(in.Chunk)
	}
	if total := in.CacheHits + in.CacheMisses; total > 0 {
		fmt.Fprintf(&b, " cache %.0f%% (%d✓/%d)", float64(in.CacheHits)/float64(total)*100, in.CacheHits, in.CacheMisses)
	}
	if in.CDNBytes > 0 {
		fmt.Fprintf(&b, " cdn %s", formatBytes(in.CDNBytes))
		if in.CDNRateBps > 0 {
			fmt.Fprintf(&b, " @%s/s", formatBytes(int64(in.CDNRateBps)))
		}
	}
	fmt.Fprintf(&b, " elapsed %s", formatElapsed(in.Elapsed))
	if in.ETAKnown {
		fmt.Fprintf(&b, " ETA %s", formatElapsed(in.ETA))
	}
	return b.String()
}

// genProgressFrac derives the bar fraction from the phase counters:
// prefill counts prompt positions (the running chunk counts
// layer-by-layer), decode counts generated/maxNew. Anything else
// is indeterminate (-1) rather than a made-up percentage.
func genProgressFrac(phase string, promptPos, promptChunk, promptTokens, layer, layers, generated, maxNew int) float64 {
	switch phase {
	case "prefill":
		if promptTokens <= 0 {
			return -1
		}
		done := float64(promptPos)
		if promptChunk > 0 && layers > 0 && layer >= 0 {
			done += float64(promptChunk) * float64(layer) / float64(layers)
		}
		return done / float64(promptTokens)
	case "decode":
		if maxNew <= 0 {
			return -1
		}
		return float64(generated) / float64(maxNew)
	}
	return -1
}

// telemetryStateCopy snapshots the in-process activity state (the
// same fields `top` publishes) without holding the lock.
func telemetryStateCopy() telemetryState {
	telState.mu.Lock()
	defer telState.mu.Unlock()
	return telemetryState{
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
}

// telemetryResetActivity marks a new turn as loading with no stale
// layer/token counters from the previous reply.
func telemetryResetActivity() {
	telState.mu.Lock()
	defer telState.mu.Unlock()
	telState.layer = -1
	telState.promptPos, telState.promptChunk, telState.generated = 0, 0, 0
	telState.genStart = time.Time{}
	telState.firstToken = time.Time{}
	telState.lastToken = time.Time{}
	telState.tokenTimes = [8]time.Time{}
	telState.lastTokPerS = 0
	telemetrySetPhaseLocked(telState, "loading")
	clearSharedTurnActivity() // stale chunk/experts from last turn
}

// genStatusTracker builds frames for one chat turn from live
// telemetry + fetch-cache deltas since the turn started.
type genStatusTracker struct {
	prefix      string
	model       string
	start       time.Time
	cacheBefore fetchCacheMetrics
}

func (t *genStatusTracker) frame(tick int) string {
	now := time.Now()
	st := telemetryStateCopy()
	in := genStatusInput{
		Prefix: t.prefix, Model: t.model, Phase: st.phase,
		Layer: st.layer, Layers: st.layers,
		PromptPos: st.promptPos, PromptTokens: st.promptTokens,
		Generated: st.generated, MaxNew: st.maxNew,
		Elapsed: now.Sub(t.start),
		Frac: genProgressFrac(st.phase, st.promptPos, st.promptChunk,
			st.promptTokens, st.layer, st.layers, st.generated, st.maxNew),
	}
	if rate, ok := st.tokPerSLocked(now); ok {
		in.TokPerS, in.TokKnown = rate, true
	}
	if rate, ok := st.recentTokPerSLocked(now); ok {
		in.RecentTokPerS, in.RecentKnown = rate, true
	}
	if eta, ok := st.etaLocked(now); ok {
		in.ETA, in.ETAKnown = time.Duration(eta*float64(time.Second)), true
	}
	// Experts + chunk from the shared activity telemetry (the
	// same record `top` publishes); the per-turn tracker is the
	// fallback for routes recorded before this frame existed.
	_, chunk, _, experts := sharedActivitySnapshot(now)
	in.Experts = experts
	if len(in.Experts) == 0 {
		if tr := activeExpertTracker.Load(); tr != nil {
			_, in.Experts = tr.lastRouted()
		}
	}
	in.Chunk = formatChunkActivity(chunk)
	// Weight IO right now: CDN subranges in flight/waiting beat the
	// cumulative cache story; a turn served so far with zero misses
	// is honestly "cache". Otherwise no IO label (compute).
	cdnInFlight, cdnWaiting := 0, 0
	if gate := globalCDNGate.Load(); gate != nil {
		gate.mu.Lock()
		cdnInFlight = gate.inDemand + gate.inPrefetch
		cdnWaiting = gate.waitDemand
		gate.mu.Unlock()
	}
	if c := existingDefaultFetchCache(filepath.Join(home(), "cache", "chunks")); c != nil {
		m := c.Metrics()
		in.CacheHits = max64(m.Hits-t.cacheBefore.Hits, 0)
		in.CacheMisses = max64(m.Misses-t.cacheBefore.Misses, 0)
		in.CDNBytes = max64(m.CDNBytes-t.cacheBefore.CDNBytes, 0)
	}
	switch {
	case cdnInFlight > 0 || cdnWaiting > 0:
		in.IOPhase = "CDN"
		if bps := cdnFetchMetricsSnapshot().ThroughputBps; bps > 0 {
			in.CDNRateBps = float64(bps)
		} else if in.CDNBytes > 0 && in.Elapsed > 0 {
			in.CDNRateBps = float64(in.CDNBytes) / in.Elapsed.Seconds()
		}
	case in.CacheHits > 0 && in.CacheMisses == 0:
		in.IOPhase = "cache"
	}
	return formatGenStatus(in, tick)
}

// ---- byte-download status (update) -------------------------------------

// formatDownloadStatus renders one download frame; total <= 0 is
// indeterminate (no percentage/ETA invented).
func formatDownloadStatus(label string, done, total int64, elapsed time.Duration, tick int) string {
	frac := -1.0
	if total > 0 {
		frac = float64(done) / float64(total)
	}
	var b strings.Builder
	fmt.Fprintf(&b, "%s %s %s", spinner(tick), label, progressBar(frac, 20, tick))
	if total > 0 {
		fmt.Fprintf(&b, " %.0f%% %s/%s", min(frac, 1)*100, formatBytes(done), formatBytes(total))
	} else {
		fmt.Fprintf(&b, " %s", formatBytes(done))
	}
	if elapsed > 0 && done > 0 {
		rate := float64(done) / elapsed.Seconds()
		fmt.Fprintf(&b, " @%s/s", formatBytes(int64(rate)))
		if total > done && rate > 0 {
			fmt.Fprintf(&b, " ETA %s", formatElapsed(time.Duration(float64(total-done)/rate)*time.Second))
		}
	}
	fmt.Fprintf(&b, " elapsed %s", formatElapsed(elapsed))
	return b.String()
}

// downloadProgress adapts a byte-count callback to a liveStatus:
// the HTTP reader reports (done,total), a ticker renders. Stop
// erases the line so the permanent result line prints cleanly.
type downloadProgress struct {
	live  *liveStatus
	mu    sync.Mutex
	done  int64
	total int64
	start time.Time
}

func startDownloadProgress(w io.Writer, label string) *downloadProgress {
	d := &downloadProgress{start: time.Now()}
	d.live = startLiveStatus(w, 150*time.Millisecond, func(tick int) string {
		d.mu.Lock()
		done, total := d.done, d.total
		d.mu.Unlock()
		return formatDownloadStatus(label, done, total, time.Since(d.start), tick)
	})
	return d
}

func (d *downloadProgress) report(done, total int64) {
	d.mu.Lock()
	d.done, d.total = done, total
	d.mu.Unlock()
}

func (d *downloadProgress) Stop() { d.live.Stop() }
func (d *downloadProgress) enabled() bool {
	return d != nil && d.live.enabled()
}
