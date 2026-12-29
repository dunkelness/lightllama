package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

func writeSnapshotFile(t *testing.T, dir string, snap telemetrySnapshot) string {
	t.Helper()
	data, err := json.Marshal(snap)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, strconv.Itoa(snap.PID)+".json")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func sampleSnapshot(now time.Time) telemetrySnapshot {
	cpu := 250.0
	sysCPU := 42.0
	tok := 1.5
	eta := 90.0
	return telemetrySnapshot{
		Schema: telemetrySchema, PID: 4242, Command: "run",
		StartedAt: now.Add(-time.Minute), UpdatedAt: now,
		PublishIntervalMs: 1000,
		Model: telemetryModel{Name: "qwen4:35b-a3b", Kind: "moe",
			Architecture: "qwen4exp", Engine: "native",
			SizeBytesEst: 21_270_000_000, Layers: 40},
		Activity: telemetryActivity{Phase: "decode", Layer: 17, Layers: 40,
			PromptTokens: 152, PromptPos: 152, GeneratedTokens: 12,
			MaxNew: 512, ContextTokens: 8192, ActiveRequests: 1,
			PhaseElapsedS: 8, GenerationElapsed: 40, TokPerS: &tok, ETAS: &eta},
		CDN: telemetryCDN{Bytes: 300 << 20, Requests: 900, RequestBytes: 310 << 20,
			RateBps: 2.5e6, EWMAbps: 2_000_000, InFlight: 16,
			InFlightDemand: 10, InFlightPrefetch: 6,
			WaitingDemand: 3, GateCapacity: 32, GateWaitPrefetchMs: 40},
		Cache: telemetryCache{Known: true, Hits: 800, MemHits: 100,
			SSDHits: 650, LocalHits: 50, Misses: 200, Deduped: 10,
			HitRate: 0.802, Entries: 5000, StoredBytes: 5 << 30,
			BudgetBytes: 32 << 30, MemStored: 1 << 30, MemBudget: 2 << 30,
			ServedBytes: 6 << 30, HitBytes: 5 << 30, MemEntries: 700},
		Prefetch: telemetryPrefetch{Fetches: 300, Bytes: 1 << 30, Used: 240, Wasted: 40,
			InFlightBytes: 64 << 20, InFlightBudget: 256 << 20, Queued: 5,
			InFlightCalls: 20, AlreadyCached: 12, Skipped: 3},
		Predictor: telemetryPredictor{Hits: 240, Total: 300, Actual: 320, Precision: 0.8, Recall: 0.75,
			RetentionPromoted: 50, RetentionDemoted: 20, RetentionEvicted: 5},
		Index:   telemetryIndex{Known: true, Status: "loaded", Entries: 60000, FileBytes: 40 << 20, RAMBytesEst: 90 << 20, DeepBytes: 70 << 20},
		Process: telemetryProcess{RSSBytes: 3 << 30, PeakRSSBytes: 4 << 30, HeapAlloc: 2 << 30, HeapSys: 3 << 30, Goroutines: 80, Threads: 42, CPUSeconds: 120, CPUPercent: &cpu},
		System: telemetrySystem{CPUs: 8, CPUPercent: &sysCPU,
			CPUCoresPercent: []float64{10, 20, 30, 40, 95, 60, 70, 80},
			Load1:           ptrFloat(2.5), Load5: ptrFloat(2.0), Load15: ptrFloat(1.5),
			UptimeS: 90061, MemTotal: 16 << 30, MemAvailable: 6 << 30,
			MemFree: 2 << 30, MemCached: 3 << 30, MemBuffers: 512 << 20,
			SwapTotal: 4 << 30, SwapUsed: 1 << 30},
		Disk: telemetryDisk{Known: true, FreeBytes: 50 << 30, TotalBytes: 250 << 30, ReserveBytes: 1 << 30, CacheStored: 5 << 30, NeededUpperBound: 16 << 30},
	}
}

func TestParseTopArgs(t *testing.T) {
	opts, err := parseTopArgs([]string{"--once", "--json", "--interval", "500ms", "--pid=42"})
	if err != nil {
		t.Fatal(err)
	}
	if !opts.once || !opts.json || opts.interval != 500*time.Millisecond || opts.pid != 42 {
		t.Fatalf("opts=%+v", opts)
	}
	if opts, err = parseTopArgs([]string{"-d", "2"}); err != nil || opts.interval != 2*time.Second {
		t.Fatalf("plain seconds: opts=%+v err=%v", opts, err)
	}
	for _, bad := range [][]string{
		{"--bogus"}, {"--interval"}, {"--interval", "1ms"},
		{"--interval", "61s"}, {"--interval", "soon"},
		{"--pid", "0"}, {"--pid", "-3"}, {"--pid", "x"}, {"run"},
	} {
		if _, err := parseTopArgs(bad); err == nil {
			t.Fatalf("parseTopArgs(%v) should fail", bad)
		}
	}
}

func TestReadTelemetrySnapshotsValidation(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	good := sampleSnapshot(now)
	writeSnapshotFile(t, dir, good)

	stale := sampleSnapshot(now.Add(-time.Minute))
	stale.PID = 4243
	writeSnapshotFile(t, dir, stale)

	corpse := sampleSnapshot(now.Add(-2 * time.Hour))
	corpse.PID = 4244
	corpsePath := writeSnapshotFile(t, dir, corpse)

	// pid mismatch, bad schema, torn JSON, symlink, oversized: ignored.
	mismatch := sampleSnapshot(now)
	mismatch.PID = 9999
	data, _ := json.Marshal(mismatch)
	_ = os.WriteFile(filepath.Join(dir, "4245.json"), data, 0o600)
	badSchema := sampleSnapshot(now)
	badSchema.PID, badSchema.Schema = 4246, 99
	writeSnapshotFile(t, dir, badSchema)
	_ = os.WriteFile(filepath.Join(dir, "4247.json"), []byte("{torn"), 0o600)
	_ = os.Symlink(filepath.Join(dir, "4242.json"), filepath.Join(dir, "4248.json"))
	_ = os.WriteFile(filepath.Join(dir, "4249.json"),
		bytes.Repeat([]byte("x"), telemetryMaxFileBytes+1), 0o600)
	_ = os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("hi"), 0o600)

	snaps := readTelemetrySnapshots(dir, now)
	if len(snaps) != 2 {
		t.Fatalf("got %d snapshots, want 2: %+v", len(snaps), snaps)
	}
	if snaps[0].PID != 4242 || snaps[0].Stale {
		t.Fatalf("live first: %+v", snaps[0])
	}
	if snaps[1].PID != 4243 || !snaps[1].Stale {
		t.Fatalf("stale second: %+v", snaps[1])
	}
	if _, err := os.Stat(corpsePath); !os.IsNotExist(err) {
		t.Fatalf("corpse snapshot should be removed, stat err=%v", err)
	}
}

func TestSnapshotSanitization(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	snap := sampleSnapshot(now)
	snap.Model.Name = "evil\x1b[2Jmodel\x07"
	snap.Command = "run\x1b]8;;http://x\x07"
	writeSnapshotFile(t, dir, snap)
	snaps := readTelemetrySnapshots(dir, now)
	if len(snaps) != 1 {
		t.Fatalf("snaps=%d", len(snaps))
	}
	frame := renderTopFrame(snaps, now)
	if strings.Contains(frame, "\x1b") || strings.Contains(frame, "\x07") {
		t.Fatalf("frame contains terminal escapes from publisher data:\n%q", frame)
	}
	if !strings.Contains(frame, "evil[2Jmodel") {
		t.Fatalf("sanitized name missing:\n%s", frame)
	}
}

func TestRenderTopFrame(t *testing.T) {
	now := time.Now()
	frame := renderTopFrame([]telemetrySnapshot{sampleSnapshot(now)}, now)
	for _, want := range []string{
		"pid=4242", "model=qwen4:35b-a3b", "phase=decode", "layer=18/40",
		"token=12/512", "2.5 MB/s", "hit_rate=80.2%", "precision=80.0%",
		"recall=75.0%", "eta 1m30s", "1.50 tok/s", "index loaded",
		"entries=60000", "cpu=250%", "needed<=", "waiting_demand=3",
		"queued=5", "swap",
	} {
		if !strings.Contains(frame, want) {
			t.Fatalf("frame missing %q:\n%s", want, frame)
		}
	}
	empty := renderTopFrame(nil, now)
	if !strings.Contains(empty, "no LightLlama process") ||
		!strings.Contains(empty, "lightllama serve") {
		t.Fatalf("empty frame should explain how to start one:\n%s", empty)
	}
}

func TestTopOnceJSONAndText(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	writeSnapshotFile(t, dir, sampleSnapshot(now))

	var out bytes.Buffer
	if err := runTop(topOptions{once: true, json: true, interval: time.Second},
		&out, nil, false, dir); err != nil {
		t.Fatal(err)
	}
	var payload struct {
		Schema    int                 `json:"schema"`
		Processes []telemetrySnapshot `json:"processes"`
	}
	if err := json.Unmarshal(out.Bytes(), &payload); err != nil {
		t.Fatalf("json: %v\n%s", err, out.String())
	}
	if payload.Schema != telemetrySchema || len(payload.Processes) != 1 ||
		payload.Processes[0].Activity.Layer != 17 ||
		payload.Processes[0].CDN.RateBps != 2.5e6 {
		t.Fatalf("payload=%+v", payload)
	}

	out.Reset()
	if err := runTop(topOptions{once: true, interval: time.Second, pid: 4242},
		&out, nil, false, dir); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "LightLlama top") {
		t.Fatalf("text frame:\n%s", out.String())
	}

	// No process: text --once is an error, JSON is an empty list.
	emptyDir := t.TempDir()
	out.Reset()
	if err := runTop(topOptions{once: true, interval: time.Second},
		&out, nil, false, emptyDir); err == nil {
		t.Fatal("text --once with no process should error")
	}
	out.Reset()
	if err := runTop(topOptions{once: true, json: true, interval: time.Second},
		&out, nil, false, emptyDir); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), `"processes":[]`) {
		t.Fatalf("empty json: %s", out.String())
	}
}

func TestTopTUIFrameAndQuit(t *testing.T) {
	dir := t.TempDir()
	writeSnapshotFile(t, dir, sampleSnapshot(time.Now()))
	var out bytes.Buffer
	// 'q' on stdin quits after the first frame.
	err := runTop(topOptions{interval: 100 * time.Millisecond},
		&out, strings.NewReader("q\n"), true, dir)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "\x1b[H\x1b[2J") ||
		!strings.Contains(out.String(), "LightLlama top") {
		t.Fatalf("tui output missing ANSI frame:\n%q", out.String())
	}
}

func TestPublisherWritesSafeSnapshot(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)
	t.Setenv("LIGHTLLAMA_TOP_INTERVAL_MS", "250")

	// Simulate a generation in progress.
	finish := telemetryBeginGeneration(
		Model{Name: "qwen4:35b-a3b", Kind: "moe", SizeGB: 21.27,
			URL: "https://example.invalid/model.gguf?token=SECRET"},
		"native", 152, 512, 8192)
	telemetrySetLayers(40)
	telemetrySetPrefill(100, 32)
	telemetrySetLayer(17, 40)
	telemetryToken()
	defer finish()

	stop := startTelemetryPublisher("run")
	path := filepath.Join(homeDir, "telemetry", strconv.Itoa(os.Getpid())+".json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("snapshot not published immediately: %v", err)
	}
	if strings.Contains(string(data), "SECRET") ||
		strings.Contains(string(data), "example.invalid") {
		t.Fatalf("snapshot leaks model URL:\n%s", data)
	}
	fi, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != 0o600 {
		t.Fatalf("snapshot perm=%o, want 600", fi.Mode().Perm())
	}
	if di, err := os.Stat(filepath.Join(homeDir, "telemetry")); err != nil ||
		di.Mode().Perm() != 0o700 {
		t.Fatalf("telemetry dir perm: %v %v", di, err)
	}
	snaps := readTelemetrySnapshots(filepath.Join(homeDir, "telemetry"), time.Now())
	if len(snaps) != 1 {
		t.Fatalf("snaps=%d", len(snaps))
	}
	s := snaps[0]
	if s.Command != "run" || s.Model.Name != "qwen4:35b-a3b" ||
		s.Activity.Phase != "decode" || s.Activity.Layer != 17 ||
		s.Activity.GeneratedTokens != 1 || s.Activity.ActiveRequests != 1 {
		t.Fatalf("snapshot=%+v activity=%+v", s, s.Activity)
	}
	if s.Process.HeapAlloc == 0 || s.System.CPUs == 0 {
		t.Fatalf("process/system not measured: %+v %+v", s.Process, s.System)
	}
	stop()
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("stop should remove snapshot, stat err=%v", err)
	}
	// Disabled publishing and short commands publish nothing.
	t.Setenv("LIGHTLLAMA_TOP", "0")
	stop = startTelemetryPublisher("serve")
	stop()
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatal("LIGHTLLAMA_TOP=0 should not publish")
	}
	t.Setenv("LIGHTLLAMA_TOP", "")
	stop = startTelemetryPublisher("list")
	stop()
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatal("short commands should not publish")
	}
}

func TestTelemetryETA(t *testing.T) {
	now := time.Now()
	// Decode: 10 tokens in 9s after first token => 1 tok/s,
	// 90 remaining => 90s ETA.
	st := &telemetryState{phase: "decode", generated: 10, maxNew: 100,
		firstToken: now.Add(-9 * time.Second), genStart: now.Add(-30 * time.Second)}
	if eta, ok := st.etaLocked(now); !ok || eta < 89 || eta > 91 {
		t.Fatalf("decode eta=%v ok=%v", eta, ok)
	}
	// Prefill: half the prompt done in 20s => ~20s left.
	st = &telemetryState{phase: "prefill", promptTokens: 200, promptPos: 100,
		genStart: now.Add(-20 * time.Second)}
	if eta, ok := st.etaLocked(now); !ok || eta < 19 || eta > 21 {
		t.Fatalf("prefill eta=%v ok=%v", eta, ok)
	}
	// Too early / idle: unknown, never invented.
	st = &telemetryState{phase: "prefill", promptTokens: 200, promptPos: 1,
		genStart: now.Add(-time.Second)}
	if _, ok := st.etaLocked(now); ok {
		t.Fatal("prefill eta should be unknown at 0.5%")
	}
	st = &telemetryState{phase: "idle"}
	if _, ok := st.etaLocked(now); ok {
		t.Fatal("idle eta should be unknown")
	}
}

func TestParseProcSystem(t *testing.T) {
	total, idle := parseProcStatCPU([]byte(
		"cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 50 0 25 400 25 0 0 0 0 0\n"))
	if total != 1000 || idle != 850 {
		t.Fatalf("total=%d idle=%d", total, idle)
	}
	memTotal, memAvail, swapTotal, swapUsed := parseProcMeminfo([]byte(
		"MemTotal:       16384000 kB\nMemAvailable:    8192000 kB\n" +
			"SwapTotal:       4194304 kB\nSwapFree:        3145728 kB\n"))
	if memTotal != 16384000<<10 || memAvail != 8192000<<10 ||
		swapTotal != 4194304<<10 || swapUsed != (4194304-3145728)<<10 {
		t.Fatalf("meminfo: %d %d %d %d", memTotal, memAvail, swapTotal, swapUsed)
	}
}

func TestParseProcStatCoresAndPercent(t *testing.T) {
	data := []byte("cpu  300 0 150 2400 150 0 0 0 0 0\n" +
		"cpu1 200 0 100 800 100 0 0 0 0 0\n" + // out of order on purpose
		"cpu0 100 0 50 1600 50 0 0 0 0 0\n" +
		"intr 12345\n")
	cores := parseProcStatCores(data)
	if len(cores) != 2 || cores[0].total != 1800 || cores[0].idle != 1650 ||
		cores[1].total != 1200 || cores[1].idle != 900 {
		t.Fatalf("cores=%+v", cores)
	}
	// cpu0: +200 total, +50 idle => 75% busy. cpu1: +100/+100 => 0%.
	cur := []procCPU{{total: 2000, idle: 1700}, {total: 1300, idle: 1000}}
	pct := cpuCoresPercent(cores, cur)
	if len(pct) != 2 || pct[0] != 75 || pct[1] != 0 {
		t.Fatalf("pct=%v", pct)
	}
	// Mismatched counts / no time advance / gaps: n/d, never guessed.
	if cpuCoresPercent(cores, cur[:1]) != nil ||
		cpuCoresPercent(cores, cores) != nil ||
		cpuCoresPercent(nil, cur) != nil {
		t.Fatal("cpuCoresPercent should be nil when it cannot diff")
	}
	if got := parseProcStatCores([]byte("cpu1 1 0 1 8 0 0 0 0 0 0\n")); got != nil {
		t.Fatalf("gap in cpu numbering should give nil, got %+v", got)
	}
	l1, l5, l15, ok := parseProcLoadavg([]byte("2.50 2.00 1.50 3/456 789\n"))
	if !ok || l1 != 2.5 || l5 != 2.0 || l15 != 1.5 {
		t.Fatalf("loadavg %v %v %v %v", l1, l5, l15, ok)
	}
	if _, _, _, ok := parseProcLoadavg([]byte("junk\n")); ok {
		t.Fatal("junk loadavg should not parse")
	}
	free, cached, buffers := parseProcMeminfoExtra([]byte(
		"MemFree: 2048 kB\nCached: 4096 kB\nBuffers: 1024 kB\nSwapCached: 99 kB\n"))
	if free != 2048<<10 || cached != 4096<<10 || buffers != 1024<<10 {
		t.Fatalf("meminfo extra %d %d %d", free, cached, buffers)
	}
}

func TestTopKeysStateMachine(t *testing.T) {
	st := topViewState{interval: time.Second}
	if applyTopKey(&st, 'p', 3) != topKeyRedraw || !st.paused {
		t.Fatalf("p should pause: %+v", st)
	}
	if applyTopKey(&st, ' ', 3) != topKeyRedraw || st.paused {
		t.Fatalf("space should resume: %+v", st)
	}
	if applyTopKey(&st, '?', 3) != topKeyRedraw || !st.help {
		t.Fatalf("? should show help: %+v", st)
	}
	if applyTopKey(&st, 'h', 3) != topKeyRedraw || st.help {
		t.Fatalf("h should hide help: %+v", st)
	}
	if applyTopKey(&st, '+', 3) != topKeyRedraw || st.interval != 2*time.Second {
		t.Fatalf("+ should lengthen interval: %+v", st)
	}
	if applyTopKey(&st, '-', 3) != topKeyRedraw || st.interval != time.Second {
		t.Fatalf("- should shorten interval: %+v", st)
	}
	for i := 0; i < 20; i++ {
		applyTopKey(&st, '-', 3)
	}
	if st.interval != 100*time.Millisecond {
		t.Fatalf("interval floor: %v", st.interval)
	}
	for i := 0; i < 20; i++ {
		applyTopKey(&st, '+', 3)
	}
	if st.interval != 60*time.Second {
		t.Fatalf("interval ceiling: %v", st.interval)
	}
	if applyTopKey(&st, 'n', 3) != topKeyRedraw || st.selected != 1 ||
		applyTopKey(&st, '\t', 3) != topKeyRedraw || st.selected != 2 ||
		applyTopKey(&st, 'n', 3) != topKeyRedraw || st.selected != 0 ||
		applyTopKey(&st, 'N', 3) != topKeyRedraw || st.selected != 2 {
		t.Fatalf("selection cycling: %+v", st)
	}
	if applyTopKey(&st, 'r', 3) != topKeyRefresh ||
		applyTopKey(&st, 'x', 3) != topKeyNone ||
		applyTopKey(&st, '\n', 3) != topKeyNone ||
		applyTopKey(&st, 'q', 3) != topKeyQuit ||
		applyTopKey(&st, 3, 3) != topKeyQuit {
		t.Fatalf("r/x/Enter/q/Ctrl-C actions wrong: %+v", st)
	}
	// No processes: selection keys are harmless.
	st.selected = 0
	applyTopKey(&st, 'n', 0)
	if st.selected != 0 {
		t.Fatalf("selected with no processes: %+v", st)
	}
}

func TestRenderTopResponsiveColorAndSelection(t *testing.T) {
	now := time.Now()
	first := sampleSnapshot(now)
	second := sampleSnapshot(now)
	second.PID, second.Command, second.Model.Name = 4243, "serve", "other:1b"
	second.Activity.ActiveRequests = 3
	snaps := []telemetrySnapshot{first, second}

	plain := renderTopFrameOpts(snaps, now, topRenderOptions{
		width: 50, selected: 1, paused: true, help: true,
		interval: 2 * time.Second, showKeys: true,
	})
	if strings.Contains(plain, "\x1b") {
		t.Fatalf("plain frame contains ANSI:\n%q", plain)
	}
	for _, line := range strings.Split(strings.TrimRight(plain, "\n"), "\n") {
		if visibleLen(line) > 50 {
			t.Fatalf("line wider than 50 (%d): %q\n%s", visibleLen(line), line, plain)
		}
	}
	for _, want := range []string{
		"processes=2", "active_requests=4", "totals rss=", "[PAUSED]",
		"keys:", "cpu0", "cpu7", "95%", "load=2.50/2.00/1.50",
		"mem [", "swap [", "disk free=", "queue [", "demand=10",
		"prefetch_queue", "experts routed=320", "precision [",
		"index loaded", "threads=42", "eta_at", "model other:1b",
		"keys q quit", "now 2s", "PAUSED",
	} {
		if !strings.Contains(plain, want) {
			t.Fatalf("frame missing %q:\n%s", want, plain)
		}
	}
	// Detail follows the selection, not always snaps[0].
	if strings.Contains(plain, "model qwen4:35b-a3b kind=") {
		t.Fatalf("detail should describe selected process:\n%s", plain)
	}

	colored := renderTopFrameOpts(snaps, now, topRenderOptions{
		width: 60, color: true, showKeys: true, interval: time.Second,
	})
	if !strings.Contains(colored, "\x1b[32m") || !strings.Contains(colored, "\x1b[31m") {
		t.Fatalf("coloured frame missing green/red bars:\n%q", colored)
	}
	for _, line := range strings.Split(strings.TrimRight(colored, "\n"), "\n") {
		if visibleLen(line) > 60 {
			t.Fatalf("coloured line wider than 60 visible (%d): %q", visibleLen(line), line)
		}
	}

	// Old publisher (no per-core fields): honest n/d, aggregate kept.
	old := sampleSnapshot(now)
	old.System.CPUCoresPercent = nil
	old.System.Load1, old.System.Load5, old.System.Load15 = nil, nil, nil
	frame := renderTopFrame([]telemetrySnapshot{old}, now)
	if !strings.Contains(frame, "cpu cores n/d") || !strings.Contains(frame, "cpu=42%") {
		t.Fatalf("old snapshot frame:\n%s", frame)
	}
}

func TestTopWidthNoColorArgsAndJSONCompat(t *testing.T) {
	opts, err := parseTopArgs([]string{"--width=80", "--no-color"})
	if err != nil || opts.width != 80 || !opts.noColor {
		t.Fatalf("opts=%+v err=%v", opts, err)
	}
	for _, bad := range [][]string{{"--width", "39"}, {"--width", "301"}, {"--width", "wide"}} {
		if _, err := parseTopArgs(bad); err == nil {
			t.Fatalf("parseTopArgs(%v) should fail", bad)
		}
	}
	if v, set := os.LookupEnv("NO_COLOR"); set {
		os.Unsetenv("NO_COLOR")
		defer os.Setenv("NO_COLOR", v)
	}
	if topColorEnabled(topOptions{}, true) != true ||
		topColorEnabled(topOptions{once: true}, true) ||
		topColorEnabled(topOptions{json: true}, true) ||
		topColorEnabled(topOptions{noColor: true}, true) ||
		topColorEnabled(topOptions{}, false) {
		t.Fatal("topColorEnabled matrix wrong (NO_COLOR/TERM aside)")
	}
	t.Setenv("NO_COLOR", "1")
	if topColorEnabled(topOptions{}, true) {
		t.Fatal("NO_COLOR must disable colour")
	}

	// --once --json carries the additive fields; an old snapshot
	// file without them still loads and renders.
	dir := t.TempDir()
	now := time.Now()
	writeSnapshotFile(t, dir, sampleSnapshot(now))
	var out bytes.Buffer
	if err := runTop(topOptions{once: true, json: true, interval: time.Second},
		&out, nil, false, dir); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"cpu_cores_percent":[10,20,30,40,95,60,70,80]`,
		`"load1":2.5`, `"threads":42`, `"inflight_demand":10`} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("json missing %s:\n%s", want, out.String())
		}
	}
	oldJSON := `{"schema":1,"pid":777,"command":"run","started_at":"` +
		now.Format(time.RFC3339) + `","updated_at":"` + now.Format(time.RFC3339) +
		`","publish_interval_ms":1000,"model":{"name":"m"},"activity":{"phase":"idle","layer":-1,"generated_tokens":0,"active_requests":0,"phase_elapsed_s":1,"tok_per_s":null,"eta_s":null},"cdn":{"bytes":0,"requests":0,"request_bytes":0,"rate_bps":0,"ewma_bps":0,"inflight":0,"waiting_demand":0,"gate_capacity":0,"errors":0,"gate_wait_demand_ms":0},"cache":{"known":false,"hits":0,"mem_hits":0,"ssd_hits":0,"local_hits":0,"misses":0,"deduped":0,"hit_rate":0,"entries":0,"stored_bytes":0,"budget_bytes":0,"mem_stored_bytes":0,"mem_budget_bytes":0,"served_bytes":0,"evictions":0},"prefetch":{"fetches":0,"bytes":0,"used":0,"used_bytes":0,"wasted":0,"wasted_bytes":0,"inflight_bytes":0,"queued":0,"inflight_calls":0},"predictor":{"predict_hits":0,"predict_total":0,"predict_actual":0,"precision":0,"recall":0},"index":{"known":false},"process":{"heap_alloc_bytes":1,"heap_sys_bytes":2,"goroutines":3,"cpu_percent":null},"system":{"cpus":4,"cpu_percent":null},"disk":{"known":false,"cache_stored_bytes":0}}`
	if err := os.WriteFile(filepath.Join(dir, "777.json"), []byte(oldJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	snaps := readTelemetrySnapshots(dir, now)
	if len(snaps) != 2 {
		t.Fatalf("old+new snapshots: %d", len(snaps))
	}
}

func TestTopTUIKeysPauseHelpRefreshQuit(t *testing.T) {
	dir := t.TempDir()
	writeSnapshotFile(t, dir, sampleSnapshot(time.Now()))
	var out bytes.Buffer
	// help on, pause, longer interval, refresh while paused, quit.
	// A minute-long interval keeps ticks out of the assertion.
	err := runTop(topOptions{interval: time.Minute, width: 80},
		&out, strings.NewReader("?p+rq"), true, dir)
	if err != nil {
		t.Fatal(err)
	}
	got := out.String()
	for _, want := range []string{"keys:", "[PAUSED]", "now 60s", "keys q quit"} {
		if !strings.Contains(got, want) {
			t.Fatalf("tui keys output missing %q:\n%s", want, got)
		}
	}
	if n := strings.Count(got, "LightLlama top"); n < 5 {
		t.Fatalf("want a frame per key action, got %d frames:\n%s", n, got)
	}
	for _, line := range strings.Split(got, "\n") {
		line = strings.TrimPrefix(line, "\x1b[H\x1b[2J")
		if visibleLen(line) > 80 {
			t.Fatalf("tui line wider than --width 80 (%d): %q", visibleLen(line), line)
		}
	}
}

func TestSanitizeCoresClamped(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	snap := sampleSnapshot(now)
	snap.System.CPUCoresPercent = []float64{-5, 250, 50}
	writeSnapshotFile(t, dir, snap)
	snaps := readTelemetrySnapshots(dir, now)
	if len(snaps) != 1 {
		t.Fatalf("snaps=%d", len(snaps))
	}
	got := snaps[0].System.CPUCoresPercent
	if len(got) != 3 || got[0] != 0 || got[1] != 100 || got[2] != 50 {
		t.Fatalf("cores not clamped: %v", got)
	}
}

func TestTelemetryRecentAndMeanRate(t *testing.T) {
	start := time.Unix(100, 0)
	st := &telemetryState{phase: "decode", active: 1, genStart: start.Add(-2*time.Second), firstToken: start, generated: 12}
	for i := 0; i < st.generated; i++ {
		st.lastToken = start.Add(time.Duration(i)*500*time.Millisecond)
		st.tokenTimes[i%len(st.tokenTimes)] = st.lastToken
	}
	now := st.lastToken
	if rate, ok := st.tokPerSLocked(now.Add(5*time.Second)); !ok || rate != 2 {
		t.Fatalf("mean must remain 2: %v %v", rate, ok)
	}
	if rate, ok := st.recentTokPerSLocked(now); !ok || rate != 2 {
		t.Fatalf("recent must be 2: %v %v", rate, ok)
	}
	if rate, ok := st.recentTokPerSLocked(now.Add(3500*time.Millisecond)); !ok || rate != 1 {
		t.Fatalf("recent must reflect waiting: %v %v", rate, ok)
	}
	st.active = 0
	st.phase = "idle"
	if rate, ok := st.recentTokPerSLocked(now.Add(time.Hour)); !ok || rate != 2 {
		t.Fatalf("idle rate must stay frozen: %v %v", rate, ok)
	}
	if ttft, ok := st.ttftLocked(); !ok || ttft != 2 {
		t.Fatalf("TTFT must be 2: %v %v", ttft, ok)
	}
}

func TestTopHardwareVisible(t *testing.T) {
	now := time.Now()
	s := sampleSnapshot(now)
	duty := 42.0
	s.GPU = telemetryGPU{Backend:"metal", State:"executing with CPU fallback", Commands:123, Projections:360, MoEGroups:9, MoEExperts:36, CommandDuty:&duty, ResidentKnown:true, ResidentBytes:1<<30, BudgetBytes:4<<30}
	s.Process.FootprintBytes = 6<<30
	s.System.MemTotal = 16<<30
	s.System.CPUs = 8
	frame := renderTopFrame([]telemetrySnapshot{s}, now)
	for _, want := range []string{"HARDWARE / EXECUTION","CPU  process","RAM  footprint","GPU  metal | command duty~ 42%","MoE groups=9 experts=36","resident charge"} {
		if !strings.Contains(frame,want) { t.Fatalf("missing %q",want) }
	}
}
