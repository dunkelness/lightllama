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
			WaitingDemand: 3, GateCapacity: 32},
		Cache: telemetryCache{Known: true, Hits: 800, MemHits: 100,
			SSDHits: 650, LocalHits: 50, Misses: 200, Deduped: 10,
			HitRate: 0.802, Entries: 5000, StoredBytes: 5 << 30,
			BudgetBytes: 32 << 30, MemStored: 1 << 30, MemBudget: 2 << 30,
			ServedBytes: 6 << 30},
		Prefetch:  telemetryPrefetch{Fetches: 300, Bytes: 1 << 30, Used: 240, Wasted: 40, InFlightBytes: 64 << 20, Queued: 5, InFlightCalls: 20},
		Predictor: telemetryPredictor{Hits: 240, Total: 300, Actual: 320, Precision: 0.8, Recall: 0.75},
		Index:     telemetryIndex{Known: true, Status: "loaded", Entries: 60000, FileBytes: 40 << 20, RAMBytesEst: 90 << 20, DeepBytes: 70 << 20},
		Process:   telemetryProcess{RSSBytes: 3 << 30, PeakRSSBytes: 4 << 30, HeapAlloc: 2 << 30, HeapSys: 3 << 30, Goroutines: 80, CPUSeconds: 120, CPUPercent: &cpu},
		System:    telemetrySystem{CPUs: 8, CPUPercent: &sysCPU, MemTotal: 16 << 30, MemAvailable: 6 << 30, SwapTotal: 4 << 30, SwapUsed: 1 << 30},
		Disk:      telemetryDisk{Known: true, FreeBytes: 50 << 30, TotalBytes: 250 << 30, ReserveBytes: 1 << 30, CacheStored: 5 << 30, NeededUpperBound: 16 << 30},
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
