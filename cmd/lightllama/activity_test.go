package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// resetSharedActivity isolates the global shared telemetry for one
// test and restores whatever was there before.
func resetSharedActivity(t *testing.T) {
	t.Helper()
	sharedActivity.mu.Lock()
	savedCurrent, savedChunks, savedLast := sharedActivity.current, sharedActivity.chunks, sharedActivity.lastChunk
	savedLayer, savedExperts := sharedActivity.expertLayer, sharedActivity.experts
	sharedActivity.current, sharedActivity.lastChunk = nil, nil
	sharedActivity.chunks = map[uint64]*chunkRecord{}
	sharedActivity.expertLayer, sharedActivity.experts = -1, nil
	sharedActivity.mu.Unlock()
	t.Cleanup(func() {
		sharedActivity.mu.Lock()
		sharedActivity.current, sharedActivity.chunks, sharedActivity.lastChunk = savedCurrent, savedChunks, savedLast
		sharedActivity.expertLayer, sharedActivity.experts = savedLayer, savedExperts
		sharedActivity.mu.Unlock()
	})
}

func TestSafeActivityTextExactEscapedTruncated(t *testing.T) {
	// Short command: exact, untouched.
	got, truncated, runes := safeActivityText("go test ./... && echo 'hola'", activityCommandMaxRunes)
	if got != "go test ./... && echo 'hola'" || truncated || runes != len([]rune(got)) {
		t.Fatalf("exact=%q truncated=%v runes=%d", got, truncated, runes)
	}
	// Controls are escaped visibly, never raw terminal escapes.
	got, _, _ = safeActivityText("echo a\necho b\x1b[31m\tfin", activityCommandMaxRunes)
	if strings.ContainsAny(got, "\n\r\x1b\t") || !strings.Contains(got, `\n`) || !strings.Contains(got, `\x1b`) {
		t.Fatalf("escaped=%q", got)
	}
	// Long unicode command: rune-boundary truncation + marker with
	// the original length; the kept prefix is exact.
	long := strings.Repeat("á", 300)
	got, truncated, runes = safeActivityText(long, activityCommandMaxRunes)
	if !truncated || runes != 300 || !strings.HasPrefix(got, strings.Repeat("á", activityCommandMaxRunes)) ||
		!strings.Contains(got, "truncado: 300 runas") {
		t.Fatalf("truncated=%v runes=%d got=%q", truncated, runes, got)
	}
	// Invalid UTF-8 becomes U+FFFD, not raw bytes.
	got, _, _ = safeActivityText("echo \xff\xfe", activityCommandMaxRunes)
	if !strings.Contains(got, "�") {
		t.Fatalf("invalid utf8 got=%q", got)
	}
}

func TestCurrentActivityLifecycleAndStaleID(t *testing.T) {
	resetSharedActivity(t)
	id := beginCurrentActivity(activityRecord{
		kind: "ejecutando", tool: "shell", command: "sleep 5", cwd: "/tmp/proyecto", state: "waiting",
	})
	updateCurrentActivity(id, func(r *activityRecord) { r.state = "running"; r.childPID = 4242 })
	cur, _, _, _ := sharedActivitySnapshot(time.Now())
	if cur == nil || cur.Kind != "ejecutando" || cur.Tool != "shell" || cur.ChildPID != 4242 ||
		cur.Command != "sleep 5" || cur.CWD != "/tmp/proyecto" || cur.State != "running" || cur.ExitCode != nil {
		t.Fatalf("cur=%+v", cur)
	}
	line := formatCurrentActivity(cur)
	for _, want := range []string{"ejecutando shell", "pid=4242", "elapsed=", "cwd=/tmp/proyecto", "$ sleep 5"} {
		if !strings.Contains(line, want) {
			t.Errorf("line missing %q: %s", want, line)
		}
	}
	exit := 3
	updateCurrentActivity(id, func(r *activityRecord) { r.exitCode = &exit })
	finishCurrentActivity(id, "done")
	cur, _, _, _ = sharedActivitySnapshot(time.Now().Add(time.Hour))
	if cur.State != "done" || cur.ExitCode == nil || *cur.ExitCode != 3 || cur.ElapsedS > 60 {
		t.Fatalf("finished cur=%+v (elapsed must freeze)", cur)
	}
	if line := formatCurrentActivity(cur); !strings.Contains(line, "exit=3") || !strings.Contains(line, "estado=done") {
		t.Fatalf("done line=%s", line)
	}
	// A stale id cannot erase or mutate a newer activity.
	id2 := beginCurrentActivity(activityRecord{kind: "leyendo", tool: "read_file", path: "/tmp/proyecto/a.go", cwd: "/tmp/proyecto"})
	finishCurrentActivity(id, "failed")
	updateCurrentActivity(id, func(r *activityRecord) { r.path = "/etc/passwd" })
	cur, _, _, _ = sharedActivitySnapshot(time.Now())
	if cur.Kind != "leyendo" || cur.Path != "/tmp/proyecto/a.go" || cur.State != "running" {
		t.Fatalf("stale id leaked: %+v", cur)
	}
	finishCurrentActivity(id2, "done")
}

func TestChunkActivityParsePriorityAndFinish(t *testing.T) {
	resetSharedActivity(t)
	label, tensor, expert, offset, bytesN := parseChunkKey("repo/model.gguf:blk.12.ffn_gate_exps.weight:expert7:123456:8388608")
	if tensor != "blk.12.ffn_gate_exps.weight" || expert != 7 || offset != 123456 || bytesN != 8388608 ||
		!strings.Contains(label, "expert7") || strings.Contains(label, "repo/") {
		t.Fatalf("label=%q tensor=%q expert=%d offset=%d bytes=%d", label, tensor, expert, offset, bytesN)
	}
	if _, _, expert, _, _ := parseChunkKey("repo/model.gguf:output.weight:rows:0:1024:999:4096"); expert != -1 {
		t.Fatalf("rows expert=%d", expert)
	}

	prefetchID := beginChunkActivity("repo/m.gguf:blk.13.ffn_up_exps.weight:expert1:100:200", 200, true, "fetch")
	demandID := beginChunkActivity("repo/m.gguf:blk.12.ffn_gate_exps.weight:expert7:123456:8388608", 8388608, false, "fetch")
	_, chunk, _, _ := sharedActivitySnapshot(time.Now())
	// Demand wins over prefetch even though prefetch started first.
	if chunk == nil || chunk.Mode != "demand" || chunk.InFlight != 2 || chunk.Expert == nil || *chunk.Expert != 7 ||
		chunk.Source != "fetch" || chunk.State != "running" {
		t.Fatalf("chunk=%+v", chunk)
	}
	if line := formatChunkActivity(chunk); !strings.Contains(line, "chunk blk.12") ||
		!strings.Contains(line, "expert=7") || !strings.Contains(line, "fetch/demand") || !strings.Contains(line, "inflight=2") {
		t.Fatalf("chunk line=%s", line)
	}
	finishChunkActivity(demandID, "cdn", nil)
	_, chunk, _, _ = sharedActivitySnapshot(time.Now())
	if chunk.Mode != "prefetch" || chunk.InFlight != 1 {
		t.Fatalf("after demand finish chunk=%+v", chunk)
	}
	finishChunkActivity(prefetchID, "cdn", nil)
	_, chunk, _, _ = sharedActivitySnapshot(time.Now().Add(time.Hour))
	// Last completed chunk stays, labelled, elapsed frozen.
	if chunk.State != "done" || chunk.Source != "cdn" || chunk.InFlight != 0 || chunk.ElapsedS > 60 {
		t.Fatalf("last chunk=%+v", chunk)
	}
	clearSharedTurnActivity()
	if _, chunk, _, _ := sharedActivitySnapshot(time.Now()); chunk != nil {
		t.Fatalf("chunk after turn clear=%+v", chunk)
	}
}

func TestSharedExpertsAndTopRenderActivity(t *testing.T) {
	resetSharedActivity(t)
	setSharedExperts(11, []int{3, 7, 9})
	_, _, layer, experts := sharedActivitySnapshot(time.Now())
	if layer == nil || *layer != 11 || len(experts) != 3 {
		t.Fatalf("layer=%v experts=%v", layer, experts)
	}
	if got := formatExperts(layer, experts); got != "expertos capa 12 [3,7,9]" {
		t.Fatalf("formatExperts=%q", got)
	}

	now := time.Now()
	snap := sampleSnapshot(now)
	exit := 0
	snap.Activity.Current = &telemetryCurrentActivity{
		Kind: "ejecutando", Tool: "shell", Command: "go test ./...",
		CWD: "/home/x/proyecto", State: "done", ChildPID: 4242,
		ExitCode: &exit, ElapsedS: 12,
	}
	expert := 7
	snap.Activity.Chunk = &telemetryChunkActivity{
		Label:  "blk.12.ffn_gate_exps.weight:expert7:123456:8388608",
		Expert: &expert, Bytes: 8388608, Source: "fetch", Mode: "demand",
		State: "running", InFlight: 9, ElapsedS: 4,
	}
	snap.Activity.ExpertLayer = layer
	snap.Activity.Experts = experts
	frame := renderTopFrame([]telemetrySnapshot{snap}, now)
	for _, want := range []string{
		"act=ejecutando/shell(done)",
		"actividad actual: ejecutando shell estado=done pid=4242 exit=0 elapsed=12s cwd=/home/x/proyecto $ go test ./...",
		"chunk blk.12.ffn_gate_exps.weight:expert7", "expert=7", "fetch/demand", "inflight=9",
		"cdn_inflight=", "últimos expertos capa 12 [3,7,9]",
	} {
		if !strings.Contains(frame, want) {
			t.Errorf("top frame missing %q:\n%s", want, frame)
		}
	}
}

func TestSanitizeSnapshotActivityHostile(t *testing.T) {
	snap := sampleSnapshot(time.Now())
	snap.Activity.Current = &telemetryCurrentActivity{
		Kind: "ejecutando", Tool: "shell", State: "running",
		Command: "echo hi\n\x1b[31m" + strings.Repeat("x", 1000),
		Path:    "/tmp/\x1b[2Ka", CWD: "/tmp", ChildPID: -5, ElapsedS: -1,
	}
	snap.Activity.Experts = make([]int, 100)
	sanitizeSnapshot(&snap)
	c := snap.Activity.Current
	if strings.ContainsAny(c.Command+c.Path, "\n\x1b") || len([]rune(c.Command)) > activityCommandMaxRunes+64 ||
		c.ChildPID != 0 || c.ElapsedS != 0 || len(snap.Activity.Experts) != 64 {
		t.Fatalf("sanitized=%+v experts=%d", c, len(snap.Activity.Experts))
	}
}

func TestPublisherSnapshotCarriesSharedActivity(t *testing.T) {
	resetSharedActivity(t)
	id := beginCurrentActivity(activityRecord{kind: "buscando", tool: "search_files",
		path: "/tmp/p/a.go", detail: "TODO", cwd: "/tmp/p"})
	defer finishCurrentActivity(id, "done")
	chunkID := beginChunkActivity("repo/m.gguf:blk.1.ffn_down_exps.weight:expert2:10:20", 20, false, "fetch")
	defer finishChunkActivity(chunkID, "cdn", nil)
	setSharedExperts(0, []int{2})
	p := &telemetryPublisher{started: time.Now(), interval: time.Second}
	snap := p.snapshot(time.Now())
	if snap.Activity.Current == nil || snap.Activity.Current.Kind != "buscando" ||
		snap.Activity.Current.Detail != "TODO" || snap.Activity.Chunk == nil ||
		snap.Activity.Chunk.Expert == nil || *snap.Activity.Chunk.Expert != 2 ||
		len(snap.Activity.Experts) != 1 {
		t.Fatalf("snapshot activity=%+v", snap.Activity)
	}
}

func TestAgentToolsPublishCurrentActivity(t *testing.T) {
	resetSharedActivity(t)
	root := t.TempDir()
	ws, err := newAgentWorkspace(root)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ws.execute(mustCall(t, "write_file", `{"path":"a.txt","content":"hola TODO\n"}`)); err != nil {
		t.Fatal(err)
	}
	cur, _, _, _ := sharedActivitySnapshot(time.Now())
	if cur.Kind != "escribiendo" || cur.Tool != "write_file" || cur.State != "done" ||
		cur.Path != filepath.Join(ws.root, "a.txt") || cur.CWD != ws.root {
		t.Fatalf("write cur=%+v", cur)
	}
	if _, err := ws.execute(mustCall(t, "read_file", `{"path":"a.txt"}`)); err != nil {
		t.Fatal(err)
	}
	cur, _, _, _ = sharedActivitySnapshot(time.Now())
	if cur.Kind != "leyendo" || cur.Path != filepath.Join(ws.root, "a.txt") {
		t.Fatalf("read cur=%+v", cur)
	}
	if _, err := ws.execute(mustCall(t, "search_files", `{"query":"TODO"}`)); err != nil {
		t.Fatal(err)
	}
	cur, _, _, _ = sharedActivitySnapshot(time.Now())
	if cur.Kind != "buscando" || cur.Detail != "TODO" || !strings.HasPrefix(cur.Path, ws.root) {
		t.Fatalf("search cur=%+v", cur)
	}
	out, err := ws.execute(mustCall(t, "shell", `{"command":"printf hola; exit 3"}`))
	if err != nil {
		t.Fatal(err)
	}
	cur, _, _, _ = sharedActivitySnapshot(time.Now())
	if cur.Kind != "ejecutando" || cur.Tool != "shell" || cur.Command != "printf hola; exit 3" ||
		cur.CWD != ws.root || cur.ChildPID <= 0 || cur.ExitCode == nil || *cur.ExitCode != 3 || cur.State != "done" {
		t.Fatalf("shell cur=%+v out=%q", cur, out)
	}
	if !strings.Contains(out, "exit=3") || !strings.Contains(out, "pid=") {
		t.Fatalf("shell out=%q", out)
	}
	_ = os.Remove(filepath.Join(root, "a.txt"))
}

func TestAgentLiveStatusLineShowsExecutingCommand(t *testing.T) {
	resetSharedActivity(t)
	t.Setenv("LIGHTLLAMA_STATUS", "1") // force the live line onto buffers
	root := t.TempDir()
	replies := []string{
		`<tool_call>{"name":"shell","arguments":{"command":"sleep 0.45; echo listo"}}</tool_call>`,
		"Hecho.",
	}
	var out, errOut bytes.Buffer
	err := runChat([]string{"--files", root, "--permission", "full", "qwen2.5:0.5b", "duerme"},
		strings.NewReader(""), &out, &errOut, false, fakeAgentDeps(&replies))
	if err != nil {
		t.Fatal(err)
	}
	got := errOut.String()
	for _, want := range []string{"ejecutando shell", "pid=", "sleep 0.45; echo listo", "exit=0"} {
		if !strings.Contains(got, want) {
			t.Errorf("agent stderr missing %q:\n%q", want, got)
		}
	}
}

func TestGenStatusIncludesChunk(t *testing.T) {
	line := formatGenStatus(genStatusInput{
		Model: "qwen4:35b-a3b", Phase: "prefill", IOPhase: "CDN", Frac: 0.1,
		Layer: 11, Layers: 40, Experts: []int{3, 7},
		Chunk:   "chunk blk.12.ffn_gate_exps.weight:expert7:1:2 expert=7 fetch/demand inflight=9 elapsed=4s",
		Elapsed: 30 * time.Second,
	}, 0)
	for _, want := range []string{"experts[3,7]", "chunk blk.12", "expert=7", "fetch/demand", "inflight=9"} {
		if !strings.Contains(line, want) {
			t.Errorf("gen status missing %q: %s", want, line)
		}
	}
}

func TestShellActivityVisibleWhileRunning(t *testing.T) {
	resetSharedActivity(t)
	root := t.TempDir()
	ws, err := newAgentWorkspace(root)
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() {
		_, err := ws.execute(mustCall(t, "shell", `{"command":"sleep 0.6; exit 7"}`))
		done <- err
	}()
	// While it runs, the shared record (what top publishes and the
	// status line renders) must name the command, cwd and child PID.
	deadline := time.Now().Add(3 * time.Second)
	for {
		cur, _, _, _ := sharedActivitySnapshot(time.Now())
		if cur != nil && cur.State == "running" && cur.ChildPID > 0 {
			if cur.Command != "sleep 0.6; exit 7" || cur.CWD != ws.root || cur.ExitCode != nil {
				t.Fatalf("running cur=%+v", cur)
			}
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("never saw running shell activity: %+v", cur)
		}
		time.Sleep(10 * time.Millisecond)
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	cur, _, _, _ := sharedActivitySnapshot(time.Now())
	if cur.State != "done" || cur.ExitCode == nil || *cur.ExitCode != 7 || cur.ChildPID <= 0 {
		t.Fatalf("finished cur=%+v", cur)
	}
}
