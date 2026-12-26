package main

// Audit regressions (CLI/serve/API/ps-stop/tools/embeddings):
// queue admission under burst, keep_alive overflow, option ranges,
// schema-validator cycles/budgets, Modelfile/cp/registry honesty,
// embedding num_ctx + unload clobbering, stray </think> streaming.

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

// The queue bound must hold even when a burst reserves slots before
// any waiter has taken the engine semaphore: admission counts
// in-system requests (1 running + maxQueue waiting), not just the
// semaphore state at reserve time.
func TestQueueReserveBurstBounded(t *testing.T) {
	s := &serveMux{backend: &scriptedBackend{}, loaded: map[string]*loadedModel{},
		defaultKeep: 300, now: time.Now, maxQueue: 2}
	_ = s.handler()
	admitted := 0
	for i := 0; i < 10; i++ {
		if !s.queueReserve() {
			admitted++
		}
	}
	if admitted != 3 {
		t.Fatalf("burst admitted %d, want 1 running + 2 waiting", admitted)
	}
	// maxQueue=0: exactly one in system, second rejected even
	// though the first has not taken the semaphore yet.
	s0 := &serveMux{backend: &scriptedBackend{}, loaded: map[string]*loadedModel{},
		defaultKeep: 300, now: time.Now, maxQueue: 0, queueInit: true}
	_ = s0.handler()
	if s0.queueReserve() {
		t.Fatal("first reserve rejected with maxQueue=0")
	}
	if !s0.queueReserve() {
		t.Fatal("second reserve admitted with maxQueue=0 (would wait)")
	}
	// A waiter that disconnects frees its admission slot.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := s0.queueWait(ctx); err == nil {
		t.Fatal("queueWait with cancelled ctx succeeded")
	}
	if s0.queueReserve() {
		t.Fatal("reserve after queued cancel still rejected")
	}
}

func TestParseKeepAliveEdges(t *testing.T) {
	cases := []struct {
		raw     string
		want    int64
		wantErr bool
	}{
		{`0`, 0, false},
		{`-1`, -1, false},
		{`300`, 300, false},
		{`0.5`, 1, false}, // positive sub-second must not become unload-now
		{`"500ms"`, 1, false},
		{`"5m"`, 300, false},
		{`1e30`, 0, true}, // huge positive must not wrap to forever
		{`99999999999999999999`, 0, true},
		{`"100000000h"`, 0, true}, // duration beyond cap
		{`"bogus"`, 0, true},
		{`true`, 0, true},
	}
	for _, c := range cases {
		got, err := parseKeepAlive(json.RawMessage(c.raw))
		if c.wantErr {
			if err == nil {
				t.Errorf("keep_alive %s: got %v, want error", c.raw, *got)
			}
			continue
		}
		if err != nil || got == nil || *got != c.want {
			t.Errorf("keep_alive %s: got %v err %v, want %d", c.raw, got, err, c.want)
		}
	}
	// Env default is clamped, never an overflowing timer.
	t.Setenv("LIGHTLLAMA_KEEP_ALIVE", "99999999999999")
	if got := defaultKeepAliveSeconds(); got <= 0 || got > maxKeepAliveSeconds {
		t.Fatalf("defaultKeepAliveSeconds huge env = %d, want clamp <= %d", got, maxKeepAliveSeconds)
	}
}

func TestServeOptionRangeEdges(t *testing.T) {
	cliTestEnv(t)
	fake := &scriptedBackend{replies: []string{"ok"}}
	mux := newServeMuxBackend(fake)
	for _, body := range []string{
		`{"model":"qwen2.5:0.5b","messages":[{"role":"user","content":"hi"}],"options":{"num_ctx":2000000}}`,
		`{"model":"qwen2.5:0.5b","messages":[{"role":"user","content":"hi"}],"options":{"repeat_last_n":-5}}`,
		`{"model":"qwen2.5:0.5b","messages":[{"role":"user","content":"hi"}],"keep_alive":1e30}`,
	} {
		rec := serveReq(mux, http.MethodPost, "/api/chat", body)
		if rec.Code != http.StatusBadRequest {
			t.Errorf("body %s: status %d, want 400 (%s)", body, rec.Code, rec.Body)
		}
	}
	if fake.calls() != 0 {
		t.Fatalf("invalid options generated %d times", fake.calls())
	}
	// num_ctx at the documented 1M cap is accepted.
	rec := serveReq(mux, http.MethodPost, "/api/chat",
		`{"model":"qwen2.5:0.5b","messages":[{"role":"user","content":"hi"}],"stream":false,"options":{"num_ctx":1048576}}`)
	if rec.Code != 200 {
		t.Fatalf("num_ctx=1048576: status %d %s", rec.Code, rec.Body)
	}
}

// A self-referential $ref (or an exponentially branching anyOf via
// $defs) in a client schema must be a validation error, not a
// stack-overflow crash / CPU hang of the whole server.
func TestValidateJSONSchemaCycleAndBudget(t *testing.T) {
	cycle := `{"$ref":"#/$defs/x","$defs":{"x":{"$ref":"#/$defs/x"}}}`
	if err := validateJSONSchema(json.RawMessage(`{}`), json.RawMessage(cycle)); err == nil {
		t.Fatal("cyclic $ref schema validated without error")
	}
	// x_i = anyOf[$ref x_{i-1}, $ref x_{i-1}], leaf never matches:
	// naive validation is 2^40 calls from a tiny schema.
	var b strings.Builder
	b.WriteString(`{"$ref":"#/$defs/x40","$defs":{"x0":{"type":"string","enum":["never"]}`)
	for i := 1; i <= 40; i++ {
		b.WriteString(`,"x` + strconv.Itoa(i) + `":{"anyOf":[{"$ref":"#/$defs/x` + strconv.Itoa(i-1) + `"},{"$ref":"#/$defs/x` + strconv.Itoa(i-1) + `"}]}`)
	}
	b.WriteString(`}}`)
	start := time.Now()
	if err := validateJSONSchema(json.RawMessage(`"v"`), json.RawMessage(b.String())); err == nil {
		t.Fatal("exponential anyOf schema validated without error")
	}
	if time.Since(start) > 5*time.Second {
		t.Fatalf("exponential schema took %v, budget not enforced", time.Since(start))
	}
	// Legit recursive schema (tree) still validates.
	tree := `{"$ref":"#/$defs/node","$defs":{"node":{"type":"object","properties":{"v":{"type":"integer"},"kids":{"type":"array","items":{"$ref":"#/$defs/node"}}},"required":["v"]}}}`
	if err := validateJSONSchema(json.RawMessage(`{"v":1,"kids":[{"v":2,"kids":[]}]}`), json.RawMessage(tree)); err != nil {
		t.Fatalf("recursive tree schema rejected: %v", err)
	}
	// Invalid pattern / unknown type are schema errors, not passes.
	if err := validateJSONSchema(json.RawMessage(`"x"`), json.RawMessage(`{"type":"string","pattern":"[unclosed"}`)); err == nil {
		t.Fatal("invalid pattern silently passed")
	}
	if err := validateJSONSchema(json.RawMessage(`"x"`), json.RawMessage(`{"type":"str"}`)); err == nil {
		t.Fatal("unknown type name silently passed")
	}
}

func TestModelfileAndCopyCreateHonesty(t *testing.T) {
	cliTestEnv(t)
	dir := t.TempDir()
	write := func(name, content string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	// SYSTEM/PARAMETER must not be silently ignored behind "success".
	if err := createModel("m1", write("Modelfile.sys", "FROM qwen2.5:0.5b\nSYSTEM you are terse\n")); err == nil ||
		!strings.Contains(err.Error(), "SYSTEM") {
		t.Fatalf("create with SYSTEM: err=%v, want explicit unsupported", err)
	}
	// A Modelfile without FROM is an error, not a silent default.
	if err := createModel("m2", write("Modelfile.empty", "# nothing\n")); err == nil {
		t.Fatal("create with FROM-less Modelfile succeeded")
	}
	// Case-insensitive FROM + comments work.
	if err := createModel("m3", write("Modelfile.ok", "# c\nfrom qwen2.5:0.5b\n")); err != nil {
		t.Fatalf("create ok Modelfile: %v", err)
	}
	if m, err := resolve("m3"); err != nil || m.Repo == "" {
		t.Fatalf("resolve m3: %+v %v", m, err)
	}
	// cp/create must not shadow a built-in alias with another model.
	if err := copyModel("qwen2.5:0.5b", "qwen4:35b-a3b"); err == nil {
		t.Fatal("cp onto built-in alias succeeded (would mislabel the model)")
	}
	if err := createModel("qwen4:35b-a3b", ""); err == nil {
		t.Fatal("create onto built-in alias succeeded")
	}
	if err := copyModel("qwen2.5:0.5b", "qwen2.5:0.5b"); err == nil {
		t.Fatal("cp onto itself succeeded")
	}
	if err := copyModel("qwen2.5:0.5b", "bad name"); err == nil {
		t.Fatal("cp to name with space succeeded")
	}
	if err := copyModel("qwen2.5:0.5b", "mine"); err != nil {
		t.Fatalf("cp ok: %v", err)
	}
}

func TestRegistrySaveHonesty(t *testing.T) {
	cliTestEnv(t)
	// Corrupt registry: saving must refuse and leave the file
	// untouched instead of silently discarding every pulled model.
	if err := os.MkdirAll(home(), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(registryPath(), []byte("{broken"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := saveRegistry(map[string]Model{"x": {Name: "x"}}); err == nil {
		t.Fatal("saveRegistry over corrupt registry succeeded")
	}
	data, _ := os.ReadFile(registryPath())
	if string(data) != "{broken" {
		t.Fatalf("corrupt registry was overwritten: %q", data)
	}
	// Healthy save: atomic (no temp left), 0600, round-trips.
	if err := os.Remove(registryPath()); err != nil {
		t.Fatal(err)
	}
	if err := saveRegistry(map[string]Model{"x": {Name: "x", Repo: "o/r", File: "f.gguf"}}); err != nil {
		t.Fatal(err)
	}
	if got := loadRegistry()["x"]; got.Repo != "o/r" {
		t.Fatalf("registry round-trip: %+v", got)
	}
	entries, _ := os.ReadDir(home())
	for _, e := range entries {
		if strings.Contains(e.Name(), ".tmp") {
			t.Fatalf("temp file left behind: %s", e.Name())
		}
	}
	if st, err := os.Stat(registryPath()); err != nil || st.Mode().Perm() != 0o600 {
		t.Fatalf("registry mode: %v %v", st, err)
	}
}

// embedFake records the num_ctx the API layer passes through.
type embedFake struct {
	scriptedBackend
	numCtx   int
	truncate bool
	err      error
	onEmbed  func()
}

func (b *embedFake) Embed(_ context.Context, _ Model, inputs []string, truncate bool, numCtx int) ([][]float64, embedInfo, error) {
	b.numCtx, b.truncate = numCtx, truncate
	if b.onEmbed != nil {
		b.onEmbed()
	}
	if b.err != nil {
		return nil, embedInfo{}, b.err
	}
	out := make([][]float64, len(inputs))
	for i := range inputs {
		out[i] = []float64{1, 0}
	}
	return out, embedInfo{Mode: "model-mean", Pooling: "mean", Dims: 2, PromptTokens: 3}, nil
}

func TestServeEmbedNumCtxAndUnloadClobber(t *testing.T) {
	cliTestEnv(t)
	fake := &embedFake{}
	mux := newServeMuxBackend(fake)
	rec := serveReq(mux, http.MethodPost, "/api/embed",
		`{"model":"qwen2.5:0.5b","input":"hola","options":{"num_ctx":128}}`)
	if rec.Code != 200 {
		t.Fatalf("embed: %d %s", rec.Code, rec.Body)
	}
	if fake.numCtx != 128 {
		t.Fatalf("options.num_ctx not passed to embed backend: %d", fake.numCtx)
	}
	rec = serveReq(mux, http.MethodPost, "/api/embed",
		`{"model":"qwen2.5:0.5b","input":"hola","options":{"num_ctx":-3}}`)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("embed num_ctx=-3: %d, want 400", rec.Code)
	}

	// A load-only request registering the model while an embed is
	// failing must not have its session unloaded by the embed's
	// cleanup (that left /api/ps claiming a dropped session).
	fake2 := &embedFake{err: errors.New("assembly boom")}
	s := &serveMux{backend: fake2, loaded: map[string]*loadedModel{},
		defaultKeep: 300, now: time.Now}
	handler := s.handler()
	m, _ := resolve("qwen2.5:0.5b")
	fake2.onEmbed = func() {
		if _, err := s.acquire(context.Background(), m, nil); err == nil {
			s.release(m)
		}
	}
	rec = serveReq(handler, http.MethodPost, "/api/embed",
		`{"model":"qwen2.5:0.5b","input":"hola"}`)
	if rec.Code == 200 {
		t.Fatalf("failing embed returned 200: %s", rec.Body)
	}
	if !s.isLoaded(m.Name) {
		t.Fatal("model registration lost")
	}
	if fake2.unloadCount() != 0 {
		t.Fatalf("embed cleanup unloaded a session registered concurrently (unloads=%d)", fake2.unloadCount())
	}
}

func TestEmbeddingHelpersEdges(t *testing.T) {
	if got := featureEmbedding("hola", 0); len(got) != 0 {
		t.Fatalf("featureEmbedding dims=0: %v", got)
	}
	long := strings.Repeat("á", 300)
	if got := headerSafe(long); !utf8.ValidString(got) {
		t.Fatalf("headerSafe split UTF-8: %q", got)
	}
}

// Legacy backend text with a stray </think> (template opened the
// block) must stream as thinking, matching the non-stream split.
func TestLegacyStrayThinkCloseStreamsAsThinking(t *testing.T) {
	cliTestEnv(t)
	mux := newServeMux(func(Model, string) (string, error) {
		return "reasoning here</think>final answer", nil
	})
	rec := serveReq(mux, http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	body := rec.Body.String()
	if !strings.Contains(body, `"reasoning_content":"reasoning "`) ||
		!strings.Contains(body, `"content":"final "`) {
		t.Fatalf("stray </think> not streamed as reasoning: %s", body)
	}
	if strings.Contains(body, "</think>") {
		t.Fatalf("think tag leaked into stream: %s", body)
	}
}

func TestParseServeArgsColonHost(t *testing.T) {
	getenv := func(string) string { return "" }
	if _, _, err := parseServeArgs([]string{"--host", "a:b:c"}, getenv); err == nil {
		t.Fatal("host a:b:c accepted")
	}
	if host, port, err := parseServeArgs([]string{"--host", "::1"}, getenv); err != nil || host != "::1" || port != "11434" {
		t.Fatalf("bare IPv6: %q %q %v", host, port, err)
	}
	if host, port, err := parseServeArgs([]string{"--host", "[::1]:9999"}, getenv); err != nil || host != "::1" || port != "9999" {
		t.Fatalf("bracketed IPv6: %q %q %v", host, port, err)
	}
}
