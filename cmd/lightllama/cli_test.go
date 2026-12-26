package main

// CLI robustness (fase7): hello command, native-run without args must
// not panic, unknown models fail clearly before any GGUF mapping, and
// the context/KV printed by the CLI is the plan applied to native KV.

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type fakeDecode struct {
	called bool
	model  Model
	prompt string
	maxNew int
	plan   ContextPlan
	answer string
	err    error
}

func (f *fakeDecode) decode(m Model, prompt string, maxNew int, plan ContextPlan) (string, error) {
	f.called, f.model, f.prompt, f.maxNew, f.plan = true, m, prompt, maxNew, plan
	if f.answer == "" {
		f.answer = "fake answer"
	}
	return f.answer, f.err
}

func cliTestEnv(t *testing.T) {
	t.Helper()
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	t.Setenv("LIGHTLLAMA_CONTEXT", "")
	t.Setenv("LIGHTLLAMA_MAX_NEW", "")
	t.Setenv("LIGHTLLAMA_KV_BUDGET_MB", "")
	t.Setenv("LIGHTLLAMA_EMBEDDINGS", "")
}

func TestRunNativeRunNoArgsNoPanic(t *testing.T) {
	cliTestEnv(t)
	for _, args := range [][]string{nil, {}, {"qwen2.5:0.5b"}} {
		fake := &fakeDecode{}
		err := runNativeRun(args, &bytes.Buffer{}, fake.decode)
		if err == nil || !strings.Contains(err.Error(), "usage: lightllama native-run <model> <prompt...>") {
			t.Fatalf("args=%v err=%v, want usage error", args, err)
		}
		if fake.called {
			t.Fatalf("args=%v: decoder called despite missing args", args)
		}
	}
}

func TestRunNativeRunUnknownModelClearError(t *testing.T) {
	cliTestEnv(t)
	fake := &fakeDecode{}
	err := runNativeRun([]string{"no-existe", "hola"}, &bytes.Buffer{}, fake.decode)
	if err == nil || !strings.Contains(err.Error(), "model 'no-existe' not found") ||
		!strings.Contains(err.Error(), "qwen2.5:0.5b") ||
		!strings.Contains(err.Error(), "lightllama list --remote") {
		t.Fatalf("err=%v, want clear model-not-found with known models", err)
	}
	if strings.Contains(err.Error(), "empty GGUF") {
		t.Fatalf("err=%v, cryptic zero-Model error leaked", err)
	}
	if fake.called {
		t.Fatal("decoder called for unknown model")
	}
}

func TestResolveUnknownModelClearError(t *testing.T) {
	cliTestEnv(t)
	if _, err := resolve("no-existe"); err == nil ||
		!strings.Contains(err.Error(), "model 'no-existe' not found (known models:") {
		t.Fatalf("resolve err=%v", err)
	}
	if _, err := requireModelArg("lightllama x <model>", nil); err == nil ||
		!strings.Contains(err.Error(), "usage: lightllama x <model>") {
		t.Fatalf("requireModelArg no-args err=%v", err)
	}
	if _, err := requireModelArg("lightllama x <model>", []string{"no-existe"}); err == nil ||
		!strings.Contains(err.Error(), "not found") {
		t.Fatalf("requireModelArg unknown err=%v", err)
	}
}

func TestRunHelloDefaults(t *testing.T) {
	cliTestEnv(t)
	fake := &fakeDecode{answer: "Hello! How can I help?"}
	var out bytes.Buffer
	if err := runHello(nil, &out, fake.decode); err != nil {
		t.Fatal(err)
	}
	if !fake.called || fake.model.Name != "qwen2.5:0.5b" || fake.prompt != "hello" || fake.maxNew != 32 {
		t.Fatalf("hello defaults: called=%v model=%q prompt=%q maxNew=%d",
			fake.called, fake.model.Name, fake.prompt, fake.maxNew)
	}
	// Printed context/kv must be exactly the plan handed to the decoder.
	want := fmt.Sprintf("hello model=qwen2.5:0.5b context=%d kv=%s", fake.plan.ContextTokens, fake.plan.KVType)
	if !strings.Contains(out.String(), want) || !strings.Contains(out.String(), "Hello! How can I help?") {
		t.Fatalf("hello output %q, want header %q + answer", out.String(), want)
	}
	if fake.plan.ContextTokens <= 0 || (fake.plan.KVType != "q8_0" && fake.plan.KVType != "q4_0") {
		t.Fatalf("hello plan not applicable to native KV: %+v", fake.plan)
	}
}

func TestRunHelloExplicitAndUnknownModel(t *testing.T) {
	cliTestEnv(t)
	fake := &fakeDecode{}
	var out bytes.Buffer
	if err := runHello([]string{"qwen3.5:0.8b", "hola", "mundo"}, &out, fake.decode); err != nil {
		t.Fatal(err)
	}
	if fake.model.Name != "qwen3.5:0.8b" || fake.prompt != "hola mundo" {
		t.Fatalf("hello explicit: model=%q prompt=%q", fake.model.Name, fake.prompt)
	}
	fake2 := &fakeDecode{}
	err := runHello([]string{"no-existe"}, &bytes.Buffer{}, fake2.decode)
	if err == nil || !strings.Contains(err.Error(), "model 'no-existe' not found") ||
		!strings.Contains(err.Error(), "usage: lightllama hello") {
		t.Fatalf("hello unknown model err=%v", err)
	}
	if fake2.called {
		t.Fatal("decoder called for unknown hello model")
	}
}

func TestNativeRunPrintedContextIsAppliedPlan(t *testing.T) {
	cliTestEnv(t)
	t.Setenv("LIGHTLLAMA_CONTEXT", "4096")
	fake := &fakeDecode{}
	var out bytes.Buffer
	if err := runNativeRun([]string{"qwen2.5:0.5b", "hola"}, &out, fake.decode); err != nil {
		t.Fatal(err)
	}
	if fake.plan.ContextTokens != 4096 {
		t.Fatalf("plan context=%d, want LIGHTLLAMA_CONTEXT=4096 applied", fake.plan.ContextTokens)
	}
	if !strings.Contains(out.String(), "native-run model=qwen2.5:0.5b context=4096 kv="+fake.plan.KVType) {
		t.Fatalf("printed header %q does not match applied plan %+v", out.String(), fake.plan)
	}
	if fake.maxNew != 128 {
		t.Fatalf("native-run maxNew=%d, want default 128", fake.maxNew)
	}
}

func TestApplyContextPlanToNativeKV(t *testing.T) {
	// Glimmer-shaped: layer 0 sliding (window 2048), layer 1 global.
	arch := &archModel{
		Cfg:    archConfig{SlidingWindow: 2048, SlidingPattern: []bool{true, false}},
		Layers: make([]*archLayer, 2),
	}
	applyContextPlan(arch, ContextPlan{ContextTokens: 8192, KVType: "q4_0"})
	kv := arch.NewKV()
	if kv[0].Quant != "q4_0" || kv[1].Quant != "q4_0" {
		t.Fatalf("KV quant not applied: %q %q", kv[0].Quant, kv[1].Quant)
	}
	if kv[0].Max != 2048 {
		t.Fatalf("sliding layer KV max=%d, want window 2048 (plan must not widen it)", kv[0].Max)
	}
	if kv[1].Max != 8192 {
		t.Fatalf("global layer KV max=%d, want printed context 8192", kv[1].Max)
	}

	// A plan smaller than the window caps every layer and evicts.
	applyContextPlan(arch, ContextPlan{ContextTokens: 2, KVType: "q8_0"})
	kv = arch.NewKV()
	for i := range kv {
		if kv[i].Max != 2 || kv[i].Quant != "q8_0" {
			t.Fatalf("layer %d KV max=%d quant=%q, want 2/q8_0", i, kv[i].Max, kv[i].Quant)
		}
		for pos := 0; pos < 3; pos++ {
			kv[i].Append([]float32{float32(pos)}, []float32{float32(pos)})
		}
		if kv[i].Len() != 2 || kv[i].Evicted() != 1 {
			t.Fatalf("layer %d KV len=%d evicted=%d, want 2/1 (context cap enforced)",
				i, kv[i].Len(), kv[i].Evicted())
		}
	}

	// No plan: historical behaviour (sliding capped, global unbounded, f32).
	plain := &archModel{
		Cfg:    archConfig{SlidingWindow: 2048, SlidingPattern: []bool{true, false}},
		Layers: make([]*archLayer, 2),
	}
	kv = plain.NewKV()
	if kv[0].Max != 2048 || kv[1].Max != 0 || kv[0].Quant != "" {
		t.Fatalf("no-plan KV changed: %+v %+v", kv[0], kv[1])
	}
}

func TestFitContextBudget(t *testing.T) {
	plan := ContextPlan{ContextTokens: 4096, KVType: "q8_0"}
	if n, err := fitContextBudget(100, 128, plan); err != nil || n != 128 {
		t.Fatalf("within budget: n=%d err=%v", n, err)
	}
	if n, err := fitContextBudget(4000, 128, plan); err != nil || n != 96 {
		t.Fatalf("capped: n=%d err=%v, want 96", n, err)
	}
	if n, err := fitContextBudget(4096, 128, plan); err != nil || n != 0 {
		t.Fatalf("exact fit: n=%d err=%v, want 0", n, err)
	}
	if _, err := fitContextBudget(4097, 128, plan); err == nil ||
		!strings.Contains(err.Error(), "exceeds context 4096") ||
		!strings.Contains(err.Error(), "LIGHTLLAMA_CONTEXT") {
		t.Fatalf("over budget err=%v, want clear context error", err)
	}
}

func TestNormalizeContextPlan(t *testing.T) {
	cliTestEnv(t)
	m, err := resolve("qwen2.5:0.5b")
	if err != nil {
		t.Fatal(err)
	}
	plan, err := normalizeContextPlan(m, "hola", ContextPlan{})
	if err != nil || plan.ContextTokens <= 0 || plan.KVType == "" {
		t.Fatalf("zero plan not filled: %+v err=%v", plan, err)
	}
	if _, err := normalizeContextPlan(m, "hola", ContextPlan{ContextTokens: 4096, KVType: "f16"}); err == nil ||
		!strings.Contains(err.Error(), "unsupported KV type") {
		t.Fatalf("bad KV type err=%v", err)
	}
}

func TestNativeGenerateUsesPrintedPlan(t *testing.T) {
	out := nativeGenerate("hola", 8, ContextPlan{ContextTokens: 12345, KVType: "q4_0"})
	if !strings.Contains(out, "kv=q4_0 kv_max=12345") {
		t.Fatalf("agent native loop ignores printed plan: %s", out)
	}
}

// --- prewarm CLI validation (early, before resolve/manifest/CDN) ---

func TestPrewarmOnlyValidatedEarly(t *testing.T) {
	cliTestEnv(t)
	cases := []struct {
		args []string
		want string
	}{
		{[]string{"--only", "experts"}, `--only "experts"`},
		{[]string{"no-existe", "--only", "experts"}, `--only "experts"`},
		{[]string{"qwen2.5:0.5b", "--only=experts"}, `--only "experts"`},
		{[]string{"--only="}, "--only needs a value"},
		{[]string{"--only"}, "--only needs a value"},
		{[]string{"qwen2.5:0.5b", "--max-items", "x"}, `--max-items "x"`},
		{[]string{"qwen2.5:0.5b", "--concurrency=-1"}, "--concurrency must be >= 0"},
		{[]string{"qwen2.5:0.5b", "--max-bytes", "NaN"}, `--max-bytes "NaN"`},
		{[]string{"qwen2.5:0.5b", "--dry-run=maybe"}, "--dry-run"},
	}
	for _, c := range cases {
		err := runPrewarmCommand(c.args, &bytes.Buffer{}, &bytes.Buffer{})
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Fatalf("args=%v err=%v, want containing %q", c.args, err, c.want)
		}
		if strings.Contains(err.Error(), "not found") || strings.Contains(err.Error(), "model required") {
			t.Fatalf("args=%v err=%v: flag validation must come before model resolution", c.args, err)
		}
	}
	// Valid --flag=value forms parse (help short-circuits before any I/O).
	var out bytes.Buffer
	if err := runPrewarmCommand([]string{"--only=lm-head", "--dry-run=true", "--help"}, &out, &bytes.Buffer{}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "--only all|deterministic|lm-head") {
		t.Fatalf("prewarm help missing --only line: %q", out.String())
	}
}

func TestParseByteSizeRejectsNonFiniteAndOverflow(t *testing.T) {
	for _, s := range []string{"NaN", "Inf", "+InfGB", "1e30GB", "-5MB", ""} {
		if _, err := parseByteSize(s); err == nil {
			t.Fatalf("parseByteSize(%q) accepted", s)
		}
	}
	if n, err := parseByteSize("500MB"); err != nil || n != 500_000_000 {
		t.Fatalf("500MB = %d, %v", n, err)
	}
}

func TestLoadPrewarmManifestRejectsUnusable(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) string {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	// Short fingerprint used to panic on Fingerprint[:12] at print time.
	short := write("short.json", `{"version":2,"fingerprint":"abc","items":[{"key":"k","bytes":10}]}`)
	if _, err := loadPrewarmManifest(short); err == nil {
		t.Fatal("short-fingerprint manifest accepted")
	}
	neg := write("neg.json", `{"version":2,"fingerprint":"0123456789abcdef","items":[{"key":"k","bytes":-1}]}`)
	if _, err := loadPrewarmManifest(neg); err == nil {
		t.Fatal("negative-bytes manifest accepted")
	}
	ok := write("ok.json", `{"version":2,"fingerprint":"0123456789abcdef","items":[{"key":"k","bytes":10}]}`)
	if _, err := loadPrewarmManifest(ok); err != nil {
		t.Fatalf("valid manifest rejected: %v", err)
	}
}

// --- serve API ---

type fakeRunner struct {
	calls  int
	answer string
	err    error
	prompt string
}

func (f *fakeRunner) run(m Model, prompt string) (string, error) {
	f.calls++
	f.prompt = prompt
	if f.answer == "" {
		f.answer = "hola mundo"
	}
	return f.answer, f.err
}

func serveReq(mux http.Handler, method, path, body string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)
	return rec
}

func TestServeInvalidJSONIs400AndNeverGenerates(t *testing.T) {
	cliTestEnv(t)
	paths := []string{"/api/generate", "/api/chat", "/v1/chat/completions", "/v1/completions", "/api/embed", "/v1/embeddings"}
	bodies := []string{"{", "", `{"model":123,"prompt":"hola"}`, `{"prompt":"hola"} {"prompt":"otra"}`, `{"prompt":42}`, `[]`}
	for _, path := range paths {
		for _, body := range bodies {
			fake := &fakeRunner{}
			rec := serveReq(newServeMux(fake.run), http.MethodPost, path, body)
			if rec.Code != http.StatusBadRequest {
				t.Fatalf("POST %s body=%q status=%d, want 400 (%s)", path, body, rec.Code, rec.Body)
			}
			if fake.calls != 0 {
				t.Fatalf("POST %s body=%q: generation ran on invalid JSON", path, body)
			}
			if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
				t.Fatalf("POST %s body=%q content-type=%q", path, body, ct)
			}
			var decoded map[string]any
			if err := json.Unmarshal(rec.Body.Bytes(), &decoded); err != nil || decoded["error"] == nil {
				t.Fatalf("POST %s body=%q error body=%q", path, body, rec.Body)
			}
			if strings.HasPrefix(path, "/v1/") {
				errObj, ok := decoded["error"].(map[string]any)
				if !ok || errObj["code"] == nil || errObj["message"] == nil {
					t.Fatalf("POST %s body=%q want OpenAI error object, got %q", path, body, rec.Body)
				}
			}
		}
	}
	// Valid JSON but nothing to generate/embed is also a 400.
	for _, path := range paths {
		fake := &fakeRunner{}
		rec := serveReq(newServeMux(fake.run), http.MethodPost, path, `{}`)
		if rec.Code != http.StatusBadRequest || fake.calls != 0 {
			t.Fatalf("POST %s {} status=%d calls=%d, want 400/0", path, rec.Code, fake.calls)
		}
	}
}

func TestServeMethodsUnknownPathAndModel(t *testing.T) {
	cliTestEnv(t)
	fake := &fakeRunner{}
	mux := newServeMux(fake.run)
	if rec := serveReq(mux, http.MethodGet, "/api/generate", ""); rec.Code != http.StatusMethodNotAllowed ||
		rec.Header().Get("Allow") != http.MethodPost {
		t.Fatalf("GET /api/generate = %d Allow=%q, want 405/POST", rec.Code, rec.Header().Get("Allow"))
	}
	if rec := serveReq(mux, http.MethodPost, "/api/tags", `{}`); rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST /api/tags = %d, want 405", rec.Code)
	}
	for _, path := range []string{"/api/nope", "/v1/nope", "/nope"} {
		if rec := serveReq(mux, http.MethodGet, path, ""); rec.Code != http.StatusNotFound {
			t.Fatalf("GET %s = %d, want 404", path, rec.Code)
		}
	}
	if rec := serveReq(mux, http.MethodGet, "/", ""); rec.Code != http.StatusOK {
		t.Fatalf("GET / = %d, want 200", rec.Code)
	}
	rec := serveReq(mux, http.MethodPost, "/v1/chat/completions",
		`{"model":"no-existe","messages":[{"role":"user","content":"hola"}]}`)
	if rec.Code != http.StatusNotFound || !strings.Contains(rec.Body.String(), `"code":"model_not_found"`) {
		t.Fatalf("unknown model = %d %s, want 404 model_not_found", rec.Code, rec.Body)
	}
	if fake.calls != 0 {
		t.Fatal("generation ran for method/404/model errors")
	}
}

func TestServeGenerateChatCompletionsShapes(t *testing.T) {
	cliTestEnv(t)
	fake := &fakeRunner{answer: "respuesta"}
	mux := newServeMux(fake.run)

	rec := serveReq(mux, http.MethodPost, "/api/generate", `{"model":"qwen2.5:0.5b","prompt":"hola"}`)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"response":"respuesta"`) {
		t.Fatalf("generate = %d %s", rec.Code, rec.Body)
	}
	// OpenAI content parts and array prompt are valid input, not 400.
	rec = serveReq(mux, http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","messages":[{"role":"user","content":[{"type":"text","text":"hola"}]}]}`)
	if rec.Code != 200 || !strings.Contains(fake.prompt, "user: hola") {
		t.Fatalf("chat parts = %d %s prompt=%q", rec.Code, rec.Body, fake.prompt)
	}
	rec = serveReq(mux, http.MethodPost, "/v1/completions",
		`{"model":"qwen2.5:0.5b","prompt":["hola","mundo"]}`)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"object":"text_completion"`) ||
		!strings.Contains(rec.Body.String(), `"text":"respuesta"`) {
		t.Fatalf("completions = %d %s, want text_completion with text", rec.Code, rec.Body)
	}
	// Message without role / without content: 400, no generation.
	before := fake.calls
	for _, body := range []string{
		`{"messages":[{"content":"hola"}]}`,
		`{"messages":[{"role":"user","content":""}]}`,
	} {
		if rec := serveReq(mux, http.MethodPost, "/api/chat", body); rec.Code != 400 {
			t.Fatalf("chat %s = %d, want 400", body, rec.Code)
		}
	}
	if fake.calls != before {
		t.Fatal("generation ran for invalid messages")
	}
}

func TestServeStreamingPreservesWhitespaceAndFinishes(t *testing.T) {
	cliTestEnv(t)
	answer := "hola\nmundo  cruel"
	fake := &fakeRunner{answer: answer}
	mux := newServeMux(fake.run)

	rec := serveReq(mux, http.MethodPost, "/api/generate",
		`{"model":"qwen2.5:0.5b","prompt":"hola","stream":true}`)
	var joined strings.Builder
	done := false
	for _, line := range strings.Split(strings.TrimSpace(rec.Body.String()), "\n") {
		var chunk struct {
			Response string `json:"response"`
			Done     bool   `json:"done"`
		}
		if err := json.Unmarshal([]byte(line), &chunk); err != nil {
			t.Fatalf("ndjson line %q: %v", line, err)
		}
		joined.WriteString(chunk.Response)
		done = done || chunk.Done
	}
	if joined.String() != answer || !done {
		t.Fatalf("streamed %q done=%v, want exact %q + done", joined.String(), done, answer)
	}

	rec = serveReq(mux, http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","stream":true,"messages":[{"role":"user","content":"hola"}]}`)
	body := rec.Body.String()
	if !strings.Contains(body, `"finish_reason":"stop"`) || !strings.HasSuffix(strings.TrimSpace(body), "data: [DONE]") {
		t.Fatalf("SSE stream missing final stop/[DONE]: %s", body)
	}
	if got := strings.Join(splitStreamChunks(answer), ""); got != answer {
		t.Fatalf("splitStreamChunks concat %q != %q", got, answer)
	}
}

func TestServeEmbedArrayAndValidation(t *testing.T) {
	cliTestEnv(t)
	// Legacy fake backend has no model embedding path; hashing
	// answers only on explicit opt-in (default is model-or-error).
	t.Setenv("LIGHTLLAMA_EMBEDDINGS", "hashing")
	mux := newServeMux((&fakeRunner{}).run)
	rec := serveReq(mux, http.MethodPost, "/v1/embeddings",
		`{"model":"qwen2.5:0.5b","input":["hola","mundo"]}`)
	var decoded struct {
		Model      string      `json:"model"`
		Embeddings [][]float64 `json:"embeddings"`
		Data       []struct {
			Index int `json:"index"`
		} `json:"data"`
	}
	if rec.Code != 200 || json.Unmarshal(rec.Body.Bytes(), &decoded) != nil ||
		len(decoded.Embeddings) != 2 || len(decoded.Data) != 2 || decoded.Data[1].Index != 1 ||
		decoded.Model != "qwen2.5:0.5b" {
		t.Fatalf("embed array = %d %s", rec.Code, rec.Body)
	}
	for _, body := range []string{
		`{"model":"no-existe","input":"hola"}`,
		`{"model":"qwen2.5:0.5b","input":""}`,
		`{"model":"qwen2.5:0.5b","input":[]}`,
		`{"model":"qwen2.5:0.5b"}`,
	} {
		rec := serveReq(mux, http.MethodPost, "/api/embed", body)
		want := 400
		if strings.Contains(body, "no-existe") {
			want = 404
		}
		if rec.Code != want {
			t.Fatalf("embed %s = %d, want %d (%s)", body, rec.Code, want, rec.Body)
		}
	}
}

func TestServeModelsSortedWithRegistry(t *testing.T) {
	cliTestEnv(t)
	saveRegistry(map[string]Model{
		"aaa-custom": {Name: "aaa-custom", Repo: "repo/x", File: "x.gguf", SizeGB: 1, Kind: "dense", Runnable: true},
	})
	mux := newServeMux((&fakeRunner{}).run)
	rec := serveReq(mux, http.MethodGet, "/api/tags", "")
	var tags struct {
		Models []struct {
			Name string `json:"name"`
		} `json:"models"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &tags); err != nil || len(tags.Models) == 0 {
		t.Fatalf("tags = %s err=%v", rec.Body, err)
	}
	if tags.Models[0].Name != "aaa-custom" {
		t.Fatalf("registry model not listed first (sorted): %+v", tags.Models[:2])
	}
	for i := 1; i < len(tags.Models); i++ {
		if tags.Models[i-1].Name >= tags.Models[i].Name {
			t.Fatalf("tags not sorted: %q >= %q", tags.Models[i-1].Name, tags.Models[i].Name)
		}
	}
	rec = serveReq(mux, http.MethodGet, "/v1/models", "")
	if !strings.Contains(rec.Body.String(), `"id":"aaa-custom"`) {
		t.Fatalf("v1 models missing registry model: %s", rec.Body)
	}
}

func TestServeRunnerErrorIs500JSON(t *testing.T) {
	cliTestEnv(t)
	mux := newServeMux((&fakeRunner{err: fmt.Errorf("boom")}).run)
	// Ollama defaults to streaming: keepalive commits 200 + empty
	// chunk immediately, then the protocol error frame.
	rec := serveReq(mux, http.MethodPost, "/api/generate", `{"prompt":"hola"}`)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"keepalive":true`) ||
		!strings.Contains(rec.Body.String(), `"error":"boom"`) {
		t.Fatalf("runner error = %d %s, want keepalive + error frame", rec.Code, rec.Body)
	}
	rec = serveReq(mux, http.MethodPost, "/api/generate", `{"prompt":"hola","stream":false}`)
	if rec.Code != 500 || !strings.Contains(rec.Body.String(), `"error":"boom"`) {
		t.Fatalf("non-stream runner error = %d %s, want 500 JSON", rec.Code, rec.Body)
	}
}

func TestParseServeArgs(t *testing.T) {
	noEnv := func(string) string { return "" }
	if host, port, err := parseServeArgs(nil, noEnv); err != nil || host != "127.0.0.1" || port != "11434" {
		t.Fatalf("defaults %s:%s %v", host, port, err)
	}
	env := func(k string) string {
		if k == "OLLAMA_HOST" {
			return "[::1]:9999"
		}
		return ""
	}
	if host, port, err := parseServeArgs([]string{"--port=0"}, env); err != nil || host != "::1" || port != "0" {
		t.Fatalf("env+flag %s:%s %v", host, port, err)
	}
	if host, port, err := parseServeArgs([]string{"--host", "0.0.0.0:1234"}, noEnv); err != nil || host != "0.0.0.0" || port != "1234" {
		t.Fatalf("--host host:port %s:%s %v", host, port, err)
	}
	for _, args := range [][]string{
		{"--bogus"}, {"--port"}, {"--port", "99999"}, {"--port=abc"},
		{"--port", "-1"}, {"--host", "http://127.0.0.1:11434"}, {"extra"},
	} {
		if _, _, err := parseServeArgs(args, noEnv); err == nil {
			t.Fatalf("parseServeArgs(%v) accepted", args)
		}
	}
}

// --- misc CLI helpers ---

func TestRemoveModelCreateArgsNonNegInt(t *testing.T) {
	cliTestEnv(t)
	saveRegistry(map[string]Model{"mio": {Name: "mio", Repo: "r", File: "f.gguf", SizeGB: 1, Kind: "dense", Runnable: true}})
	if err := removeModel("mio"); err != nil {
		t.Fatal(err)
	}
	if err := removeModel("mio"); err == nil || !strings.Contains(err.Error(), "not found") {
		t.Fatalf("second rm err=%v, want not found", err)
	}
	if name, file, err := parseCreateArgs([]string{"nuevo", "-f", "Modelfile"}); err != nil || name != "nuevo" || file != "Modelfile" {
		t.Fatalf("create args %q %q %v", name, file, err)
	}
	for _, args := range [][]string{nil, {"nuevo", "-f"}, {"nuevo", "--bogus"}, {"nuevo", "extra"}} {
		if _, _, err := parseCreateArgs(args); err == nil {
			t.Fatalf("parseCreateArgs(%v) accepted", args)
		}
	}
	if n, err := parseNonNegIntArg("usage", "layer", "3"); err != nil || n != 3 {
		t.Fatalf("layer 3 = %d %v", n, err)
	}
	for _, s := range []string{"x", "-1", "1.5"} {
		if _, err := parseNonNegIntArg("usage", "layer", s); err == nil {
			t.Fatalf("parseNonNegIntArg(%q) accepted", s)
		}
	}
	if err := requireExactArgs("lightllama x", []string{"a"}, 0); err == nil {
		t.Fatal("requireExactArgs accepted extra arg")
	}
}
