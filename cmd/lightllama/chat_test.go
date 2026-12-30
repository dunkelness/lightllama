package main

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

// fakeChatEngine records histories and streams a canned reply in chunks.
type fakeChatEngine struct {
	histories [][]ChatMessage
	chunks    []string
	err       error
	partial   string // returned with err, after streaming chunks
	calls     int
}

func (f *fakeChatEngine) turn(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error) {
	f.calls++
	f.histories = append(f.histories, append([]ChatMessage(nil), messages...))
	var full strings.Builder
	for _, c := range f.chunks {
		full.WriteString(c)
		if onText != nil && !onText(c) {
			return full.String(), nil // stopped early, like Ctrl-C
		}
	}
	if f.err != nil {
		return f.partial, f.err
	}
	return full.String(), nil
}

func chatDepsFor(native, fallback *fakeChatEngine, mode string) func(Model) (chatDeps, error) {
	return func(m Model) (chatDeps, error) {
		d := chatDeps{mode: mode}
		if native != nil {
			d.native = native.turn
		}
		if fallback != nil {
			d.fallback = fallback.turn
		}
		return d, nil
	}
}

func TestRunChatInteractiveHistoryStreamingAndBye(t *testing.T) {
	cliTestEnv(t)
	native := &fakeChatEngine{chunks: []string{"</think>Ho", "la", "!"}} // qwen4 template opens <think> in prompt
	var out, errOut bytes.Buffer
	in := strings.NewReader("primero\nsegundo\n/bye\nnunca\n")
	err := runChat([]string{"qwen4:35b-a3b"}, in, &out, &errOut, true, chatDepsFor(native, nil, "native"))
	if err != nil {
		t.Fatal(err)
	}
	if native.calls != 2 {
		t.Fatalf("calls=%d, want 2 (/bye exits, trailing line ignored)", native.calls)
	}
	// Second turn must carry full history: user, assistant, user.
	h := native.histories[1]
	if len(h) != 3 || h[0].Content != "primero" || h[1].Role != "assistant" || h[1].Content != "Hola!" || h[2].Content != "segundo" {
		t.Fatalf("history turn2 = %+v", h)
	}
	if !strings.Contains(out.String(), ">>> ") || strings.Count(out.String(), "Hola!") != 2 {
		t.Fatalf("out=%q", out.String())
	}
}

func TestRunChatCommandsClearSystemMultilineUnknown(t *testing.T) {
	cliTestEnv(t)
	native := &fakeChatEngine{chunks: []string{"ok"}}
	var out, errOut bytes.Buffer
	in := strings.NewReader("/set system Sé breve\n/show system\n/show info\n/inventado\n\"\"\"\nlínea uno\nlínea dos\n\"\"\"\n/clear\ndespués\n/bye\n")
	err := runChat([]string{"qwen2.5:0.5b"}, in, &out, &errOut, true, chatDepsFor(native, nil, "native"))
	if err != nil {
		t.Fatal(err)
	}
	if native.calls != 2 {
		t.Fatalf("calls=%d, want 2 (commands are not sent to the model)", native.calls)
	}
	h := native.histories[0]
	if len(h) != 2 || h[0].Role != "system" || h[0].Content != "Sé breve" || h[1].Content != "línea uno\nlínea dos" {
		t.Fatalf("multiline history=%+v", h)
	}
	// /clear keeps the system message, drops the conversation.
	h = native.histories[1]
	if len(h) != 2 || h[0].Role != "system" || h[1].Content != "después" {
		t.Fatalf("after /clear history=%+v", h)
	}
	for _, want := range []string{"Sé breve", "model=qwen2.5:0.5b", "Cleared session context."} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("out %q missing %q", out.String(), want)
		}
	}
	if !strings.Contains(errOut.String(), "unknown command") {
		t.Fatalf("errOut=%q, want unknown-command note", errOut.String())
	}
}

func TestRunChatOneShotAndPipedStdin(t *testing.T) {
	cliTestEnv(t)
	native := &fakeChatEngine{chunks: []string{"</think>respuesta"}}
	var out, errOut bytes.Buffer
	if err := runChat([]string{"deepseek-v4.1:flash", "hola", "mundo"}, strings.NewReader(""), &out, &errOut, false, chatDepsFor(native, nil, "native")); err != nil {
		t.Fatal(err)
	}
	if native.histories[0][0].Content != "hola mundo" || out.String() != "respuesta\n" {
		t.Fatalf("one-shot history=%+v out=%q", native.histories[0], out.String())
	}
	// Piped stdin with no prompt arg is a single prompt (Ollama).
	out.Reset()
	native.chunks = []string{"respuesta"}
	if err := runChat([]string{"qwen2.5:0.5b"}, strings.NewReader("desde pipe\n"), &out, &errOut, false, chatDepsFor(native, nil, "native")); err != nil {
		t.Fatal(err)
	}
	if native.histories[1][0].Content != "desde pipe" {
		t.Fatalf("piped history=%+v", native.histories[1])
	}
	if err := runChat([]string{"qwen2.5:0.5b"}, strings.NewReader("  \n"), &out, &errOut, false, chatDepsFor(native, nil, "native")); err == nil {
		t.Fatal("empty piped stdin accepted")
	}
}

func TestRunChatFallbackRules(t *testing.T) {
	cliTestEnv(t)
	boom := errors.New("native: unsupported tensor type")
	// Dense runnable: native fails before any text -> llama.cpp fallback, said out loud.
	native := &fakeChatEngine{err: boom}
	fallback := &fakeChatEngine{chunks: []string{"desde llama"}}
	var out, errOut bytes.Buffer
	err := runChat([]string{"qwen2.5:0.5b", "hola"}, strings.NewReader(""), &out, &errOut, false, chatDepsFor(native, fallback, "native"))
	if err != nil || fallback.calls != 1 || !strings.Contains(out.String(), "desde llama") {
		t.Fatalf("fallback: err=%v calls=%d out=%q", err, fallback.calls, out.String())
	}
	if !strings.Contains(errOut.String(), "falling back to llama.cpp") || !strings.Contains(errOut.String(), "unsupported tensor") {
		t.Fatalf("fallback not explicit: errOut=%q", errOut.String())
	}
	// MoE (no fallback wired): native error is returned, nothing fabricated.
	native = &fakeChatEngine{err: boom}
	out.Reset()
	err = runChat([]string{"qwen4:35b-a3b", "hola"}, strings.NewReader(""), &out, &errOut, false, chatDepsFor(native, nil, "native"))
	if !errors.Is(err, boom) || out.Len() != 0 {
		t.Fatalf("MoE: err=%v out=%q, want native error and no fake text", err, out.String())
	}
	// Partial streaming then failure: never fall back (would duplicate).
	native = &fakeChatEngine{chunks: []string{"parcial"}, err: boom, partial: "parcial"}
	fallback = &fakeChatEngine{chunks: []string{"duplicado"}}
	out.Reset()
	err = runChat([]string{"qwen2.5:0.5b", "hola"}, strings.NewReader(""), &out, &errOut, false, chatDepsFor(native, fallback, "native"))
	if !errors.Is(err, boom) || fallback.calls != 0 || out.String() != "parcial\n" {
		t.Fatalf("partial: err=%v fallbackCalls=%d out=%q", err, fallback.calls, out.String())
	}
}

func TestRunChatInteractiveErrorKeepsChattingAndRollsBack(t *testing.T) {
	cliTestEnv(t)
	native := &fakeChatEngine{err: errors.New("boom")}
	var out, errOut bytes.Buffer
	in := strings.NewReader("uno\n/bye\n")
	if err := runChat([]string{"qwen4:35b-a3b"}, in, &out, &errOut, true, chatDepsFor(native, nil, "native")); err != nil {
		t.Fatalf("interactive error should not exit the REPL: %v", err)
	}
	if !strings.Contains(errOut.String(), "Error: boom") {
		t.Fatalf("errOut=%q", errOut.String())
	}
}

func TestParseRunArgsAndEngineMode(t *testing.T) {
	cliTestEnv(t)
	opts, err := parseRunArgs([]string{"--verbose", "--nowordwrap", "qwen2.5:0.5b", "--esto", "es prompt"})
	if err != nil || !opts.verbose || opts.prompt != "--esto es prompt" {
		t.Fatalf("opts=%+v err=%v", opts, err)
	}
	for _, args := range [][]string{
		nil, {"--verbose"}, {"no-existe", "hola"},
		{"--keepalive", "5m", "qwen2.5:0.5b"},
		{"--format", "json", "qwen2.5:0.5b"},
		{"--inventado", "qwen2.5:0.5b"},
	} {
		if _, err := parseRunArgs(args); err == nil {
			t.Fatalf("args=%v accepted, want clear error", args)
		}
	}
	for v, want := range map[string]string{"": "native", "native": "native", "auto": "native", "llama": "llama", "llama.cpp": "llama"} {
		got, err := engineMode(func(string) string { return v })
		if err != nil || got != want {
			t.Fatalf("engineMode(%q)=%q,%v want %q", v, got, err, want)
		}
	}
	if _, err := engineMode(func(string) string { return "cuda" }); err == nil {
		t.Fatal("bogus LIGHTLLAMA_ENGINE accepted")
	}
	// LIGHTLLAMA_ENGINE=llama on a MoE alias: clear error, no fake run.
	t.Setenv("LIGHTLLAMA_ENGINE", "llama")
	m, _ := resolve("qwen4:35b-a3b")
	if _, err := productionChatDeps(m); err == nil || !strings.Contains(err.Error(), "native engine") {
		t.Fatalf("llama-on-MoE err=%v", err)
	}
}

func TestTrimHistoryKeepsSystemAndNewest(t *testing.T) {
	long := strings.Repeat("palabra ", 200)
	msgs := []ChatMessage{{Role: "system", Content: "sys"}}
	for i := 0; i < 6; i++ {
		msgs = append(msgs,
			ChatMessage{Role: "user", Content: long},
			ChatMessage{Role: "assistant", Content: long})
	}
	msgs = append(msgs, ChatMessage{Role: "user", Content: "última"})
	trimmed, dropped := trimHistory(msgs, 300)
	if dropped == 0 || trimmed[0].Role != "system" || trimmed[len(trimmed)-1].Content != "última" {
		t.Fatalf("trimmed=%d dropped=%d first=%+v last=%+v", len(trimmed), dropped, trimmed[0], trimmed[len(trimmed)-1])
	}
	if len(trimmed) >= len(msgs) {
		t.Fatal("history not trimmed")
	}
}

// TestArchGenerateOnTokenStreamingAndStop proves the native Generate
// loop really streams sampled tokens and stops when asked (the hook
// chat Ctrl-C and stdout streaming rely on, all three architectures
// share the same three lines).
func TestArchGenerateOnTokenStreamingAndStop(t *testing.T) {
	f := newArchFixture("qwen3", map[string]string{
		"qwen3.block_count":                      "1",
		"qwen3.attention.head_count":             "2",
		"qwen3.attention.head_count_kv":          "1",
		"qwen3.attention.key_length":             "2",
		"qwen3.attention.layer_norm_rms_epsilon": "1e-06",
	})
	f.add("token_embd.weight", []uint64{4, 4}, []float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1})
	p := "blk.0."
	f.add(p+"attn_norm.weight", []uint64{4}, ones(4))
	f.add(p+"attn_q.weight", []uint64{4, 4}, make([]float32, 16))
	f.add(p+"attn_k.weight", []uint64{4, 2}, make([]float32, 8))
	f.add(p+"attn_v.weight", []uint64{4, 2}, make([]float32, 8))
	f.add(p+"attn_output.weight", []uint64{4, 4}, make([]float32, 16))
	f.add(p+"ffn_norm.weight", []uint64{4}, ones(4))
	f.add(p+"ffn_gate.weight", []uint64{4, 4}, make([]float32, 16))
	f.add(p+"ffn_up.weight", []uint64{4, 4}, make([]float32, 16))
	f.add(p+"ffn_down.weight", []uint64{4, 4}, make([]float32, 16))
	f.add("output_norm.weight", []uint64{4}, ones(4))
	head := make([]float32, 16)
	head[3*4+0] = 1 // token 0 -> argmax 3, token 3 -> argmax 3 (loops)
	head[3*4+3] = 1
	f.add("output.weight", []uint64{4, 4}, head)
	m, err := archModelFromTensors(f.info, f.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	var streamed []int
	got, _, _, err := m.GenerateStream([]int{0}, 100, SamplerConfig{Temperature: 0, RepeatPenalty: 1}, []int{2}, nil,
		func(id int) error {
			streamed = append(streamed, id)
			if len(streamed) >= 3 {
				return errStopGeneration
			}
			return nil
		})
	if !errors.Is(err, errStopGeneration) {
		t.Fatalf("err=%v, want errStopGeneration", err)
	}
	err = nil
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 || len(streamed) != 3 || got[0] != streamed[0] {
		t.Fatalf("got=%v streamed=%v, want 3 streamed tokens then stop", got, streamed)
	}
}

func TestTranscriptPrompt(t *testing.T) {
	got := transcriptPrompt([]ChatMessage{
		{Role: "system", Content: "s"},
		{Role: "user", Content: "u"},
		{Role: "assistant", Content: "a"},
		{Role: "user", Content: "u2"},
	})
	want := "System: s\n\nUser: u\n\nAssistant: a\n\nUser: u2\n\nAssistant:"
	if got != want {
		t.Fatalf("transcript=%q want %q", got, want)
	}
}

func TestRunChatBannerHonestEngineAndSetSystemSpacing(t *testing.T) {
	cliTestEnv(t)
	fallback := &fakeChatEngine{chunks: []string{"ok"}}
	var out, errOut bytes.Buffer
	in := strings.NewReader("/set  system   Sé breve\n/show system\n/bye\n")
	err := runChat([]string{"qwen2.5:0.5b"}, in, &out, &errOut, true, chatDepsFor(nil, fallback, "llama"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "llama.cpp engine") || strings.Contains(out.String(), "native engine, streaming") {
		t.Fatalf("banner must not claim native streaming on llama path: %q", out.String())
	}
	if !strings.Contains(out.String(), "Sé breve") || strings.Contains(out.String(), "/set") {
		t.Fatalf("/set system with extra spaces leaked command into prompt: %q", out.String())
	}
}

func TestRunChatDebugStatsCommands(t *testing.T) {
	cliTestEnv(t)
	native := &fakeChatEngine{chunks: []string{"Ho", "la"}}
	var out, errOut bytes.Buffer
	in := strings.NewReader("/stats\n/help\nhola\n/stats\n/debug\nsegundo\n/debug off\ntercero\n/stats\n/bye\n")
	err := runChat([]string{"qwen4:35b-a3b"}, in, &out, &errOut, true, chatDepsFor(native, nil, "native"))
	if err != nil {
		t.Fatal(err)
	}
	o := out.String()
	for _, want := range []string{
		"no responses yet", "/debug [on|off]", "/stats",
		"last response:", "engine=LightLlama native", "session: turns=1",
		"Debug on:", "Debug off:", "session: turns=3",
		"time split: io_wall=", "compute+other=",
	} {
		if !strings.Contains(o, want) {
			t.Fatalf("out missing %q:\n%s", want, o)
		}
	}
	// Debug auto-stats only for the debug turn (segundo), on stderr.
	if n := strings.Count(errOut.String(), "stats: engine="); n != 1 {
		t.Fatalf("debug auto-stats count=%d, want 1; errOut=%q", n, errOut.String())
	}
	// /debug with a bogus argument is a clear error, session survives.
	out.Reset()
	errOut.Reset()
	in = strings.NewReader("/debug quizas\n/stats extra\n/bye\n")
	if err := runChat([]string{"qwen4:35b-a3b"}, in, &out, &errOut, true, chatDepsFor(native, nil, "native")); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(errOut.String(), "unknown /debug command") || !strings.Contains(errOut.String(), "unknown /stats command") {
		t.Fatalf("errOut=%q", errOut.String())
	}
}

func TestRunChatNormalCleanVerboseStats(t *testing.T) {
	cliTestEnv(t)
	native := &fakeChatEngine{chunks: []string{"</think>respuesta"}}
	var out, errOut bytes.Buffer
	// Normal one-shot: reply only, nothing technical on stderr.
	if err := runChat([]string{"qwen4:35b-a3b", "hola"}, strings.NewReader(""), &out, &errOut, false, chatDepsFor(native, nil, "native")); err != nil {
		t.Fatal(err)
	}
	if out.String() != "respuesta\n" || errOut.Len() != 0 {
		t.Fatalf("normal: out=%q errOut=%q", out.String(), errOut.String())
	}
	// --verbose/--debug: stats block on stderr, stdout stays clean.
	for _, flag := range []string{"--verbose", "--debug"} {
		out.Reset()
		errOut.Reset()
		if err := runChat([]string{flag, "qwen4:35b-a3b", "hola"}, strings.NewReader(""), &out, &errOut, false, chatDepsFor(native, nil, "native")); err != nil {
			t.Fatal(err)
		}
		if out.String() != "respuesta\n" {
			t.Fatalf("%s stdout polluted: %q", flag, out.String())
		}
		for _, want := range []string{"stats: engine=LightLlama native", "ttft=", "time split:"} {
			if !strings.Contains(errOut.String(), want) {
				t.Fatalf("%s errOut missing %q: %q", flag, want, errOut.String())
			}
		}
	}
}

func TestRunChatStatsEngineLabels(t *testing.T) {
	cliTestEnv(t)
	// Auto-routed llama.cpp is labelled auto, with backend n/d split.
	fallback := &fakeChatEngine{chunks: []string{"desde llama"}}
	depsFor := func(m Model) (chatDeps, error) {
		return chatDeps{mode: "llama", autoLlama: true, fallback: fallback.turn}, nil
	}
	var out, errOut bytes.Buffer
	in := strings.NewReader("hola\n/stats\n/bye\n")
	if err := runChat([]string{"qwen2.5:0.5b"}, in, &out, &errOut, true, depsFor); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"llama.cpp engine (auto)", "engine=llama.cpp (auto)", "ttft=n/d", "time split: n/d", "(est.)"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("auto llama out missing %q:\n%s", want, out.String())
		}
	}
	// MLX mode: labelled MLX, backend footer counts win over estimates.
	mlx := &fakeChatEngine{chunks: []string{"desde mlx"}}
	backendStats := func() *backendGenStats {
		return &backendGenStats{PromptTokens: 12, GeneratedTokens: 34, DecodeTokPerS: 56.789, PeakMemoryBytes: 1 << 30}
	}
	depsFor = func(m Model) (chatDeps, error) {
		return chatDeps{mode: "mlx", mlx: mlx.turn, backendStats: backendStats}, nil
	}
	out.Reset()
	in = strings.NewReader("hola\n/stats\n/bye\n")
	if err := runChat([]string{"qwen2.5:0.5b"}, in, &out, &errOut, true, depsFor); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"MLX engine (mlx-lm)", "engine=MLX (mlx-lm)", "prompt=12 generated=34", "decode=56.79 tok/s", "backend peak_memory="} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("mlx out missing %q:\n%s", want, out.String())
		}
	}
	// Native failure -> llama.cpp labelled fallback in stats.
	native := &fakeChatEngine{err: errors.New("boom")}
	fallback = &fakeChatEngine{chunks: []string{"rescate"}}
	out.Reset()
	errOut.Reset()
	in = strings.NewReader("hola\n/stats\n/bye\n")
	if err := runChat([]string{"qwen2.5:0.5b"}, in, &out, &errOut, true, chatDepsFor(native, fallback, "native")); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "engine=llama.cpp (fallback)") {
		t.Fatalf("fallback stats label missing:\n%s", out.String())
	}
	if !strings.Contains(errOut.String(), "falling back to llama.cpp") {
		t.Fatalf("fallback note must stay visible in normal mode: %q", errOut.String())
	}
}

func TestEngineModeMLXAndDebugFlag(t *testing.T) {
	cliTestEnv(t)
	if mode, err := engineMode(func(string) string { return "mlx" }); err != nil || mode != "mlx" {
		t.Fatalf("engineMode(mlx)=%q,%v", mode, err)
	}
	opts, err := parseRunArgs([]string{"--debug", "qwen2.5:0.5b", "hola"})
	if err != nil || !opts.verbose || opts.prompt != "hola" {
		t.Fatalf("opts=%+v err=%v", opts, err)
	}
}

// Deep state is visible where stats belong (/stats, /show info) and
// nowhere in normal output: a normal MoE turn prints only the reply.
func TestRunChatStatsShowsDeepNormalClean(t *testing.T) {
	cliTestEnv(t)
	native := &fakeChatEngine{chunks: []string{"respuesta"}}
	depsFor := func(m Model) (chatDeps, error) {
		return chatDeps{mode: "native", native: native.turn,
			routeStatus: func() string {
				return "ml_route=index deep=on bytes=123 ram_bytes=123 budget=456 routes=1 components=6 skipped=5"
			}}, nil
	}
	var out, errOut bytes.Buffer
	in := strings.NewReader("/stats\nhola\n/stats\n/show info\n/bye\n")
	if err := runChat([]string{"qwen4:35b-a3b"}, in, &out, &errOut, true, depsFor); err != nil {
		t.Fatal(err)
	}
	if n := strings.Count(out.String(), "deep=on bytes=123"); n != 3 {
		t.Fatalf("deep=on shown %d times in /stats+/show, want 3:\n%s", n, out.String())
	}
	if strings.Contains(errOut.String(), "deep=") || strings.Contains(errOut.String(), "native-decode") ||
		strings.Contains(errOut.String(), "stats:") {
		t.Fatalf("normal run leaked technical stats to stderr: %q", errOut.String())
	}
}


func TestChatProjectDirectiveAliases(t *testing.T) {
 for in,want:=range map[string]string{
  "/projects":"/files",
  "/project":"/files",
  "/project off":"/files off",
  "/project:/tmp/w task":"/files:/tmp/w task",
  `/project "/tmp/with spaces" task`:`/files "/tmp/with spaces" task`,
  "/projectile is text":"/projectile is text",
  "tell me about /project":"tell me about /project",
 }{
  if got:=normalizeProjectDirective(in);got!=want{t.Fatalf("%q -> %q want %q",in,got,want)}
 }
}

func TestRunChatConvenienceCommandsAreNotPrompts(t *testing.T) {
 cliTestEnv(t)
 native:=&fakeChatEngine{chunks:[]string{"ok"}}
 var out,errOut bytes.Buffer
 root:=t.TempDir()
 in:=strings.NewReader("/models --remote\n/pull\n/top --json\n/project "+root+"\n/projects\n/project off\nhello\n/bye\n")
 if err:=runChat([]string{"qwen2.5:0.5b"},in,&out,&errOut,true,chatDepsFor(native,nil,"native"));err!=nil{t.Fatal(err)}
 if native.calls!=1{t.Fatalf("commands invoked model %d times",native.calls)}
 for _,want:=range []string{"qwen2.5:0.5b","Current model:","generated_at","Agent on: files=","Agent files=","Agent off:"}{
  if !strings.Contains(out.String(),want){t.Fatalf("output missing %q in %q",want,out.String())}
 }
 if !strings.Contains(errOut.String(),"usage:"){t.Fatalf("invalid pull must show usage, got %q",errOut.String())}
 if len(native.histories[0])!=1||native.histories[0][0].Content!="hello"{t.Fatalf("command leaked to model: %+v",native.histories[0])}
}

func TestRunChatParameterValidation(t *testing.T) {
 t.Setenv("LIGHTLLAMA_TEMP","0.1")
 if e:=setChatParameter("temp","0.4");e!=nil{t.Fatal(e)}
 if samplerFromEnv().Temperature!=0.4{t.Fatal("temperature not updated")}
 for _,p:=range [][2]string{{"temp","NaN"},{"top_p","2"},{"context","1"},{"max_new","0"},{"shell","yes"}}{if e:=setChatParameter(p[0],p[1]);e==nil{t.Fatalf("invalid parameter accepted: %v",p)}}
}
