package main

// CLI robustness (fase7): hello command, native-run without args must
// not panic, unknown models fail clearly before any GGUF mapping, and
// the context/KV printed by the CLI is the plan applied to native KV.

import (
	"bytes"
	"fmt"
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
