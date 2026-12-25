package main

import (
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSamplerPenaltiesMinPDeterminism(t *testing.T) {
	logits := []float32{5, 4.9, 0, -5}
	cfg := defaultSampler()
	cfg.Temperature = 0
	if got := sampleLogits(logits, cfg, nil, nil); got != 0 {
		t.Fatalf("greedy=%d want 0", got)
	}
	// Repeat penalty must demote the already-generated winner.
	cfg.RepeatPenalty = 2
	if got := sampleLogits(logits, cfg, []int{0, 0, 0}, nil); got != 1 {
		t.Fatalf("repeat-penalized=%d want 1", got)
	}
	// NaN/+Inf are impossible; empty is -1, never a panic.
	if got := sampleLogits([]float32{float32(math.NaN()), 1, float32(math.Inf(1))}, cfg, nil, nil); got != 1 {
		t.Fatalf("nan/inf=%d want 1", got)
	}
	if got := sampleLogits(nil, cfg, nil, nil); got != -1 {
		t.Fatalf("empty=%d want -1", got)
	}
	// Seeded sampling is reproducible and min-p/top-p keep it in the head.
	cfg = defaultSampler()
	cfg.Seed = 42
	a := sampleLogits(logits, cfg, nil, rand.New(rand.NewSource(42)))
	b := sampleLogits(logits, cfg, nil, rand.New(rand.NewSource(42)))
	if a != b || a > 1 {
		t.Fatalf("seeded a=%d b=%d", a, b)
	}
	args := strings.Join(llamaSamplerArgs(cfg), " ")
	for _, want := range []string{"--temp", "--top-k 40", "--min-p", "--repeat-penalty", "--seed 42"} {
		if !strings.Contains(args, want) {
			t.Fatalf("llama args %q missing %q", args, want)
		}
	}
}

func TestQuantizedKV(t *testing.T) {
	v := []float32{1, -0.5, 0.25, 0, 0.1, -0.1, 0.75, -1}
	for quant, tol := range map[string]float32{"q8_0": 0.01, "q4_0": 0.16} {
		kv := &KVCache{Quant: quant}
		kv.Append(v, v)
		got := kv.KVec(0)
		for i := range v {
			if math.Abs(float64(got[i]-v[i])) > float64(tol) {
				t.Fatalf("%s[%d]=%v want ~%v", quant, i, got[i], v[i])
			}
		}
	}
	q8 := &KVCache{Quant: "q8_0"}
	q4 := &KVCache{Quant: "q4_0"}
	f32 := &KVCache{}
	for i := 0; i < 10; i++ {
		q8.Append(v, v)
		q4.Append(v, v)
		f32.Append(v, v)
	}
	if !(q4.Bytes() < q8.Bytes() && q8.Bytes() < f32.Bytes()/2) {
		t.Fatalf("bytes q4=%d q8=%d f32=%d", q4.Bytes(), q8.Bytes(), f32.Bytes())
	}
	// Sliding window caps growth.
	win := &KVCache{Quant: "q8_0", Max: 3}
	for i := 0; i < 7; i++ {
		win.Append(v, v)
	}
	if win.Len() != 3 || win.Evicted() != 4 {
		t.Fatalf("window len=%d evicted=%d", win.Len(), win.Evicted())
	}
	if out := attention([]float32{1, 0}, &KVCache{Quant: "q4_0"}); len(out) != 2 {
		t.Fatalf("empty attention %v", out)
	}
}

func TestAutoContextPlanVirtualRAG(t *testing.T) {
	t.Setenv("LIGHTLLAMA_CONTEXT", "")
	t.Setenv("LIGHTLLAMA_KV_BUDGET_MB", "512")
	m := Model{Name: "x", SizeGB: 0.4, Kind: "dense-tiny"}
	// A 2M-token project must NOT force a 1M KV window: RAG retrieves a
	// bounded slice, the rest is virtual context.
	plan := autoContextPlan(m, "arregla el sampler", 2_000_000)
	if plan.ContextTokens > 32768 {
		t.Fatalf("context=%d, project size leaked into KV window (%+v)", plan.ContextTokens, plan)
	}
	if plan.VirtualTokens < 2_000_000 || plan.RetrievedTokens != 8192 {
		t.Fatalf("virtual=%d retrieved=%d", plan.VirtualTokens, plan.RetrievedTokens)
	}
	if plan.KVType != "q8_0" || plan.KVBytesEst > plan.KVBudgetBytes {
		t.Fatalf("kv=%s est=%d budget=%d", plan.KVType, plan.KVBytesEst, plan.KVBudgetBytes)
	}
	// Tiny KV budget forces q4_0 and/or a smaller window.
	t.Setenv("LIGHTLLAMA_KV_BUDGET_MB", "1")
	big := Model{Name: "y", SizeGB: 21, Kind: "moe"}
	plan = autoContextPlan(big, strings.Repeat("palabra ", 20000), 0)
	if plan.KVType != "q4_0" {
		t.Fatalf("kv=%s want q4_0 under 1MiB budget", plan.KVType)
	}
	// Long prompt grows by tiers, not straight to 262k.
	t.Setenv("LIGHTLLAMA_KV_BUDGET_MB", "8192")
	plan = autoContextPlan(m, strings.Repeat("hola mundo ", 4000), 0)
	if plan.ContextTokens < 16384 || plan.ContextTokens > 65536 {
		t.Fatalf("long-prompt context=%d", plan.ContextTokens)
	}
}

func TestMemoryRAGRelevanceBudgetCompact(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	remember("user", "El sampler de LightLlama usa top-p y penalización de repetición")
	remember("user", "Receta de tortilla con cebolla y patatas")
	remember("user", "El sampler de LightLlama usa top-p y penalización de repetición") // dup
	hits := searchMemory("sampler top-p repetición", 5)
	if len(hits) != 1 || !strings.Contains(hits[0].Text, "sampler") {
		t.Fatalf("hits=%+v", hits)
	}
	if hits := searchMemory("astrofísica cuántica orbital", 5); len(hits) != 0 {
		t.Fatalf("irrelevant hits injected: %+v", hits)
	}
	ctx := ragContext("¿qué usa el sampler?")
	if !strings.Contains(ctx, "Memoria relevante") || strings.Contains(ctx, "tortilla") {
		t.Fatalf("rag ctx:\n%s", ctx)
	}
	// Compaction: UTF-8 safe, keeps facts, dedups.
	long := strings.Repeat("áéíóú relleno sin datos. ", 300) + "El puerto es 11434 y la ruta /api/chat funciona."
	remember("assistant", long)
	before, after := compactMemory()
	if after > before {
		t.Fatalf("compact %d -> %d", before, after)
	}
	for _, r := range loadMemory() {
		if strings.Contains(r.Text, "11434") && !r.Compacted {
			t.Fatalf("long record not compacted")
		}
		if !strings.ContainsRune(r.Text, 'á') && strings.Contains(r.Text, "relleno") {
			t.Fatalf("utf8 broken: %q", r.Text[:80])
		}
	}
	if st, err := os.Stat(memoryPath()); err != nil || st.Mode().Perm() != 0o600 {
		t.Fatalf("memory perms %v err=%v", st.Mode(), err)
	}
}

func TestProjectIndexSkipsSecretsAndSearches(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	root := t.TempDir()
	write := func(rel, content string) {
		p := filepath.Join(root, rel)
		_ = os.MkdirAll(filepath.Dir(p), 0o755)
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("sampler.go", "package x\n// sampleLogits aplica top-p min-p y repeat penalty\n")
	write("README.md", "# Proyecto\nDocumentación general del proyecto.\n")
	write(".env", "API_KEY=secreto-sampler-top-p\n")
	write("node_modules/dep/index.js", "sampler top-p repeat penalty en dependencia\n")
	write("ignored.txt", "sampler top-p repeat penalty ignorado\n")
	write(".gitignore", "ignored.txt\n")
	files, chunks, _, err := indexProject(root)
	if err != nil || files < 2 || chunks < 2 {
		t.Fatalf("index files=%d chunks=%d err=%v", files, chunks, err)
	}
	hits := searchProject(root, "sampler top-p repeat penalty", 5)
	if len(hits) == 0 || hits[0].Path != "sampler.go" {
		t.Fatalf("hits=%+v", hits)
	}
	for _, h := range hits {
		if h.Path == ".env" || strings.HasPrefix(h.Path, "node_modules") || h.Path == "ignored.txt" {
			t.Fatalf("secret/ignored file indexed: %s", h.Path)
		}
		if strings.Contains(h.Text, "secreto") {
			t.Fatalf("secret leaked into index")
		}
	}
	// Incremental re-index keeps working and stays searchable.
	if _, _, _, err := indexProject(root); err != nil {
		t.Fatal(err)
	}
	if hits := searchProject(root, "sampleLogits", 5); len(hits) == 0 {
		t.Fatal("no hits after incremental re-index")
	}
	if ctx := projectContext(root, "sampler"); !strings.Contains(ctx, "sampler.go") {
		t.Fatalf("project ctx %q", ctx)
	}
	// Path traversal is rejected, normal writes work.
	if err := safeWriteProjectFile(root, "../escape.txt", "x"); err == nil {
		t.Fatal("traversal accepted")
	}
	if err := safeWriteProjectFile(root, "/etc/passwd", "x"); err == nil {
		t.Fatal("absolute path accepted")
	}
	if err := safeWriteProjectFile(root, "sub/ok.txt", "hola"); err != nil {
		t.Fatal(err)
	}
}
