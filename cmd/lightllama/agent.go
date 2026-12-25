package main

// Native agent loop: project index + conversation RAG + automatic context/KV
// + forward block + safe file generation with backup.

import (
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// nativeGenerate runs the toy native loop under the same context
// plan the agent report prints: KV quant and cap come from plan,
// not a hardcoded window that disagrees with the report.
func nativeGenerate(prompt string, steps int, plan ContextPlan) string {
	// Native token loop over byte tokens using forward block + sampler.
	// Architecture weight loading plugs into forwardBlock; this loop proves
	// independence from Ollama/llama.cpp for control flow and memory.
	dim, hidden := 4, 8
	ident := []float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}
	w := transformerWeights{
		AttnNorm: []float32{1, 1, 1, 1}, Wq: ident, Wk: ident, Wv: ident, Wo: ident,
		FFNNorm: []float32{1, 1, 1, 1},
		Wgate:   make([]float32, hidden*dim), Wup: make([]float32, hidden*dim), Wdown: make([]float32, dim*hidden),
		Dim: dim, Hidden: hidden,
	}
	kvType := plan.KVType
	if kvType != "q4_0" && kvType != "q8_0" {
		kvType = "q8_0"
	}
	kvMax := plan.ContextTokens
	if kvMax <= 0 {
		kvMax = 4096
	}
	kv := &KVCache{Quant: kvType, Max: kvMax}
	cfg := samplerFromEnv()
	rng := rand.New(rand.NewSource(1))
	if cfg.Seed >= 0 {
		rng = rand.New(rand.NewSource(cfg.Seed))
	}
	x := []float32{1, 0.5, 0.25, 0.125}
	var sampled []int
	for i := 0; i < steps; i++ {
		x = forwardBlock(x, w, kv, i)
		sampled = append(sampled, sampleLogits(x, cfg, sampled, rng))
	}
	return fmt.Sprintf("native forward steps=%d kv=%s kv_max=%d tokens=%d kv_bytes=%d sampled=%v sampler=temp=%.2f top_k=%d top_p=%.2f min_p=%.2f repeat=%.2f state=%v prompt_tokens=%d",
		steps, kvType, kvMax, kv.Len(), kv.Bytes(), sampled, cfg.Temperature, cfg.TopK, cfg.TopP, cfg.MinP, cfg.RepeatPenalty, x, estimateTokens(prompt))
}

func runAgent(root, prompt string) (string, error) {
	files, chunks, tokens, err := indexProject(root)
	if err != nil {
		return "", err
	}
	m, _ := resolve("qwen4:35b-a3b")
	plan := autoContextPlan(m, prompt, tokens)
	ctx := projectContext(root, prompt)
	mem := ragContext(prompt)
	if mem == prompt {
		mem = "(sin memoria relevante)"
	}
	native := nativeGenerate(prompt, 8, plan)
	report := fmt.Sprintf("# LightLlama agent plan\n\nPrompt: %s\n\nProject: %s\nFiles: %d\nChunks: %d\nEstimated project tokens: %d\nVirtual context: %d\nRetrieved budget: %d\nContext: %d\nOutput reserve: %d\nKV: %s (est. %d MiB, budget %d MiB)\nStrategy: %s\nNative: %s\n\n## Memory context\n%s\n\n## Project context\n%s\n", prompt, root, files, chunks, tokens, plan.VirtualTokens, plan.RetrievedTokens, plan.ContextTokens, plan.OutputReserve, plan.KVType, plan.KVBytesEst>>20, plan.KVBudgetBytes>>20, plan.Strategy, native, mem, ctx)
	out := filepath.Join(root, "LIGHTLLAMA_PLAN.md")
	if old, err := os.ReadFile(out); err == nil {
		_ = os.WriteFile(out+".bak."+time.Now().Format("20060102150405"), old, 0o644)
	}
	if err := os.WriteFile(out, []byte(report), 0o644); err != nil {
		return "", err
	}
	remember("user", prompt)
	remember("assistant", "Agent plan written to "+out+" strategy="+plan.Strategy)
	return fmt.Sprintf("agent ok files=%d chunks=%d tokens=%d context=%d kv=%s strategy=%s wrote=%s", files, chunks, tokens, plan.ContextTokens, plan.KVType, plan.Strategy, out), nil
}

func safeWriteProjectFile(root, rel, content string) error {
	if filepath.IsAbs(rel) {
		return fmt.Errorf("unsafe path %s", rel)
	}
	rootAbs := canonicalRoot(root)
	path := filepath.Join(rootAbs, filepath.Clean(rel))
	if path != rootAbs && !strings.HasPrefix(path, rootAbs+string(filepath.Separator)) {
		return fmt.Errorf("unsafe path %s", rel)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	// Reject symlink escapes through an existing parent directory.
	if parent, err := filepath.EvalSymlinks(filepath.Dir(path)); err == nil {
		if parent != rootAbs && !strings.HasPrefix(parent, rootAbs+string(filepath.Separator)) {
			return fmt.Errorf("unsafe path %s", rel)
		}
	}
	if old, err := os.ReadFile(path); err == nil {
		_ = os.WriteFile(path+".bak."+time.Now().Format("20060102150405"), old, 0o644)
	}
	return os.WriteFile(path, []byte(content), 0o644)
}
