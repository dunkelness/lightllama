package main

// Native agent loop: project index + conversation RAG + automatic context/KV
// + forward block + safe file generation with backup.

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

func nativeGenerate(prompt string, steps int) string {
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
	kv := &KVCache{}
	x := []float32{1, 0.5, 0.25, 0.125}
	for i := 0; i < steps; i++ {
		x = forwardBlock(x, w, kv, i)
	}
	return fmt.Sprintf("native forward steps=%d kv=%d state=%v prompt_tokens=%d", steps, len(kv.K), x, estimateTokens(prompt))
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
	native := nativeGenerate(prompt, 8)
	report := fmt.Sprintf("# LightLlama agent plan\n\nPrompt: %s\n\nProject: %s\nFiles: %d\nChunks: %d\nEstimated project tokens: %d\nContext: %d\nKV: %s\nStrategy: %s\nNative: %s\n\n## Memory context\n%s\n\n## Project context\n%s\n", prompt, root, files, chunks, tokens, plan.ContextTokens, plan.KVType, plan.Strategy, native, mem, ctx)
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
	clean := filepath.Clean(rel)
	if strings.HasPrefix(clean, "..") {
		return fmt.Errorf("unsafe path %s", rel)
	}
	path := filepath.Join(root, clean)
	_ = os.MkdirAll(filepath.Dir(path), 0o755)
	if old, err := os.ReadFile(path); err == nil {
		_ = os.WriteFile(path+".bak."+time.Now().Format("20060102150405"), old, 0o644)
	}
	return os.WriteFile(path, []byte(content), 0o644)
}
