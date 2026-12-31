package main

import (
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestSpecContextPersistentDraft(t *testing.T) {
	path := filepath.Join(t.TempDir(), "context.bin")
	var a, b specContextLearner
	a.attach(path, 100)
	a.observe([]int{1, 2, 3, 4}, 5)
	if got := a.draft([]int{1, 2, 3}, 4, 4); len(got) != 0 {
		t.Fatal(got)
	}
	a.observe([]int{2, 3, 4, 5}, 6)
	a.flush()
	b.attach(path, 100)
	if got := b.draft([]int{1, 2, 3}, 4, 4); !slices.Equal(got, []int{4, 5, 6}) {
		t.Fatal(got)
	}
	b.observe([]int{1, 2, 3, 4}, 9)
	if got := b.draft([]int{1, 2, 3}, 4, 4); len(got) != 0 {
		t.Fatal("conflict", got)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if b.load(raw[:len(raw)-1], 100) || b.load(raw, 101) {
		t.Fatal("accepted invalid store")
	}
	info, err := os.Stat(path)
	if err != nil || info.Mode().Perm() != 0600 {
		t.Fatal(info, err)
	}
}
func TestSpecContextSampledTargetParity(t *testing.T) {
	t.Setenv("LIGHTLLAMA_SPECULATIVE", "off")
	t.Setenv("LIGHTLLAMA_PROMPT_CACHE", "0")
	t.Setenv("LIGHTLLAMA_SPEC_SAMPLED", "1")
	t.Setenv("LIGHTLLAMA_SPEC_CONTEXT", "1")
	t.Setenv("LIGHTLLAMA_SPEC_LEARNED", "1")
	t.Setenv("LIGHTLLAMA_SPEC_CONSENSUS", "0")
	t.Setenv("LIGHTLLAMA_SPEC_EARLY_CHEAP", "0")
	makeModel := func() *qwen4Model {
		m := qwen4SyntheticModel(t, qwen4SyntheticInfo())
		m.src.lmHead = func([]float32) ([]float32, error) {
			out := make([]float32, m.Cfg.Vocab)
			for i := range out {
				out[i] = float32(i) / 100
			}
			return out, nil
		}
		return m
	}
	cfg := SamplerConfig{Temperature: .8, TopK: 6, TopP: 1}
	prompt := []int{1, 2, 3}
	rng := rand.New(rand.NewSource(27))
	want, _, err := makeModel().Generate(prompt, 30, cfg, nil, rng)
	if err != nil {
		t.Fatal(err)
	}
	wantRNG := rng.Int63()
	m := makeModel()
	for i := 4; i < len(want); i++ {
		m.specContext.observe(want[:i], want[i])
	}
	t.Setenv("LIGHTLLAMA_SPECULATIVE", "auto")
	before := contextSpecTrials.Load()
	rng = rand.New(rand.NewSource(27))
	got, _, err := m.Generate(prompt, 30, cfg, nil, rng)
	if err != nil || !slices.Equal(got, want) || rng.Int63() != wantRNG {
		t.Fatal(got, want, err)
	}
	if contextSpecTrials.Load() == before {
		t.Fatal("context draft not exercised")
	}
}
