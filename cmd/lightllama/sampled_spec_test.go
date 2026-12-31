package main

import (
	"fmt"
	"math/rand"
	"slices"
	"testing"
)

func TestQwen4SampledSpeculationRNGParity(t *testing.T) {
	t.Setenv("LIGHTLLAMA_PROMPT_CACHE", "0")
	t.Setenv("LIGHTLLAMA_SPEC_SAMPLED", "1")
	t.Setenv("LIGHTLLAMA_PREFILL_BATCH", "1")
	t.Setenv("LIGHTLLAMA_SPEC_CHECKPOINT_MB", "64")
	// A repeating prefix produces both accepted and rejected history
	// proposals. Fixed target logits isolate RNG correctness from rounding.
	newModel := func() *qwen4Model {
		m := qwen4SyntheticModel(t, qwen4SyntheticInfo())
		m.src.lmHead = func(_ []float32) ([]float32, error) {
			out := make([]float32, m.Cfg.Vocab)
			for i := range out {
				out[i] = -100
			}
			out[1], out[2], out[3] = 0.5, 0.49, 0.45
			return out, nil
		}
		return m
	}
	prompt := make([]int, 0, 96)
	for i := 0; i < 32; i++ {
		prompt = append(prompt, 1, 2, 3)
	}
	cfg := SamplerConfig{Temperature: 0.2, TopK: 3, TopP: 0.95, MinP: 0.05, RepeatPenalty: 1.05, RepeatLastN: 64}
	for _, journal := range []string{"0", "1"} {
		t.Run(fmt.Sprintf("journal=%s", journal), func(t *testing.T) {
			t.Setenv("LIGHTLLAMA_SPEC_PARTIAL", journal)
			t.Setenv("LIGHTLLAMA_SPECULATIVE", "off")
			a := rand.New(rand.NewSource(42))
			want, _, err := newModel().Generate(prompt, 80, cfg, nil, a)
			if err != nil {
				t.Fatal(err)
			}
			wantRNG := a.Int63()
			t.Setenv("LIGHTLLAMA_SPECULATIVE", "ngram")
			b := rand.New(rand.NewSource(42))
			beforeTrials, beforeReplay := sampledSpecTrials.Load(), sampledSpecReplays.Load()
			got, _, err := newModel().Generate(prompt, 80, cfg, nil, b)
			if err != nil || !slices.Equal(got, want) || b.Int63() != wantRNG {
				t.Fatalf("sampled speculation changed target tokens/RNG: got=%v want=%v err=%v", got, want, err)
			}
			if sampledSpecTrials.Load() == beforeTrials || sampledSpecReplays.Load() == beforeReplay {
				t.Fatal("did not exercise rejected draft replay")
			}
		})
	}
}
