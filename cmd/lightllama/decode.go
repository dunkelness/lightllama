package main

import (
	"fmt"
	"math/rand"
	"strings"
)

// Native decode wiring: tokenizer EncodeChat -> architecture Generate -> Decode.
// Fails explicitly on IQ/shard/MLA blockers; never fabricates text.
func nativeDecode(m Model, prompt string, maxNew int) (string, error) {
	set, err := inspectShardModel(m)
	if err != nil {
		return "", err
	}
	info := set.Merged
	tok, err := tokenizerFromGGUF(info)
	if err != nil {
		return "", err
	}
	ids, err := tok.EncodeChat([]ChatMessage{{Role: "user", Content: prompt}}, ChatOptions{AddGenerationPrompt: true})
	if err != nil {
		ids, _ = tok.Encode(prompt, EncodeOptions{})
	}
	// Shard-aware assembly: info (merged) is only the metadata/tokenizer
	// view; weights must be fetched from each tensor's owning shard,
	// never from shard 1 at merged offsets.
	arch, err := loadArchModelShards(set)
	if err != nil {
		return "", fmt.Errorf("native architecture assembly: %w", err)
	}
	sampler := samplerFromEnv()
	rng := rand.New(rand.NewSource(42))
	out, _, err := arch.Generate(ids, maxNew, sampler, []int{tok.EOS}, rng)
	if err != nil {
		return "", err
	}
	text, err := tok.Decode(out, true)
	return strings.TrimSpace(text), err
}
