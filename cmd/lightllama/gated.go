package main

import (
	"fmt"
	"math"
)

// applyAttnGate applies Muse Glimmer gated attention:
// attn *= sigmoid(W_gate @ attn_norm(x)), before output projection.
func applyAttnGate(attn, gate []float32) error {
	if len(attn) != len(gate) {
		return fmt.Errorf("attn gate length %d, want %d", len(gate), len(attn))
	}
	for i := range attn {
		g := float64(gate[i])
		var sig float64
		if g >= 0 {
			sig = 1 / (1 + math.Exp(-g))
		} else {
			e := math.Exp(g)
			sig = e / (1 + e)
		}
		attn[i] *= float32(sig)
	}
	return nil
}
