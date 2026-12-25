package main

// Native kernel primitives for LightLlama engine.
//
// Objective: own the math layer instead of delegating everything forever:
// RMSNorm, RoPE, softmax, matvec, SiLU/FFN, MoE top-k router, KV cache and
// sampler. Architecture-specific weight loading/dequant and GPU kernels are
// layered on these primitives.
//
// TODO: GGUF quant dequant for Q4_K/Q5_K/Q6_K/IQ*, tokenizer BPE, Metal/CUDA.

import (
	"fmt"
	"math"
	"sort"
)

func rmsNorm(x []float32, weight []float32, eps float32) []float32 {
	var sum float64
	for _, v := range x {
		sum += float64(v * v)
	}
	scale := float32(1.0 / math.Sqrt(sum/float64(len(x))+float64(eps)))
	out := make([]float32, len(x))
	for i := range x {
		w := float32(1)
		if i < len(weight) {
			w = weight[i]
		}
		out[i] = x[i] * scale * w
	}
	return out
}

func rope(x []float32, pos int, base float64) []float32 {
	out := append([]float32(nil), x...)
	for i := 0; i+1 < len(x); i += 2 {
		freq := math.Pow(base, -float64(i)/float64(len(x)))
		angle := float64(pos) * freq
		c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
		out[i] = x[i]*c - x[i+1]*s
		out[i+1] = x[i]*s + x[i+1]*c
	}
	return out
}

func softmax(x []float32) []float32 {
	maxv := x[0]
	for _, v := range x {
		if v > maxv {
			maxv = v
		}
	}
	out := make([]float32, len(x))
	var sum float64
	for i, v := range x {
		out[i] = float32(math.Exp(float64(v - maxv)))
		sum += float64(out[i])
	}
	for i := range out {
		out[i] /= float32(sum)
	}
	return out
}

func matvec(w []float32, x []float32, rows, cols int) []float32 {
	out := make([]float32, rows)
	for r := 0; r < rows; r++ {
		var sum float64
		for c := 0; c < cols && c < len(x); c++ {
			sum += float64(w[r*cols+c] * x[c])
		}
		out[r] = float32(sum)
	}
	return out
}

func silu(x float32) float32 {
	return x / float32(1+math.Exp(float64(-x)))
}

func ffn(x, gate, up, down []float32, hidden, inter int) []float32 {
	g := matvec(gate, x, inter, hidden)
	u := matvec(up, x, inter, hidden)
	mid := make([]float32, inter)
	for i := range mid {
		mid[i] = silu(g[i]) * u[i]
	}
	return matvec(down, mid, hidden, inter)
}

type ExpertChoice struct {
	Expert int     `json:"expert"`
	Weight float32 `json:"weight"`
}

func moeTopK(logits []float32, k int) []ExpertChoice {
	probs := softmax(logits)
	idx := make([]int, len(probs))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return probs[idx[a]] > probs[idx[b]] })
	if k > len(idx) {
		k = len(idx)
	}
	out := make([]ExpertChoice, k)
	var sum float32
	for i := 0; i < k; i++ {
		sum += probs[idx[i]]
	}
	for i := 0; i < k; i++ {
		out[i] = ExpertChoice{idx[i], probs[idx[i]] / sum}
	}
	return out
}

type KVCache struct {
	K [][]float32
	V [][]float32
}

func (c *KVCache) Append(k, v []float32) {
	c.K = append(c.K, append([]float32(nil), k...))
	c.V = append(c.V, append([]float32(nil), v...))
}

func attention(q []float32, cache *KVCache) []float32 {
	scores := make([]float32, len(cache.K))
	scale := float32(1.0 / math.Sqrt(float64(len(q))))
	for i, k := range cache.K {
		var sum float64
		for j := range q {
			sum += float64(q[j] * k[j])
		}
		scores[i] = float32(sum) * scale
	}
	weights := softmax(scores)
	out := make([]float32, len(q))
	for i, v := range cache.V {
		for j := range out {
			out[j] += weights[i] * v[j]
		}
	}
	return out
}

func sampleGreedy(logits []float32) int {
	best := 0
	for i, v := range logits {
		if v > logits[best] {
			best = i
		}
	}
	return best
}

func nativeSelfTest() string {
	x := []float32{1, 2, 3, 4}
	n := rmsNorm(x, nil, 1e-6)
	r := rope(x, 3, 10000)
	s := softmax([]float32{1, 2, 3})
	choices := moeTopK([]float32{0.1, 2, 0.5, 1}, 2)
	cache := &KVCache{}
	cache.Append([]float32{1, 0}, []float32{10, 0})
	cache.Append([]float32{0, 1}, []float32{0, 20})
	att := attention([]float32{1, 0}, cache)
	return fmt.Sprintf("rmsnorm=%v rope0=%.3f softmax=%v moe=%v attention=%v greedy=%d", n, r[0], s, choices, att, sampleGreedy([]float32{1, 9, 2}))
}
