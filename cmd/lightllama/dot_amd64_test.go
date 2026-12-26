//go:build amd64 && !noasm

package main

import (
	"math"
	"math/rand"
	"testing"
)

// The VM CPU has AVX, so dispatch never selects SSE2 here; exercise
// the baseline kernels directly so the old-CPU path is not shipped
// untested.
func TestSSE2KernelsBitIdentical(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	for n := 4; n <= 256; n += 4 {
		w := make([]float32, n)
		x := make([]float32, n)
		for i := range w {
			w[i] = float32(rng.NormFloat64() * 100)
			x[i] = float32(rng.NormFloat64())
		}
		seed := dotAcc{-1.5, 2.25, -3.125, 0.5}
		if got, want := dotAccAddSSE2(seed, w, x), dotAccAddGo(seed, w, x); dotAccBits(got) != dotAccBits(want) {
			t.Fatalf("n=%d SSE2 dot=%v want %v", n, got, want)
		}
		if cpuAVX {
			if got, want := dotAccAddAVX(seed, w, x), dotAccAddGo(seed, w, x); dotAccBits(got) != dotAccBits(want) {
				t.Fatalf("n=%d AVX dot=%v want %v", n, got, want)
			}
		}
		accSSE2 := make([]float64, n)
		accGo := make([]float64, n)
		matmatAxpySSE2(accSSE2, -2.5, x)
		matmatAxpyGo(accGo, -2.5, x)
		for i := range accGo {
			if math.Float64bits(accSSE2[i]) != math.Float64bits(accGo[i]) {
				t.Fatalf("n=%d SSE2 axpy p=%d got %v want %v", n, i, accSSE2[i], accGo[i])
			}
		}
	}
	t.Logf("cpuAVX=%v simd=%s", cpuAVX, simdName())
}
