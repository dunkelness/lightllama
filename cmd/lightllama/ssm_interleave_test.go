package main

import (
	"math"
	"math/rand"
	"testing"
)

func ssmTestInputs(n int) ([]float32, []float32, []float32, []float32) {
	rng := rand.New(rand.NewSource(42))
	makeV := func(size int) []float32 {
		a := make([]float32, size)
		for i := range a {
			a[i] = rng.Float32()*2 - 1
		}
		return a
	}
	return makeV(n * n), makeV(n), makeV(n), makeV(n)
}
func TestSSMInterleavedRowsExact(t *testing.T) {
	for _, n := range []int{32, 33, 64, 127, 128, 129} {
		for _, decay := range []float32{0, 0.98, 1} {
			st, q, k, v := ssmTestInputs(n)
			ref := append([]float32(nil), st...)
			a, b := make([]float32, n), make([]float32, n)
			for step := 0; step < 4; step++ {
				ssmDeltaRows(st, q, k, v, a, decay, .3, .1)
				ssmDeltaRowsReference(ref, q, k, v, b, decay, .3, .1)
				for i, x := range st {
					if math.Float32bits(x) != math.Float32bits(ref[i]) {
						t.Fatalf("state n=%d i=%d", n, i)
					}
				}
				for i, x := range a {
					if math.Float32bits(x) != math.Float32bits(b[i]) {
						t.Fatalf("output n=%d i=%d", n, i)
					}
				}
			}
		}
	}
}
func BenchmarkSSMInterleavedRows(b *testing.B) {
	st, q, k, v := ssmTestInputs(128)
	out := make([]float32, 128)
	b.Run("reference", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			ssmDeltaRowsReference(st, q, k, v, out, .98, .3, .1)
		}
	})
	b.Run("interleaved", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			ssmDeltaRows(st, q, k, v, out, .98, .3, .1)
		}
	})
}

func TestQuietWarmPlanColdRecovery(t *testing.T) {
	var p warmIndexPlanState
	p.fastCost(0, 0, 0, 0, 0)
	for i := 1; i <= 64; i++ {
		p.fastCost(int64(i*16), 0, i, 0, int64(i*10000))
	}
	if !p.quiet || !p.active {
		t.Fatal("warm mode did not activate")
	}
	p.fastCost(1024, 2, 1, 0, 650000)
	if p.quiet {
		t.Fatal("cold burst not recovered")
	}
}
func TestAutomaticSharedCreditGate(t *testing.T) {
	t.Setenv("LIGHTLLAMA_METAL_SHARED_BUDGET", "")
	t.Setenv("LIGHTLLAMA_EXPERT_RAM_CACHE_MB", "")
	if !sharedBudgetEnabled("darwin", "arm64", 16<<30) || sharedBudgetEnabled("linux", "amd64", 16<<30) {
		t.Fatal("wrong platform gate")
	}
	t.Setenv("LIGHTLLAMA_EXPERT_RAM_CACHE_MB", "4096")
	if sharedBudgetEnabled("darwin", "arm64", 16<<30) {
		t.Fatal("fixed budget altered")
	}
	t.Setenv("LIGHTLLAMA_METAL_SHARED_BUDGET", "0")
	if sharedBudgetEnabled("darwin", "arm64", 16<<30) {
		t.Fatal("explicit opt-out ignored")
	}
}
