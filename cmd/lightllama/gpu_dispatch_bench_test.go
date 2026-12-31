package main

import (
	"testing"

	"github.com/dunkelness/lightllama/internal/gpu"
)

// VM-only dispatch overhead benchmarks (fake backend over the CPU
// reference; no GPU execution). They bound the host-side cost that
// remains between Metal commands: cache acquire/release on the hot
// path and grouped-command preparation. M1 tok/s still needs the
// hardware protocol; these numbers only prove host overhead did not
// regress between revisions on identical input.
func benchDispatcher(b *testing.B) (*gpuDispatcher, *quantMatrix, *quantMatrix, []float32) {
	b.Helper()
	fake := &fakeGroupedBackend{fakeResidentBackend: &fakeResidentBackend{Reference: gpu.NewReference()}, inter: 256}
	d, err := newGPUDispatcher(fake, "bench", 1, 64<<20)
	if err != nil {
		b.Fatal(err)
	}
	mk := func(rows, cols int, seed uint32) (*quantMatrix, []float32) {
		info := ggmlTypes[gpu.TypeQ4_K]
		data := make([]byte, rows*(cols/info.blockElems)*info.blockBytes)
		rng := seed
		for i := range data {
			rng = rng*1664525 + 1013904223
			data[i] = byte(rng >> 24)
		}
		q, err := newQuantMatrix(gpu.TypeQ4_K, data, rows, cols)
		if err != nil {
			b.Fatal(err)
		}
		x := make([]float32, cols)
		for i := range x {
			x[i] = float32(i%7) * 0.01
		}
		return q, x
	}
	g, x := mk(256, 512, 11)
	u, _ := mk(256, 512, 12)
	out := make([]float32, 512)
	if !d.tryBatch([]*quantMatrix{g, u}, x, out) {
		b.Fatal("warm batch fallback")
	}
	return d, g, u, x
}

func BenchmarkGPUDispatchHotAcquireRelease(b *testing.B) {
	d, g, u, _ := benchDispatcher(b)
	qs := []*quantMatrix{g, u}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		entries, ok := d.acquireGroup(qs)
		if !ok {
			b.Fatal("acquire")
		}
		d.releaseEntries(entries)
	}
}

func BenchmarkGPUDispatchTryBatchWarm(b *testing.B) {
	d, g, u, x := benchDispatcher(b)
	qs := []*quantMatrix{g, u}
	out := make([]float32, 512)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if !d.tryBatch(qs, x, out) {
			b.Fatal("batch fallback")
		}
	}
}
