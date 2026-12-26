package main

// Decode-speed benchmarks for the Qwen4-35B-A3B UD-IQ1_S type mix
// measured on the M1 (0.146-0.163 tok/s, cache hit .995, CDN low:
// compute-bound). Active parameters per decode token by type
// (docs/qwen4-active-params.md + indices/qwen4-35b-a3b.index.json.gz):
// Q4_K ~53% (trunk+head), routed IQ mix ~30% (IQ1_S/IQ2_XXS dominant,
// then IQ1_M/IQ2_XS), Q5_K ~12%, Q8_0 ~5%, F32 router ~1%. These
// benchmarks pin each type at real decode shapes so a kernel change
// can be priced in Melem/s before it is trusted on the M1. Worker
// count follows LIGHTLLAMA_WORKERS (1 = per-core kernel cost,
// unset = VM GOMAXPROCS pool + scheduling).

import (
	"fmt"
	"testing"
)

func BenchmarkDecodeMatvecTypes(b *testing.B) {
	shapes := []struct {
		name       string
		rows, cols int
	}{
		{"attn_2048x2048", 2048, 2048},
		{"expert_gate_512x2048", 512, 2048},
		{"expert_down_2048x512", 2048, 512},
	}
	for _, typ := range []uint32{12, 13, 8, 19, 16, 29, 17, 0} {
		for _, shape := range shapes {
			q, err := newQuantMatrix(typ, quantTestData(typ, shape.rows, shape.cols, 4), shape.rows, shape.cols)
			if err != nil {
				b.Fatal(err)
			}
			x := quantTestX(shape.cols, 1)
			b.Run(fmt.Sprintf("%s/%s", ggmlTypes[typ].name, shape.name), func(b *testing.B) {
				b.SetBytes(int64(shape.rows) * int64(shape.cols)) // MB/s == Melem/s
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					benchSink, err = q.matvec(x)
					if err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// Head-shaped: 248320x2048 is too large to rebuild per run; 8192 rows
// (8 chunks of 1024) prices the same per-row kernel + pool.
func BenchmarkDecodeHeadQ4K(b *testing.B) {
	q, err := newQuantMatrix(12, quantTestData(12, 8192, 2048, 4), 8192, 2048)
	if err != nil {
		b.Fatal(err)
	}
	x := quantTestX(2048, 1)
	b.SetBytes(8192 * 2048)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		benchSink, err = q.matvec(x)
		if err != nil {
			b.Fatal(err)
		}
	}
}

// Router-shaped F32 (256x2048): small enough that pool spawn/grab
// granularity and the serial threshold decide, not the kernel.
func BenchmarkDecodeRouterF32(b *testing.B) {
	q, err := newQuantMatrix(0, quantTestData(0, 256, 2048, 4), 256, 2048)
	if err != nil {
		b.Fatal(err)
	}
	x := quantTestX(2048, 1)
	b.SetBytes(256 * 2048)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		benchSink, err = q.matvec(x)
		if err != nil {
			b.Fatal(err)
		}
	}
}

// The grab quantum must give several grabs per worker on decode
// shapes (256x2048 router, 512x2048 expert gate) so an E-core
// cannot set the barrier time with a single 64K-element grab.
func TestGrabRowsQuantum(t *testing.T) {
	if g := grabRows(2048); g != 8 { // 16K elements / 2048 cols
		t.Fatalf("grabRows(2048)=%d want 8", g)
	}
	if grabs := 256 / grabRows(2048); grabs < 16 {
		t.Fatalf("router grabs=%d want >=16", grabs)
	}
	if g := grabRows(8192); g != 2 {
		t.Fatalf("grabRows(8192)=%d want 2 (floor)", g)
	}
	if g := grabRows(256); g != 64 {
		t.Fatalf("grabRows(256)=%d want 64 (cap)", g)
	}
}

// Pooled scratch must be reused across matvec calls (no per-call
// scratch allocation in steady state) and sized for the request.
func TestScratchSetPool(t *testing.T) {
	a := getScratchSet(4, 256)
	if len(a.buf) != 4*2*256 || len(a.sc) != 4 {
		t.Fatalf("set buf=%d sc=%d", len(a.buf), len(a.sc))
	}
	putScratchSet(a)
	b := getScratchSet(2, 256)
	if b != a {
		t.Fatal("scratch set not reused from pool")
	}
	if len(b.buf) != 2*2*256 || len(b.sc) != 2 {
		t.Fatalf("resized set buf=%d sc=%d", len(b.buf), len(b.sc))
	}
	putScratchSet(b)
}
