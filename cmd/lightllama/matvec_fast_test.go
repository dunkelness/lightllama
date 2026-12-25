package main

import (
	"fmt"
	"math"
	"testing"
)

// The dotAcc grouping (column c -> accumulator c%4, tail -> s0) is the
// contract that keeps matvec, quantized streaming and matmat
// bit-identical to each other. Pin it directly, including odd lengths
// and segmented adds at block boundaries.
func TestDotAccGrouping(t *testing.T) {
	for n := 0; n <= 37; n++ {
		w := quantTestX(n, 3.25)
		x := quantTestX(n, 7.5)
		var s [4]float64
		for c := 0; c < n; c++ {
			k := 0
			if c < n&^3 {
				k = c & 3
			}
			s[k] += float64(w[c] * x[c])
		}
		want := float32((s[0] + s[1]) + (s[2] + s[3]))
		if got := dotF32(w, x); got != want {
			t.Fatalf("n=%d dotF32=%v want %v", n, got, want)
		}
		// Segmented at a multiple-of-4 boundary equals the whole dot.
		if n >= 8 {
			var a dotAcc
			a = a.add(w[:8], x[:8])
			a = a.add(w[8:], x[8:])
			if a.sum() != want {
				t.Fatalf("n=%d segmented=%v want %v", n, a.sum(), want)
			}
		}
	}
	// Grouped f64 accumulation must stay within a few f32 ulps of the
	// exact (sequential f64) sum on realistic magnitudes.
	w := quantTestX(8192, 1.25)
	x := quantTestX(8192, 2.5)
	var seq float64
	for c := range w {
		seq += float64(w[c] * x[c])
	}
	if diff := math.Abs(float64(dotF32(w, x)) - seq); diff > 1e-4 {
		t.Fatalf("dotF32 deviates %g from sequential f64 sum %v", diff, seq)
	}
}

// Odd column counts exercise the tail-to-s0 rule in matmat: batched
// must stay bit-identical to per-position matvec in both resident
// forms (quantized scalar rows have no block alignment requirement).
func TestMatmatOddColsBitIdentical(t *testing.T) {
	rows, cols := 37, 101
	xs := [][]float32{quantTestX(cols, 1), quantTestX(cols, 2), quantTestX(cols, 3)}
	for _, typ := range []uint32{0, 1, 30} { // F32 F16 BF16
		q, err := newQuantMatrix(typ, quantTestData(typ, rows, cols, 9), rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		batched, err := q.matmat(xs)
		if err != nil {
			t.Fatal(err)
		}
		for p, x := range xs {
			single, err := q.matvec(x)
			if err != nil {
				t.Fatal(err)
			}
			assertExact(t, ggmlTypes[typ].name+" matmat odd cols", batched[p], single)
		}
	}
	vals := quantTestX(rows*cols, 4)
	wm := weightMatrix{f32: vals, rows: rows, cols: cols}
	batched, err := wm.matmat(xs, rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	for p, x := range xs {
		single, err := wm.matvec(x, rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		assertExact(t, "f32 matmat odd cols", batched[p], single)
	}
}

func TestParallelWorkers(t *testing.T) {
	if got := parallelWorkers(2048, 2048*2048); got < 1 {
		t.Fatalf("parallelWorkers large = %d", got)
	}
	if got := parallelWorkers(4, 4*16); got != 1 {
		t.Fatalf("parallelWorkers tiny = %d, want 1 (serial)", got)
	}
	if got := parallelWorkers(0, 0); got != 1 {
		t.Fatalf("parallelWorkers empty = %d, want 1", got)
	}
	if got := parallelWorkers(2, 1<<30); got > 2 {
		t.Fatalf("parallelWorkers rows cap = %d, want <=2", got)
	}
}

var fastBenchSink float32

func BenchmarkDotF32(b *testing.B) {
	w := quantTestX(2048, 1)
	x := quantTestX(2048, 2)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		fastBenchSink = dotF32(w, x)
	}
}

// Scalar-resident matvecs (F32/F16/BF16 trunk, norms, router) used to
// pay a type switch per element; pin their speed next to Q4_K.
func BenchmarkQuantMatvecScalar2048(b *testing.B) {
	for _, typ := range []uint32{0, 1, 30} {
		b.Run(ggmlTypes[typ].name, func(b *testing.B) {
			q, err := newQuantMatrix(typ, quantTestData(typ, 2048, 2048, 4), 2048, 2048)
			if err != nil {
				b.Fatal(err)
			}
			x := quantTestX(2048, 1)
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

// Expert-shaped projections: parallel threshold behaviour at sizes
// where goroutine spawn used to dominate.
func BenchmarkQuantMatvecExpertShape(b *testing.B) {
	for _, shape := range [][2]int{{512, 2048}, {2048, 512}, {256, 256}} {
		rows, cols := shape[0], shape[1]
		q, err := newQuantMatrix(19, quantTestData(19, rows, cols, 4), rows, cols)
		if err != nil {
			b.Fatal(err)
		}
		x := quantTestX(cols, 1)
		b.Run(fmt.Sprintf("%s_%dx%d", ggmlTypes[19].name, rows, cols), func(b *testing.B) {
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

// Per-block dequant cost for the types that dominate decode.
func BenchmarkDequantInto(b *testing.B) {
	for _, typ := range []uint32{12, 14, 19, 16, 8, 23} { // Q4_K Q6_K IQ1_S IQ2_XXS Q8_0 IQ4_XS
		info := ggmlTypes[typ]
		data := quantTestData(typ, 1, info.blockElems, 3)
		into, ok := blockDequantizerInto(typ)
		if !ok {
			b.Fatalf("%s: no Into decoder", info.name)
		}
		out := make([]float32, info.blockElems)
		b.Run(info.name, func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				into(data, out)
			}
			fastBenchSink = out[0]
		})
	}
}
