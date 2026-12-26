package main

import (
	"math"
	"math/rand"
	"testing"
)

// SIMD kernels must be bit-identical to the scalar dotAcc reference,
// not merely within tolerance: matvec, quantized streaming and
// matmat pin exact equality against each other (qmatvec_test.go),
// and all of them funnel through dotAccAdd/matmatAxpy.
//
// On the user's M1 (arm64, cannot run in the VM): the same test is
// the check — `go test ./cmd/lightllama/ -run 'TestDotAcc|TestMatmatAxpy|TestBackend'`
// plus `go test -run xxx -bench 'BenchmarkDot|BenchmarkMatmatAxpy'`.

func dotAccBits(a dotAcc) [4]uint64 {
	return [4]uint64{
		math.Float64bits(a.s0), math.Float64bits(a.s1),
		math.Float64bits(a.s2), math.Float64bits(a.s3),
	}
}

func TestDotAccSIMDBitIdentical(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	for n := 0; n <= 300; n++ {
		w := make([]float32, n)
		x := make([]float32, n)
		for i := range w {
			// Wide exponent range: cancellation, denormal-ish
			// products and large partial sums.
			w[i] = float32(rng.NormFloat64() * math.Pow(10, float64(rng.Intn(13)-6)))
			x[i] = float32(rng.NormFloat64())
		}
		seed := dotAcc{1.5, -2.25, 3.125, -0.5}
		want := dotAccAddGo(seed, w, x)
		if got := dotAccAdd(seed, w, x); dotAccBits(got) != dotAccBits(want) {
			t.Fatalf("n=%d dotAccAdd=%v want %v (bits %x vs %x)", n, got, want, dotAccBits(got), dotAccBits(want))
		}
		// Segmented at block boundaries (32/256 in production).
		if n >= 64 {
			var a dotAcc = seed
			a = a.add(w[:32], x[:32])
			a = a.add(w[32:], x[32:])
			if dotAccBits(a) != dotAccBits(want) {
				t.Fatalf("n=%d segmented=%v want %v", n, a, want)
			}
		}
	}
	// Special values: signed zeros, denormals, overflow to Inf,
	// Inf*0 = NaN. NaN payloads may differ between scalar and
	// vector units, so NaN lanes compare by class, not bits; every
	// finite/Inf/zero lane must match exactly.
	special := []float32{
		0, float32(math.Copysign(0, -1)), 1, -1,
		math.Float32frombits(1), math.Float32frombits(0x007fffff), // denormals
		3.4e38, -3.4e38, 1e-30, -1e-30,
		float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN()),
		2, -0.5, 123456.75, -987.25,
	}
	for _, shift := range []int{0, 1, 2, 3} {
		w := append(append([]float32{}, special[shift:]...), special[:shift]...)
		x := append(append([]float32{}, special...), special...)
		x = x[:len(w)]
		want := dotAccAddGo(dotAcc{}, w, x)
		got := dotAccAdd(dotAcc{}, w, x)
		ga, wa := [4]float64{got.s0, got.s1, got.s2, got.s3}, [4]float64{want.s0, want.s1, want.s2, want.s3}
		for i := range ga {
			if math.IsNaN(wa[i]) && math.IsNaN(ga[i]) {
				continue
			}
			if math.Float64bits(ga[i]) != math.Float64bits(wa[i]) {
				t.Fatalf("shift=%d lane=%d got %v (%x) want %v (%x)", shift, i, ga[i], math.Float64bits(ga[i]), wa[i], math.Float64bits(wa[i]))
			}
		}
	}
}

func TestMatmatAxpyBitIdentical(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for n := 0; n <= 65; n++ {
		xc := make([]float32, n)
		for i := range xc {
			xc[i] = float32(rng.NormFloat64() * 10)
		}
		for _, wv := range []float32{0, -0.0, 1.5, -273.25, 3.4e38, 1e-30} {
			accGo := make([]float64, n)
			accSIMD := make([]float64, n)
			for i := range accGo {
				accGo[i] = float64(i) - 17.5
				accSIMD[i] = accGo[i]
			}
			matmatAxpyGo(accGo, wv, xc)
			matmatAxpy(accSIMD, wv, xc)
			for i := range accGo {
				if math.Float64bits(accGo[i]) != math.Float64bits(accSIMD[i]) {
					t.Fatalf("n=%d wv=%v p=%d got %v want %v", n, wv, i, accSIMD[i], accGo[i])
				}
			}
		}
	}
}

func TestSIMDNameHonest(t *testing.T) {
	name := simdName()
	if name == "" {
		t.Fatal("simdName empty")
	}
	t.Logf("simd=%s", name)
}

// --- Benchmarks: scalar reference vs dispatched SIMD, same shapes
// as BenchmarkDotF32 (2048) and the matmat chunk (n=32 positions).

func BenchmarkDot2048Go(b *testing.B) {
	w := quantTestX(2048, 1)
	x := quantTestX(2048, 2)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		fastBenchSink = dotAccAddGo(dotAcc{}, w, x).sum()
	}
}

func BenchmarkDot2048SIMD(b *testing.B) {
	w := quantTestX(2048, 1)
	x := quantTestX(2048, 2)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		fastBenchSink = dotAccAdd(dotAcc{}, w, x).sum()
	}
}

// Block-segment shape: quantized rowDot dots one decoded block
// (256 for K-quants, 32 for Q8_0/IQ) at a time.
func BenchmarkDotBlock256Go(b *testing.B) {
	w := quantTestX(256, 1)
	x := quantTestX(256, 2)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		var a dotAcc
		for s := 0; s < 8; s++ {
			a = dotAccAddGo(a, w, x)
		}
		fastBenchSink = a.sum()
	}
}

func BenchmarkDotBlock256SIMD(b *testing.B) {
	w := quantTestX(256, 1)
	x := quantTestX(256, 2)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		var a dotAcc
		for s := 0; s < 8; s++ {
			a = a.add(w, x)
		}
		fastBenchSink = a.sum()
	}
}

func BenchmarkMatmatAxpy32Go(b *testing.B) {
	acc := make([]float64, 32)
	xc := quantTestX(32, 2)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		matmatAxpyGo(acc, 1.5, xc)
	}
	fastBenchSink = float32(acc[0])
}

func BenchmarkMatmatAxpy32SIMD(b *testing.B) {
	acc := make([]float64, 32)
	xc := quantTestX(32, 2)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		matmatAxpy(acc, 1.5, xc)
	}
	fastBenchSink = float32(acc[0])
}

// Prefill-shaped matmat through the public path (f32 resident,
// 2048x2048, 32 positions): exercises matmatSegment+matmatAxpy.
func BenchmarkMatmatF32_2048x32(b *testing.B) {
	vals := quantTestX(2048*2048, 4)
	wm := weightMatrix{f32: vals, rows: 2048, cols: 2048}
	xs := make([][]float32, 32)
	for p := range xs {
		xs[p] = quantTestX(2048, float64(p+1))
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := wm.matmat(xs, 2048, 2048)
		if err != nil {
			b.Fatal(err)
		}
		fastBenchSink = out[0][0]
	}
}
