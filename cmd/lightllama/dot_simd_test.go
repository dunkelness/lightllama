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

// axpyF32 (attention V accumulation, MoE combine) must match the
// scalar two-rounding form bit for bit: separate mul/add in SIMD,
// never FMA. Includes lengths crossing the 16/8/4 unrolls and the
// scalar tail, plus special values (NaN by class).
func TestAxpyF32BitIdentical(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	for n := 0; n <= 130; n++ {
		v := make([]float32, n)
		dstGo := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * math.Pow(10, float64(rng.Intn(9)-4)))
			dstGo[i] = float32(rng.NormFloat64())
		}
		dstSIMD := append([]float32(nil), dstGo...)
		for _, w := range []float32{0, -0.0, 0.37, -1.5, 3.4e30} {
			axpyF32Go(dstGo, w, v)
			axpyF32(dstSIMD, w, v)
		}
		for i := range dstGo {
			if math.Float32bits(dstGo[i]) != math.Float32bits(dstSIMD[i]) {
				t.Fatalf("n=%d i=%d got %v (%x) want %v (%x)", n, i,
					dstSIMD[i], math.Float32bits(dstSIMD[i]), dstGo[i], math.Float32bits(dstGo[i]))
			}
		}
	}
	special := []float32{0, float32(math.Copysign(0, -1)), 1, -1,
		math.Float32frombits(1), 3.4e38, -3.4e38, 1e-30,
		float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN()), 2}
	dstGo := append([]float32(nil), special...)
	dstSIMD := append([]float32(nil), special...)
	axpyF32Go(dstGo, -0.5, special)
	axpyF32(dstSIMD, -0.5, special)
	for i := range dstGo {
		if math.IsNaN(float64(dstGo[i])) && math.IsNaN(float64(dstSIMD[i])) {
			continue
		}
		if math.Float32bits(dstGo[i]) != math.Float32bits(dstSIMD[i]) {
			t.Fatalf("special i=%d got %v want %v", i, dstSIMD[i], dstGo[i])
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

// Attention-shaped axpy: one head's V accumulation over headDim=128,
// scalar reference vs dispatched SIMD.
func BenchmarkAxpyF32_128Go(b *testing.B) {
	dst := quantTestX(128, 1)
	v := quantTestX(128, 2)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		axpyF32Go(dst, 0.37, v)
	}
	fastBenchSink = dst[0]
}

func BenchmarkAxpyF32_128SIMD(b *testing.B) {
	dst := quantTestX(128, 1)
	v := quantTestX(128, 2)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		axpyF32(dst, 0.37, v)
	}
	fastBenchSink = dst[0]
}

// GQA over a quantized KV cache must be bit-identical to GQA over
// the same cache dequantized to f32: the range decode
// (kVecRangeInto) and the axpyF32 V accumulation change no values.
func TestAttentionGQAQuantizedBitIdentical(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	nHead, nKVHead, headDim, n := 8, 2, 32, 37
	dim := nKVHead * headDim
	for _, quant := range []string{"q8_0", "q4_0"} {
		qcache := &KVCache{Quant: quant}
		fcache := &KVCache{}
		for i := 0; i < n; i++ {
			k := make([]float32, dim)
			v := make([]float32, dim)
			for j := range k {
				k[j] = float32(rng.NormFloat64())
				v[j] = float32(rng.NormFloat64())
			}
			qcache.Append(k, v)
			// f32 cache holding exactly the dequantized values.
			fcache.Append(qcache.KVec(i), qcache.VVec(i))
		}
		q := make([]float32, nHead*headDim)
		for j := range q {
			q[j] = float32(rng.NormFloat64())
		}
		got := attentionGQA(q, qcache, nHead, nKVHead, headDim)
		want := attentionGQA(q, fcache, nHead, nKVHead, headDim)
		for j := range want {
			if math.Float32bits(got[j]) != math.Float32bits(want[j]) {
				t.Fatalf("%s j=%d got %v want %v", quant, j, got[j], want[j])
			}
		}
		// Range decode equals slicing the whole-vector decode.
		scratch := make([]float32, headDim)
		for i := 0; i < n; i++ {
			full := qcache.KVec(i)
			for off := 0; off < dim; off += headDim {
				r := qcache.kVecRangeInto(i, off, headDim, scratch)
				for j := range r {
					if r[j] != full[off+j] {
						t.Fatalf("%s i=%d off=%d j=%d range %v full %v", quant, i, off, j, r[j], full[off+j])
					}
				}
			}
		}
	}
}

// Decode-shaped GQA: 32 query heads / 8 KV heads / headDim 128 over
// a 1024-token quantized KV cache (scores dot + softmax + axpy).
func BenchmarkAttentionGQAQuant1024(b *testing.B) {
	rng := rand.New(rand.NewSource(5))
	nHead, nKVHead, headDim, n := 32, 8, 128, 1024
	dim := nKVHead * headDim
	cache := &KVCache{Quant: "q8_0"}
	for i := 0; i < n; i++ {
		k := make([]float32, dim)
		v := make([]float32, dim)
		for j := range k {
			k[j] = float32(rng.NormFloat64())
			v[j] = float32(rng.NormFloat64())
		}
		cache.Append(k, v)
	}
	q := quantTestX(nHead*headDim, 1)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out := attentionGQA(q, cache, nHead, nKVHead, headDim)
		fastBenchSink = out[0]
	}
}
