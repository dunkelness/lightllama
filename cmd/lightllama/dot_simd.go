package main

// SIMD dot/axpy kernels (agent 4/6 closure): AVX (amd64, CPUID-gated),
// SSE2 (amd64 baseline, every amd64 Go binary), NEON (arm64, mandatory
// in ARMv8-A so no runtime check), plain Go everywhere else and under
// -tags noasm. No cgo, no external deps, cross-compiles unchanged.
//
// Numeric contract — bit-identical to the scalar dotAcc grouping, not
// merely close: products are rounded to float32 first (MULPS /
// FMLA-with-zero-accumulator, whose single rounding of 0+w*x equals
// round_f32(w*x)), widened exactly to float64 (CVTPS2PD / FCVTL), and
// added into the same four accumulators s0..s3 in the same per-lane
// order (column c -> s[c%4], tail columns -> s0, combined
// (s0+s1)+(s2+s3)). A wider grouping (e.g. two independent vector
// accumulators) would be faster still but would break the
// bit-identity matvec/quantized/matmat pin in qmatvec_test.go, so the
// kernels deliberately keep one accumulator vector and pay its add
// latency chain; the win is instruction count, not reassociation.
//
// Kill switch: LIGHTLLAMA_SIMD=0 (or off/false/no) forces the Go
// reference loops, for bisecting a suspected kernel bug on a real
// model without a rebuild.

import "os"

// simdEnabled is resolved once: env is read at init, like the other
// speed knobs' callers assume a stable process configuration.
var simdEnabled = speedEnvEnabled("LIGHTLLAMA_SIMD")

// simdName reports the kernel set this binary will actually use, for
// doctor/backend reporting. It never claims a path the CPU or the
// kill switch ruled out.
func simdName() string {
	if !simdEnabled {
		return "off (LIGHTLLAMA_SIMD=0, Go scalar)"
	}
	return simdArchName()
}

// dotAccAddGo is the reference accumulation: dotAcc.add's original
// scalar loop, kept as the generic/noasm/kill-switch path and as the
// bit-identity oracle in dot_simd_test.go.
func dotAccAddGo(a dotAcc, w, x []float32) dotAcc {
	s0, s1, s2, s3 := a.s0, a.s1, a.s2, a.s3
	n := len(w)
	i := 0
	for ; i+4 <= n; i += 4 {
		s0 += float64(w[i] * x[i])
		s1 += float64(w[i+1] * x[i+1])
		s2 += float64(w[i+2] * x[i+2])
		s3 += float64(w[i+3] * x[i+3])
	}
	for ; i < n; i++ {
		s0 += float64(w[i] * x[i])
	}
	return dotAcc{s0, s1, s2, s3}
}

// dotAccAdd folds w·x into a. len(w) must equal len(x) and segments
// must start at a multiple-of-4 column (dotAcc.add's contract). The
// multiple-of-4 prefix goes to the arch kernel; the <=3 tail columns
// accumulate into s0 in Go, exactly as the reference loop does.
func dotAccAdd(a dotAcc, w, x []float32) dotAcc {
	if !simdEnabled {
		return dotAccAddGo(a, w, x)
	}
	n := len(w)
	main := n &^ 3
	if main > 0 {
		a = dotAccAddArch(a, w[:main], x[:main])
	}
	for i := main; i < n; i++ {
		a.s0 += float64(w[i] * x[i])
	}
	return a
}

// matmatAxpyGo is the reference for matmatAxpy: acc[p] += wv*xc[p]
// with the product rounded to float32 first, per matmatSegment's
// original inner loop.
func matmatAxpyGo(acc []float64, wv float32, xc []float32) {
	for p, xv := range xc {
		acc[p] += float64(wv * xv)
	}
}

// matmatAxpy is matmatSegment's inner loop over batch positions:
// acc[p] += float64(wv*xc[p]). Each acc[p] still accumulates columns
// in ascending order, so vectorising across p changes no grouping
// and stays bit-identical to the scalar loop. len(acc) >= len(xc).
func matmatAxpy(acc []float64, wv float32, xc []float32) {
	if !simdEnabled {
		matmatAxpyGo(acc, wv, xc)
		return
	}
	n := len(xc)
	main := n &^ 3
	if main > 0 {
		matmatAxpyArch(acc[:main], wv, xc[:main])
	}
	for p := main; p < n; p++ {
		acc[p] += float64(wv * xc[p])
	}
}

// axpyF32Go is the reference for axpyF32: dst[j] += w*v[j], product
// rounded to float32 first, then the float32 add — two roundings.
func axpyF32Go(dst []float32, w float32, v []float32) {
	for j, vv := range v {
		dst[j] += w * vv
	}
}

// axpyF32 is dst[j] += w*v[j] over len(v) (len(dst) >= len(v)): the
// attention V-accumulation and MoE weighted-sum inner loop, scalar
// Go until now (Go does not auto-vectorise it). The SIMD kernels use
// separate multiply and add instructions (never FMA, whose single
// rounding would differ), so results are bit-identical to
// axpyF32Go element for element.
func axpyF32(dst []float32, w float32, v []float32) {
	if !simdEnabled {
		axpyF32Go(dst, w, v)
		return
	}
	n := len(v)
	main := n &^ 3
	if main > 0 {
		axpyF32Arch(dst[:main], w, v[:main])
	}
	for j := main; j < n; j++ {
		dst[j] += w * v[j]
	}
}

// simdEnvNote is a tiny helper so backend reporting can mention the
// kill switch only when it is actually set.
func simdEnvNote() string {
	if os.Getenv("LIGHTLLAMA_SIMD") == "" {
		return ""
	}
	return " LIGHTLLAMA_SIMD=" + os.Getenv("LIGHTLLAMA_SIMD")
}
