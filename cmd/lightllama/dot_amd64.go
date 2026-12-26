//go:build !noasm

package main

// amd64 SIMD dispatch: AVX 8-wide when CPUID+OS state allow it
// (checked once, in asm, no x/sys dependency), SSE2 4-wide otherwise.
// SSE2 is part of the amd64 baseline Go targets (GOAMD64=v1), so the
// fallback needs no feature check and old Intel Macs/Windows PCs keep
// working; a v1 binary on a modern CPU still gets the AVX path.

var cpuAVX = cpuHasAVX()

func simdArchName() string {
	if cpuAVX {
		return "avx (8-wide f32 mul, f64 accumulate)"
	}
	return "sse2 (4-wide f32 mul, f64 accumulate)"
}

// dotAccAddArch: len(w) == len(x), multiple of 4, > 0.
func dotAccAddArch(a dotAcc, w, x []float32) dotAcc {
	if cpuAVX {
		return dotAccAddAVX(a, w, x)
	}
	return dotAccAddSSE2(a, w, x)
}

// matmatAxpyArch: len(xc) multiple of 4, > 0, len(acc) >= len(xc).
func matmatAxpyArch(acc []float64, wv float32, xc []float32) {
	if cpuAVX {
		matmatAxpyAVX(acc, wv, xc)
		return
	}
	matmatAxpySSE2(acc, wv, xc)
}

// axpyF32Arch: len(v) multiple of 4, > 0, len(dst) >= len(v).
func axpyF32Arch(dst []float32, w float32, v []float32) {
	if cpuAVX {
		axpyF32AVX(dst, w, v)
		return
	}
	axpyF32SSE2(dst, w, v)
}

// cpuHasAVX reports AVX usability: CPUID leaf 1 OSXSAVE+AVX and
// XCR0[2:1] (XMM+YMM state enabled by the OS). Checking the CPUID
// bit alone would fault on an OS that does not save YMM registers.
func cpuHasAVX() bool

// dotAccAddAVX / dotAccAddSSE2: see dot_amd64.s. Both keep the
// dotAcc grouping bit-identical (one accumulator vector
// [s0 s1 s2 s3], products rounded to f32, widened to f64, added in
// column order per lane).
func dotAccAddAVX(a dotAcc, w, x []float32) dotAcc
func dotAccAddSSE2(a dotAcc, w, x []float32) dotAcc

// matmatAxpyAVX / matmatAxpySSE2: acc[p] += float64(wv*xc[p]).
func matmatAxpyAVX(acc []float64, wv float32, xc []float32)
func matmatAxpySSE2(acc []float64, wv float32, xc []float32)

// axpyF32AVX / axpyF32SSE2: dst[j] += w*v[j], mul and add separate.
func axpyF32AVX(dst []float32, w float32, v []float32)
func axpyF32SSE2(dst []float32, w float32, v []float32)
