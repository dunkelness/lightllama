//go:build !noasm

package main

// amd64 SIMD dispatch: AVX 8-wide when CPUID+OS state allow it
// (checked once, in asm, no x/sys dependency), SSE2 4-wide otherwise.
// SSE2 is part of the amd64 baseline Go targets (GOAMD64=v1), so the
// fallback needs no feature check and old Intel Macs/Windows PCs keep
// working; a v1 binary on a modern CPU still gets the AVX path.

var cpuAVX = cpuHasAVX()
var cpuAVX2 = cpuHasAVX2()

func simdArchName() string {
	if cpuAVX2 {
		return "avx2 (8-wide f32 mul, f64 accumulate, fused quant dot)"
	}
	if cpuAVX {
		return "avx (8-wide f32 mul, f64 accumulate)"
	}
	return "sse2 (4-wide f32 mul, f64 accumulate)"
}

// fusedQuantAvailable gates the AVX2 fused dequant+dot kernels
// (qmatvec.go fusedBlockDot). Without AVX2 the dequant-to-scratch +
// AVX/SSE2 dot path runs unchanged.
func fusedQuantAvailable() bool { return cpuAVX2 }

// fusedLaneIdx is the [0..7] lane-index vector dot32PackedNibAVX2
// adds to a chunk's qh bit base. Read-only.
var fusedLaneIdx = [8]int32{0, 1, 2, 3, 4, 5, 6, 7}

func dot32NibArch(a dotAcc, qs []byte, nibShift int32, d, m float32, off int32, x []float32) dotAcc {
	return dot32NibAVX2(a, qs, nibShift, d, m, off, x)
}
func dot32I8Arch(a dotAcc, qs []byte, d, m float32, off int32, x []float32) dotAcc {
	return dot32I8AVX2(a, qs, d, m, off, x)
}
func dot32PackedNibArch(a dotAcc, qs []byte, qh uint32, d, m float32, off int32, x []float32) dotAcc {
	return dot32PackedNibAVX2(a, qs, qh, d, m, off, x)
}
func dot32NibHiArch(a dotAcc, qs, qh []byte, nibShift, qhShift, qhMask int32, d0, d1, m0, m1 float32, off int32, x []float32) dotAcc {
	return dot32NibHiAVX2(a, qs, qh, nibShift, qhShift, qhMask, d0, d1, m0, m1, off, x)
}
func dot32GridArch(a dotAcc, grids [4]uint64, signs uint32, scales, deltas [4]float32, signed int32, x []float32) dotAcc {
	return dot32GridAVX2(a, grids, signs, scales, deltas, signed, x)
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

// cpuHasAVX2 is cpuHasAVX plus CPUID leaf 7 EBX bit 5 (AVX2 integer
// vector ops the fused quant kernels need: VPMOVZXBD/VPSRLVD/...).
func cpuHasAVX2() bool

// Fused quantized 32-value block dots: see dot_amd64.s. Each computes
// w = d*float32(q+off)-m in registers with the scalar dequantizer's
// exact roundings, then the dotAcc product/accumulate sequence.
func dot32NibAVX2(a dotAcc, qs []byte, nibShift int32, d, m float32, off int32, x []float32) dotAcc
func dot32I8AVX2(a dotAcc, qs []byte, d, m float32, off int32, x []float32) dotAcc
func dot32PackedNibAVX2(a dotAcc, qs []byte, qh uint32, d, m float32, off int32, x []float32) dotAcc
func dot32NibHiAVX2(a dotAcc, qs, qh []byte, nibShift, qhShift, qhMask int32, d0, d1, m0, m1 float32, off int32, x []float32) dotAcc
func dot32GridAVX2(a dotAcc, grids [4]uint64, signs uint32, scales, deltas [4]float32, signed int32, x []float32) dotAcc

func fusedQuantSupported(typ uint32) bool { return fusedQuantAvailable() && fusedQuantType(typ) }
