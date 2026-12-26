//go:build !noasm

package main

// arm64 SIMD dispatch: NEON (ASIMD) is mandatory in ARMv8-A, which
// is Go's arm64 baseline, so no runtime feature check is needed or
// possible without cgo/sysctl. Apple Silicon (M1+) and every other
// Go arm64 target take this path.

func simdArchName() string {
	return "neon (8-wide f32 mul, f64 accumulate)"
}

// dotAccAddArch: len(w) == len(x), multiple of 4, > 0.
func dotAccAddArch(a dotAcc, w, x []float32) dotAcc {
	return dotAccAddNEON(a, w, x)
}

// matmatAxpyArch: len(xc) multiple of 4, > 0, len(acc) >= len(xc).
func matmatAxpyArch(acc []float64, wv float32, xc []float32) {
	matmatAxpyNEON(acc, wv, xc)
}

// axpyF32Arch: len(v) multiple of 4, > 0, len(dst) >= len(v).
func axpyF32Arch(dst []float32, w float32, v []float32) {
	axpyF32NEON(dst, w, v)
}

// dotAccAddNEON / matmatAxpyNEON: see dot_arm64.s. Same bit-identical
// dotAcc grouping as the amd64 kernels.
func dotAccAddNEON(a dotAcc, w, x []float32) dotAcc
func matmatAxpyNEON(acc []float64, wv float32, xc []float32)

// axpyF32NEON: dst[j] += w*v[j], FMUL then FADD separate (no FMLA:
// its single rounding would differ from axpyF32Go).
func axpyF32NEON(dst []float32, w float32, v []float32)

// onesF64 is the [1 1] multiplier that turns VFMLA into an exact
// vector FADD (acc += prod*1, single rounding of an exact product),
// because Go's arm64 assembler has no VFADD mnemonic. Read-only.
var onesF64 = [2]float64{1, 1}

// No fused quant dot on arm64 yet: qmatvec.go keeps the
// dequant-to-scratch + NEON dot path (bit-identical either way).
// The primitives below are never called while this returns false.
func fusedQuantAvailable() bool { return false }
func dot32NibArch(a dotAcc, qs []byte, nibShift int32, d, m float32, off int32, x []float32) dotAcc {
	return a
}
func dot32I8Arch(a dotAcc, qs []byte, d, m float32, off int32, x []float32) dotAcc { return a }
func dot32PackedNibArch(a dotAcc, qs []byte, qh uint32, d, m float32, off int32, x []float32) dotAcc {
	return a
}
func dot32NibHiArch(a dotAcc, qs, qh []byte, nibShift, qhShift, qhMask int32, d0, d1, m0, m1 float32, off int32, x []float32) dotAcc {
	return a
}

func dot32GridArch(a dotAcc, grids [4]uint64, signs uint32, scales, deltas [4]float32, signed int32, x []float32) dotAcc {
	return a
}
