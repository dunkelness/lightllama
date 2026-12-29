//go:build !noasm

package main

import "math"

// arm64 SIMD dispatch: NEON (ASIMD) is mandatory in ARMv8-A, which
// is Go's arm64 baseline, so no runtime feature check is needed or
// possible without cgo/sysctl. Apple Silicon (M1+) and every other
// Go arm64 target take this path.

func simdArchName() string {
	return "neon (8-wide f32 mul, f64 accumulate, IQ1_S/IQ3_S fused grid-dot)"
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

// ARM64 implements the IQ grid path only. Other quantizers still use
// dequant-to-scratch plus NEON; their stubs are never dispatched.
func fusedQuantAvailable() bool { return true }
func fusedQuantSupported(typ uint32) bool { return typ == 19 || typ == 21 }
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

// A sign byte indexes eight vector XOR masks (one bit per float).
// Read-only after initialization, no per-block mask allocation.
var iqNEONSignMasks = func() (m [256][8]uint32) {
	for i := range m {
		for j := range m[i] {
			m[i][j] = uint32((i>>j)&1) << 31
		}
	}
	return m
}()

// dot32GridArch keeps the packed grid bytes until NEON widens them,
// adds the IQ1 delta, scales, applies IQ3 signs, and dots with x.
// Non-finite scales use the existing decoder's exact NaN behavior.
func dot32GridArch(a dotAcc, grids [4]uint64, signs uint32, scales, deltas [4]float32, signed int32, x []float32) dotAcc {
	for _, d := range scales {
		if math.Float32bits(d)&0x7f800000 == 0x7f800000 {
			var w [32]float32
			for k, g := range grids {
				if signed != 0 {
					for j := 0; j < 8; j++ {
						w[8*k+j] = scales[k] * (float32(int8(g>>uint(8*j))) + deltas[k])
					}
				} else {
					iqGrid8(w[8*k:8*k+8], g, uint8(signs>>uint(8*k)), scales[k])
				}
			}
			return dotAccAddNEON(a, w[:], x)
		}
	}
	return dot32GridNEON(a, &grids, &scales, &deltas, signs, signed, x)
}

//go:noescape
func dot32GridNEON(a dotAcc, grids *[4]uint64, scales, deltas *[4]float32, signs uint32, signed int32, x []float32) dotAcc
