//go:build noasm || (!amd64 && !arm64)

package main

// Generic fallback: architectures without a SIMD kernel (and any
// build with -tags noasm) run the Go reference loops. Results are
// bit-identical to the SIMD paths by construction.

func simdArchName() string {
	return "go scalar (no SIMD kernel for this arch/build)"
}

func dotAccAddArch(a dotAcc, w, x []float32) dotAcc {
	return dotAccAddGo(a, w, x)
}

func matmatAxpyArch(acc []float64, wv float32, xc []float32) {
	matmatAxpyGo(acc, wv, xc)
}

func axpyF32Arch(dst []float32, w float32, v []float32) {
	axpyF32Go(dst, w, v)
}

// No fused quant dot without asm kernels: qmatvec.go keeps the
// dequant-to-scratch + Go dot path. Primitives never called.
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

func fusedQuantSupported(typ uint32) bool { return false }
