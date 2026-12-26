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
