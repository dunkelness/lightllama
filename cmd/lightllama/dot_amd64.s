#include "textflag.h"

// amd64 dot/axpy kernels. Numeric contract (dot_simd.go): products
// rounded to float32, widened exactly to float64, added into the
// single accumulator vector [s0 s1 s2 s3] in per-lane column order,
// so results are bit-identical to dotAccAddGo. No FMA anywhere: it
// would skip the float32 rounding of the product.

// func cpuHasAVX() bool
TEXT ·cpuHasAVX(SB), NOSPLIT, $0-1
	MOVL $1, AX
	CPUID
	// ECX: bit 27 OSXSAVE, bit 28 AVX.
	MOVL CX, DX
	ANDL $0x18000000, DX
	CMPL DX, $0x18000000
	JNE noavx
	// XCR0 bits 1 (XMM) and 2 (YMM) must be set by the OS.
	MOVL $0, CX
	BYTE $0x0F; BYTE $0x01; BYTE $0xD0 // XGETBV
	ANDL $0x6, AX
	CMPL AX, $0x6
	JNE noavx
	MOVB $1, ret+0(FP)
	RET
noavx:
	MOVB $0, ret+0(FP)
	RET

// func dotAccAddAVX(a dotAcc, w, x []float32) dotAcc
// len(w) == len(x), multiple of 4, > 0. a is 4 float64 at 0(FP);
// w base at 32(FP), len 40(FP); x base 56(FP); return at 80(FP).
TEXT ·dotAccAddAVX(SB), NOSPLIT, $0-112
	MOVQ w_base+32(FP), AX
	MOVQ w_len+40(FP), CX
	MOVQ x_base+56(FP), BX
	LEAQ a+0(FP), DX
	VMOVUPD (DX), Y0 // Y0 = [s0 s1 s2 s3]
	CMPQ CX, $16
	JLT loop8check
loop16:
	VMOVUPS (AX), Y2
	VMULPS (BX), Y2, Y2
	VCVTPS2PD X2, Y3
	VADDPD Y3, Y0, Y0
	VEXTRACTF128 $1, Y2, X2
	VCVTPS2PD X2, Y3
	VADDPD Y3, Y0, Y0
	VMOVUPS 32(AX), Y2
	VMULPS 32(BX), Y2, Y2
	VCVTPS2PD X2, Y3
	VADDPD Y3, Y0, Y0
	VEXTRACTF128 $1, Y2, X2
	VCVTPS2PD X2, Y3
	VADDPD Y3, Y0, Y0
	ADDQ $64, AX
	ADDQ $64, BX
	SUBQ $16, CX
	CMPQ CX, $16
	JGE loop16
loop8check:
	CMPQ CX, $8
	JLT loop4check
	VMOVUPS (AX), Y2
	VMULPS (BX), Y2, Y2
	VCVTPS2PD X2, Y3
	VADDPD Y3, Y0, Y0
	VEXTRACTF128 $1, Y2, X2
	VCVTPS2PD X2, Y3
	VADDPD Y3, Y0, Y0
	ADDQ $32, AX
	ADDQ $32, BX
	SUBQ $8, CX
loop4check:
	CMPQ CX, $4
	JLT done
	VMOVUPS (AX), X2
	VMULPS (BX), X2, X2
	VCVTPS2PD X2, Y3
	VADDPD Y3, Y0, Y0
done:
	LEAQ ret+80(FP), DX
	VMOVUPD Y0, (DX)
	VZEROUPPER
	RET

// func dotAccAddSSE2(a dotAcc, w, x []float32) dotAcc
// Same contract as dotAccAddAVX, 4-wide SSE2 (amd64 baseline).
// X0 = [s0 s1], X1 = [s2 s3].
TEXT ·dotAccAddSSE2(SB), NOSPLIT, $0-112
	MOVQ w_base+32(FP), AX
	MOVQ w_len+40(FP), CX
	MOVQ x_base+56(FP), BX
	MOVUPD a_s0+0(FP), X0
	MOVUPD a_s2+16(FP), X1
loop4:
	MOVUPS (AX), X2
	MULPS (BX), X2
	CVTPS2PD X2, X3 // [p0 p1]
	ADDPD X3, X0
	MOVHLPS X2, X4 // low 64 bits = [p2 p3]
	CVTPS2PD X4, X3
	ADDPD X3, X1
	ADDQ $16, AX
	ADDQ $16, BX
	SUBQ $4, CX
	JNZ loop4
	MOVUPD X0, ret_s0+80(FP)
	MOVUPD X1, ret_s2+96(FP)
	RET

// func matmatAxpyAVX(acc []float64, wv float32, xc []float32)
// acc[p] += float64(wv*xc[p]); len(xc) multiple of 4, > 0.
// acc base 0(FP), wv 24(FP), xc base 32(FP), xc len 40(FP).
// Unrolled 16/8/4: each acc[p] is independent, so interleaving
// groups only hides load/convert latency; arithmetic per element
// (f32 product, widen, f64 add) is unchanged.
TEXT ·matmatAxpyAVX(SB), NOSPLIT, $0-56
	MOVQ acc_base+0(FP), AX
	MOVQ xc_base+32(FP), BX
	MOVQ xc_len+40(FP), CX
	VBROADCASTSS wv+24(FP), X4
	CMPQ CX, $16
	JLT loop8check
loop16:
	VMOVUPS (BX), X2
	VMULPS X4, X2, X2
	VMOVUPS 16(BX), X6
	VMULPS X4, X6, X6
	VCVTPS2PD X2, Y3
	VMOVUPD (AX), Y5
	VADDPD Y3, Y5, Y5
	VMOVUPD Y5, (AX)
	VCVTPS2PD X6, Y7
	VMOVUPD 32(AX), Y5
	VADDPD Y7, Y5, Y5
	VMOVUPD Y5, 32(AX)
	VMOVUPS 32(BX), X2
	VMULPS X4, X2, X2
	VMOVUPS 48(BX), X6
	VMULPS X4, X6, X6
	VCVTPS2PD X2, Y3
	VMOVUPD 64(AX), Y5
	VADDPD Y3, Y5, Y5
	VMOVUPD Y5, 64(AX)
	VCVTPS2PD X6, Y7
	VMOVUPD 96(AX), Y5
	VADDPD Y7, Y5, Y5
	VMOVUPD Y5, 96(AX)
	ADDQ $64, BX
	ADDQ $128, AX
	SUBQ $16, CX
	CMPQ CX, $16
	JGE loop16
loop8check:
	CMPQ CX, $8
	JLT loop4check
	VMOVUPS (BX), X2
	VMULPS X4, X2, X2
	VMOVUPS 16(BX), X6
	VMULPS X4, X6, X6
	VCVTPS2PD X2, Y3
	VMOVUPD (AX), Y5
	VADDPD Y3, Y5, Y5
	VMOVUPD Y5, (AX)
	VCVTPS2PD X6, Y7
	VMOVUPD 32(AX), Y5
	VADDPD Y7, Y5, Y5
	VMOVUPD Y5, 32(AX)
	ADDQ $32, BX
	ADDQ $64, AX
	SUBQ $8, CX
loop4check:
	CMPQ CX, $4
	JLT done
	VMOVUPS (BX), X2
	VMULPS X4, X2, X2
	VCVTPS2PD X2, Y3
	VMOVUPD (AX), Y5
	VADDPD Y3, Y5, Y5
	VMOVUPD Y5, (AX)
done:
	VZEROUPPER
	RET

// func matmatAxpySSE2(acc []float64, wv float32, xc []float32)
// Same contract as matmatAxpyAVX, 4-wide SSE2, unrolled by 8.
TEXT ·matmatAxpySSE2(SB), NOSPLIT, $0-56
	MOVQ acc_base+0(FP), AX
	MOVQ xc_base+32(FP), BX
	MOVQ xc_len+40(FP), CX
	MOVSS wv+24(FP), X4
	SHUFPS $0, X4, X4 // broadcast wv to 4 lanes
	CMPQ CX, $8
	JLT loop4check
loop8:
	MOVUPS (BX), X2
	MULPS X4, X2
	MOVUPS 16(BX), X6
	MULPS X4, X6
	CVTPS2PD X2, X3 // [p0 p1]
	MOVUPD (AX), X5
	ADDPD X3, X5
	MOVUPD X5, (AX)
	CVTPS2PD X6, X7
	MOVUPD 32(AX), X5
	ADDPD X7, X5
	MOVUPD X5, 32(AX)
	MOVHLPS X2, X2
	CVTPS2PD X2, X3 // [p2 p3]
	MOVUPD 16(AX), X5
	ADDPD X3, X5
	MOVUPD X5, 16(AX)
	MOVHLPS X6, X6
	CVTPS2PD X6, X7
	MOVUPD 48(AX), X5
	ADDPD X7, X5
	MOVUPD X5, 48(AX)
	ADDQ $32, BX
	ADDQ $64, AX
	SUBQ $8, CX
	CMPQ CX, $8
	JGE loop8
loop4check:
	CMPQ CX, $4
	JLT done
	MOVUPS (BX), X2
	MULPS X4, X2
	CVTPS2PD X2, X3 // [p0 p1]
	MOVUPD (AX), X5
	ADDPD X3, X5
	MOVUPD X5, (AX)
	MOVHLPS X2, X6
	CVTPS2PD X6, X3 // [p2 p3]
	MOVUPD 16(AX), X5
	ADDPD X3, X5
	MOVUPD X5, 16(AX)
done:
	RET

// func axpyF32AVX(dst []float32, w float32, v []float32)
// dst[j] += w*v[j]; len(v) multiple of 4, > 0, len(dst) >= len(v).
// dst base 0(FP), w 24(FP), v base 32(FP), v len 40(FP).
// VMULPS then VADDPS as separate instructions (no FMA): the product
// rounds to float32 before the add, bit-identical to axpyF32Go.
// Unrolled 16/8/4; elements are independent.
TEXT ·axpyF32AVX(SB), NOSPLIT, $0-56
	MOVQ dst_base+0(FP), AX
	MOVQ v_base+32(FP), BX
	MOVQ v_len+40(FP), CX
	VBROADCASTSS w+24(FP), Y4
	CMPQ CX, $16
	JLT loop8check
loop16:
	VMOVUPS (BX), Y2
	VMULPS Y4, Y2, Y2
	VMOVUPS 32(BX), Y6
	VMULPS Y4, Y6, Y6
	VMOVUPS (AX), Y5
	VADDPS Y2, Y5, Y5
	VMOVUPS Y5, (AX)
	VMOVUPS 32(AX), Y5
	VADDPS Y6, Y5, Y5
	VMOVUPS Y5, 32(AX)
	ADDQ $64, AX
	ADDQ $64, BX
	SUBQ $16, CX
	CMPQ CX, $16
	JGE loop16
loop8check:
	CMPQ CX, $8
	JLT loop4check
	VMOVUPS (BX), Y2
	VMULPS Y4, Y2, Y2
	VMOVUPS (AX), Y5
	VADDPS Y2, Y5, Y5
	VMOVUPS Y5, (AX)
	ADDQ $32, AX
	ADDQ $32, BX
	SUBQ $8, CX
loop4check:
	CMPQ CX, $4
	JLT done
	VMOVUPS (BX), X2
	VMULPS X4, X2, X2
	VMOVUPS (AX), X5
	VADDPS X2, X5, X5
	VMOVUPS X5, (AX)
done:
	VZEROUPPER
	RET

// func axpyF32SSE2(dst []float32, w float32, v []float32)
// Same contract as axpyF32AVX, 4-wide SSE2, unrolled by 8.
TEXT ·axpyF32SSE2(SB), NOSPLIT, $0-56
	MOVQ dst_base+0(FP), AX
	MOVQ v_base+32(FP), BX
	MOVQ v_len+40(FP), CX
	MOVSS w+24(FP), X4
	SHUFPS $0, X4, X4 // broadcast w to 4 lanes
	CMPQ CX, $8
	JLT loop4check
loop8:
	MOVUPS (BX), X2
	MULPS X4, X2
	MOVUPS 16(BX), X6
	MULPS X4, X6
	MOVUPS (AX), X5
	ADDPS X2, X5
	MOVUPS X5, (AX)
	MOVUPS 16(AX), X5
	ADDPS X6, X5
	MOVUPS X5, 16(AX)
	ADDQ $32, AX
	ADDQ $32, BX
	SUBQ $8, CX
	CMPQ CX, $8
	JGE loop8
loop4check:
	CMPQ CX, $4
	JLT done
	MOVUPS (BX), X2
	MULPS X4, X2
	MOVUPS (AX), X5
	ADDPS X2, X5
	MOVUPS X5, (AX)
done:
	RET
