#include "textflag.h"

// arm64 NEON dot/axpy kernels. Go's arm64 assembler has VFMLA but no
// VFMUL/VFADD/VFCVTL mnemonics, so:
//   - product vector = FMLA(0, w, x): single rounding of 0+w*x is
//     exactly round_f32(w*x) (the -0 case lands on +0, matching the
//     scalar accumulator which also starts at +0);
//   - acc += prod = FMLA(acc, prod, ones): prod*1 is exact, so the
//     single rounding is exactly the float64 add;
//   - FCVTL/FCVTL2 (f32->f64 widening, exact) are WORD encodings:
//     FCVTL Vd.2D, Vn.2S  = 0x0E617800 | Rn<<5 | Rd
//     FCVTL2 Vd.2D, Vn.4S = 0x4E617800 | Rn<<5 | Rd
//     (verified against objdump disassembly of the cross-compiled
//     binary; see dot_simd_test.go header for the M1 check to run).
// Grouping is bit-identical to dotAccAddGo: V0=[s0 s1], V1=[s2 s3],
// products added in per-lane column order. VFMLA operand order in
// Go asm is VFMLA Vm, Vn, Vd meaning Vd += Vn*Vm.

// func dotAccAddNEON(a dotAcc, w, x []float32) dotAcc
// len(w) == len(x), multiple of 4, > 0. a at 0(FP), w base 32(FP),
// w len 40(FP), x base 56(FP), return 80(FP).
TEXT ·dotAccAddNEON(SB), NOSPLIT, $0-112
	MOVD w_base+32(FP), R0
	MOVD w_len+40(FP), R2
	MOVD x_base+56(FP), R1
	MOVD $a+0(FP), R3
	VLD1 (R3), [V0.B16]
	ADD $16, R3
	VLD1 (R3), [V1.B16]
	MOVD $·onesF64(SB), R4
	VLD1 (R4), [V7.B16]
loop8:
	CMP $8, R2
	BLT loop4check
	VLD1.P 16(R0), [V2.B16]
	VLD1.P 16(R1), [V3.B16]
	VEOR V4.B16, V4.B16, V4.B16
	VFMLA V2.S4, V3.S4, V4.S4
	WORD $0x0E617885 // FCVTL V5.2D, V4.2S
	VFMLA V5.D2, V7.D2, V0.D2
	WORD $0x4E617885 // FCVTL2 V5.2D, V4.4S
	VFMLA V5.D2, V7.D2, V1.D2
	VLD1.P 16(R0), [V2.B16]
	VLD1.P 16(R1), [V3.B16]
	VEOR V4.B16, V4.B16, V4.B16
	VFMLA V2.S4, V3.S4, V4.S4
	WORD $0x0E617885 // FCVTL V5.2D, V4.2S
	VFMLA V5.D2, V7.D2, V0.D2
	WORD $0x4E617885 // FCVTL2 V5.2D, V4.4S
	VFMLA V5.D2, V7.D2, V1.D2
	SUB $8, R2
	B loop8
loop4check:
	CMP $4, R2
	BLT done
	VLD1.P 16(R0), [V2.B16]
	VLD1.P 16(R1), [V3.B16]
	VEOR V4.B16, V4.B16, V4.B16
	VFMLA V2.S4, V3.S4, V4.S4
	WORD $0x0E617885 // FCVTL V5.2D, V4.2S
	VFMLA V5.D2, V7.D2, V0.D2
	WORD $0x4E617885 // FCVTL2 V5.2D, V4.4S
	VFMLA V5.D2, V7.D2, V1.D2
done:
	MOVD $ret+80(FP), R3
	VST1 [V0.B16], (R3)
	ADD $16, R3
	VST1 [V1.B16], (R3)
	RET

// func matmatAxpyNEON(acc []float64, wv float32, xc []float32)
// acc[p] += float64(wv*xc[p]); len(xc) multiple of 4, > 0.
// acc base 0(FP), wv 24(FP), xc base 32(FP), xc len 40(FP).
// Unrolled by 8 with interleaved groups (acc[p] independent, so
// this only hides load/convert latency; per-element arithmetic
// unchanged). FCVTL V9.2D,V10.2S = 0x0E617800|10<<5|9,
// FCVTL2 = 0x4E617800|10<<5|9.
TEXT ·matmatAxpyNEON(SB), NOSPLIT, $0-56
	MOVD acc_base+0(FP), R0
	MOVD xc_base+32(FP), R1
	MOVD xc_len+40(FP), R2
	FMOVS wv+24(FP), F5
	VDUP V5.S[0], V5.S4
	MOVD $·onesF64(SB), R4
	VLD1 (R4), [V7.B16]
loop8:
	CMP $8, R2
	BLT loop4check
	VLD1.P 16(R1), [V2.B16]
	VLD1.P 16(R1), [V6.B16]
	VEOR V4.B16, V4.B16, V4.B16
	VFMLA V5.S4, V2.S4, V4.S4
	VEOR V10.B16, V10.B16, V10.B16
	VFMLA V5.S4, V6.S4, V10.S4
	WORD $0x0E617883 // FCVTL V3.2D, V4.2S
	VLD1 (R0), [V8.B16]
	VFMLA V3.D2, V7.D2, V8.D2
	VST1 [V8.B16], (R0)
	WORD $0x0E617949 // FCVTL V9.2D, V10.2S
	ADD $32, R0
	VLD1 (R0), [V8.B16]
	VFMLA V9.D2, V7.D2, V8.D2
	VST1 [V8.B16], (R0)
	WORD $0x4E617883 // FCVTL2 V3.2D, V4.4S
	SUB $16, R0
	VLD1 (R0), [V8.B16]
	VFMLA V3.D2, V7.D2, V8.D2
	VST1 [V8.B16], (R0)
	WORD $0x4E617949 // FCVTL2 V9.2D, V10.4S
	ADD $32, R0
	VLD1 (R0), [V8.B16]
	VFMLA V9.D2, V7.D2, V8.D2
	VST1 [V8.B16], (R0)
	ADD $16, R0
	SUB $8, R2
	B loop8
loop4check:
	CMP $4, R2
	BLT done
	VLD1.P 16(R1), [V2.B16]
	VEOR V4.B16, V4.B16, V4.B16
	VFMLA V5.S4, V2.S4, V4.S4
	WORD $0x0E617883 // FCVTL V3.2D, V4.2S
	VLD1 (R0), [V8.B16]
	VFMLA V3.D2, V7.D2, V8.D2
	VST1 [V8.B16], (R0)
	WORD $0x4E617883 // FCVTL2 V3.2D, V4.4S
	ADD $16, R0
	VLD1 (R0), [V8.B16]
	VFMLA V3.D2, V7.D2, V8.D2
	VST1 [V8.B16], (R0)
done:
	RET

// func axpyF32NEON(dst []float32, w float32, v []float32)
// dst[j] += w*v[j]; len(v) multiple of 4, > 0, len(dst) >= len(v).
// dst base 0(FP), w 24(FP), v base 32(FP), v len 40(FP).
// Go's arm64 assembler has no VFMUL/VFADD mnemonics, so WORD
// encodings (verified against clang --target=aarch64 output):
//   FMUL Vd.4S, Vn.4S, Vm.4S = 0x6E20DC00 | Vm<<16 | Vn<<5 | Vd
//   FADD Vd.4S, Vn.4S, Vm.4S = 0x4E20D400 | Vm<<16 | Vn<<5 | Vd
// Separate mul/add (never VFMLA): product rounds to float32 before
// the add, bit-identical to axpyF32Go. Unrolled by 8.
TEXT ·axpyF32NEON(SB), NOSPLIT, $0-56
	MOVD dst_base+0(FP), R0
	MOVD v_base+32(FP), R1
	MOVD v_len+40(FP), R2
	FMOVS w+24(FP), F5
	VDUP V5.S[0], V5.S4
loop8:
	CMP $8, R2
	BLT loop4check
	VLD1.P 16(R1), [V2.B16]
	VLD1.P 16(R1), [V6.B16]
	WORD $0x6E25DC43 // FMUL V3.4S, V2.4S, V5.4S
	WORD $0x6E25DCCA // FMUL V10.4S, V6.4S, V5.4S
	VLD1 (R0), [V8.B16]
	WORD $0x4E23D508 // FADD V8.4S, V8.4S, V3.4S
	VST1 [V8.B16], (R0)
	ADD $16, R0
	VLD1 (R0), [V9.B16]
	WORD $0x4E2AD529 // FADD V9.4S, V9.4S, V10.4S
	VST1 [V9.B16], (R0)
	ADD $16, R0
	SUB $8, R2
	B loop8
loop4check:
	CMP $4, R2
	BLT done
	VLD1.P 16(R1), [V2.B16]
	WORD $0x6E25DC43 // FMUL V3.4S, V2.4S, V5.4S
	VLD1 (R0), [V8.B16]
	WORD $0x4E23D508 // FADD V8.4S, V8.4S, V3.4S
	VST1 [V8.B16], (R0)
done:
	RET

// func dot32GridNEON(a dotAcc, grids *[4]uint64, scales, deltas *[4]float32,
//                    signs uint32, signed int32, x []float32) dotAcc
// Four packed 8-byte codebook rows; one widening/convert per 4 values.
// Separate FMUL instructions preserve both float32 roundings. FCVTL
// and per-lane float64 sums are the same as dotAccAddNEON.
// a=0, grids=32, scales=40, deltas=48, signs=56, signed=60, x=64, ret=88.
TEXT ·dot32GridNEON(SB), NOSPLIT, $0-120
	MOVD grids+32(FP), R0
	MOVD scales+40(FP), R1
	MOVD deltas+48(FP), R2
	MOVD x_base+64(FP), R3
	MOVD $a+0(FP), R4
	VLD1 (R4), [V0.B16]
	ADD $16, R4
	VLD1 (R4), [V1.B16]
	MOVD $·onesF64(SB), R4
	VLD1 (R4), [V7.B16]
	MOVWU signs+56(FP), R5
	MOVW signed+60(FP), R6
	MOVD $·iqNEONSignMasks(SB), R7
	MOVD $4, R9
gridlane:
	FMOVD (R0), F2
	ADD $8, R0
	CBZ R6, gridunsigned
	WORD $0x0F08A442 // SSHLL V2.8H, V2.8B, #0
	B gridwide
gridunsigned:
	WORD $0x2F08A442 // USHLL V2.8H, V2.8B, #0
gridwide:
	WORD $0x0F10A443 // SSHLL V3.4S, V2.4H, #0
	WORD $0x4F10A444 // SSHLL2 V4.4S, V2.8H, #0
	WORD $0x4E21D863 // SCVTF V3.4S, V3.4S
	WORD $0x4E21D884 // SCVTF V4.4S, V4.4S
	FMOVS (R2), F5
	ADD $4, R2
	VDUP V5.S[0], V5.S4
	WORD $0x4E25D463 // FADD V3.4S, V3.4S, V5.4S
	WORD $0x4E25D484 // FADD V4.4S, V4.4S, V5.4S
	FMOVS (R1), F5
	ADD $4, R1
	VDUP V5.S[0], V5.S4
	WORD $0x6E25DC63 // FMUL V3.4S, V3.4S, V5.4S
	WORD $0x6E25DC84 // FMUL V4.4S, V4.4S, V5.4S
	AND $255, R5, R8
	LSL $5, R8, R8
	ADD R7, R8, R8
	LSR $8, R5, R5
	VLD1.P 16(R8), [V8.B16]
	VLD1 (R8), [V9.B16]
	VEOR V8.B16, V3.B16, V3.B16
	VEOR V9.B16, V4.B16, V4.B16
	VLD1.P 16(R3), [V2.B16]
	WORD $0x6E22DC63 // FMUL V3.4S, V3.4S, V2.4S
	WORD $0x0E617866 // FCVTL V6.2D, V3.2S
	VFMLA V6.D2, V7.D2, V0.D2
	WORD $0x4E617866 // FCVTL2 V6.2D, V3.4S
	VFMLA V6.D2, V7.D2, V1.D2
	VLD1.P 16(R3), [V2.B16]
	WORD $0x6E22DC84 // FMUL V4.4S, V4.4S, V2.4S
	WORD $0x0E617886 // FCVTL V6.2D, V4.2S
	VFMLA V6.D2, V7.D2, V0.D2
	WORD $0x4E617886 // FCVTL2 V6.2D, V4.4S
	VFMLA V6.D2, V7.D2, V1.D2
	SUB $1, R9
	CBNZ R9, gridlane
	MOVD $ret+88(FP), R4
	VST1 [V0.B16], (R4)
	ADD $16, R4
	VST1 [V1.B16], (R4)
	RET
