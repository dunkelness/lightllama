package main

// Exact IQ (i-quant) dequantizers: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
// IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS.
//
// The block layouts, scale/sign packing and arithmetic follow the GGML
// reference dequantize_row_iq* functions (MIT, the ggml authors); the
// codebook tables they index live in iq_grids.go with the MIT notice.
// There is no approximation anywhere here: every output is
// scale * codebook value (times an explicit or parity-completed sign),
// exactly as GGML computes it. A short block returns nil, matching the
// other block dequantizers, so dequantTensor reports the truncation
// instead of fabricating the tail.
//
// Layout summary (all multi-byte fields little-endian, d is fp16):
//
//	IQ2_XXS 66B:  d, then 8 groups of {index[4], aux u32}. The aux word
//	              holds four 7-bit sign fields and a 4-bit group scale.
//	IQ2_XS  74B:  d, u16 lane words[32] (9-bit grid index + 7 sign
//	              bits), scales[8] (one nibble per pair of lanes).
//	IQ2_S   82B:  d, index[32], sign[32], qh[8] (2 high index bits per
//	              lane), scales[8].
//	IQ3_XXS 98B:  d, index[64] (two 4-value grid rows per lane),
//	              aux u32[8] as in IQ2_XXS.
//	IQ3_S   110B: d, index[64], qh[8] (1 high index bit per row),
//	              sign[32], scales[4] (one nibble per group).
//	IQ1_S   50B:  d, index[32], qh u16[8] (3 high index bits per lane,
//	              3-bit odd group scale, delta sign bit).
//	IQ1_M   56B:  index[32], qh[16] (high index bits + delta sign),
//	              scale words u16[4] whose top nibbles assemble the
//	              fp16 d and whose low bits hold odd local scales.
//	IQ4_NL  18B:  d, nibbles[16] into kvaluesIQ4NL, low plane first.
//	IQ4_XS  136B: d, scalesH u16, scalesL[4] (6-bit signed group
//	              scales, offset -32), nibbles[128] in 16-byte planes.
//
// Wired into blockDequantizer (dequant.go) and blockDequantizerInto
// (qmatvec.go); golden-tested in iq_test.go, and the streaming matvec
// over IQ blocks is bit-identical to dequant+matvec (qmatvec_test.go).

import (
	"encoding/binary"
	"math"
)

// iqBlockDequantizer returns the per-block IQ decoder for a GGML type
// id, for merging into blockDequantizer in dequant.go.
func iqBlockDequantizer(t uint32) (func([]byte) []float32, bool) {
	switch t {
	case 16:
		return dequantIQ2_XXS, true
	case 17:
		return dequantIQ2_XS, true
	case 18:
		return dequantIQ3_XXS, true
	case 19:
		return dequantIQ1_S, true
	case 20:
		return dequantIQ4_NL, true
	case 21:
		return dequantIQ3_S, true
	case 22:
		return dequantIQ2_S, true
	case 23:
		return dequantIQ4_XS, true
	case 29:
		return dequantIQ1_M, true
	}
	return nil, false
}

// iqSigned applies a sign bit branchlessly: XOR-ing the float32 sign
// bit is exactly negation (including -0), without a data-dependent
// branch per element on random sign bytes.
func iqSigned(v float32, signs uint8, j uint) float32 {
	return math.Float32frombits(math.Float32bits(v) ^ uint32(signs>>j&1)<<31)
}

// iqGrid8 writes one 8-value unsigned grid row (IQ2 family) into
// out[:8] as scale*value with per-value signs from the sign byte
// (bit j set means negative). Grid bytes are the little-endian bytes
// of the packed uint64, matching GGML's int8 view of the table.
// Fully unrolled: the loop form's variable shifts, sign branch and
// bounds checks made IQ2_XXS the slowest matvec type on the VM.
func iqGrid8(out []float32, grid uint64, signs uint8, scale float32) {
	out = out[:8]
	out[0] = iqSigned(scale*float32(uint8(grid)), signs, 0)
	out[1] = iqSigned(scale*float32(uint8(grid>>8)), signs, 1)
	out[2] = iqSigned(scale*float32(uint8(grid>>16)), signs, 2)
	out[3] = iqSigned(scale*float32(uint8(grid>>24)), signs, 3)
	out[4] = iqSigned(scale*float32(uint8(grid>>32)), signs, 4)
	out[5] = iqSigned(scale*float32(uint8(grid>>40)), signs, 5)
	out[6] = iqSigned(scale*float32(uint8(grid>>48)), signs, 6)
	out[7] = iqSigned(scale*float32(uint8(grid>>56)), signs, 7)
}

// iqGrid4 is iqGrid8 for the 4-value IQ3 grid rows; signs are the low
// 4 bits of the lane's sign byte, shifted by the caller for row two.
func iqGrid4(out []float32, grid uint32, signs uint8, scale float32) {
	out = out[:4]
	out[0] = iqSigned(scale*float32(uint8(grid)), signs, 0)
	out[1] = iqSigned(scale*float32(uint8(grid>>8)), signs, 1)
	out[2] = iqSigned(scale*float32(uint8(grid>>16)), signs, 2)
	out[3] = iqSigned(scale*float32(uint8(grid>>24)), signs, 3)
}

// dequantIQ2_XXS: 256 values, 66 bytes.
func dequantIQ2_XXSInto(block []byte, out []float32) {
	d := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	for g := 0; g < 8; g++ {
		aux := binary.LittleEndian.Uint32(block[6+8*g:])
		// Group scale: d * (0.5 + top nibble) * 0.25, as in GGML.
		db := d * (0.5 + float32(aux>>28)) * 0.25
		for lane := 0; lane < 4; lane++ {
			i := 4*g + lane
			signs := ksignsIQ2XS[(aux>>(7*uint(lane)))&0x7f]
			iqGrid8(out[8*i:], iq2xxsGrid[block[2+8*g+lane]], signs, db)
		}
	}
}

func dequantIQ2_XXS(block []byte) []float32 {
	if len(block) < 66 {
		return nil
	}
	out := make([]float32, 256)
	dequantIQ2_XXSInto(block, out)
	return out
}

// dequantIQ2_XS: 256 values, 74 bytes.
func dequantIQ2_XSInto(block []byte, out []float32) {
	d := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	for g := 0; g < 8; g++ {
		for lane := 0; lane < 4; lane++ {
			i := 4*g + lane
			word := binary.LittleEndian.Uint16(block[2+2*i:])
			local := (block[66+g] >> (4 * uint(lane/2))) & 0x0f
			db := d * (0.5 + float32(local)) * 0.25
			signs := ksignsIQ2XS[word>>9]
			iqGrid8(out[8*i:], iq2xsGrid[word&0x1ff], signs, db)
		}
	}
}

func dequantIQ2_XS(block []byte) []float32 {
	if len(block) < 74 {
		return nil
	}
	out := make([]float32, 256)
	dequantIQ2_XSInto(block, out)
	return out
}

// dequantIQ2_S: 256 values, 82 bytes.
func dequantIQ2_SInto(block []byte, out []float32) {
	d := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	for g := 0; g < 8; g++ {
		for lane := 0; lane < 4; lane++ {
			i := 4*g + lane
			index := int(block[2+i]) |
				int((block[66+g]>>(2*uint(lane)))&0x03)<<8
			local := (block[74+g] >> (4 * uint(lane/2))) & 0x0f
			db := d * (0.5 + float32(local)) * 0.25
			iqGrid8(out[8*i:], iq2sGrid[index], block[34+i], db)
		}
	}
}

func dequantIQ2_S(block []byte) []float32 {
	if len(block) < 82 {
		return nil
	}
	out := make([]float32, 256)
	dequantIQ2_SInto(block, out)
	return out
}

// dequantIQ3_XXS: 256 values, 98 bytes.
func dequantIQ3_XXSInto(block []byte, out []float32) {
	d := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	for g := 0; g < 8; g++ {
		aux := binary.LittleEndian.Uint32(block[66+4*g:])
		db := d * (0.5 + float32(aux>>28)) * 0.5
		for lane := 0; lane < 4; lane++ {
			i := 4*g + lane
			signs := ksignsIQ2XS[(aux>>(7*uint(lane)))&0x7f]
			iqGrid4(out[8*i:], iq3xxsGrid[block[2+2*i]], signs, db)
			iqGrid4(out[8*i+4:], iq3xxsGrid[block[3+2*i]], signs>>4, db)
		}
	}
}

func dequantIQ3_XXS(block []byte) []float32 {
	if len(block) < 98 {
		return nil
	}
	out := make([]float32, 256)
	dequantIQ3_XXSInto(block, out)
	return out
}

// dequantIQ3_S: 256 values, 110 bytes.
func dequantIQ3_SInto(block []byte, out []float32) {
	d := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	for g := 0; g < 8; g++ {
		local := (block[106+g/2] >> (4 * uint(g%2))) & 0x0f
		db := d * float32(1+2*int(local))
		for lane := 0; lane < 4; lane++ {
			i := 4*g + lane
			signs := block[74+i]
			for row := 0; row < 2; row++ {
				index := int(block[2+2*i+row]) |
					int((block[66+g]>>(2*uint(lane)+uint(row)))&0x01)<<8
				iqGrid4(out[8*i+4*row:], iq3sGrid[index],
					signs>>(4*uint(row)), db)
			}
		}
	}
}

func dequantIQ3_S(block []byte) []float32 {
	if len(block) < 110 {
		return nil
	}
	out := make([]float32, 256)
	dequantIQ3_SInto(block, out)
	return out
}

// iq1Lane writes one 8-value ternary grid row shifted by delta
// (+-0.125) and scaled into out[:8], the shared IQ1_S/IQ1_M lane
// arithmetic. Unrolled like iqGrid8.
func iq1Lane(out []float32, index int, scale, delta float32) {
	grid := iq1sGrid[index]
	out = out[:8]
	out[0] = scale * (float32(int8(grid)) + delta)
	out[1] = scale * (float32(int8(grid>>8)) + delta)
	out[2] = scale * (float32(int8(grid>>16)) + delta)
	out[3] = scale * (float32(int8(grid>>24)) + delta)
	out[4] = scale * (float32(int8(grid>>32)) + delta)
	out[5] = scale * (float32(int8(grid>>40)) + delta)
	out[6] = scale * (float32(int8(grid>>48)) + delta)
	out[7] = scale * (float32(int8(grid>>56)) + delta)
}

// dequantIQ1_S: 256 values, 50 bytes.
func dequantIQ1_SInto(block []byte, out []float32) {
	d := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	for g := 0; g < 8; g++ {
		high := binary.LittleEndian.Uint16(block[34+2*g:])
		scale := d * float32(2*int((high>>12)&0x07)+1)
		delta := float32(0.125)
		if high&0x8000 != 0 {
			delta = -0.125
		}
		for lane := 0; lane < 4; lane++ {
			i := 4*g + lane
			index := int(block[2+i]) |
				int((high>>(3*uint(lane)))&0x07)<<8
			iq1Lane(out[8*i:], index, scale, delta)
		}
	}
}

func dequantIQ1_S(block []byte) []float32 {
	if len(block) < 50 {
		return nil
	}
	out := make([]float32, 256)
	dequantIQ1_SInto(block, out)
	return out
}

// dequantIQ1_M: 256 values, 56 bytes. The fp16 block scale is split
// across the top nibbles of the four scale words; each word's low 12
// bits hold four 3-bit odd local scales (two groups per word, one
// scale per pair of lanes).
func dequantIQ1_MInto(block []byte, out []float32) {
	var words [4]uint16
	var dBits uint16
	for k := 0; k < 4; k++ {
		words[k] = binary.LittleEndian.Uint16(block[48+2*k:])
		dBits |= (words[k] >> 12) << (4 * uint(k))
	}
	d := f16ToF32(dBits)
	for g := 0; g < 8; g++ {
		for lane := 0; lane < 4; lane++ {
			i := 4*g + lane
			high := block[32+i/2] >> (4 * uint(i%2))
			index := int(block[i]) | int(high&0x07)<<8
			local := (words[g/2] >>
				(6*uint(g%2) + 3*uint(lane/2))) & 0x07
			scale := d * float32(2*int(local)+1)
			delta := float32(0.125)
			if high&0x08 != 0 {
				delta = -0.125
			}
			iq1Lane(out[8*i:], index, scale, delta)
		}
	}
}

func dequantIQ1_M(block []byte) []float32 {
	if len(block) < 56 {
		return nil
	}
	out := make([]float32, 256)
	dequantIQ1_MInto(block, out)
	return out
}

// dequantIQ4_NL: 32 values, 18 bytes.
func dequantIQ4_NLInto(block []byte, out []float32) {
	d := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	block, out = block[:18], out[:32]
	for i := 0; i < 16; i++ {
		out[i] = d * float32(kvaluesIQ4NL[block[2+i]&0x0f])
		out[i+16] = d * float32(kvaluesIQ4NL[block[2+i]>>4])
	}
}

func dequantIQ4_NL(block []byte) []float32 {
	if len(block) < 18 {
		return nil
	}
	out := make([]float32, 32)
	dequantIQ4_NLInto(block, out)
	return out
}

// dequantIQ4_XS: 256 values, 136 bytes.
func dequantIQ4_XSInto(block []byte, out []float32) {
	d := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	block, out = block[:136], out[:256]
	scalesH := binary.LittleEndian.Uint16(block[2:4])
	for g := 0; g < 8; g++ {
		ls := int((block[4+g/2]>>(4*uint(g%2)))&0x0f) |
			int((scalesH>>(2*uint(g)))&0x03)<<4
		db := d * float32(ls-32)
		qs := block[8+16*g : 8+16*g+16]
		for i := 0; i < 16; i++ {
			out[32*g+i] = db * float32(kvaluesIQ4NL[qs[i]&0x0f])
			out[32*g+i+16] = db * float32(kvaluesIQ4NL[qs[i]>>4])
		}
	}
}

func dequantIQ4_XS(block []byte) []float32 {
	if len(block) < 136 {
		return nil
	}
	out := make([]float32, 256)
	dequantIQ4_XSInto(block, out)
	return out
}
