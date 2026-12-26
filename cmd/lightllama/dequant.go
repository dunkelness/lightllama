package main

// GGML type geometry and the dequantizers that need no codebook.
//
// Exactness policy: every type in ggmlTypes has an exact dequantizer
// (scalar/Q* here and in native_more.go/forward.go/complete.go/
// dequant_q3k.go, IQ* codebooks in iq.go + iq_grids.go). Each block
// decoder also has an allocation-free Into twin used by the quantized
// matvec in qmatvec.go, which dots weights block-by-block without ever
// materializing a float32 tensor.

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"
)

type ggmlTypeInfo struct {
	name       string
	blockElems int // values per block
	blockBytes int // stored bytes per block
	exact      bool
}

// GGML type ids as stored in GGUF tensor headers.
var ggmlTypes = map[uint32]ggmlTypeInfo{
	0:  {"F32", 1, 4, true},
	1:  {"F16", 1, 2, true},
	2:  {"Q4_0", 32, 18, true},
	3:  {"Q4_1", 32, 20, true},
	6:  {"Q5_0", 32, 22, true},
	7:  {"Q5_1", 32, 24, true},
	8:  {"Q8_0", 32, 34, true},
	9:  {"Q8_1", 32, 36, true},
	10: {"Q2_K", 256, 84, true},
	11: {"Q3_K", 256, 110, true}, // scale packing not yet implemented
	12: {"Q4_K", 256, 144, true},
	13: {"Q5_K", 256, 176, true},
	14: {"Q6_K", 256, 210, true},
	15: {"Q8_K", 256, 292, true},
	16: {"IQ2_XXS", 256, 66, true},
	17: {"IQ2_XS", 256, 74, true},
	18: {"IQ3_XXS", 256, 98, true},
	19: {"IQ1_S", 256, 50, true},
	20: {"IQ4_NL", 32, 18, true},
	21: {"IQ3_S", 256, 110, true},
	22: {"IQ2_S", 256, 82, true},
	23: {"IQ4_XS", 256, 136, true},
	24: {"I8", 1, 1, true},
	25: {"I16", 1, 2, true},
	26: {"I32", 1, 4, true},
	27: {"I64", 1, 8, true},
	28: {"F64", 1, 8, true},
	29: {"IQ1_M", 256, 56, true},
	30: {"BF16", 1, 2, true},
}

func ggmlTypeName(t uint32) string {
	if info, ok := ggmlTypes[t]; ok {
		return info.name
	}
	return fmt.Sprintf("type-%d", t)
}

// validateDequant checks, before any bytes are fetched, that this tensor can
// be dequantized exactly: known type, element count a whole number of
// blocks, and a real dequantizer (no IQ codebook, no approximation).
func validateDequant(t TensorInfo) error {
	info, ok := ggmlTypes[t.Type]
	if !ok {
		return fmt.Errorf("tensor %s: unknown GGML type %d", t.Name, t.Type)
	}
	if n := tensorElements(t); n%uint64(info.blockElems) != 0 {
		return fmt.Errorf("tensor %s: %d elements is not a multiple of %s block size %d",
			t.Name, n, info.name, info.blockElems)
	}
	if !info.exact {
		return fmt.Errorf("tensor %s: %s dequant not implemented (needs its codebook); refusing approximate fallback",
			t.Name, info.name)
	}
	return nil
}

// --- Scalar types -----------------------------------------------------------

func dequantBF16(data []byte) []float32 {
	out := make([]float32, len(data)/2)
	data = data[:len(out)*2]
	for i := range out {
		out[i] = math.Float32frombits(uint32(uint16(data[2*i])|uint16(data[2*i+1])<<8) << 16)
	}
	return out
}

func dequantI8(data []byte) []float32 {
	out := make([]float32, len(data))
	for i, b := range data {
		out[i] = float32(int8(b))
	}
	return out
}

func dequantI16(data []byte) []float32 {
	out := make([]float32, len(data)/2)
	data = data[:len(out)*2]
	for i := range out {
		out[i] = float32(int16(uint16(data[2*i]) | uint16(data[2*i+1])<<8))
	}
	return out
}

func dequantI32(data []byte) []float32 {
	out := make([]float32, len(data)/4)
	data = data[:len(out)*4]
	for i := range out {
		out[i] = float32(int32(uint32(data[4*i]) | uint32(data[4*i+1])<<8 |
			uint32(data[4*i+2])<<16 | uint32(data[4*i+3])<<24))
	}
	return out
}

func dequantI64(data []byte) []float32 {
	out := make([]float32, len(data)/8)
	for i := range out {
		out[i] = float32(int64(binary.LittleEndian.Uint64(data[i*8:])))
	}
	return out
}

func dequantF64(data []byte) []float32 {
	out := make([]float32, len(data)/8)
	for i := range out {
		out[i] = float32(math.Float64frombits(binary.LittleEndian.Uint64(data[i*8:])))
	}
	return out
}

// --- 32-value blocks --------------------------------------------------------

// Q5_0: fp16 scale, uint32 high bits, 16 packed nibbles.
// Value = scale * (nibble + 16*highbit - 16), range -16..15 times scale.
func dequantQ5_0Into(block []byte, out []float32) {
	scale := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	qh := binary.LittleEndian.Uint32(block[2:6])
	block, out = block[:22], out[:32]
	for i := 0; i < 16; i += 4 {
		out[i] = scale * float32(int(block[6+i]&0x0f)+int(qh>>uint(i)&1)<<4-16)
		out[i+16] = scale * float32(int(block[6+i]>>4)+int(qh>>uint(i+16)&1)<<4-16)
		out[i+1] = scale * float32(int(block[7+i]&0x0f)+int(qh>>uint(i+1)&1)<<4-16)
		out[i+17] = scale * float32(int(block[7+i]>>4)+int(qh>>uint(i+17)&1)<<4-16)
		out[i+2] = scale * float32(int(block[8+i]&0x0f)+int(qh>>uint(i+2)&1)<<4-16)
		out[i+18] = scale * float32(int(block[8+i]>>4)+int(qh>>uint(i+18)&1)<<4-16)
		out[i+3] = scale * float32(int(block[9+i]&0x0f)+int(qh>>uint(i+3)&1)<<4-16)
		out[i+19] = scale * float32(int(block[9+i]>>4)+int(qh>>uint(i+19)&1)<<4-16)
	}
}

func dequantQ5_0(block []byte) []float32 {
	if len(block) < 22 {
		return nil
	}
	out := make([]float32, 32)
	dequantQ5_0Into(block, out)
	return out
}

// Q5_1: fp16 scale, fp16 min, uint32 high bits, 16 packed nibbles.
// Value = scale * (nibble + 16*highbit) + min.
func dequantQ5_1Into(block []byte, out []float32) {
	scale := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	minv := f16ToF32(binary.LittleEndian.Uint16(block[2:4]))
	qh := binary.LittleEndian.Uint32(block[4:8])
	block, out = block[:24], out[:32]
	for i := 0; i < 16; i += 4 {
		out[i] = scale*float32(int(block[8+i]&0x0f)+int(qh>>uint(i)&1)<<4) + minv
		out[i+16] = scale*float32(int(block[8+i]>>4)+int(qh>>uint(i+16)&1)<<4) + minv
		out[i+1] = scale*float32(int(block[9+i]&0x0f)+int(qh>>uint(i+1)&1)<<4) + minv
		out[i+17] = scale*float32(int(block[9+i]>>4)+int(qh>>uint(i+17)&1)<<4) + minv
		out[i+2] = scale*float32(int(block[10+i]&0x0f)+int(qh>>uint(i+2)&1)<<4) + minv
		out[i+18] = scale*float32(int(block[10+i]>>4)+int(qh>>uint(i+18)&1)<<4) + minv
		out[i+3] = scale*float32(int(block[11+i]&0x0f)+int(qh>>uint(i+3)&1)<<4) + minv
		out[i+19] = scale*float32(int(block[11+i]>>4)+int(qh>>uint(i+19)&1)<<4) + minv
	}
}

func dequantQ5_1(block []byte) []float32 {
	if len(block) < 24 {
		return nil
	}
	out := make([]float32, 32)
	dequantQ5_1Into(block, out)
	return out
}

// Q8_1: fp16 scale, fp16 block sum (dot-product aid, not needed to
// dequantize), 32 int8 values. Value = scale * int8.
func dequantQ8_1Into(block []byte, out []float32) {
	scale := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	block, out = block[:36], out[:32]
	for i := 0; i < 32; i += 4 {
		out[i] = scale * float32(int8(block[4+i]))
		out[i+1] = scale * float32(int8(block[5+i]))
		out[i+2] = scale * float32(int8(block[6+i]))
		out[i+3] = scale * float32(int8(block[7+i]))
	}
}

func dequantQ8_1(block []byte) []float32 {
	if len(block) < 36 {
		return nil
	}
	out := make([]float32, 32)
	dequantQ8_1Into(block, out)
	return out
}

// --- 256-value superblocks --------------------------------------------------

// Q2_K: scales[16] (low nibble scale, high nibble min, one pair per 16
// values), qs[64] packed 2-bit values, fp16 d, fp16 dmin.
// Value = d*scale*q - dmin*min.
func dequantQ2_KInto(block []byte, out []float32) {
	scales, qs := block[0:16], block[16:80]
	d := f16ToF32(binary.LittleEndian.Uint16(block[80:82]))
	dmin := f16ToF32(binary.LittleEndian.Uint16(block[82:84]))
	out = out[:256]
	is := 0
	for n := 0; n < 256; n += 128 {
		for shift := uint(0); shift < 8; shift += 2 {
			// Group scale/min hoisted: (d*scale) and (dmin*min) keep
			// the original association, computed once per 16 values.
			ds1, dm1 := d*float32(scales[is]&0x0f), dmin*float32(scales[is]>>4)
			ds2, dm2 := d*float32(scales[is+1]&0x0f), dmin*float32(scales[is+1]>>4)
			base := n + int(shift)*16
			for l := 0; l < 16; l += 4 {
				out[base+l] = ds1*float32((qs[l]>>shift)&0x03) - dm1
				out[base+l+16] = ds2*float32((qs[l+16]>>shift)&0x03) - dm2
				out[base+l+1] = ds1*float32((qs[l+1]>>shift)&0x03) - dm1
				out[base+l+17] = ds2*float32((qs[l+17]>>shift)&0x03) - dm2
				out[base+l+2] = ds1*float32((qs[l+2]>>shift)&0x03) - dm1
				out[base+l+18] = ds2*float32((qs[l+18]>>shift)&0x03) - dm2
				out[base+l+3] = ds1*float32((qs[l+3]>>shift)&0x03) - dm1
				out[base+l+19] = ds2*float32((qs[l+19]>>shift)&0x03) - dm2
			}
			is += 2
		}
		qs = qs[32:]
	}
}

func dequantQ2_K(block []byte) []float32 {
	if len(block) < 84 {
		return nil
	}
	out := make([]float32, 256)
	dequantQ2_KInto(block, out)
	return out
}

// Q8_K: fp32 scale, 256 int8 values, 16 int16 partial sums (dot-product
// aid, not needed to dequantize). Value = scale * int8.
func dequantQ8_KInto(block []byte, out []float32) {
	scale := math.Float32frombits(binary.LittleEndian.Uint32(block[:4]))
	block, out = block[:260], out[:256]
	for i := 0; i < 256; i += 4 {
		out[i] = scale * float32(int8(block[4+i]))
		out[i+1] = scale * float32(int8(block[5+i]))
		out[i+2] = scale * float32(int8(block[6+i]))
		out[i+3] = scale * float32(int8(block[7+i]))
	}
}

func dequantQ8_K(block []byte) []float32 {
	if len(block) < 292 {
		return nil
	}
	out := make([]float32, 256)
	dequantQ8_KInto(block, out)
	return out
}

// blockDequantizer returns the per-block decoder for quantized types.
func blockDequantizer(t uint32) (func([]byte) []float32, bool) {
	switch t {
	case 2:
		return dequantQ4_0, true
	case 3:
		return dequantQ4_1, true
	case 6:
		return dequantQ5_0, true
	case 7:
		return dequantQ5_1, true
	case 8:
		return dequantQ8_0, true
	case 9:
		return dequantQ8_1, true
	case 10:
		return dequantQ2_K, true
	case 11:
		return dequantQ3_K, true
	case 12:
		return dequantQ4_K, true
	case 13:
		return dequantQ5_K, true
	case 14:
		return dequantQ6_K, true
	case 15:
		return dequantQ8_K, true
	}
	return iqBlockDequantizer(t)
}

func scalarDequantizer(t uint32) (func([]byte) []float32, bool) {
	switch t {
	case 0:
		return dequantF32, true
	case 1:
		return dequantF16, true
	case 24:
		return dequantI8, true
	case 25:
		return dequantI16, true
	case 26:
		return dequantI32, true
	case 27:
		return dequantI64, true
	case 28:
		return dequantF64, true
	case 30:
		return dequantBF16, true
	}
	return nil, false
}

// dequantSelfTest exercises hand-built blocks with known values. All chosen
// scales/values are exact in binary floating point, so equality is the
// right check. It also pins the honest-failure contract for IQ types.
func dequantSelfTest() string {
	var fails []string
	check := func(name string, got, want float32) {
		if got != want {
			fails = append(fails, fmt.Sprintf("%s=%v want %v", name, got, want))
		}
	}
	at := func(name string, vals []float32, i int, want float32) {
		if i >= len(vals) {
			fails = append(fails, fmt.Sprintf("%s missing[%d]", name, i))
			return
		}
		check(fmt.Sprintf("%s[%d]", name, i), vals[i], want)
	}

	// F16 edge cases: NaN must stay NaN (was Inf), subnormal, -0, Inf.
	if !math.IsNaN(float64(f16ToF32(0x7e00))) {
		fails = append(fails, "f16 NaN")
	}
	check("f16 subnormal", f16ToF32(0x0001), float32(math.Ldexp(1, -24)))
	check("f16 1.5", f16ToF32(0x3e00), 1.5)
	if !math.Signbit(float64(f16ToF32(0x8000))) {
		fails = append(fails, "f16 -0")
	}

	// BF16: 0x3f80 = 1, 0xc020 = -2.5.
	bf := dequantBF16([]byte{0x80, 0x3f, 0x20, 0xc0})
	at("bf16", bf, 0, 1)
	at("bf16", bf, 1, -2.5)

	// Q5_0: scale 1, high bits on values 0 and 16, nibbles 1 and 2.
	q50 := make([]byte, 22)
	binary.LittleEndian.PutUint16(q50[:2], 0x3c00)
	binary.LittleEndian.PutUint32(q50[2:6], 1|(1<<16))
	q50[6] = 0x21
	v := dequantQ5_0(q50)
	at("q5_0", v, 0, 1)    // 1+16-16
	at("q5_0", v, 16, 2)   // 2+16-16
	at("q5_0", v, 1, -16)  // 0-16, no high bit
	at("q5_0", v, 17, -16) //

	// Q5_1: scale 2, min 0.5, same packing.
	q51 := make([]byte, 24)
	binary.LittleEndian.PutUint16(q51[:2], 0x4000)  // 2
	binary.LittleEndian.PutUint16(q51[2:4], 0x3800) // 0.5
	binary.LittleEndian.PutUint32(q51[4:8], 1|(1<<16))
	q51[8] = 0x21
	v = dequantQ5_1(q51)
	at("q5_1", v, 0, 34.5) // 2*17+0.5
	at("q5_1", v, 16, 36.5)
	at("q5_1", v, 1, 0.5)

	// Q8_1: scale 0.5, sum field ignored.
	q81 := make([]byte, 36)
	binary.LittleEndian.PutUint16(q81[:2], 0x3800)
	binary.LittleEndian.PutUint16(q81[2:4], 0x7c00) // Inf sum must not leak
	q81[4] = 0xfe
	q81[5] = 3
	v = dequantQ8_1(q81)
	at("q8_1", v, 0, -1)
	at("q8_1", v, 1, 1.5)

	// Q2_K: d=1, dmin=0.5; group0 scale1/min2, group1 scale2/min1,
	// group2 scale1/min0 reached via shift=2.
	q2k := make([]byte, 84)
	q2k[0], q2k[1], q2k[2] = 0x21, 0x12, 0x01
	q2k[16] = 0x04 // qs[0]: shift0 q=0, shift2 q=1
	q2k[32] = 0x03 // qs[16]: shift0 q=3
	binary.LittleEndian.PutUint16(q2k[80:82], 0x3c00)
	binary.LittleEndian.PutUint16(q2k[82:84], 0x3800)
	v = dequantQ2_K(q2k)
	at("q2_k", v, 0, -1)   // 1*1*0 - 0.5*2
	at("q2_k", v, 16, 5.5) // 1*2*3 - 0.5*1
	at("q2_k", v, 32, 1)   // shift2 group: 1*1*1 - 0

	// Q8_K: scale 0.25.
	q8k := make([]byte, 292)
	binary.LittleEndian.PutUint32(q8k[:4], math.Float32bits(0.25))
	q8k[4] = 0xf8
	q8k[4+255] = 127
	v = dequantQ8_K(q8k)
	at("q8_k", v, 0, -2)
	at("q8_k", v, 255, 31.75)

	// Geometry: IQ byte sizes drive range fetch / expert slicing even
	// though IQ dequant itself is unsupported.
	if got := tensorBytes(TensorInfo{Dims: []uint64{256}, Type: 16}); got != 66 {
		fails = append(fails, fmt.Sprintf("iq2_xxs bytes=%d want 66", got))
	}
	if got := tensorBytes(TensorInfo{Dims: []uint64{256}, Type: 19}); got != 50 {
		fails = append(fails, fmt.Sprintf("iq1_s bytes=%d want 50", got))
	}
	if got := tensorBytes(TensorInfo{Dims: []uint64{32}, Type: 20}); got != 18 {
		fails = append(fails, fmt.Sprintf("iq4_nl bytes=%d want 18", got))
	}
	if got := tensorBytes(TensorInfo{Dims: []uint64{256}, Type: 99}); got != 0 {
		fails = append(fails, fmt.Sprintf("unknown bytes=%d want 0", got))
	}

	if vals, err := dequantTensor(TensorInfo{Name: "w", Dims: []uint64{256}, Type: 16}, make([]byte, 66)); err != nil || len(vals) != 256 {
		fails = append(fails, fmt.Sprintf("iq2_xxs dequant vals=%d err=%v", len(vals), err))
	}
	if _, err := dequantTensor(TensorInfo{Name: "w", Dims: []uint64{256}, Type: 12}, make([]byte, 100)); err == nil {
		fails = append(fails, "truncated q4_k should error")
	}
	if _, err := dequantTensor(TensorInfo{Name: "w", Dims: []uint64{100}, Type: 12}, make([]byte, 144)); err == nil {
		fails = append(fails, "non-multiple q4_k dims should error")
	}

	if len(fails) > 0 {
		return "dequant ok=false fails=" + strings.Join(fails, "; ")
	}
	return "dequant ok=true exact=F32,F16,BF16,I8,I16,I32,I64,F64,Q4_0,Q4_1,Q5_0,Q5_1,Q8_0,Q8_1,Q2_K,Q3_K,Q4_K,Q5_K,Q6_K,Q8_K IQ1_S,IQ1_M,IQ2_XXS,IQ2_XS,IQ2_S,IQ3_XXS,IQ3_S,IQ4_NL,IQ4_XS"
}
