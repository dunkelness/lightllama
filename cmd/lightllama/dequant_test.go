package main

import (
	"encoding/binary"
	"math"
	"strings"
	"testing"
)

func eq(t *testing.T, name string, vals []float32, i int, want float32) {
	t.Helper()
	if i >= len(vals) {
		t.Fatalf("%s: len %d, no index %d", name, len(vals), i)
	}
	if vals[i] != want {
		t.Errorf("%s[%d] = %v, want %v", name, i, vals[i], want)
	}
}

func TestF16Edges(t *testing.T) {
	if !math.IsNaN(float64(f16ToF32(0x7e00))) {
		t.Error("f16 NaN payload must stay NaN, not Inf")
	}
	if !math.IsInf(float64(f16ToF32(0x7c00)), 1) || !math.IsInf(float64(f16ToF32(0xfc00)), -1) {
		t.Error("f16 Inf")
	}
	if got := f16ToF32(0x0001); got != float32(math.Ldexp(1, -24)) {
		t.Errorf("f16 min subnormal = %v", got)
	}
	if got := f16ToF32(0x3e00); got != 1.5 {
		t.Errorf("f16 1.5 = %v", got)
	}
	if !math.Signbit(float64(f16ToF32(0x8000))) {
		t.Error("f16 -0 sign lost")
	}
}

// Regression vectors for the pre-existing dequantizers, with non-trivial
// scales/mins/packing so a layout slip cannot hide behind scale=1.
func TestExistingBlockDequant(t *testing.T) {
	q40 := make([]byte, 18)
	binary.LittleEndian.PutUint16(q40[:2], 0x4000) // scale 2
	q40[2] = 0xf0
	v := dequantQ4_0(q40)
	eq(t, "q4_0", v, 0, -16) // 2*(0-8)
	eq(t, "q4_0", v, 16, 14) // 2*(15-8)

	q41 := make([]byte, 20)
	binary.LittleEndian.PutUint16(q41[:2], 0x4000)  // scale 2
	binary.LittleEndian.PutUint16(q41[2:4], 0xbc00) // min -1
	q41[4] = 0xf0
	v = dequantQ4_1(q41)
	eq(t, "q4_1", v, 0, -1)
	eq(t, "q4_1", v, 16, 29)

	q80 := make([]byte, 34)
	binary.LittleEndian.PutUint16(q80[:2], 0x3800) // scale 0.5
	q80[2] = 0x80
	q80[3] = 127
	v = dequantQ8_0(q80)
	eq(t, "q8_0", v, 0, -64)
	eq(t, "q8_0", v, 1, 63.5)

	// Q4_K sub-block 4 (values 128..159): scale 40, min 17, packed as
	// low nibbles in scales[8], high 2 bits in scales[0]/scales[4] tops.
	q4k := make([]byte, 144)
	binary.LittleEndian.PutUint16(q4k[0:2], 0x3800) // d 0.5
	binary.LittleEndian.PutUint16(q4k[2:4], 0x3400) // dmin 0.25
	q4k[4+0] = 0x80                                 // scale4 high bits = 2, scale0 = 0
	q4k[4+4] = 0x40                                 // min4 high bits = 1, min0 = 0
	q4k[4+8] = 0x18                                 // scale4 low = 8, min4 low = 1
	q4k[16+64] = 0x03                               // q=3 for value 128
	v = dequantQ4_K(q4k)
	eq(t, "q4_k", v, 0, 0)
	eq(t, "q4_k", v, 128, 55.75) // 0.5*40*3 - 0.25*17

	// Q5_K high-bit planes: u1/u2 rotate per 64-value group.
	q5k := make([]byte, 176)
	binary.LittleEndian.PutUint16(q5k[0:2], 0x3c00) // d 1, dmin 0
	q5k[4+0], q5k[4+1], q5k[4+2] = 1, 1, 1          // scales 0,1,2 = 1
	q5k[16+0] = 0x07                                // qh[0]: bits 0,1,2 set
	q5k[48+0] = 0x21                                // qs[0]
	v = dequantQ5_K(q5k)
	eq(t, "q5_k", v, 0, 17)  // 1 + 16
	eq(t, "q5_k", v, 32, 18) // 2 + 16
	eq(t, "q5_k", v, 64, 16) // 0 + 16 (third plane)

	// Q6_K: signed scales, 2-bit high fields in qh.
	q6k := make([]byte, 210)
	binary.LittleEndian.PutUint16(q6k[208:210], 0x3800) // d 0.5
	q6k[192+0] = 0xfe
	q6k[192+2] = 3
	q6k[192+4] = 1
	q6k[192+6] = 0xff
	q6k[0] = 0x21  // ql[0]: low 1, high 2
	q6k[32] = 0x30 // ql[32]: low 0, high 3
	q6k[128] = 0xe4
	v = dequantQ6_K(q6k)
	eq(t, "q6_k", v, 0, 31)    // 0.5 * -2 * (1-32)
	eq(t, "q6_k", v, 32, -24)  // 0.5 * 3 * (16-32)
	eq(t, "q6_k", v, 64, 1)    // 0.5 * 1 * (2+32-32)
	eq(t, "q6_k", v, 96, -9.5) // 0.5 * -1 * (3+48-32)
}

func TestNewBlockDequant(t *testing.T) {
	q50 := make([]byte, 22)
	binary.LittleEndian.PutUint16(q50[:2], 0x3c00)
	binary.LittleEndian.PutUint32(q50[2:6], 1|(1<<16))
	q50[6] = 0x21
	v := dequantQ5_0(q50)
	eq(t, "q5_0", v, 0, 1)
	eq(t, "q5_0", v, 16, 2)
	eq(t, "q5_0", v, 1, -16)

	q51 := make([]byte, 24)
	binary.LittleEndian.PutUint16(q51[:2], 0x4000)
	binary.LittleEndian.PutUint16(q51[2:4], 0x3800)
	binary.LittleEndian.PutUint32(q51[4:8], 1|(1<<16))
	q51[8] = 0x21
	v = dequantQ5_1(q51)
	eq(t, "q5_1", v, 0, 34.5)
	eq(t, "q5_1", v, 16, 36.5)
	eq(t, "q5_1", v, 1, 0.5)

	q81 := make([]byte, 36)
	binary.LittleEndian.PutUint16(q81[:2], 0x3800)
	q81[4] = 0xfe
	q81[5] = 3
	v = dequantQ8_1(q81)
	eq(t, "q8_1", v, 0, -1)
	eq(t, "q8_1", v, 1, 1.5)

	q2k := make([]byte, 84)
	q2k[0], q2k[1], q2k[2] = 0x21, 0x12, 0x01
	q2k[16] = 0x04
	q2k[32] = 0x03
	binary.LittleEndian.PutUint16(q2k[80:82], 0x3c00)
	binary.LittleEndian.PutUint16(q2k[82:84], 0x3800)
	v = dequantQ2_K(q2k)
	eq(t, "q2_k", v, 0, -1)
	eq(t, "q2_k", v, 16, 5.5)
	eq(t, "q2_k", v, 32, 1)
	if len(v) != 256 {
		t.Errorf("q2_k len %d", len(v))
	}

	q8k := make([]byte, 292)
	binary.LittleEndian.PutUint32(q8k[:4], math.Float32bits(0.25))
	q8k[4] = 0xf8
	q8k[4+255] = 127
	v = dequantQ8_K(q8k)
	eq(t, "q8_k", v, 0, -2)
	eq(t, "q8_k", v, 255, 31.75)
}

func TestScalarDequant(t *testing.T) {
	eq(t, "bf16", dequantBF16([]byte{0x80, 0x3f, 0x20, 0xc0}), 1, -2.5)
	eq(t, "i8", dequantI8([]byte{0xfb}), 0, -5)
	buf := make([]byte, 8)
	binary.LittleEndian.PutUint32(buf, 0xfffffffb)
	eq(t, "i32", dequantI32(buf), 0, -5)
	binary.LittleEndian.PutUint64(buf, uint64(int64(1)<<40))
	eq(t, "i64", dequantI64(buf), 0, float32(int64(1)<<40))
	binary.LittleEndian.PutUint64(buf, math.Float64bits(1.5))
	eq(t, "f64", dequantF64(buf), 0, 1.5)
}

// Block geometry for every known type: this is what sizes CDN range
// fetches and expert slices, including for IQ tensors.
func TestTensorBytesGeometry(t *testing.T) {
	want := map[uint32][2]uint64{ // type -> {elements, bytes}
		0: {1, 4}, 1: {1, 2}, 2: {32, 18}, 3: {32, 20}, 6: {32, 22},
		7: {32, 24}, 8: {32, 34}, 9: {32, 36}, 10: {256, 84},
		11: {256, 110}, 12: {256, 144}, 13: {256, 176}, 14: {256, 210},
		15: {256, 292}, 16: {256, 66}, 17: {256, 74}, 18: {256, 98},
		19: {256, 50}, 20: {32, 18}, 21: {256, 110}, 22: {256, 82},
		23: {256, 136}, 24: {1, 1}, 25: {1, 2}, 26: {1, 4}, 27: {1, 8},
		28: {1, 8}, 29: {256, 56}, 30: {1, 2},
	}
	for typ, eb := range want {
		got := tensorBytes(TensorInfo{Dims: []uint64{eb[0] * 3}, Type: typ})
		if got != eb[1]*3 {
			t.Errorf("type %d (%s): bytes=%d want %d", typ, ggmlTypeName(typ), got, eb[1]*3)
		}
	}
	if got := tensorBytes(TensorInfo{Dims: []uint64{256}, Type: 99}); got != 0 {
		t.Errorf("unknown type bytes=%d want 0", got)
	}
}

func TestDequantTensorDispatch(t *testing.T) {
	for typ, info := range ggmlTypes {
		tn := TensorInfo{Name: "w", Dims: []uint64{uint64(info.blockElems)}, Type: typ}
		vals, err := dequantTensor(tn, make([]byte, info.blockBytes))
		if info.exact {
			if err != nil {
				t.Errorf("%s: unexpected error %v", info.name, err)
			} else if len(vals) != info.blockElems {
				t.Errorf("%s: %d values, want %d", info.name, len(vals), info.blockElems)
			}
		} else {
			// IQ*/Q3_K: explicit error naming the type, never an
			// approximate byte reinterpretation.
			if err == nil || !strings.Contains(err.Error(), info.name) {
				t.Errorf("%s: want explicit unsupported error, got vals=%v err=%v", info.name, vals, err)
			}
		}
	}
	if _, err := dequantTensor(TensorInfo{Name: "w", Dims: []uint64{256}, Type: 12}, make([]byte, 100)); err == nil {
		t.Error("truncated Q4_K must error, not drop the tail")
	}
	if _, err := dequantTensor(TensorInfo{Name: "w", Dims: []uint64{100}, Type: 12}, make([]byte, 144)); err == nil {
		t.Error("non-block-multiple dims must error")
	}
	if _, err := dequantTensor(TensorInfo{Name: "w", Dims: []uint64{4}, Type: 99}, make([]byte, 16)); err == nil {
		t.Error("unknown type must error")
	}
	// Extra trailing bytes are ignored, output length follows the dims.
	vals, err := dequantTensor(TensorInfo{Name: "w", Dims: []uint64{32}, Type: 8}, make([]byte, 40))
	if err != nil || len(vals) != 32 {
		t.Errorf("q8_0 with padding: len=%d err=%v", len(vals), err)
	}
}

func TestDequantSelfTest(t *testing.T) {
	if s := dequantSelfTest(); !strings.Contains(s, "ok=true") {
		t.Error(s)
	}
}
