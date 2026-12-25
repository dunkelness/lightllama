package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"testing"
)

// Golden vectors: deterministic patterned blocks (byte i = i*37+11,
// block scale d = 2.0) decoded with an independent implementation of
// the GGML reference arithmetic. Every output is an exact binary
// fraction at this scale, so sums are compared exactly, in float64.

type iqGoldenCase struct {
	name  string
	typ   uint32
	fn    func([]byte) []float32
	block string // hex
	sum   float64
	sumSq float64
	at    map[int]float32
}

var iqGoldenCases = []iqGoldenCase{
	{"IQ1_S", 19, dequantIQ1_S, "0040557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20", 40.0, 52464.0, map[int]float32{0: -5.25, 1: 0.75, 7: 0.75, 8: -5.25, 31: 6.75, 32: 3.25, 63: -22.75, 64: -1.25, 127: -3.75, 128: -15.75, 200: -2.75, 255: -8.75}},
	{"IQ1_M", 29, dequantIQ1_M, "0b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb00450a8f04d94e", 82.0, 42895.0, map[int]float32{0: -1.75, 1: 12.25, 7: -1.75, 8: -15.75, 31: -3.75, 32: -12.25, 63: -1.75, 64: -24.75, 127: -24.75, 128: 3.75, 200: 0.75, 255: -3.75}},
	{"IQ2_XXS", 16, dequantIQ2_XXS, "0040557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b70", 1527.5, 3082256.75, map[int]float32{0: -118.25, 1: 118.25, 7: 22.0, 8: -22.0, 31: 68.75, 32: -106.25, 63: -182.75, 64: -42.0, 127: 54.0, 128: -193.75, 200: -18.0, 255: -161.25}},
	{"IQ2_XS", 17, dequantIQ2_XS, "0040557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398", 2981.0, 3290647.25, map[int]float32{0: -22.0, 1: 68.75, 7: -22.0, 8: 22.0, 31: -38.0, 32: -42.0, 63: -46.0, 64: -62.0, 127: -2.0, 128: -38.0, 200: 14.0, 255: -38.0}},
	{"IQ2_S", 22, dequantIQ2_S, "0040557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0", -1601.25, 2712984.1875, map[int]float32{0: -290.25, 1: 168.75, 7: -54.0, 8: 290.25, 31: 143.75, 32: -10.0, 63: -181.25, 64: -30.0, 127: 10.0, 128: -18.75, 200: 143.75, 255: 156.25}},
	{"IQ3_XXS", 18, dequantIQ3_XXS, "0040557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10", -1368.0, 14817882.0, map[int]float32{0: -26.0, 1: 18.0, 7: -10.0, 8: -10.0, 31: -6.0, 32: -114.0, 63: -190.0, 64: -10.0, 127: -550.0, 128: -110.0, 200: 90.0, 255: -30.0}},
	{"IQ3_S", 21, dequantIQ3_S, "0040557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7cc", 2912.0, 21584864.0, map[int]float32{0: -162.0, 1: 486.0, 7: -162.0, 8: 270.0, 31: 378.0, 32: -66.0, 63: -198.0, 64: -70.0, 127: -170.0, 128: -210.0, 200: 550.0, 255: 450.0}},
	{"IQ4_NL", 20, dequantIQ4_NL, "0040557a9fc4e90e33587da2c7ec11365b80", -514.0, 537172.0, map[int]float32{0: -70.0, 1: 50.0, 7: 2.0, 8: 138.0, 31: 2.0}},
	{"IQ4_XS", 23, dequantIQ4_XS, "0040557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698e", -22010.0, 971965428.0, map[int]float32{0: 130.0, 1: -2.0, 7: 44.0, 8: -76.0, 31: 70.0, 32: 910.0, 63: -350.0, 64: 1560.0, 127: 392.0, 128: -1170.0, 200: 2280.0, 255: -32.0}},
}

func TestIQGolden(t *testing.T) {
	for _, c := range iqGoldenCases {
		block, err := hex.DecodeString(c.block)
		if err != nil {
			t.Fatalf("%s: bad hex: %v", c.name, err)
		}
		vals := c.fn(block)
		want := 256
		if c.name == "IQ4_NL" {
			want = 32
		}
		if len(vals) != want {
			t.Fatalf("%s: %d values, want %d", c.name, len(vals), want)
		}
		var sum, sumSq float64
		for _, v := range vals {
			sum += float64(v)
			sumSq += float64(v) * float64(v)
		}
		if sum != c.sum || sumSq != c.sumSq {
			t.Errorf("%s: sum=%v sumSq=%v, want %v/%v",
				c.name, sum, sumSq, c.sum, c.sumSq)
		}
		for i, want := range c.at {
			if vals[i] != want {
				t.Errorf("%s[%d] = %v, want %v", c.name, i, vals[i], want)
			}
		}
		// Truncated blocks must return nil, never a partial tail.
		if got := c.fn(block[:len(block)-1]); got != nil {
			t.Errorf("%s: truncated block gave %d values", c.name, len(got))
		}
		// Dispatch helper must agree with the direct function.
		fn, ok := iqBlockDequantizer(c.typ)
		if !ok {
			t.Errorf("%s: iqBlockDequantizer(%d) not found", c.name, c.typ)
		} else if got := fn(block); len(got) != want || got[0] != vals[0] {
			t.Errorf("%s: dispatch mismatch", c.name)
		}
	}
	if _, ok := iqBlockDequantizer(12); ok {
		t.Error("Q4_K must not dispatch through the IQ helper")
	}
}

// Hand-checkable lanes: codebook endpoints, delta sign, signed scales.
func TestIQHandVectors(t *testing.T) {
	// IQ4_NL, d=1: nibble 7 -> -10 (low plane), nibble 8 -> 1 (high).
	b := make([]byte, 18)
	binary.LittleEndian.PutUint16(b[:2], 0x3c00)
	b[2] = 0x87
	v := dequantIQ4_NL(b)
	if v[0] != -10 || v[16] != 1 {
		t.Errorf("iq4_nl: %v %v, want -10/1", v[0], v[16])
	}

	// IQ4_XS, d=1: group 0 scale (15 | 2<<4) - 32 = 15, group 1
	// scale 0 - 32 = -32. Same nibbles as above in both groups.
	x := make([]byte, 136)
	binary.LittleEndian.PutUint16(x[:2], 0x3c00)
	binary.LittleEndian.PutUint16(x[2:4], 2) // scalesH group 0 = 2
	x[4] = 0x0f                              // scalesL: group 0 = 15, group 1 = 0
	x[8] = 0x87
	x[8+16] = 0x87
	v = dequantIQ4_XS(x)
	if v[0] != -150 || v[16] != 15 || v[32] != 320 || v[48] != -32 {
		t.Errorf("iq4_xs: %v %v %v %v, want -150/15/320/-32",
			v[0], v[16], v[32], v[48])
	}

	// IQ1_S, d=1, all indices 0: grid row 0 is eight -1 values.
	// Group scale 1, delta +0.125 -> -0.875; delta sign bit -> -1.125.
	s := make([]byte, 50)
	binary.LittleEndian.PutUint16(s[:2], 0x3c00)
	v = dequantIQ1_S(s)
	if v[0] != -0.875 || v[255] != -0.875 {
		t.Errorf("iq1_s delta+: %v %v, want -0.875", v[0], v[255])
	}
	binary.LittleEndian.PutUint16(s[34:36], 0x8000)
	v = dequantIQ1_S(s)
	if v[0] != -1.125 || v[32] != -0.875 {
		t.Errorf("iq1_s delta-: %v %v, want -1.125/-0.875", v[0], v[32])
	}

	// IQ1_M: scale words assemble d=1 (0x3c00) from their top
	// nibbles; local scales 0 -> factor 1, delta +0.125 -> -0.875.
	m := make([]byte, 56)
	for k := 0; k < 4; k++ {
		binary.LittleEndian.PutUint16(m[48+2*k:],
			uint16((0x3c00>>(4*uint(k)))&0x0f)<<12)
	}
	v = dequantIQ1_M(m)
	if v[0] != -0.875 || v[255] != -0.875 {
		t.Errorf("iq1_m: %v %v, want -0.875", v[0], v[255])
	}
}

// The codebooks are GGML's verbatim; pin their little-endian SHA-256
// so any edit to iq_grids.go is a deliberate, visible change.
func TestIQGridHashes(t *testing.T) {
	hash64 := func(grid []uint64) string {
		h := sha256.New()
		var buf [8]byte
		for _, v := range grid {
			binary.LittleEndian.PutUint64(buf[:], v)
			h.Write(buf[:])
		}
		return hex.EncodeToString(h.Sum(nil))
	}
	hash32 := func(grid []uint32) string {
		h := sha256.New()
		var buf [4]byte
		for _, v := range grid {
			binary.LittleEndian.PutUint32(buf[:], v)
			h.Write(buf[:])
		}
		return hex.EncodeToString(h.Sum(nil))
	}
	for name, gotWant := range map[string][2]string{
		"iq2xxs_grid": {hash64(iq2xxsGrid[:]), "05826b5d3e472a3a78f196be62ac78acf81df0f909626e12ab9fa2a5d490dd54"},
		"iq2xs_grid":  {hash64(iq2xsGrid[:]), "06e47aaca60b4dc1d9b5a3f34540437058a6b142b4d7a59d5ded769b4d1bf1de"},
		"iq2s_grid":   {hash64(iq2sGrid[:]), "e1aa1473412b0552c2174c30ef22ab4073f6a181b85a17056e8249bd2932fd88"},
		"iq1s_grid":   {hash64(iq1sGrid[:]), "07540ffc1aeaf6ad4d97e96b0fcc765aae39671d4ae4a27bbd0e796fde167c6a"},
		"iq3xxs_grid": {hash32(iq3xxsGrid[:]), "46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d"},
		"iq3s_grid":   {hash32(iq3sGrid[:]), "bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f"},
	} {
		if gotWant[0] != gotWant[1] {
			t.Errorf("%s hash %s, want %s", name, gotWant[0], gotWant[1])
		}
	}
	if len(ksignsIQ2XS) != 128 || ksignsIQ2XS[1] != 129 ||
		ksignsIQ2XS[127] != 255 {
		t.Error("ksignsIQ2XS endpoints wrong")
	}
	if kvaluesIQ4NL[0] != -127 || kvaluesIQ4NL[15] != 113 {
		t.Error("kvaluesIQ4NL endpoints wrong")
	}
}
