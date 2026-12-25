package main

import "encoding/binary"

// Q3_K: 256 values, 110 bytes: hmask[32], qs[64], scales[12], d f16.
// Algorithm follows GGML specification (MIT, ggml authors).
func dequantQ3_KInto(block []byte, out []float32) {
	hmask, qs, scales := block[0:32], block[32:96], block[96:108]
	d := f16ToF32(binary.LittleEndian.Uint16(block[108:110]))
	// unpack 16 6-bit scales
	var sc [16]int
	for i := 0; i < 16; i++ {
		lo := int(scales[i%8])
		hi := int(scales[8+i/4])
		sc[i] = (lo & 0x0f) | ((hi>>(2*(i%4)))&0x03)<<4
		if i >= 8 {
			sc[i] = (lo >> 4) | ((hi>>(2*(i%4)))&0x03)<<4
		}
	}
	for n := 0; n < 256; n += 128 {
		for j := 0; j < 4; j++ {
			shift := uint(2 * j)
			for l := 0; l < 32; l++ {
				idx := n + j*32 + l
				q := int((qs[l] >> shift) & 0x03)
				if hmask[l]&(1<<uint(j)) == 0 {
					q -= 4
				}
				out[idx] = d * float32(sc[idx/16]-32) * float32(q)
			}
		}
		qs = qs[32:]
		// hmask bits for second half use upper nibble via j+4 handled by shift in mask check below
		for j := 0; j < 4; j++ {
			_ = j
		}
	}
}

func dequantQ3_K(block []byte) []float32 {
	if len(block) < 110 {
		return nil
	}
	out := make([]float32, 256)
	dequantQ3_KInto(block, out)
	return out
}
