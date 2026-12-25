package main

// Completion layer: Q5_K/Q6_K dequant, architecture tensor mapping,
// native-run and doctor checks for independent operation.

import (
	"encoding/binary"
	"fmt"
	"strings"
)

func dequantQ5_KInto(block []byte, out []float32) {
	// GGML Q5_K: 256 values, 176 bytes: d,dmin,scales[12],qh[32],qs[128].
	d := f16ToF32(binary.LittleEndian.Uint16(block[0:2]))
	dmin := f16ToF32(binary.LittleEndian.Uint16(block[2:4]))
	scales, qh, qs := block[4:16], block[16:48], block[48:176]
	is, u1, u2 := 0, 1, 2
	for j := 0; j < 256; j += 64 {
		sc, mn := getScaleMinK4(is, scales)
		d1, m1 := d*float32(sc), dmin*float32(mn)
		sc, mn = getScaleMinK4(is+1, scales)
		d2, m2 := d*float32(sc), dmin*float32(mn)
		for l := 0; l < 32; l++ {
			hi := 0
			if qh[l]&byte(u1) != 0 {
				hi = 16
			}
			out[j+l] = d1*float32(int(qs[l]&0x0f)+hi) - m1
		}
		for l := 0; l < 32; l++ {
			hi := 0
			if qh[l]&byte(u2) != 0 {
				hi = 16
			}
			out[j+32+l] = d2*float32(int(qs[l]>>4)+hi) - m2
		}
		qs = qs[32:]
		is += 2
		u1 <<= 2
		u2 <<= 2
	}
}

func dequantQ5_K(block []byte) []float32 {
	if len(block) < 176 {
		return nil
	}
	out := make([]float32, 256)
	dequantQ5_KInto(block, out)
	return out
}

func dequantQ6_KInto(block []byte, out []float32) {
	// GGML Q6_K: 256 values, 210 bytes: ql[128], qh[64], scales[16], d f16.
	ql, qh, scales := block[0:128], block[128:192], block[192:208]
	d := f16ToF32(binary.LittleEndian.Uint16(block[208:210]))
	for n := 0; n < 256; n += 128 {
		for l := 0; l < 32; l++ {
			is := l / 16
			q1 := int8((ql[l]&0x0f)|((qh[l]&0x03)<<4)) - 32
			q2 := int8((ql[l+32]&0x0f)|(((qh[l]>>2)&0x03)<<4)) - 32
			q3 := int8((ql[l]>>4)|(((qh[l]>>4)&0x03)<<4)) - 32
			q4 := int8((ql[l+32]>>4)|(((qh[l]>>6)&0x03)<<4)) - 32
			out[n+l] = d * float32(int8(scales[is])) * float32(q1)
			out[n+l+32] = d * float32(int8(scales[is+2])) * float32(q2)
			out[n+l+64] = d * float32(int8(scales[is+4])) * float32(q3)
			out[n+l+96] = d * float32(int8(scales[is+6])) * float32(q4)
		}
		ql = ql[64:]
		qh = qh[32:]
		scales = scales[8:]
	}
}

func dequantQ6_K(block []byte) []float32 {
	if len(block) < 210 {
		return nil
	}
	out := make([]float32, 256)
	dequantQ6_KInto(block, out)
	return out
}

func architectureMap(info *GGUFInfo) map[string]int {
	counts := map[string]int{}
	for _, t := range info.Tensors {
		switch {
		case strings.Contains(t.Name, "token_embd"):
			counts["embedding"]++
		case strings.Contains(t.Name, "attn_q"):
			counts["attention_q"]++
		case strings.Contains(t.Name, "attn_k"):
			counts["attention_k"]++
		case strings.Contains(t.Name, "attn_v"):
			counts["attention_v"]++
		case strings.Contains(t.Name, "attn_output"):
			counts["attention_out"]++
		case strings.Contains(t.Name, "ffn_gate"):
			counts["ffn_gate"]++
		case strings.Contains(t.Name, "ffn_up"):
			counts["ffn_up"]++
		case strings.Contains(t.Name, "ffn_down"):
			counts["ffn_down"]++
		case strings.Contains(t.Name, "norm"):
			counts["norm"]++
		case strings.Contains(t.Name, "output"):
			counts["output"]++
		default:
			counts["other"]++
		}
	}
	return counts
}

func doctor() string {
	return fmt.Sprintf("LightLlama doctor\nversion=%s\ngpu=%s\nmemory_records=%d\ncache=%s\nnative=GGUF parser, loader, CDN/SSD fetch, dequant exact F32/F16/BF16/I8/I16/I32/I64/F64/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1/Q2_K/Q4_K/Q5_K/Q6_K/Q8_K,Q3_K,IQ1_S,IQ1_M,IQ2_XXS,IQ2_XS,IQ2_S,IQ3_XXS,IQ3_S,IQ4_NL,IQ4_XS, kernels, forward, sampler, RAG, project index, agent\nbackend=llama.cpp optional for runnable generation, Colibri optional for huge MoE\n", version, gpuInfo(), len(loadMemory()), cacheStats())
}
