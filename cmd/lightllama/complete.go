package main

// Completion layer: Q5_K/Q6_K dequant, architecture tensor mapping,
// native-run and doctor checks for independent operation.

import (
	"encoding/binary"
	"fmt"
	"os"
	"os/exec"
	"strings"
)

func dequantQ5_KInto(block []byte, out []float32) {
	// GGML Q5_K: 256 values, 176 bytes: d,dmin,scales[12],qh[32],qs[128].
	d := f16ToF32(binary.LittleEndian.Uint16(block[0:2]))
	dmin := f16ToF32(binary.LittleEndian.Uint16(block[2:4]))
	out = out[:256]
	scales, qh, qs := block[4:16], block[16:48], block[48:176]
	is, shift := 0, uint(0)
	for j := 0; j < 256; j += 64 {
		sc, mn := getScaleMinK4(is, scales)
		d1, m1 := d*float32(sc), dmin*float32(mn)
		sc, mn = getScaleMinK4(is+1, scales)
		d2, m2 := d*float32(sc), dmin*float32(mn)
		for l := 0; l < 32; l++ {
			hi := int(qh[l]>>shift&1) << 4
			out[j+l] = d1*float32(int(qs[l]&0x0f)+hi) - m1
		}
		for l := 0; l < 32; l++ {
			hi := int(qh[l]>>(shift+1)&1) << 4
			out[j+32+l] = d2*float32(int(qs[l]>>4)+hi) - m2
		}
		qs = qs[32:]
		is += 2
		shift += 2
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
	out = out[:256]
	for n := 0; n < 256; n += 128 {
		// (d*scale) precomputed per group: same association as
		// d*float32(scale)*float32(q), one multiply fewer per value.
		var ds [8]float32
		for k := range ds {
			ds[k] = d * float32(int8(scales[k]))
		}
		for l := 0; l < 32; l++ {
			is := l / 16
			q1 := int8((ql[l]&0x0f)|((qh[l]&0x03)<<4)) - 32
			q2 := int8((ql[l+32]&0x0f)|(((qh[l]>>2)&0x03)<<4)) - 32
			q3 := int8((ql[l]>>4)|(((qh[l]>>4)&0x03)<<4)) - 32
			q4 := int8((ql[l+32]>>4)|(((qh[l]>>6)&0x03)<<4)) - 32
			out[n+l] = ds[is] * float32(q1)
			out[n+l+32] = ds[is+2] * float32(q2)
			out[n+l+64] = ds[is+4] * float32(q3)
			out[n+l+96] = ds[is+6] * float32(q4)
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
	hw := hardware()
	exe, _ := os.Executable()
	pathOK := "unknown"
	if p, err := exec.LookPath("lightllama"); err == nil {
		pathOK = p
	}
	llama := "not found (downloaded only if fallback is used)"
	if p, err := exec.LookPath("llama-cli"); err == nil {
		llama = p
	}
	return fmt.Sprintf("LightLlama doctor\nversion=%s\nos=%s arch=%s cpus=%d ram_bytes=%d disk_free_bytes=%d\nexecutable=%s\npath_lightllama=%s\nhome=%s\ngpu=%s\nmemory_records=%d\ncache=%s cache_budget_gb=%.0f\nllama_cli=%s\nfallback_budget=%s (LIGHTLLAMA_FALLBACK_MAX_GB)\nnative=dense+MoE GGUF, CDN/SSD experts, RAM context/KV\nbackend=native first; llama.cpp fallback any GGUF within budget; clear error otherwise, never fake text\nnext: lightllama search qwen3 | lightllama analyze qwen4:35b-a3b | lightllama run qwen2.5:0.5b\n", buildVersion(), hw.OS, hw.Arch, hw.CPUs, hw.RAMBytes, hw.DiskFree, exe, pathOK, hw.Home, gpuInfo(), len(loadMemory()), hw.Cache, hw.CacheGB, llama, fallbackBudgetLabel())
}
