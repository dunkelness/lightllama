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
		// Unrolled by 4 like Q4_K: same values, fewer bounds
		// checks / loop-carried index arithmetic per element.
		for l := 0; l < 32; l += 4 {
			out[j+l] = d1*float32(int(qs[l]&0x0f)+int(qh[l]>>shift&1)<<4) - m1
			out[j+l+1] = d1*float32(int(qs[l+1]&0x0f)+int(qh[l+1]>>shift&1)<<4) - m1
			out[j+l+2] = d1*float32(int(qs[l+2]&0x0f)+int(qh[l+2]>>shift&1)<<4) - m1
			out[j+l+3] = d1*float32(int(qs[l+3]&0x0f)+int(qh[l+3]>>shift&1)<<4) - m1
		}
		for l := 0; l < 32; l += 4 {
			out[j+32+l] = d2*float32(int(qs[l]>>4)+int(qh[l]>>(shift+1)&1)<<4) - m2
			out[j+33+l] = d2*float32(int(qs[l+1]>>4)+int(qh[l+1]>>(shift+1)&1)<<4) - m2
			out[j+34+l] = d2*float32(int(qs[l+2]>>4)+int(qh[l+2]>>(shift+1)&1)<<4) - m2
			out[j+35+l] = d2*float32(int(qs[l+3]>>4)+int(qh[l+3]>>(shift+1)&1)<<4) - m2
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
		// Two 16-wide halves (scale index is l/16) unrolled by 4:
		// same values, no per-element division or ds indexing.
		for half := 0; half < 2; half++ {
			ds0, ds2, ds4, ds6 := ds[half], ds[half+2], ds[half+4], ds[half+6]
			for l := half * 16; l < half*16+16; l += 4 {
				out[n+l] = ds0 * float32(int8((ql[l]&0x0f)|((qh[l]&0x03)<<4))-32)
				out[n+l+32] = ds2 * float32(int8((ql[l+32]&0x0f)|(((qh[l]>>2)&0x03)<<4))-32)
				out[n+l+64] = ds4 * float32(int8((ql[l]>>4)|(((qh[l]>>4)&0x03)<<4))-32)
				out[n+l+96] = ds6 * float32(int8((ql[l+32]>>4)|(((qh[l]>>6)&0x03)<<4))-32)
				out[n+l+1] = ds0 * float32(int8((ql[l+1]&0x0f)|((qh[l+1]&0x03)<<4))-32)
				out[n+l+33] = ds2 * float32(int8((ql[l+33]&0x0f)|(((qh[l+1]>>2)&0x03)<<4))-32)
				out[n+l+65] = ds4 * float32(int8((ql[l+1]>>4)|(((qh[l+1]>>4)&0x03)<<4))-32)
				out[n+l+97] = ds6 * float32(int8((ql[l+33]>>4)|(((qh[l+1]>>6)&0x03)<<4))-32)
				out[n+l+2] = ds0 * float32(int8((ql[l+2]&0x0f)|((qh[l+2]&0x03)<<4))-32)
				out[n+l+34] = ds2 * float32(int8((ql[l+34]&0x0f)|(((qh[l+2]>>2)&0x03)<<4))-32)
				out[n+l+66] = ds4 * float32(int8((ql[l+2]>>4)|(((qh[l+2]>>4)&0x03)<<4))-32)
				out[n+l+98] = ds6 * float32(int8((ql[l+34]>>4)|(((qh[l+2]>>6)&0x03)<<4))-32)
				out[n+l+3] = ds0 * float32(int8((ql[l+3]&0x0f)|((qh[l+3]&0x03)<<4))-32)
				out[n+l+35] = ds2 * float32(int8((ql[l+35]&0x0f)|(((qh[l+3]>>2)&0x03)<<4))-32)
				out[n+l+67] = ds4 * float32(int8((ql[l+3]>>4)|(((qh[l+3]>>4)&0x03)<<4))-32)
				out[n+l+99] = ds6 * float32(int8((ql[l+35]>>4)|(((qh[l+3]>>6)&0x03)<<4))-32)
			}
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
	mlx := detectMLX(realGPUProbe())
	mlxState := "not detected: " + mlx.Detail
	if mlx.Detected {
		mlxState = "detected: " + mlx.Detail
	}
	st := cacheDiskStatusNow()
	out := fmt.Sprintf("LightLlama doctor\nversion=%s\nos=%s arch=%s cpus=%d ram_bytes=%d disk_free_bytes=%d\nexecutable=%s\npath_lightllama=%s\nhome=%s\ngpu=%s\nmlx=%s (Apple Silicon checklist: scripts/mlx-m1.sh; MLX end-to-end on M1 not yet proven)\nbenchmark=lightllama benchmark <model> (cold+warm, isolated cache home, TTFT/tok-s/RSS/CDN MB-per-token/cache-hit; docs/benchmark.md)\nmemory_records=%d\ncache=%s cache_budget_gb=%.0f\ncache_disk: chunk_bytes=%d (%s) other_cache_bytes=%d disk_free=%s reserve=%s configured_budget=%s effective_budget=%s (cap folded with free disk + reserve; LIGHTLLAMA_CACHE_BUDGET_MB / LIGHTLLAMA_DISK_RESERVE_MB)\ncache_cleanup=lightllama cache prune (dry-run plan by default; --yes applies, --free 5GB frees to 5GB available, clean empties chunks)\nllama_cli=%s\nfallback_budget=%s (LIGHTLLAMA_FALLBACK_MAX_GB)\nnative=dense+MoE GGUF, CDN/SSD experts, RAM context/KV\nbackend=native first; llama.cpp fallback any GGUF within budget; clear error otherwise, never fake text\nnext: lightllama search qwen3 | lightllama analyze qwen4:35b-a3b | lightllama run qwen2.5:0.5b\n", buildVersion(), hw.OS, hw.Arch, hw.CPUs, hw.RAMBytes, hw.DiskFree, exe, pathOK, hw.Home, gpuInfo(), mlxState, len(loadMemory()), hw.Cache, hw.CacheGB, st.ChunkBytes, formatBytes(st.ChunkBytes), st.OtherCacheBytes, freeLabel(st), formatBytes(max64(st.ReserveBytes, 0)), budgetLabel(st.ConfiguredBudget), budgetLabel(st.EffectiveBudget), llama, fallbackBudgetLabel())
	for _, w := range st.warnings() {
		out += w + "\n"
	}
	out += dshDoctorReport()
	return out
}
