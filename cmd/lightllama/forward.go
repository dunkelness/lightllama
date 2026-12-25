package main

// Forward block, Q4_K dequant, TF-IDF embedding and GPU detection.

import (
	"encoding/binary"
	"fmt"
	"hash/fnv"
	"math"
	"os"
	"os/exec"
	"runtime"
	"strings"
)

func getScaleMinK4(j int, q []byte) (uint8, uint8) {
	if j < 4 {
		return q[j] & 63, q[j+4] & 63
	}
	return (q[j+4] & 0x0f) | ((q[j-4] >> 6) << 4), (q[j+4] >> 4) | ((q[j] >> 6) << 4)
}

func dequantQ4_K(block []byte) []float32 {
	// GGML Q4_K superblock: 256 values, 144 bytes.
	if len(block) < 144 {
		return nil
	}
	d := f16ToF32(binary.LittleEndian.Uint16(block[0:2]))
	dmin := f16ToF32(binary.LittleEndian.Uint16(block[2:4]))
	scales := block[4:16]
	qs := block[16:144]
	out := make([]float32, 256)
	is := 0
	for j := 0; j < 256; j += 64 {
		sc, mn := getScaleMinK4(is, scales)
		d1, m1 := d*float32(sc), dmin*float32(mn)
		sc, mn = getScaleMinK4(is+1, scales)
		d2, m2 := d*float32(sc), dmin*float32(mn)
		for l := 0; l < 32; l++ {
			out[j+l] = d1*float32(qs[l]&0x0f) - m1
		}
		for l := 0; l < 32; l++ {
			out[j+32+l] = d2*float32(qs[l]>>4) - m2
		}
		qs = qs[32:]
		is += 2
	}
	return out
}

type transformerWeights struct {
	AttnNorm          []float32
	Wq, Wk, Wv, Wo    []float32
	FFNNorm           []float32
	Wgate, Wup, Wdown []float32
	Dim, Hidden       int
}

func forwardBlock(x []float32, w transformerWeights, kv *kvCache, pos int) []float32 {
	h := rmsNorm(x, w.AttnNorm, 1e-5)
	q := matvecParallel(w.Wq, h, w.Dim, w.Dim)
	k := matvecParallel(w.Wk, h, w.Dim, w.Dim)
	v := matvecParallel(w.Wv, h, w.Dim, w.Dim)
	q = rope(q, pos, 10000)
	k = rope(k, pos, 10000)
	kv.append(k, v)
	attn := attention(q, kv, w.Dim)
	attnOut := matvecParallel(w.Wo, attn, w.Dim, w.Dim)
	for i := range x {
		x[i] += attnOut[i]
	}
	h = rmsNorm(x, w.FFNNorm, 1e-5)
	ffn := siluFFN(w.Wgate, w.Wup, w.Wdown, h, w.Dim, w.Hidden)
	for i := range x {
		x[i] += ffn[i]
	}
	return x
}

func embedTFIDF(text string, dim int) []float32 {
	out := make([]float32, dim)
	words := strings.Fields(strings.ToLower(text))
	for _, word := range words {
		h := fnv.New32a()
		_, _ = h.Write([]byte(word))
		out[int(h.Sum32())%dim] += 1
	}
	var norm float64
	for _, v := range out {
		norm += float64(v * v)
	}
	norm = math.Sqrt(norm)
	if norm > 0 {
		for i := range out {
			out[i] = float32(float64(out[i]) / norm)
		}
	}
	return out
}

func gpuInfo() string {
	if runtime.GOOS == "darwin" {
		return "Metal available on Apple Silicon via llama.cpp backend; native Metal kernels pending"
	}
	if _, err := exec.LookPath("nvidia-smi"); err == nil {
		return "NVIDIA detected; CUDA via llama.cpp backend; native CUDA kernels pending"
	}
	if _, err := os.Stat("/dev/dri"); err == nil {
		return "GPU device present; Vulkan via llama.cpp backend; native Vulkan kernels pending"
	}
	return "CPU only in this environment"
}

func forwardSelfTest() string {
	block := make([]byte, 144)
	binary.LittleEndian.PutUint16(block[0:2], 0x3c00)
	binary.LittleEndian.PutUint16(block[2:4], 0x0000)
	for i := 4; i < 16; i++ {
		block[i] = 1
	}
	for i := 16; i < 144; i++ {
		block[i] = 0x21
	}
	q4k := dequantQ4_K(block)
	dim, hidden := 4, 8
	ident := []float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}
	w := transformerWeights{
		AttnNorm: []float32{1, 1, 1, 1}, Wq: ident, Wk: ident, Wv: ident, Wo: ident,
		FFNNorm: []float32{1, 1, 1, 1},
		Wgate:   make([]float32, hidden*dim), Wup: make([]float32, hidden*dim), Wdown: make([]float32, dim*hidden),
		Dim: dim, Hidden: hidden,
	}
	kv := &kvCache{}
	out := forwardBlock([]float32{1, 2, 3, 4}, w, kv, 0)
	emb := embedTFIDF("hola mundo hola", 16)
	return fmt.Sprintf("q4k[0]=%.1f q4k[32]=%.1f forward=%v emb0=%.3f gpu=%s", q4k[0], q4k[32], out, emb[0], gpuInfo())
}
