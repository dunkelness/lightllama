package main

// More native engine pieces: dequant, tokenizer, sampler, parallel matvec.
//
// Objective: close the engine gap with usable primitives and speed/quality
// defaults. Full Q4_K/IQ dequant and architecture forward are layered next.

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"sort"
	"strings"
	"sync"
)

func f16ToF32(h uint16) float32 {
	sign := uint32(h>>15) & 1
	exp := int((h>>10)&0x1f) - 15
	frac := uint32(h & 0x3ff)
	if exp == -15 {
		if frac == 0 {
			return float32(math.Float32frombits(sign << 31))
		}
		return float32(math.Ldexp(float64(frac)/1024, -14)) * float32(1-2*int(sign))
	}
	if exp == 16 {
		return float32(math.Inf(1 - 2*int(sign)))
	}
	return float32(math.Ldexp(1+float64(frac)/1024, exp)) * float32(1-2*int(sign))
}

func dequantQ8_0(block []byte) []float32 {
	// GGML Q8_0 block: fp16 scale + 32 int8 values.
	if len(block) < 34 {
		return nil
	}
	scale := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	out := make([]float32, 32)
	for i := 0; i < 32; i++ {
		out[i] = scale * float32(int8(block[2+i]))
	}
	return out
}

func dequantF16(data []byte) []float32 {
	out := make([]float32, len(data)/2)
	for i := range out {
		out[i] = f16ToF32(binary.LittleEndian.Uint16(data[i*2:]))
	}
	return out
}

func dequantF32(data []byte) []float32 {
	out := make([]float32, len(data)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}
	return out
}

// Simple byte/BPE-ish tokenizer fallback until model vocab loading lands.
func tokenizeBytes(text string) []int {
	out := make([]int, 0, len(text))
	for _, b := range []byte(text) {
		out = append(out, int(b))
	}
	return out
}

func detokenizeBytes(ids []int) string {
	buf := make([]byte, len(ids))
	for i, id := range ids {
		buf[i] = byte(id)
	}
	return string(buf)
}

func sampleTopKTopP(logits []float32, temp float64, topK int, topP float64, rng *rand.Rand) int {
	if temp <= 0 {
		return sampleGreedy(logits)
	}
	scaled := make([]float32, len(logits))
	for i, v := range logits {
		scaled[i] = float32(float64(v) / temp)
	}
	probs := softmax(scaled)
	idx := make([]int, len(probs))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return probs[idx[a]] > probs[idx[b]] })
	if topK > 0 && topK < len(idx) {
		idx = idx[:topK]
	}
	cum := 0.0
	cut := len(idx)
	for i, id := range idx {
		cum += float64(probs[id])
		if cum >= topP {
			cut = i + 1
			break
		}
	}
	idx = idx[:cut]
	sum := 0.0
	for _, id := range idx {
		sum += float64(probs[id])
	}
	r := rng.Float64() * sum
	for _, id := range idx {
		r -= float64(probs[id])
		if r <= 0 {
			return id
		}
	}
	return idx[len(idx)-1]
}

func matvecParallel(w []float32, x []float32, rows, cols int) []float32 {
	out := make([]float32, rows)
	workers := runtime.NumCPU()
	if workers > rows {
		workers = rows
	}
	if workers <= 1 {
		return matvec(w, x, rows, cols)
	}
	var wg sync.WaitGroup
	chunk := (rows + workers - 1) / workers
	for start := 0; start < rows; start += chunk {
		end := start + chunk
		if end > rows {
			end = rows
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			for r := start; r < end; r++ {
				var sum float64
				base := r * cols
				for c := 0; c < cols && c < len(x); c++ {
					sum += float64(w[base+c] * x[c])
				}
				out[r] = float32(sum)
			}
		}(start, end)
	}
	wg.Wait()
	return out
}

func qualityPrompt(prompt string) string {
	return "Responde de forma directa, correcta y breve. Si piden código, da solo el código salvo que pidan explicación.\n\n" + strings.TrimSpace(prompt)
}

func nativeSelfTest2() string {
	block := make([]byte, 34)
	binary.LittleEndian.PutUint16(block[:2], 0x3c00) // 1.0 f16
	for i := 0; i < 32; i++ {
		block[2+i] = byte(int8(i - 16))
	}
	q8 := dequantQ8_0(block)
	ids := tokenizeBytes("hola")
	rng := rand.New(rand.NewSource(1))
	sampled := sampleTopKTopP([]float32{1, 3, 2}, 0.7, 2, 0.9, rng)
	par := matvecParallel([]float32{1, 2, 3, 4}, []float32{10, 20}, 2, 2)
	return fmt.Sprintf("q8[0]=%.1f q8[31]=%.1f tokens=%v text=%s sampled=%d matvec=%v", q8[0], q8[31], ids, detokenizeBytes(ids), sampled, par)
}

func dequantQ4_0(block []byte) []float32 {
	// GGML Q4_0: fp16 scale + 16 bytes packed nibbles for 32 values.
	if len(block) < 18 {
		return nil
	}
	scale := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	out := make([]float32, 32)
	for i := 0; i < 16; i++ {
		b := block[2+i]
		out[i] = scale * float32(int(b&0x0f)-8)
		out[i+16] = scale * float32(int(b>>4)-8)
	}
	return out
}

func dequantQ4_1(block []byte) []float32 {
	// GGML Q4_1: fp16 scale, fp16 min + packed nibbles.
	if len(block) < 20 {
		return nil
	}
	scale := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	minv := f16ToF32(binary.LittleEndian.Uint16(block[2:4]))
	out := make([]float32, 32)
	for i := 0; i < 16; i++ {
		b := block[4+i]
		out[i] = scale*float32(b&0x0f) + minv
		out[i+16] = scale*float32(b>>4) + minv
	}
	return out
}

// BPE merge skeleton: applies ranked merges to byte tokens.
func bpeMerge(tokens []string, ranks map[string]int) []string {
	for len(tokens) > 1 {
		bestRank := int(^uint(0) >> 1)
		bestIdx := -1
		for i := 0; i+1 < len(tokens); i++ {
			if rank, ok := ranks[tokens[i]+" "+tokens[i+1]]; ok && rank < bestRank {
				bestRank, bestIdx = rank, i
			}
		}
		if bestIdx < 0 {
			break
		}
		tokens = append(append(append([]string{}, tokens[:bestIdx]...), tokens[bestIdx]+tokens[bestIdx+1]), tokens[bestIdx+2:]...)
	}
	return tokens
}
