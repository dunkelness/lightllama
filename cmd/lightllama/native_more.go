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
	"strings"
	"sync"
)

// f16ToF32 converts IEEE fp16 to fp32 by bit manipulation (exact for
// every input, including subnormals, -0, Inf and NaN; exhaustively
// checked against the arithmetic definition in qmatvec_test.go). It is
// on the hot path of every block dequantizer and the quantized matvec,
// where the previous math.Ldexp version dominated F16/Q* scale decoding.
func f16ToF32(h uint16) float32 {
	exp := (h >> 10) & 0x1f
	if exp-1 < 30 {
		// Normal (the overwhelmingly common case): one unsigned
		// compare instead of a switch. exp-1 wraps for exp==0.
		return math.Float32frombits(uint32(h&0x8000)<<16 |
			uint32(exp+112)<<23 | uint32(h&0x3ff)<<13)
	}
	sign := uint32(h>>15) & 1
	frac := uint32(h & 0x3ff)
	if exp == 0x1f {
		return math.Float32frombits(sign<<31 | 0x7f800000 | frac<<13)
	}
	if frac == 0 {
		return math.Float32frombits(sign << 31)
	}
	// Subnormal: frac * 2^-24, exact in fp32.
	v := float32(frac) * float32(math.Ldexp(1, -24))
	if sign != 0 {
		return -v
	}
	return v
}

func dequantQ8_0Into(block []byte, out []float32) {
	// GGML Q8_0 block: fp16 scale + 32 int8 values.
	scale := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	block, out = block[:34], out[:32]
	for i := 0; i < 32; i += 4 {
		out[i] = scale * float32(int8(block[2+i]))
		out[i+1] = scale * float32(int8(block[3+i]))
		out[i+2] = scale * float32(int8(block[4+i]))
		out[i+3] = scale * float32(int8(block[5+i]))
	}
}

func dequantQ8_0(block []byte) []float32 {
	if len(block) < 34 {
		return nil
	}
	out := make([]float32, 32)
	dequantQ8_0Into(block, out)
	return out
}

func dequantF16(data []byte) []float32 {
	out := make([]float32, len(data)/2)
	data = data[:len(out)*2]
	for i := range out {
		out[i] = f16ToF32(uint16(data[2*i]) | uint16(data[2*i+1])<<8)
	}
	return out
}

func dequantF32(data []byte) []float32 {
	out := make([]float32, len(data)/4)
	data = data[:len(out)*4]
	for i := range out {
		out[i] = math.Float32frombits(uint32(data[4*i]) | uint32(data[4*i+1])<<8 |
			uint32(data[4*i+2])<<16 | uint32(data[4*i+3])<<24)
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
	cfg := defaultSampler()
	cfg.Temperature, cfg.TopK, cfg.TopP, cfg.MinP, cfg.RepeatPenalty = temp, topK, topP, 0, 1
	return sampleLogits(logits, cfg, nil, rng)
}

// parallelWorkers picks a worker count for rows*cols (times batch)
// elements of matvec/matmat work: GOMAXPROCS (not NumCPU, so a CPU
// quota or an explicit GOMAXPROCS setting is honoured), capped so each
// worker gets at least minParallelChunk elements — below that,
// goroutine spawn and cache-cold x cost more than the work saved.
// Returns 1 for serial execution.
const minParallelChunk = 1 << 16

func parallelWorkers(rows, work int) int {
	workers := runtime.GOMAXPROCS(0)
	if workers > rows {
		workers = rows
	}
	if maxByWork := work / minParallelChunk; workers > maxByWork {
		workers = maxByWork
	}
	if workers < 1 {
		workers = 1
	}
	return workers
}

func matvecParallel(w []float32, x []float32, rows, cols int) []float32 {
	workers := parallelWorkers(rows, rows*cols)
	if workers <= 1 {
		return matvec(w, x, rows, cols)
	}
	out := make([]float32, rows)
	n := cols
	if len(x) < n {
		n = len(x)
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
				base := r * cols
				m := n
				if avail := len(w) - base; avail < m {
					m = avail
				}
				if m > 0 {
					out[r] = dotF32(w[base:base+m], x[:m])
				}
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

func dequantQ4_0Into(block []byte, out []float32) {
	// GGML Q4_0: fp16 scale + 16 bytes packed nibbles for 32 values.
	scale := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	block, out = block[:18], out[:32]
	for i := 0; i < 16; i++ {
		b := block[2+i]
		out[i] = scale * float32(int(b&0x0f)-8)
		out[i+16] = scale * float32(int(b>>4)-8)
	}
}

func dequantQ4_0(block []byte) []float32 {
	if len(block) < 18 {
		return nil
	}
	out := make([]float32, 32)
	dequantQ4_0Into(block, out)
	return out
}

func dequantQ4_1Into(block []byte, out []float32) {
	// GGML Q4_1: fp16 scale, fp16 min + packed nibbles.
	scale := f16ToF32(binary.LittleEndian.Uint16(block[:2]))
	minv := f16ToF32(binary.LittleEndian.Uint16(block[2:4]))
	block, out = block[:20], out[:32]
	for i := 0; i < 16; i++ {
		b := block[4+i]
		out[i] = scale*float32(b&0x0f) + minv
		out[i+16] = scale*float32(b>>4) + minv
	}
}

func dequantQ4_1(block []byte) []float32 {
	if len(block) < 20 {
		return nil
	}
	out := make([]float32, 32)
	dequantQ4_1Into(block, out)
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
