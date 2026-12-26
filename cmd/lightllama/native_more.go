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
	"strings"
	"unsafe"
)

// f16ToF32 converts IEEE fp16 to fp32 by bit manipulation (exact for
// every input, including subnormals, -0, Inf and NaN; exhaustively
// checked against the arithmetic definition in qmatvec_test.go). It is
// on the hot path of every block dequantizer and the quantized matvec,
// where the previous math.Ldexp version dominated F16/Q* scale decoding.
func f16ToF32(h uint16) float32 {
	// Normal (exp 1..30, the overwhelmingly common case): rebias the
	// exponent in place — ((exp<<10|frac) + 112<<10) << 13 puts
	// exp+112 at bit 23 and frac at bit 13, no carry out of frac.
	// The range check wraps for exp==0 and tops out at exp==31.
	// Kept tiny so it inlines into dequant loops; cold cases live in
	// f16ToF32Slow (the fused form cost 174 > inline budget 80 and
	// every F16 element paid a call).
	if (h&0x7c00)-0x400 < 0x7800 {
		return f16NormalToF32(h)
	}
	return f16ToF32Slow(h)
}

// f16NormalToF32 converts a normal fp16 (exp 1..30) by rebiasing the
// exponent in place: ((exp<<10|frac) + 112<<10) << 13 puts exp+112 at
// bit 23 and frac at bit 13, no carry out of frac. Split out so it
// inlines into bulk decode loops, which do the exp range check
// themselves; f16ToF32 as a whole stays over the inline budget.
func f16NormalToF32(h uint16) float32 {
	return math.Float32frombits(uint32(h&0x8000)<<16 |
		(uint32(h&0x7fff)+0x1c000)<<13)
}

// f16ToF32Slow handles exp==0 (zero/subnormal) and exp==31 (Inf/NaN).
// noinline keeps f16ToF32 itself inside the inline budget.
//
//go:noinline
func f16ToF32Slow(h uint16) float32 {
	exp := (h >> 10) & 0x1f
	sign := uint32(h>>15) & 1
	frac := uint32(h & 0x3ff)
	if exp == 0x1f {
		return math.Float32frombits(sign<<31 | 0x7f800000 | frac<<13)
	}
	if frac == 0 {
		return math.Float32frombits(sign << 31)
	}
	// Subnormal: frac * 2^-24, exact in fp32 (constant, not
	// math.Ldexp: that call dominated subnormal-heavy F16 rows).
	v := float32(frac) * (1.0 / 16777216.0)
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
		h := uint16(data[2*i]) | uint16(data[2*i+1])<<8
		if (h&0x7c00)-0x400 < 0x7800 {
			out[i] = f16NormalToF32(h)
		} else {
			out[i] = f16ToF32Slow(h)
		}
	}
	return out
}

func dequantF32(data []byte) []float32 {
	out := make([]float32, len(data)/4)
	if len(out) > 0 && hostLittleEndian && uintptr(unsafe.Pointer(&data[0]))%4 == 0 {
		// Zero-copy view + memcpy instead of per-element bit assembly.
		copy(out, unsafe.Slice((*float32)(unsafe.Pointer(&data[0])), len(out)))
		return out
	}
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
// elements of matvec/matmat work: computeWorkers() (GOMAXPROCS, or
// LIGHTLLAMA_WORKERS; not NumCPU, so a CPU quota is honoured),
// capped so each worker gets at least minParallelChunk elements —
// below that, goroutine spawn and cache-cold x cost more than the
// work saved. Returns 1 for serial execution.
// 32K elements/worker: at 64K a 256x2048 router (524K elements)
// capped at 8 workers only by luck of arithmetic and smaller
// projections (HC up 8192x256 is 2M, fine; shared gate 512x2048
// with a 2-worker budget is fine) — the binding constraint was
// grab granularity (qmatvec.go grabRows), but halving the floor
// also lets 256-row projections use every core with several
// grabs each instead of one static-feeling chunk per worker.
const minParallelChunk = 1 << 15

func parallelWorkers(rows, work int) int {
	workers := computeWorkers()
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
	return matvecParallelW(w, x, rows, cols, 0)
}

// matvecParallelW is matvecParallel with an explicit worker budget
// (nested-pool cap, see workersFor) and dynamic row grabs so fast
// cores take more rows than slow ones (M1 P/E clusters). Two rows
// are dotted interleaved in 256-column segments to hide the dotAcc
// f64 latency chain; per-row grouping is unchanged (bit-identical).
func matvecParallelW(w []float32, x []float32, rows, cols, maxWorkers int) []float32 {
	workers := workersFor(rows, rows*cols, maxWorkers)
	out := make([]float32, rows)
	n := cols
	if len(x) < n {
		n = len(x)
	}
	rowDot := func(r int) float32 {
		base := r * cols
		m := n
		if avail := len(w) - base; avail < m {
			m = avail
		}
		if m <= 0 {
			return 0
		}
		return dotF32(w[base:base+m], x[:m])
	}
	parallelRowRanges(rows, cols, workers, func(_, start, end int) {
		r := start
		for ; r+2 <= end; r += 2 {
			b0, b1 := r*cols, (r+1)*cols
			m0, m1 := n, n
			if avail := len(w) - b0; avail < m0 {
				m0 = avail
			}
			if avail := len(w) - b1; avail < m1 {
				m1 = avail
			}
			if m0 <= 0 || m1 <= 0 || m0 != m1 {
				out[r], out[r+1] = rowDot(r), rowDot(r+1)
				continue
			}
			var a0, a1 dotAcc
			for c := 0; c < m0; c += 256 {
				seg := 256
				if c+seg > m0 {
					seg = m0 - c
				}
				// Segments must start at a multiple of 4 for the
				// dotAcc grouping; 256 is, and only the last
				// segment may carry the tail.
				a0 = a0.add(w[b0+c:b0+c+seg], x[c:c+seg])
				a1 = a1.add(w[b1+c:b1+c+seg], x[c:c+seg])
			}
			out[r], out[r+1] = a0.sum(), a1.sum()
		}
		if r < end {
			out[r] = rowDot(r)
		}
	})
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
	for i := 0; i < 16; i += 4 {
		out[i] = scale * float32(int(block[2+i]&0x0f)-8)
		out[i+16] = scale * float32(int(block[2+i]>>4)-8)
		out[i+1] = scale * float32(int(block[3+i]&0x0f)-8)
		out[i+17] = scale * float32(int(block[3+i]>>4)-8)
		out[i+2] = scale * float32(int(block[4+i]&0x0f)-8)
		out[i+18] = scale * float32(int(block[4+i]>>4)-8)
		out[i+3] = scale * float32(int(block[5+i]&0x0f)-8)
		out[i+19] = scale * float32(int(block[5+i]>>4)-8)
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
	for i := 0; i < 16; i += 4 {
		out[i] = scale*float32(block[4+i]&0x0f) + minv
		out[i+16] = scale*float32(block[4+i]>>4) + minv
		out[i+1] = scale*float32(block[5+i]&0x0f) + minv
		out[i+17] = scale*float32(block[5+i]>>4) + minv
		out[i+2] = scale*float32(block[6+i]&0x0f) + minv
		out[i+18] = scale*float32(block[6+i]>>4) + minv
		out[i+3] = scale*float32(block[7+i]&0x0f) + minv
		out[i+19] = scale*float32(block[7+i]>>4) + minv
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
