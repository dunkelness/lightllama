package main

// Sampler (temp/top-k/top-p/min-p/penalties) and quantized KV cache.
//
// The native KV cache used to store float32 K/V unbounded, so the q8_0/q4_0
// plan was only honoured by the llama.cpp backend. Here q8_0/q4_0 are real:
// per-token symmetric quantization (one fp32 scale per K and per V vector,
// q4 packed two values per byte), with an optional sliding-window cap so a
// long generation cannot grow RAM without bound.

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"strconv"
	"strings"
)

type SamplerConfig struct {
	Temperature      float64
	TopK             int
	TopP             float64
	MinP             float64
	RepeatPenalty    float64
	RepeatLastN      int
	PresencePenalty  float64
	FrequencyPenalty float64
	Seed             int64
}

// defaultSampler favours correct, stable answers (code/agent use) while
// still breaking repetition loops.
func defaultSampler() SamplerConfig {
	return SamplerConfig{
		Temperature: 0.2, TopK: 40, TopP: 0.95, MinP: 0.05,
		RepeatPenalty: 1.05, RepeatLastN: 64, Seed: -1,
	}
}

func envFloat(name string, dst *float64) {
	if v := os.Getenv(name); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			*dst = f
		}
	}
}

func envInt(name string, dst *int) {
	if v := os.Getenv(name); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			*dst = n
		}
	}
}

// samplerFromEnv: LIGHTLLAMA_TEMP/TOP_K/TOP_P/MIN_P/REPEAT_PENALTY/SEED.
func samplerFromEnv() SamplerConfig {
	c := defaultSampler()
	envFloat("LIGHTLLAMA_TEMP", &c.Temperature)
	envInt("LIGHTLLAMA_TOP_K", &c.TopK)
	envFloat("LIGHTLLAMA_TOP_P", &c.TopP)
	envFloat("LIGHTLLAMA_MIN_P", &c.MinP)
	envFloat("LIGHTLLAMA_REPEAT_PENALTY", &c.RepeatPenalty)
	envFloat("LIGHTLLAMA_PRESENCE_PENALTY", &c.PresencePenalty)
	envFloat("LIGHTLLAMA_FREQUENCY_PENALTY", &c.FrequencyPenalty)
	if v := os.Getenv("LIGHTLLAMA_SEED"); v != "" {
		if n, err := strconv.ParseInt(v, 10, 64); err == nil {
			c.Seed = n
		}
	}
	return c.sanitized()
}

func (c SamplerConfig) sanitized() SamplerConfig {
	if c.Temperature < 0 || math.IsNaN(c.Temperature) {
		c.Temperature = 0
	}
	if c.TopK < 0 {
		c.TopK = 0
	}
	if c.TopP <= 0 || c.TopP > 1 || math.IsNaN(c.TopP) {
		c.TopP = 1
	}
	if c.MinP < 0 || c.MinP > 1 || math.IsNaN(c.MinP) {
		c.MinP = 0
	}
	if c.RepeatPenalty <= 0 || math.IsNaN(c.RepeatPenalty) {
		c.RepeatPenalty = 1
	}
	if c.RepeatLastN < 0 {
		c.RepeatLastN = 0
	}
	return c
}

// llamaSamplerArgs renders the config for llama-cli so the backend samples
// exactly like the native engine instead of a hardcoded --temp 0.2.
func llamaSamplerArgs(c SamplerConfig) []string {
	c = c.sanitized()
	args := []string{
		"--temp", strconv.FormatFloat(c.Temperature, 'g', -1, 64),
		"--top-k", strconv.Itoa(c.TopK),
		"--top-p", strconv.FormatFloat(c.TopP, 'g', -1, 64),
		"--min-p", strconv.FormatFloat(c.MinP, 'g', -1, 64),
		"--repeat-penalty", strconv.FormatFloat(c.RepeatPenalty, 'g', -1, 64),
		"--repeat-last-n", strconv.Itoa(c.RepeatLastN),
		"--presence-penalty", strconv.FormatFloat(c.PresencePenalty, 'g', -1, 64),
		"--frequency-penalty", strconv.FormatFloat(c.FrequencyPenalty, 'g', -1, 64),
	}
	if c.Seed >= 0 {
		args = append(args, "--seed", strconv.FormatInt(c.Seed, 10))
	}
	return args
}

// sampleLogits applies penalties -> temperature -> top-k -> min-p -> top-p.
// history holds recently generated token ids (for repeat/presence/frequency
// penalties). NaN/+Inf logits are treated as impossible; an all-impossible
// vector falls back to greedy over the sanitized values. rng may be nil, in
// which case cfg.Seed (or 1) makes sampling deterministic.
func sampleLogits(logits []float32, cfg SamplerConfig, history []int, rng *rand.Rand) int {
	if len(logits) == 0 {
		return -1
	}
	cfg = cfg.sanitized()
	work := make([]float32, len(logits))
	for i, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 1) {
			v = -1e30
		}
		work[i] = v
	}
	// Penalties (llama.cpp semantics).
	if len(history) > 0 && (cfg.RepeatPenalty != 1 || cfg.PresencePenalty != 0 || cfg.FrequencyPenalty != 0) {
		window := history
		if cfg.RepeatLastN > 0 && len(window) > cfg.RepeatLastN {
			window = window[len(window)-cfg.RepeatLastN:]
		}
		counts := map[int]int{}
		for _, id := range window {
			if id >= 0 && id < len(work) {
				counts[id]++
			}
		}
		for id, n := range counts {
			if cfg.RepeatPenalty != 1 {
				if work[id] > 0 {
					work[id] /= float32(cfg.RepeatPenalty)
				} else {
					work[id] *= float32(cfg.RepeatPenalty)
				}
			}
			work[id] -= float32(cfg.PresencePenalty + cfg.FrequencyPenalty*float64(n))
		}
	}
	if cfg.Temperature <= 0 {
		return sampleGreedy(work)
	}
	scaled := make([]float32, len(work))
	for i, v := range work {
		scaled[i] = float32(float64(v) / cfg.Temperature)
	}
	probs := softmax(scaled)
	idx := rankSamplerProbs(probs,cfg.TopK)
	if cfg.MinP > 0 && len(idx) > 1 {
		floor := float64(probs[idx[0]]) * cfg.MinP
		cut := 1
		for cut < len(idx) && float64(probs[idx[cut]]) >= floor {
			cut++
		}
		idx = idx[:cut]
	}
	if cfg.TopP < 1 {
		cum, cut := 0.0, len(idx)
		for i, id := range idx {
			cum += float64(probs[id])
			if cum >= cfg.TopP {
				cut = i + 1
				break
			}
		}
		idx = idx[:cut]
	}
	sum := 0.0
	for _, id := range idx {
		sum += float64(probs[id])
	}
	if sum <= 0 {
		return idx[0]
	}
	if rng == nil {
		seed := cfg.Seed
		if seed < 0 {
			seed = 1
		}
		rng = rand.New(rand.NewSource(seed))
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

// Keep the same float32 probabilities, tie-breaking by token ID, and
// final order as the full vocabulary sort. With top-k=40 a bounded
// worst-first heap avoids sorting ~150k entries on every generated token.
// NaNs retain the legacy sort semantics rather than assuming total order.
func rankSamplerProbs(probs []float32,k int)[]int {
 better:=func(a,b int)bool{if probs[a]==probs[b]{return a<b};return probs[a]>probs[b]}
 full:=func()[]int{
  ids:=make([]int,len(probs));for i:=range ids{ids[i]=i}
  sort.Slice(ids,func(a,b int)bool{return better(ids[a],ids[b])})
  if k>0&&k<len(ids){ids=ids[:k]};return ids
 }
 if k<=0||k>=len(probs)/4||!speedEnvEnabled("LIGHTLLAMA_SAMPLER_HEAP"){return full()}
 ids:=make([]int,k)
 for i:=range ids{ids[i]=i;if math.IsNaN(float64(probs[i])){return full()}}
 down:=func(i int){
  for{
   child:=2*i+1;if child>=len(ids){return}
   if child+1<len(ids)&&better(ids[child],ids[child+1]){child++}
   if !better(ids[i],ids[child]){return}
   ids[i],ids[child]=ids[child],ids[i];i=child
  }
 }
 for i:=len(ids)/2-1;i>=0;i--{down(i)}
 for i:=k;i<len(probs);i++{
  if math.IsNaN(float64(probs[i])){return full()}
  if better(i,ids[0]){ids[0]=i;down(0)}
 }
 sort.Slice(ids,func(a,b int)bool{return better(ids[a],ids[b])})
 return ids
}

// --- Quantized KV cache -------------------------------------------------

func quantizeVec(v []float32, quant string) ([]byte, float32) {
	maxAbs := float32(0)
	for _, x := range v {
		if a := float32(math.Abs(float64(x))); a > maxAbs {
			maxAbs = a
		}
	}
	switch quant {
	case "q8_0":
		scale := maxAbs / 127
		if scale == 0 {
			scale = 1
		}
		out := make([]byte, len(v))
		for i, x := range v {
			q := int(math.Round(float64(x / scale)))
			if q > 127 {
				q = 127
			} else if q < -127 {
				q = -127
			}
			out[i] = byte(int8(q))
		}
		return out, scale
	case "q4_0":
		scale := maxAbs / 7
		if scale == 0 {
			scale = 1
		}
		out := make([]byte, (len(v)+1)/2)
		for i, x := range v {
			q := int(math.Round(float64(x/scale))) + 8 // 1..15, 8 == 0
			if q > 15 {
				q = 15
			} else if q < 1 {
				q = 1
			}
			if i%2 == 0 {
				out[i/2] |= byte(q)
			} else {
				out[i/2] |= byte(q) << 4
			}
		}
		return out, scale
	}
	return nil, 1
}

func dequantizeVec(data []byte, scale float32, dim int, quant string) []float32 {
	out := make([]float32, dim)
	switch quant {
	case "q8_0":
		for i := 0; i < dim && i < len(data); i++ {
			out[i] = scale * float32(int8(data[i]))
		}
	case "q4_0":
		for i := 0; i < dim; i++ {
			b := data[i/2]
			q := int(b & 0x0f)
			if i%2 == 1 {
				q = int(b >> 4)
			}
			out[i] = scale * float32(q-8)
		}
	}
	return out
}

// dequantizeVecRangeInto decodes values [off, off+len(dst)) of a
// quantized KV vector into dst, with the exact arithmetic of
// dequantizeVec (single per-vector scale, so a range decodes
// independently). GQA attention reads one head (headDim values) of
// each cached vector per KV head; decoding the whole dim-wide
// vector there paid nKVHead times the necessary dequant work and
// one dim-sized allocation per position per head.
func dequantizeVecRangeInto(data []byte, scale float32, off int, quant string, dst []float32) {
	switch quant {
	case "q8_0":
		for j := range dst {
			if off+j < len(data) {
				dst[j] = scale * float32(int8(data[off+j]))
			} else {
				dst[j] = 0
			}
		}
	case "q4_0":
		for j := range dst {
			i := off + j
			b := data[i/2]
			q := int(b & 0x0f)
			if i%2 == 1 {
				q = int(b >> 4)
			}
			dst[j] = scale * float32(q-8)
		}
	default:
		clear(dst)
	}
}

// kvBytesPerToken estimates KV RAM for a full model. Layer/KV-dim are not in
// the alias table, so this is a size-tier heuristic (documented as estimate,
// overridable in effect via LIGHTLLAMA_KV_BUDGET_MB / LIGHTLLAMA_CONTEXT).
func kvBytesPerToken(m Model, quant string) int64 {
	layers, kvDim := 32, 1024 // ~7B-class default
	switch {
	case m.SizeGB <= 0.6:
		layers, kvDim = 24, 128
	case m.SizeGB <= 2:
		layers, kvDim = 28, 512
	case m.SizeGB <= 5:
		layers, kvDim = 36, 1024
	case strings.Contains(m.Kind, "moe"):
		layers, kvDim = 40, 512
	}
	bpv := 2.0 // f16, per K or V element
	switch quant {
	case "q8_0":
		bpv = 1.0
	case "q4_0":
		bpv = 0.5
	}
	return int64(float64(layers) * float64(kvDim) * 2 * bpv)
}

func kvBudgetBytes() int64 {
	if v := os.Getenv("LIGHTLLAMA_KV_BUDGET_MB"); v != "" {
		if n, err := strconv.ParseInt(v, 10, 64); err == nil && n > 0 {
			return n << 20
		}
	}
	if ram := totalRAMBytes(); ram > 0 {
		return ram / 4 // weights are SSD/CDN; KV may use up to 25% of RAM
	}
	return 2 << 30
}

func totalRAMBytes() int64 {
	data, err := os.ReadFile("/proc/meminfo") // Linux; other OSes use the default
	if err != nil {
		return 0
	}
	for _, line := range splitLines(string(data)) {
		var kb int64
		if _, err := fmt.Sscanf(line, "MemTotal: %d kB", &kb); err == nil && kb > 0 {
			return kb << 10
		}
	}
	return 0
}

func splitLines(s string) []string {
	var out []string
	start := 0
	for i := 0; i < len(s); i++ {
		if s[i] == '\n' {
			out = append(out, s[start:i])
			start = i + 1
		}
	}
	return append(out, s[start:])
}
