package main

// MoE forward: router -> expert fetch (CDN HTTP Range / SSD cache) -> dequant
// -> per-expert SwiGLU FFN -> weighted residual sum.
//
// This is the decode-time path HormigaAI needs: dense/router weights stay
// resident, routed experts are fetched only when the router picks them, in
// parallel, and the SSD chunk cache makes repeat picks local. It is generic
// over the expert source so tests can drive it from a seeded cache while
// production drives it from the remote GGUF.
//
// Honest limits: expert compute needs a dequantizer for the tensor type.
// Scalar/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1/Q2_K/Q4_K/Q5_K/Q6_K/Q8_K work
// today; IQ*/Q3_K expert tensors
// (the current MoE aliases are IQ1_S) fetch and cache correctly but fail
// dequant with an explicit error instead of fabricated weights.

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"sync"
)

// fetchStats accounts expert slice traffic. Bytes counts slice bytes served
// (cache hits included); CacheHits/CacheMisses split where they came from.
type fetchStats struct {
	Bytes       int64 `json:"bytes"`
	Slices      int   `json:"slices"`
	CacheHits   int   `json:"cache_hits"`
	CacheMisses int   `json:"cache_misses"`
}

func (s *fetchStats) add(o fetchStats) {
	s.Bytes += o.Bytes
	s.Slices += o.Slices
	s.CacheHits += o.CacheHits
	s.CacheMisses += o.CacheMisses
}

// expertFFNWeights is one dequantized routed expert: SwiGLU gate/up are
// [Inter x Hidden], down is [Hidden x Inter], row-major.
type expertFFNWeights struct {
	Gate, Up, Down []float32
	Hidden, Inter  int
}

// expertSource loads one expert of one layer. Implementations must return
// fetch stats even on error (bytes already pulled into the SSD cache count).
type expertSource func(layer, expert int) (expertFFNWeights, fetchStats, error)

// moeForward routes x through routerW ([nExpert x len(x)] row-major), fetches
// the top-k experts in parallel via src, runs each expert FFN and returns the
// router-weighted sum. Accumulation is in choice order, so results are
// deterministic regardless of fetch completion order.
func moeForward(x, routerW []float32, nExpert, topK, layer int, cfg routerConfig, src expertSource) ([]float32, []ExpertChoice, fetchStats, error) {
	var stats fetchStats
	if len(x) == 0 {
		return nil, nil, stats, fmt.Errorf("moeForward: empty hidden state")
	}
	if nExpert <= 0 || len(routerW) < nExpert*len(x) {
		return nil, nil, stats, fmt.Errorf("moeForward: router weight %d values, want %d experts x %d hidden", len(routerW), nExpert, len(x))
	}
	if topK <= 0 {
		return nil, nil, stats, fmt.Errorf("moeForward: topK must be > 0, got %d", topK)
	}
	if src == nil {
		return nil, nil, stats, fmt.Errorf("moeForward: nil expert source")
	}
	logits := matvecParallel(routerW, x, nExpert, len(x))
	choices := moeRoute(logits, cfg, topK)

	type result struct {
		out   []float32
		stats fetchStats
		err   error
	}
	results := make([]result, len(choices))
	var wg sync.WaitGroup
	for i, c := range choices {
		wg.Add(1)
		go func(i int, c ExpertChoice) {
			defer wg.Done()
			w, st, err := src(layer, c.Expert)
			results[i].stats = st
			if err != nil {
				results[i].err = fmt.Errorf("layer %d expert %d: %w", layer, c.Expert, err)
				return
			}
			if w.Hidden != len(x) || len(w.Gate) < w.Inter*w.Hidden || len(w.Up) < w.Inter*w.Hidden || len(w.Down) < w.Hidden*w.Inter {
				results[i].err = fmt.Errorf("layer %d expert %d: weight shapes gate=%d up=%d down=%d for hidden=%d inter=%d",
					layer, c.Expert, len(w.Gate), len(w.Up), len(w.Down), w.Hidden, w.Inter)
				return
			}
			results[i].out = ffn(x, w.Gate, w.Up, w.Down, w.Hidden, w.Inter)
		}(i, c)
	}
	wg.Wait()

	out := make([]float32, len(x))
	var firstErr error
	for i, c := range choices {
		stats.add(results[i].stats)
		if results[i].err != nil {
			if firstErr == nil {
				firstErr = results[i].err
			}
			continue
		}
		for j := range out {
			out[j] += c.Weight * results[i].out[j]
		}
	}
	if firstErr != nil {
		return nil, choices, stats, firstErr
	}
	return out, choices, stats, nil
}

// prefetchExperts warms the SSD cache for predicted choices (router-trace
// prediction) without using the weights. With the CDN source this also
// dequantizes, so unsupported tensor types surface here too.
func prefetchExperts(layer int, choices []ExpertChoice, src expertSource) (fetchStats, error) {
	var stats fetchStats
	errs := make([]error, len(choices))
	per := make([]fetchStats, len(choices))
	var wg sync.WaitGroup
	for i, c := range choices {
		wg.Add(1)
		go func(i int, c ExpertChoice) {
			defer wg.Done()
			_, per[i], errs[i] = src(layer, c.Expert)
		}(i, c)
	}
	wg.Wait()
	var firstErr error
	for i := range choices {
		stats.add(per[i])
		if errs[i] != nil && firstErr == nil {
			firstErr = fmt.Errorf("prefetch layer %d expert %d: %w", layer, choices[i].Expert, errs[i])
		}
	}
	return stats, firstErr
}

// moeBlockWeights is a transformer block whose FFN is routed MoE instead of
// dense. Shared, when set, is an always-on shared expert added unweighted
// (DeepSeek/Qwen style); gated shared experts need arch-specific handling.
type moeBlockWeights struct {
	transformerWeights
	Router    []float32 // [NExpert x Dim]
	NExpert   int
	TopK      int
	Layer     int
	RouterCfg routerConfig
	Shared    *expertFFNWeights
}

// forwardBlockMoE runs attention (dense, resident) then the routed MoE FFN,
// fetching experts on demand. On expert error it returns the post-attention
// state and the error: the caller must not continue decoding that token.
func forwardBlockMoE(x []float32, w moeBlockWeights, kv *KVCache, pos int, src expertSource) ([]float32, []ExpertChoice, fetchStats, error) {
	x = attentionResidual(x, w.transformerWeights, kv, pos)
	h := rmsNorm(x, w.FFNNorm, w.eps())
	moeOut, choices, stats, err := moeForward(h, w.Router, w.NExpert, w.TopK, w.Layer, w.RouterCfg, src)
	if err != nil {
		return x, choices, stats, err
	}
	for i := range x {
		x[i] += moeOut[i]
	}
	if w.Shared != nil {
		shared := ffn(h, w.Shared.Gate, w.Shared.Up, w.Shared.Down, w.Shared.Hidden, w.Shared.Inter)
		for i := range x {
			x[i] += shared[i]
		}
	}
	return x, choices, stats, nil
}

// cdnExpertSource builds an expertSource over a remote GGUF: each expert is
// three HTTP Range slices (gate/up/down) through the SSD chunk cache, then
// dequantized. GGUF expert tensors are [ne0, ne1, nExpert] with the expert
// axis slowest, so one expert is one contiguous slice per matrix.
func cdnExpertSource(m Model, info *GGUFInfo) expertSource {
	byName := make(map[string]TensorInfo, len(info.Tensors))
	for _, t := range info.Tensors {
		byName[t.Name] = t
	}
	return func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		var stats fetchStats
		names := []string{
			fmt.Sprintf("blk.%d.ffn_gate_exps.weight", layer),
			fmt.Sprintf("blk.%d.ffn_up_exps.weight", layer),
			fmt.Sprintf("blk.%d.ffn_down_exps.weight", layer),
		}
		tensors := make([]TensorInfo, 3)
		for i, name := range names {
			t, ok := byName[name]
			if !ok {
				return expertFFNWeights{}, stats, fmt.Errorf("tensor %s not in mapped GGUF (split shard or dense layer?)", name)
			}
			if len(t.Dims) != 3 {
				return expertFFNWeights{}, stats, fmt.Errorf("tensor %s dims %v, want [in out nExpert]", name, t.Dims)
			}
			tensors[i] = t
		}
		hidden, inter := int(tensors[0].Dims[0]), int(tensors[0].Dims[1])
		if int(tensors[1].Dims[0]) != hidden || int(tensors[1].Dims[1]) != inter ||
			int(tensors[2].Dims[0]) != inter || int(tensors[2].Dims[1]) != hidden {
			return expertFFNWeights{}, stats, fmt.Errorf("layer %d expert shapes gate=%v up=%v down=%v inconsistent for hidden=%d inter=%d",
				layer, tensors[0].Dims, tensors[1].Dims, tensors[2].Dims, hidden, inter)
		}
		parts := make([][]float32, 3)
		for i, t := range tensors {
			data, hit, err := fetchExpertSlice(m, info, t, expert)
			stats.Bytes += int64(len(data))
			stats.Slices++
			if hit {
				stats.CacheHits++
			} else if err == nil {
				stats.CacheMisses++
			}
			if err != nil {
				return expertFFNWeights{}, stats, fmt.Errorf("%s: %w", t.Name, err)
			}
			slice := TensorInfo{Name: t.Name, Dims: t.Dims[:2], Type: t.Type}
			vals, err := dequantTensor(slice, data)
			if err != nil {
				return expertFFNWeights{}, stats, fmt.Errorf("%s expert %d: %w", t.Name, expert, err)
			}
			if len(vals) != hidden*inter {
				return expertFFNWeights{}, stats, fmt.Errorf("%s expert %d: dequantized %d values, want %d", t.Name, expert, len(vals), hidden*inter)
			}
			parts[i] = vals
		}
		return expertFFNWeights{Gate: parts[0], Up: parts[1], Down: parts[2], Hidden: hidden, Inter: inter}, stats, nil
	}
}

// loadRouterWeight loads blk.<layer>.ffn_gate_inp.weight ([hidden x nExpert]
// in GGUF ne order, i.e. routerW[expert*hidden+i]) from CDN/SSD cache.
func loadRouterWeight(m Model, info *GGUFInfo, layer int) (w []float32, hidden, nExpert int, hit bool, err error) {
	name := fmt.Sprintf("blk.%d.ffn_gate_inp.weight", layer)
	for _, t := range info.Tensors {
		if t.Name != name {
			continue
		}
		if len(t.Dims) != 2 {
			return nil, 0, 0, false, fmt.Errorf("router %s dims %v, want [hidden nExpert]", name, t.Dims)
		}
		hidden, nExpert = int(t.Dims[0]), int(t.Dims[1])
		w, hit, err = loadTensorRemote(m, info, t)
		if err != nil {
			return nil, hidden, nExpert, hit, err
		}
		if len(w) != hidden*nExpert {
			return nil, hidden, nExpert, hit, fmt.Errorf("router %s: %d values, want %d", name, len(w), hidden*nExpert)
		}
		return w, hidden, nExpert, hit, nil
	}
	return nil, 0, 0, false, fmt.Errorf("router tensor %s not in mapped GGUF", name)
}

// probeHidden is a deterministic unit-RMS vector used ONLY to exercise the
// router/fetch/forward path in fetch-decode before real per-token hidden
// states exist. It is not a token embedding and its routing choices are not
// model behaviour.
func probeHidden(hidden int) []float32 {
	x := make([]float32, hidden)
	var sum float64
	for i := range x {
		x[i] = float32(math.Sin(float64(i)*0.37) + 0.5*math.Cos(float64(i)*0.11))
		sum += float64(x[i] * x[i])
	}
	scale := float32(math.Sqrt(float64(hidden) / sum))
	for i := range x {
		x[i] *= scale
	}
	return x
}

func vecNorm(x []float32) float64 {
	var sum float64
	for _, v := range x {
		sum += float64(v * v)
	}
	return math.Sqrt(sum)
}

// moeSelfTest drives router -> (in-memory) expert fetch -> FFN end to end
// with known weights, plus GQA attention. Numeric assertions live in
// moe_forward_test.go; this is the CLI-visible smoke line.
func moeSelfTest() string {
	x := []float32{1, -1}
	router := []float32{2, 0, 0, 0.5} // 2 experts x hidden 2
	ident := []float32{1, 0, 0, 1}
	src := func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		gate := ident
		if expert == 1 {
			gate = []float32{2, 0, 0, 2}
		}
		return expertFFNWeights{Gate: gate, Up: ident, Down: ident, Hidden: 2, Inter: 2},
			fetchStats{Bytes: 48, Slices: 3, CacheMisses: 3}, nil
	}
	out, choices, stats, err := moeForward(x, router, 2, 2, 0, routerConfig{}, src)
	cache := &KVCache{}
	cache.Append([]float32{1, 0}, []float32{10, 20})
	cache.Append([]float32{0, 1}, []float32{30, 40})
	gqa := attentionGQA([]float32{1, 0, 0, 1}, cache, 2, 1, 2)
	return fmt.Sprintf("moe out=%v choices=%v bytes=%d slices=%d err=%v gqa=%v", out, choices, stats.Bytes, stats.Slices, err, gqa)
}

// metadataInt reads an integer GGUF metadata value by key suffix, e.g.
// ".expert_used_count" matches "qwen3moe.expert_used_count".
func metadataInt(info *GGUFInfo, suffix string, fallback int) int {
	for k, v := range info.Metadata {
		if strings.HasSuffix(k, suffix) {
			if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && n > 0 {
				return n
			}
		}
	}
	return fallback
}
