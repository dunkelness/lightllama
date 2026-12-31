package main

// Native kernel primitives for LightLlama engine.
//
// Objective: own the math layer instead of delegating everything forever:
// RMSNorm, RoPE, softmax, matvec, SiLU/FFN, MoE top-k router, KV cache and
// sampler. Architecture-specific weight loading/dequant are layered on
// these primitives; the dot/axpy inner loops are SIMD (AVX/SSE2/NEON,
// dot_simd.go) with bit-identical grouping.
//
// IQ* dequant and tokenizer BPE live in iq.go/tokenizer.go; native GPU
// kernels do not exist yet — backend.go detects Metal/CUDA/Vulkan and
// routes honestly to CPU SIMD. MoE routing lives in
// moeRoute; router->fetch->FFN execution in moe_forward.go.

import (
	"fmt"
	"math"
	"sort"
	"sync"
)

func rmsNorm(x []float32, weight []float32, eps float32) []float32 {
	if len(x) == 0 {
		return nil
	}
	out := make([]float32, len(x))
	rmsNormInto(out, x, weight, eps)
	return out
}

// Same reduction and multiplication order, but callers that own an output
// buffer can avoid allocating a temporary for each normalized stream.
func rmsNormInto(out, x, weight []float32, eps float32) {
	if len(x) == 0 {
		return
	}
	a := dotAcc{}.add(x, x)
	sum := (a.s0 + a.s1) + (a.s2 + a.s3)
	scale := float32(1.0 / math.Sqrt(sum/float64(len(x))+float64(eps)))
	for i := range x {
		w := float32(1)
		if i < len(weight) {
			w = weight[i]
		}
		out[i] = x[i] * scale * w
	}
}

// RoPE cos/sin tables, cached per (dim, base, pos). The
// uncached form paid math.Pow+Cos+Sin per pair per head per layer
// (~11us for dim=128 on the VM, thousands of calls per token), yet
// every head and layer at a given position uses the identical table.
// Entries are computed with the exact original formula, so results
// are bit-identical; the map is cleared when it grows past a few
// positions' worth of tables (positions only move forward).
type ropeKey struct {
	dim  int
	base float64
	pos  int
}

var ropeCache = struct {
	sync.RWMutex
	tables map[ropeKey][]float32 // interleaved cos,sin per pair
}{tables: map[ropeKey][]float32{}}

func ropeTable(dim, pos int, base float64) []float32 {
	key := ropeKey{dim, base, pos}
	ropeCache.RLock()
	if t, ok := ropeCache.tables[key]; ok {
		ropeCache.RUnlock()
		return t
	}
	ropeCache.RUnlock()
	ropeCache.Lock()
	if len(ropeCache.tables) >= 512 {
		clear(ropeCache.tables)
	}
	ropeCache.Unlock()
	pairs := dim / 2
	t := make([]float32, 2*pairs)
	for i := 0; i < pairs; i++ {
		// Both layouts use freq = base^(-2*pair/dim): rope's pair p
		// sits at i=2p with exponent -i/dim, ropeHalf's at exponent
		// -2p/dim directly. One table serves both.
		angle := float64(pos) * math.Pow(base, -float64(2*i)/float64(dim))
		t[2*i] = float32(math.Cos(angle))
		t[2*i+1] = float32(math.Sin(angle))
	}
	ropeCache.Lock()
	ropeCache.tables[key] = t
	ropeCache.Unlock()
	return t
}

func rope(x []float32, pos int, base float64) []float32 {
	out := append([]float32(nil), x...)
	t := ropeTable(len(x), pos, base)
	for i := 0; i+1 < len(x); i += 2 {
		c, s := t[i], t[i+1]
		out[i] = x[i]*c - x[i+1]*s
		out[i+1] = x[i]*s + x[i+1]*c
	}
	return out
}

func softmax(x []float32) []float32 {
	if len(x) == 0 {
		return nil
	}
	maxv := x[0]
	for _, v := range x {
		if v > maxv {
			maxv = v
		}
	}
	out := make([]float32, len(x))
	var sum float64
	for i, v := range x {
		out[i] = float32(math.Exp(float64(v - maxv)))
		sum += float64(out[i])
	}
	for i := range out {
		out[i] /= float32(sum)
	}
	return out
}

// dotAcc is the one accumulation scheme every matvec/matmat path in
// this package shares, so quantized-streaming, resident-f32, serial,
// parallel and batched results stay bit-identical to each other.
//
// A single float64 accumulator is latency-bound (each add waits on the
// previous one): measured on the VM, a 2048 dot took 2.55us serially
// vs 1.51us with four independent accumulators — the same speed as
// float32 accumulation, so there is no reason to drop to f32 sums.
// Products are still rounded to float32 first and accumulated in
// float64 exactly as before; only the grouping changes (column c goes
// to accumulator c%4, tail columns to s0, combined (s0+s1)+(s2+s3)).
// Versus the old strictly-sequential sum the result can differ by a
// few float64 ulps before the final float32 rounding — far below f32
// resolution, but no longer guaranteed bit-equal to a naive loop.
type dotAcc struct{ s0, s1, s2, s3 float64 }

// add folds w·x into the accumulators and returns the updated value.
// len(w) must equal len(x), and for the grouping to match a
// whole-row dot, segments must start at a column that is a multiple
// of 4 (block sizes 32/256 guarantee this) and only the final
// segment may have a non-multiple-of-4 length.
//
// The work itself is dotAccAdd (dot_simd.go): AVX/SSE2/NEON kernels
// that keep this exact grouping bit-for-bit, or the scalar reference
// loop (dotAccAddGo) on other archs / -tags noasm /
// LIGHTLLAMA_SIMD=0.
func (a dotAcc) add(w, x []float32) dotAcc {
	return dotAccAdd(a, w, x)
}

func (a dotAcc) sum() float32 {
	return float32((a.s0 + a.s1) + (a.s2 + a.s3))
}

// dotF32 is w·x over the shorter length, in dotAcc grouping.
func dotF32(w, x []float32) float32 {
	n := len(w)
	if len(x) < n {
		n = len(x)
	}
	return dotAcc{}.add(w[:n], x[:n]).sum()
}

func matvec(w []float32, x []float32, rows, cols int) []float32 {
	out := make([]float32, rows)
	for r := 0; r < rows; r++ {
		// Legacy truncation semantics: a short w or x shortens the dot
		// instead of panicking.
		n := cols
		if len(x) < n {
			n = len(x)
		}
		if avail := len(w) - r*cols; avail < n {
			n = avail
		}
		if n <= 0 {
			continue
		}
		out[r] = dotF32(w[r*cols:r*cols+n], x[:n])
	}
	return out
}

func silu(x float32) float32 {
	return x / float32(1+math.Exp(float64(-x)))
}

func ffn(x, gate, up, down []float32, hidden, inter int) []float32 {
	g := matvec(gate, x, inter, hidden)
	u := matvec(up, x, inter, hidden)
	mid := make([]float32, inter)
	for i := range mid {
		mid[i] = silu(g[i]) * u[i]
	}
	return matvec(down, mid, hidden, inter)
}

type ExpertChoice struct {
	Expert int     `json:"expert"`
	Weight float32 `json:"weight"`
}

// routerConfig selects how router logits become expert weights.
// Mode "" or "softmax": softmax over all experts, take top-k (Qwen MoE;
// Renorm=true matches norm_topk_prob). Mode "sigmoid": selection score is
// sigmoid(logit)+Bias[i], weight is sigmoid(logit) (DeepSeek noaux_tc;
// group-limited gating is not implemented). Mode "sqrtsoftplus"
// (expert_gating_func=4, DeepSeek V4/V4.1): weight is
// sqrt(softplus(logit)), selection score is weight+Bias[i] — the bias
// steers selection only, never the weight. Scale multiplies final weights
// (routed_scaling_factor). RenormEps is added to the renorm denominator
// (DeepSeek V4.1 uses 1e-20). Clamp, when > 0, is the SwiGLU clamp the
// routed experts of this layer apply (gate capped above, up within
// +-Clamp); moeForward/ds41 honour it, moeRoute ignores it.
// Zero value = legacy softmax+renorm.
type routerConfig struct {
	Mode      string
	Renorm    bool
	Scale     float32
	Bias      []float32
	RenormEps float64
	Clamp     float32
}

// sqrtSoftplus is sqrt(log(1+exp(x))) without overflow for large |x|.
func sqrtSoftplus(x float32) float32 {
	return float32(math.Sqrt(float64(softplus32(x))))
}

// swigluClampMid is silu(min(gate,clamp)) * clamp(up,-clamp,clamp), the
// DeepSeek V4/V4.1 expert activation (clamp<=0 = plain SwiGLU).
func swigluClampMid(gate, up, clamp float32) float32 {
	if clamp > 0 {
		if gate > clamp {
			gate = clamp
		}
		if up > clamp {
			up = clamp
		} else if up < -clamp {
			up = -clamp
		}
	}
	return silu(gate) * up
}

func moeTopK(logits []float32, k int) []ExpertChoice {
	return moeRoute(logits, routerConfig{Renorm: true}, k)
}

func moeRoute(logits []float32, cfg routerConfig, k int) []ExpertChoice {
	if len(logits) == 0 || k <= 0 {
		return nil
	}
	if k > len(logits) {
		k = len(logits)
	}
	renorm := cfg.Renorm || cfg.Mode == ""
	scale := cfg.Scale
	if scale == 0 {
		scale = 1
	}
	var score, weight []float32 // selection score / pre-renorm weight
	if cfg.Mode == "sigmoid" || cfg.Mode == "sqrtsoftplus" {
		score = make([]float32, len(logits))
		weight = make([]float32, len(logits))
		for i, v := range logits {
			if cfg.Mode == "sigmoid" {
				weight[i] = float32(1 / (1 + math.Exp(float64(-v))))
			} else {
				weight[i] = sqrtSoftplus(v)
			}
			score[i] = weight[i]
			if i < len(cfg.Bias) {
				score[i] += cfg.Bias[i]
			}
		}
	} else {
		// Selection score and weight are the same probabilities;
		// alias instead of copying into a second slice.
		probs := softmax(logits)
		score, weight = probs, probs
	}
	// Deterministic: score desc, expert index asc on ties. For the
	// usual topK<=16, exact insertion selection is O(n*k) with no
	// index slice and no sort closure; large k keeps the full sort.
	// The selected order is identical either way.
	var idx []int
	if k <= 16 {
		var top [16]int
		nTop := 0
		for i := range logits {
			if nTop == k {
				last := top[k-1]
				if score[i] < score[last] || (score[i] == score[last] && i > last) {
					continue
				}
			}
			pos := nTop
			if pos == k {
				pos = k - 1
			}
			for pos > 0 {
				prev := top[pos-1]
				if score[prev] > score[i] || (score[prev] == score[i] && prev < i) {
					break
				}
				top[pos] = prev
				pos--
			}
			top[pos] = i
			if nTop < k {
				nTop++
			}
		}
		idx = top[:nTop]
	} else {
		idx = make([]int, len(logits))
		for i := range idx {
			idx[i] = i
		}
		sort.Slice(idx, func(a, b int) bool {
			if score[idx[a]] != score[idx[b]] {
				return score[idx[a]] > score[idx[b]]
			}
			return idx[a] < idx[b]
		})
		idx = idx[:k]
	}
	var sum float64
	for _, i := range idx {
		sum += float64(weight[i])
	}
	out := make([]ExpertChoice, k)
	for i, e := range idx {
		w := weight[e]
		if renorm && sum+cfg.RenormEps > 0 {
			w = float32(float64(w) / (sum + cfg.RenormEps))
		}
		out[i] = ExpertChoice{e, w * scale}
	}
	return out
}

type KVCache struct {
	K     [][]float32
	V     [][]float32
	Quant string
	Max   int

	dim     int
	kq      [][]byte
	vq      [][]byte
	ks      []float32
	vs      []float32
	evicted int
}

func (c *KVCache) Len() int {
	if c.Quant == "q8_0" || c.Quant == "q4_0" {
		return len(c.kq)
	}
	return len(c.K)
}

func (c *KVCache) Evicted() int { return c.evicted }

// Bytes is the resident KV size (quantized payload + scales, or f32 data).
func (c *KVCache) Bytes() int64 {
	var n int64
	if c.Quant == "q8_0" || c.Quant == "q4_0" {
		for i := range c.kq {
			n += int64(len(c.kq[i]) + len(c.vq[i]) + 8)
		}
		return n
	}
	for i := range c.K {
		n += int64((len(c.K[i]) + len(c.V[i])) * 4)
	}
	return n
}

func (c *KVCache) Append(k, v []float32) {
	if c.dim == 0 {
		c.dim = len(k)
	}
	if c.Quant == "q8_0" || c.Quant == "q4_0" {
		kd, ks := quantizeVec(k, c.Quant)
		vd, vs := quantizeVec(v, c.Quant)
		c.kq, c.vq = append(c.kq, kd), append(c.vq, vd)
		c.ks, c.vs = append(c.ks, ks), append(c.vs, vs)
	} else {
		c.K = append(c.K, append([]float32(nil), k...))
		c.V = append(c.V, append([]float32(nil), v...))
	}
	for c.Max > 0 && c.Len() > c.Max {
		c.evictOldest()
	}
}

func (c *KVCache) evictOldest() {
	c.evicted++
	if c.Quant == "q8_0" || c.Quant == "q4_0" {
		c.kq, c.vq, c.ks, c.vs = c.kq[1:], c.vq[1:], c.ks[1:], c.vs[1:]
	} else {
		c.K, c.V = c.K[1:], c.V[1:]
	}
}

func (c *KVCache) KVec(i int) []float32 {
	if c.Quant == "q8_0" || c.Quant == "q4_0" {
		return dequantizeVec(c.kq[i], c.ks[i], c.dim, c.Quant)
	}
	return c.K[i]
}

func (c *KVCache) VVec(i int) []float32 {
	if c.Quant == "q8_0" || c.Quant == "q4_0" {
		return dequantizeVec(c.vq[i], c.vs[i], c.dim, c.Quant)
	}
	return c.V[i]
}

// kVecRangeInto / vVecRangeInto return values [off, off+m) of cached
// vector i, m capped at what the vector holds (nil when off is past
// the end). Quantized caches decode only that range into scratch
// (cap >= m) instead of the whole vector; f32 caches return a
// sub-slice. Values are identical to slicing KVec(i)/VVec(i).
func (c *KVCache) kVecRangeInto(i, off, m int, scratch []float32) []float32 {
	if c.Quant == "q8_0" || c.Quant == "q4_0" {
		if avail := c.dim - off; avail < m {
			m = avail
		}
		if m <= 0 {
			return nil
		}
		dst := scratch[:m]
		dequantizeVecRangeInto(c.kq[i], c.ks[i], off, c.Quant, dst)
		return dst
	}
	k := c.K[i]
	if avail := len(k) - off; avail < m {
		m = avail
	}
	if m <= 0 {
		return nil
	}
	return k[off : off+m]
}

func (c *KVCache) vVecRangeInto(i, off, m int, scratch []float32) []float32 {
	if c.Quant == "q8_0" || c.Quant == "q4_0" {
		if avail := c.dim - off; avail < m {
			m = avail
		}
		if m <= 0 {
			return nil
		}
		dst := scratch[:m]
		dequantizeVecRangeInto(c.vq[i], c.vs[i], off, c.Quant, dst)
		return dst
	}
	v := c.V[i]
	if avail := len(v) - off; avail < m {
		m = avail
	}
	if m <= 0 {
		return nil
	}
	return v[off : off+m]
}

func attention(q []float32, cache *KVCache) []float32 {
	out := make([]float32, len(q))
	if cache == nil || cache.Len() == 0 || len(q) == 0 {
		return out
	}
	scores := make([]float32, cache.Len())
	scale := float32(1.0 / math.Sqrt(float64(len(q))))
	for i := 0; i < cache.Len(); i++ {
		scores[i] = dotF32(q, cache.KVec(i)) * scale
	}
	weights := softmax(scores)
	for i := 0; i < cache.Len(); i++ {
		v := cache.VVec(i)
		m := len(out)
		if len(v) < m {
			m = len(v)
		}
		if m > 0 {
			axpyF32(out[:m], weights[i], v[:m])
		}
	}
	return out
}

// attentionGQA is grouped-query attention for one query token: q is
// [nHead*headDim], cache entries are [nKVHead*headDim], each KV head serves
// nHead/nKVHead query heads. RoPE must already be applied to q and cached k.
// Works over the quantized KV cache via KVec/VVec.
func attentionGQA(q []float32, cache *KVCache, nHead, nKVHead, headDim int) []float32 {
	out := make([]float32, nHead*headDim)
	if cache == nil || cache.Len() == 0 || nHead <= 0 || nKVHead <= 0 || headDim <= 0 || nHead%nKVHead != 0 {
		return out
	}
	group := nHead / nKVHead
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	n := cache.Len()
	// Loop over KV heads outer, query heads of the group inner, and
	// decode only this head's range of each cached vector
	// (kVecRangeInto): the whole-vector KVec/VVec form dequantized
	// dim values per position per KV head to use headDim of them.
	// Each head's scores/accumulation keep their exact original
	// order, so results are bit-identical.
	scratch := make([]float32, headDim)
	scores := make([][]float32, group)
	for g := range scores {
		scores[g] = make([]float32, n)
	}
	for kvHead := 0; kvHead < nKVHead; kvHead++ {
		off := kvHead * headDim
		for g := range scores {
			clear(scores[g])
		}
		for i := 0; i < n; i++ {
			ks := cache.kVecRangeInto(i, off, headDim, scratch)
			m := len(ks)
			if m <= 0 {
				continue
			}
			for g := 0; g < group; g++ {
				qh := q[(kvHead*group+g)*headDim : (kvHead*group+g+1)*headDim]
				mm := m
				if len(qh) < mm {
					mm = len(qh)
				}
				if mm > 0 {
					scores[g][i] = dotF32(qh[:mm], ks[:mm]) * scale
				}
			}
		}
		weights := make([][]float32, group)
		for g := range scores {
			weights[g] = softmax(scores[g])
		}
		for i := 0; i < n; i++ {
			vs := cache.vVecRangeInto(i, off, headDim, scratch)
			m := len(vs)
			if m <= 0 {
				continue
			}
			for g := 0; g < group; g++ {
				dst := out[(kvHead*group+g)*headDim : (kvHead*group+g)*headDim+m]
				axpyF32(dst, weights[g][i], vs)
			}
		}
	}
	return out
}

// ropeHalf applies RoPE in NeoX half-split layout (pairs i, i+dim/2), used by
// Qwen-family models in llama.cpp; rope() above is the interleaved layout.
// Picking the wrong one silently garbles positions, so arch config must say.
func ropeHalf(x []float32, pos int, base float64) []float32 {
	out := append([]float32(nil), x...)
	half := len(x) / 2
	t := ropeTable(len(x), pos, base)
	for i := 0; i < half; i++ {
		c, s := t[2*i], t[2*i+1]
		out[i] = x[i]*c - x[i+half]*s
		out[i+half] = x[i]*s + x[i+half]*c
	}
	return out
}

func sampleGreedy(logits []float32) int {
	if len(logits) == 0 {
		return -1
	}
	best := 0
	for i, v := range logits {
		if v > logits[best] {
			best = i
		}
	}
	return best
}

func nativeSelfTest() string {
	x := []float32{1, 2, 3, 4}
	n := rmsNorm(x, nil, 1e-6)
	r := rope(x, 3, 10000)
	s := softmax([]float32{1, 2, 3})
	choices := moeTopK([]float32{0.1, 2, 0.5, 1}, 2)
	cache := &KVCache{}
	cache.Append([]float32{1, 0}, []float32{10, 0})
	cache.Append([]float32{0, 1}, []float32{0, 20})
	att := attention([]float32{1, 0}, cache)
	return fmt.Sprintf("rmsnorm=%v rope0=%.3f softmax=%v moe=%v attention=%v greedy=%d", n, r[0], s, choices, att, sampleGreedy([]float32{1, 9, 2}))
}
