package main

// Native kernel primitives for LightLlama engine.
//
// Objective: own the math layer instead of delegating everything forever:
// RMSNorm, RoPE, softmax, matvec, SiLU/FFN, MoE top-k router, KV cache and
// sampler. Architecture-specific weight loading/dequant and GPU kernels are
// layered on these primitives.
//
// IQ* dequant and tokenizer BPE live in iq.go/tokenizer.go; GPU kernels pending. MoE routing lives in
// moeRoute; router->fetch->FFN execution in moe_forward.go.

import (
	"fmt"
	"math"
	"sort"
)

func rmsNorm(x []float32, weight []float32, eps float32) []float32 {
	if len(x) == 0 {
		return nil
	}
	a := dotAcc{}.add(x, x)
	sum := (a.s0 + a.s1) + (a.s2 + a.s3)
	scale := float32(1.0 / math.Sqrt(sum/float64(len(x))+float64(eps)))
	out := make([]float32, len(x))
	for i := range x {
		w := float32(1)
		if i < len(weight) {
			w = weight[i]
		}
		out[i] = x[i] * scale * w
	}
	return out
}

func rope(x []float32, pos int, base float64) []float32 {
	out := append([]float32(nil), x...)
	for i := 0; i+1 < len(x); i += 2 {
		freq := math.Pow(base, -float64(i)/float64(len(x)))
		angle := float64(pos) * freq
		c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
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
// Value receiver plus local copies keep the four sums in registers;
// a pointer receiver left them as memory RMWs and cost most of the
// gain. len(w) must equal len(x), and for the grouping to match a
// whole-row dot, segments must start at a column that is a multiple
// of 4 (block sizes 32/256 guarantee this) and only the final
// segment may have a non-multiple-of-4 length.
func (a dotAcc) add(w, x []float32) dotAcc {
	s0, s1, s2, s3 := a.s0, a.s1, a.s2, a.s3
	n := len(w)
	i := 0
	for ; i+4 <= n; i += 4 {
		s0 += float64(w[i] * x[i])
		s1 += float64(w[i+1] * x[i+1])
		s2 += float64(w[i+2] * x[i+2])
		s3 += float64(w[i+3] * x[i+3])
	}
	for ; i < n; i++ {
		s0 += float64(w[i] * x[i])
	}
	return dotAcc{s0, s1, s2, s3}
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
	score := make([]float32, len(logits))  // selection score
	weight := make([]float32, len(logits)) // pre-renorm expert weight
	if cfg.Mode == "sigmoid" || cfg.Mode == "sqrtsoftplus" {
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
		probs := softmax(logits)
		copy(score, probs)
		copy(weight, probs)
	}
	idx := make([]int, len(logits))
	for i := range idx {
		idx[i] = i
	}
	// Deterministic: score desc, expert index asc on ties.
	sort.Slice(idx, func(a, b int) bool {
		if score[idx[a]] != score[idx[b]] {
			return score[idx[a]] > score[idx[b]]
		}
		return idx[a] < idx[b]
	})
	idx = idx[:k]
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
		for j := range out {
			if j < len(v) {
				out[j] += weights[i] * v[j]
			}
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
	for head := 0; head < nHead; head++ {
		kvHead := head / group
		qh := q[head*headDim : (head+1)*headDim]
		scores := make([]float32, cache.Len())
		for i := 0; i < cache.Len(); i++ {
			k := cache.KVec(i)
			off := kvHead * headDim
			n := headDim
			if len(qh) < n {
				n = len(qh)
			}
			if avail := len(k) - off; avail < n {
				n = avail
			}
			if n > 0 {
				scores[i] = dotF32(qh[:n], k[off:off+n]) * scale
			}
		}
		weights := softmax(scores)
		for i := 0; i < cache.Len(); i++ {
			v := cache.VVec(i)
			for j := 0; j < headDim && kvHead*headDim+j < len(v); j++ {
				out[head*headDim+j] += weights[i] * v[kvHead*headDim+j]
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
	for i := 0; i < half; i++ {
		freq := math.Pow(base, -float64(2*i)/float64(len(x)))
		angle := float64(pos) * freq
		c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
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
