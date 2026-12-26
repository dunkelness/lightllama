package main

// Muse-Glimmer (muse-glimmer) text-decoder semantics that differ from the
// Qwen-shaped default path, as stored in the GGUF the alias points at
// (unsloth/Muse-Glimmer-1.5-30B-GGUF, UD-IQ2_XXS):
//
//   - Hybrid attention: attention.sliding_window=2048 with
//     attention.sliding_window_pattern=[1,1,1,0]*13 over 52 layers.
//     Sliding layers use RoPE (theta 500000, ggml NORM interleaved-pair
//     layout — the converter un-permutes HF rotate-half); the global
//     layers (3,7,...,51) are NoPE full attention. KV is capped only on
//     sliding layers; capping a global layer would silently drop the
//     long context those layers exist for.
//   - Four centered RMSNorms per block: HF computes (1+g)*rms(x), but the
//     GGUF converter stores the gain already shifted (w=1+g), so the
//     stored weight is applied directly — adding 1 again would double
//     the centering. attn_norm/ffn_norm use eps 1e-5, the post norms
//     (post_attention_norm/post_ffw_norm) eps 1e-8.
//   - Weightless RMSNorm on the embedding row (eps 1e-5), no sqrt(hidden)
//     embedding scale. The final output_norm is a plain (uncentered)
//     RMSNorm.
//   - Q/K per-head RMSNorm (eps 1e-5); qk_scale_factor=3.87 is absorbed
//     into the stored attn_q_norm weight (constant 3.87, k_norm is ones),
//     so no extra Q multiplier is applied for this GGUF. A GGUF that
//     instead carries qk_scale_factor in metadata gets it applied to Q
//     explicitly (see parseArchConfig) — never both.
//   - Logits: logit_scale (0.19611613) multiplies the lm-head output
//     before the final tanh softcap: 20*tanh(logits*scale/20).
//   - Gated attention (attn_gate.weight, sigmoid) lives in gated.go.
//
// Everything here is driven by metadata/family in parseArchConfig; this
// file holds the pure helpers so they are unit-testable without a model.

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"sync"
)

// layerSliding reports whether layer uses sliding-window attention.
// No pattern = the historical behaviour: every layer slides when a
// window is configured.
func (c archConfig) layerSliding(layer int) bool {
	if c.SlidingWindow <= 0 {
		return false
	}
	if c.SlidingPattern == nil {
		return true
	}
	if layer < 0 || layer >= len(c.SlidingPattern) {
		return false
	}
	return c.SlidingPattern[layer]
}

// layerRoPE reports whether layer applies RoPE. Only Glimmer's global
// (non-sliding) layers are NoPE; other families with a sliding pattern
// (e.g. Gemma-style) still rotate on global layers.
func (c archConfig) layerRoPE(layer int) bool {
	if c.Family == "glimmer" && c.SlidingPattern != nil && !c.layerSliding(layer) {
		return false
	}
	return true
}

// kvMaxForLayer is the KV cap for one layer: the sliding window on
// sliding layers, unbounded (0) on global layers.
func (c archConfig) kvMaxForLayer(layer int) int {
	if c.layerSliding(layer) {
		return c.SlidingWindow
	}
	return 0
}

// parseSlidingPattern reads attention.sliding_window_pattern in either
// stored form: a per-layer bool/int array (the real Glimmer GGUF:
// array[52] of 1/1/1/0) or a scalar period P meaning layers with
// layer%P < P-1 slide (some converters store P=4). A pattern the parser
// could only summarize ("array[n] first=...") without typed values is an
// error: guessing all-sliding would cap the global NoPE layers and
// rotate them, silently changing the model.
func parseSlidingPattern(info *GGUFInfo, cfg archConfig) ([]bool, error) {
	const suffix = ".attention.sliding_window_pattern"
	if arr, ok, err := metadataArrayUints(info, cfg.Arch, suffix); ok {
		if err != nil {
			return nil, fmt.Errorf("architecture %s: sliding_window_pattern: %w", cfg.Arch, err)
		}
		if len(arr) != cfg.Layers {
			return nil, fmt.Errorf("architecture %s: sliding_window_pattern has %d entries, want %d layers", cfg.Arch, len(arr), cfg.Layers)
		}
		pat := make([]bool, len(arr))
		for i, v := range arr {
			pat[i] = v != 0
		}
		return pat, nil
	}
	v, ok := archMeta(info, cfg.Arch, suffix)
	if !ok {
		return nil, nil
	}
	if strings.HasPrefix(v, "array[") {
		return nil, fmt.Errorf("architecture %s: sliding_window_pattern %q has no typed values (parser kept only the summary); refusing to guess the SWA/NoPE pattern", cfg.Arch, v)
	}
	period, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil || period < 2 {
		return nil, fmt.Errorf("architecture %s: sliding_window_pattern=%q, want per-layer array or period >= 2", cfg.Arch, v)
	}
	pat := make([]bool, cfg.Layers)
	for i := range pat {
		pat[i] = i%period < period-1
	}
	return pat, nil
}

// rmsNormCentered is RMSNorm with a centered gain. storedShifted=true
// means weight already holds (1+g) as the GGUF converter writes it, so
// the gain is weight[i]; false means weight holds raw g and the gain is
// 1+weight[i] (HF form). Mixing the two up is a silent numeric error,
// hence the explicit parameter instead of a family check inside.
func rmsNormCentered(x, weight []float32, eps float32, storedShifted bool) []float32 {
	if len(x) == 0 {
		return nil
	}
	var sum float64
	for _, v := range x {
		sum += float64(v * v)
	}
	scale := float32(1.0 / math.Sqrt(sum/float64(len(x))+float64(eps)))
	out := make([]float32, len(x))
	for i := range x {
		gain := float32(1)
		if i < len(weight) {
			gain = weight[i]
			if !storedShifted {
				gain += 1
			}
		}
		out[i] = x[i] * scale * gain
	}
	return out
}

// blockNorm applies one of the four per-block norms with the config's
// semantics: centered (stored-shifted) for Glimmer, plain otherwise;
// post norms use PostNormEps when set.
func (c archConfig) blockNorm(x, weight []float32, post bool) []float32 {
	eps := c.Eps
	if post && c.PostNormEps > 0 {
		eps = c.PostNormEps
	}
	if c.CenteredNorms {
		return rmsNormCentered(x, weight, eps, true)
	}
	return rmsNorm(x, weight, eps)
}

// applyLogitScaleSoftcap applies logit_scale then the final tanh
// softcap, in that order: softcap*tanh(v*scale/softcap). With no
// softcap it is a plain multiply; scale 1 and softcap 0 is identity.
func applyLogitScaleSoftcap(logits []float32, scale, softcap float32) {
	if scale == 0 {
		scale = 1
	}
	for i, v := range logits {
		v *= scale
		if softcap > 0 {
			v = softcap * float32(math.Tanh(float64(v/softcap)))
		}
		logits[i] = v
	}
}

// ropeInterleavedInPlace applies ggml NORM RoPE (adjacent pairs
// (2i,2i+1), freq base^(-2i/dim)) to x[:dim] in place. This is the
// layout Glimmer's Q/K projections are stored in; ropeHalf (NeoX) on
// the same weights rotates the wrong pairs.
// ropeTrigCache memoises the last (dim, pos, base, scale) cos/sin
// table: every head of every layer at one position recomputed the
// same Pow/Cos/Sin per pair (~100k transcendentals per Glimmer
// token). Single-entry, so memory is one dim/2 table and a position
// change simply recomputes. Values are computed with the identical
// formula and stored as float32, so rotation is bit-identical.
var ropeTrigCache struct {
	sync.Mutex
	dim      int
	pos      int
	base     float64
	scale    float64
	cos, sin []float32
}

func ropeInterleavedInPlace(x []float32, pos int, base, ropeScale float64) {
	if ropeScale == 0 {
		ropeScale = 1
	}
	ropeTrigCache.Lock()
	if ropeTrigCache.dim != len(x) || ropeTrigCache.pos != pos ||
		ropeTrigCache.base != base || ropeTrigCache.scale != ropeScale {
		effPos := float64(pos) / ropeScale
		pairs := len(x) / 2
		cosT := make([]float32, pairs)
		sinT := make([]float32, pairs)
		for j := 0; j < pairs; j++ {
			freq := math.Pow(base, -float64(2*j)/float64(len(x)))
			angle := effPos * freq
			cosT[j] = float32(math.Cos(angle))
			sinT[j] = float32(math.Sin(angle))
		}
		ropeTrigCache.dim, ropeTrigCache.pos = len(x), pos
		ropeTrigCache.base, ropeTrigCache.scale = base, ropeScale
		ropeTrigCache.cos, ropeTrigCache.sin = cosT, sinT
	}
	cosT, sinT := ropeTrigCache.cos, ropeTrigCache.sin
	ropeTrigCache.Unlock()
	for j := 0; j < len(cosT); j++ {
		i := 2 * j
		c, s := cosT[j], sinT[j]
		a, b := x[i], x[i+1]
		x[i] = a*c - b*s
		x[i+1] = a*s + b*c
	}
}
