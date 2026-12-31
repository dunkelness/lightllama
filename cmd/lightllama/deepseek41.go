package main

// DeepSeek V4.1 Flash (general.architecture=deepseek41) native forward.
//
// This is NOT the classic DeepSeek V2/V3 MLA that architecture.go refuses
// (attn_kv_a_mqa / attn_kv_b): V4.1 is a shared-KV latent attention with
// hyper-connection residual streams, cross-layer compressed KV, a
// two-level lightning indexer and Engram n-gram memory. Geometry of the
// catalogued UD-IQ1_S file (5 shards, 1043 tensors, verified by inspect):
// hidden 5120, 40 layers, 64 query heads x 512 over ONE 512-wide KV
// latent (key == value), q-LoRA rank 1280 (blk.N.attn_q_a.weight
// [5120,1280] -> attn_q_a_norm -> attn_q_b [1280,32768]), grouped output
// (8 groups x rank 1024: attn_output_a [4096,8192], attn_output_b
// [8192,5120]), RoPE on the last 64 dims of each head (interleaved
// pairs, inverse-rotated on the attention output), per-head attention
// sink in the softmax denominator only, 128-token sliding window on
// every layer, compression ratios [0,0,2x18,1x20] with compressed KV
// produced only by layers 2/8/14/20 and indexer selections only by
// 2/8/14/20/24/28/32/36 (layer 20 also publishes candidate blocks:
// max-pooled blocks of 8, top 2048, newest block pinned), 4
// hyper-connection streams with the lagged pre-mix (a sublayer reads
// with the mix the previous sublayer computed; the first read is
// one-hot stream 0; the head reads with the last FFN mix), Engram
// before layers 1 and 14 (24 hashed rows of per_layer_token_embd
// [256,768022850] IQ4_NL per token, projected by engram_kv to 4 keys +
// 1 value, signed-sqrt gate per stream), MoE 6-of-384 sqrtsoftplus
// routing (expert_gating_func=4, selection bias exp_probs_b, renorm
// over unbiased weights with +1e-20, scale 1.5) + 1 shared expert,
// SwiGLU clamp 10 on routed and shared experts, YaRN RoPE (factor 16
// over 65536, beta_fast 32 / beta_slow 1, theta 160000) on compressed
// layers and plain theta-10000 RoPE on the two window-only layers.
//
// Honest limits: arithmetic is float32 over the GGUF weights exactly as
// dequantized. The reference inference additionally rounds activations
// (window KV to FP8, compressed latents and indexer q/k to FP4, the
// attention output to FP8) to mimic its QAT kernels; llama.cpp's GGUF
// graph does not apply those roundings either, and neither do we —
// outputs will differ from the reference in the last bits, not in
// structure. Vision tokens and the DSpark draft head are out of scope
// (text path only; exp_probs_b_vl is the vision-token router bias and
// is deliberately not used). Resident matrices load per layer in their
// on-disk GGML encoding (quantMatrix) and are dropped after the layer:
// RAM holds one layer plus caches, weights stream from SSD/CDN.

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"sync"
	"sync/atomic"
	"time"
)

// ds41Config is the parsed deepseek41 geometry. Per-layer slices are
// indexed by layer; KvSrc/IdxSrc hold the producing layer or -1.
type ds41Config struct {
	Hidden, Layers, Vocab   int
	NHead, HeadDim, RopeDim int
	QLora                   int
	OutGroups, OutRank      int
	Window                  int
	Eps                     float32
	RopeBase                float64 // window-only layers
	CompressBase            float64 // compressed layers
	YarnFactor              float64
	YarnOrigLen             int
	YarnBetaFast            float64
	YarnBetaSlow            float64

	HC      int // hyper-connection streams
	HCEps   float32
	HCIters int

	Experts, TopK, ExpertInter int
	RouterScale                float32
	ClampExp, ClampShexp       []float32 // per layer, 0 = no clamp

	Ratio  []int // per layer: 0 window-only, 1, 2
	KvSrc  []int
	IdxSrc []int
	IsKv   []bool
	IsIdx  []bool

	IdxHeads, IdxDim, IdxTopK          int
	CandSrc, CandBlocks, CandBlockSize int

	EngramLayers []int
	EngramIndex  []int // per layer: index into EngramLayers or -1
	NGram        int
	PLEHeads     int
	PLEDim       int // per_layer_token_embd row width
	PLEOffsets   []int64
	PLEVocab     []int64 // prime bucket sizes, flattened [layer][ngram][head]
	PLEMult      []int64 // hash multipliers, flattened [layer][lookback]
	TokenMap     []int64 // token id -> compressed id
	PadToken     int     // raw pad token id; compressed via TokenMap
	PLETotalRows int64
}

func (c *ds41Config) mixDim() int { return (2 + c.HC) * c.HC }
func (c *ds41Config) hashCols() int {
	return (c.NGram - 1) * c.PLEHeads
}

// parseDS41Config reads metadata + tensor shapes. Every array the math
// needs must be present typed (MetadataArrays); a summarized
// "array[n] first=..." is an error naming the key, never a guess.
func parseDS41Config(info *GGUFInfo) (*ds41Config, error) {
	if info == nil {
		return nil, fmt.Errorf("deepseek41: nil GGUF info")
	}
	arch := info.Metadata["general.architecture"]
	if arch != "deepseek41" {
		return nil, fmt.Errorf("deepseek41: general.architecture=%q, want deepseek41", arch)
	}
	idx := tensorIndex(info)
	embd, ok := idx["token_embd.weight"]
	if !ok || len(embd.Dims) != 2 {
		return nil, fmt.Errorf("deepseek41: token_embd.weight missing or dims %v", embd.Dims)
	}
	c := &ds41Config{
		Hidden: int(embd.Dims[0]), Vocab: int(embd.Dims[1]),
		Layers:       archMetaInt(info, arch, ".block_count", 0),
		NHead:        archMetaInt(info, arch, ".attention.head_count", 0),
		HeadDim:      archMetaInt(info, arch, ".attention.key_length", 0),
		RopeDim:      archMetaInt(info, arch, ".rope.dimension_count", 0),
		QLora:        archMetaInt(info, arch, ".attention.q_lora_rank", 0),
		OutGroups:    archMetaInt(info, arch, ".attention.output_group_count", 0),
		OutRank:      archMetaInt(info, arch, ".attention.output_lora_rank", 0),
		Window:       archMetaInt(info, arch, ".attention.sliding_window", 0),
		Eps:          float32(archMetaFloat(info, arch, ".attention.layer_norm_rms_epsilon", 0)),
		RopeBase:     archMetaFloat(info, arch, ".rope.freq_base", 0),
		CompressBase: archMetaFloat(info, arch, ".attention.compress_rope_freq_base", 0),
		YarnFactor:   archMetaFloat(info, arch, ".rope.scaling.factor", 1),
		YarnOrigLen:  archMetaInt(info, arch, ".rope.scaling.original_context_length", 0),
		YarnBetaFast: archMetaFloat(info, arch, ".rope.scaling.yarn_beta_fast", 0),
		YarnBetaSlow: archMetaFloat(info, arch, ".rope.scaling.yarn_beta_slow", 0),
		HC:           archMetaInt(info, arch, ".hyper_connection.count", 0),
		HCEps:        float32(archMetaFloat(info, arch, ".hyper_connection.epsilon", 0)),
		HCIters:      archMetaInt(info, arch, ".hyper_connection.sinkhorn_iterations", 0),
		Experts:      archMetaInt(info, arch, ".expert_count", 0),
		TopK:         archMetaInt(info, arch, ".expert_used_count", 0),
		ExpertInter:  archMetaInt(info, arch, ".expert_feed_forward_length", 0),
		RouterScale:  float32(archMetaFloat(info, arch, ".expert_weights_scale", 1)),
		IdxHeads:     archMetaInt(info, arch, ".attention.indexer.head_count", 0),
		IdxDim:       archMetaInt(info, arch, ".attention.indexer.key_length", 0),
		IdxTopK:      archMetaInt(info, arch, ".attention.indexer.top_k", 0),
		CandSrc:      archMetaInt(info, arch, ".attention.indexer.candidate_source_layer", -1),
		CandBlocks:   archMetaInt(info, arch, ".attention.indexer.candidate_top_k_blocks", 0),
		CandBlockSize: archMetaInt(info, arch,
			".attention.indexer.candidate_block_size", 0),
		NGram:    archMetaInt(info, arch, ".ple.ngram_size", 0),
		PLEHeads: archMetaInt(info, arch, ".ple.heads_per_ngram", 0),
		PLEDim:   archMetaInt(info, arch, ".embedding_length_per_layer_input", 0),
		PadToken: archMetaInt(info, arch, ".engram.pad_token_id", -1),
	}
	if kvHeads := archMetaInt(info, arch, ".attention.head_count_kv", 1); kvHeads != 1 {
		return nil, fmt.Errorf("deepseek41: attention.head_count_kv=%d, want 1 (shared KV latent)", kvHeads)
	}
	if v := archMetaInt(info, arch, ".attention.value_length", c.HeadDim); v != c.HeadDim {
		return nil, fmt.Errorf("deepseek41: attention.value_length=%d != key_length=%d (key must be value)", v, c.HeadDim)
	}
	if gf := archMetaInt(info, arch, ".expert_gating_func", 0); gf != 4 {
		return nil, fmt.Errorf("deepseek41: expert_gating_func=%d, want 4 (sqrtsoftplus)", gf)
	}
	if typ, _ := archMeta(info, arch, ".rope.scaling.type"); typ != "" && typ != "yarn" && typ != "none" {
		return nil, fmt.Errorf("deepseek41: rope.scaling.type=%q, want yarn", typ)
	}
	for _, chk := range []struct {
		name string
		bad  bool
	}{
		{"hidden", c.Hidden <= 0}, {"layers", c.Layers <= 0}, {"vocab", c.Vocab <= 0},
		{"head_count", c.NHead <= 0}, {"key_length", c.HeadDim <= 0},
		{"rope.dimension_count", c.RopeDim <= 0 || c.RopeDim > c.HeadDim || c.RopeDim%2 != 0},
		{"q_lora_rank", c.QLora <= 0}, {"output_group_count", c.OutGroups <= 0 || c.NHead%c.OutGroups != 0},
		{"output_lora_rank", c.OutRank <= 0}, {"sliding_window", c.Window <= 0},
		{"layer_norm_rms_epsilon", c.Eps <= 0}, {"rope.freq_base", c.RopeBase <= 0},
		{"compress_rope_freq_base", c.CompressBase <= 0},
		{"hyper_connection.count", c.HC < 2 || c.HC > 8},
		{"hyper_connection.epsilon", c.HCEps <= 0},
		{"hyper_connection.sinkhorn_iterations", c.HCIters <= 0},
		{"expert_count", c.Experts <= 0}, {"expert_used_count", c.TopK <= 0 || c.TopK > c.Experts},
		{"expert_feed_forward_length", c.ExpertInter <= 0},
		{"indexer.head_count", c.IdxHeads <= 0}, {"indexer.key_length", c.IdxDim < c.RopeDim},
		{"indexer.top_k", c.IdxTopK <= 0},
	} {
		if chk.bad {
			return nil, fmt.Errorf("deepseek41: metadata %s missing or inconsistent", chk.name)
		}
	}
	if c.YarnFactor != 1 && (c.YarnOrigLen <= 0 || c.YarnBetaFast <= 0 || c.YarnBetaSlow <= 0) {
		return nil, fmt.Errorf("deepseek41: yarn factor %g but original_context_length=%d beta_fast=%g beta_slow=%g",
			c.YarnFactor, c.YarnOrigLen, c.YarnBetaFast, c.YarnBetaSlow)
	}

	ints := func(suffix string) ([]int64, error) {
		vals, ok, err := metadataArrayInts(info, arch, suffix)
		if err != nil {
			return nil, fmt.Errorf("deepseek41: %w", err)
		}
		if !ok {
			return nil, fmt.Errorf("deepseek41: metadata array %s%s missing (typed arrays required)", arch, suffix)
		}
		return vals, nil
	}
	ratios, err := ints(".attention.compress_ratios")
	if err != nil {
		return nil, err
	}
	if len(ratios) < c.Layers {
		return nil, fmt.Errorf("deepseek41: compress_ratios has %d entries, want >= %d layers", len(ratios), c.Layers)
	}
	kvSrcList, err := ints(".attention.kv_source_layers")
	if err != nil {
		return nil, err
	}
	idxSrcList, err := ints(".attention.indexer.source_layers")
	if err != nil {
		return nil, err
	}
	c.Ratio = make([]int, c.Layers)
	c.KvSrc = make([]int, c.Layers)
	c.IdxSrc = make([]int, c.Layers)
	c.IsKv = make([]bool, c.Layers)
	c.IsIdx = make([]bool, c.Layers)
	for _, s := range kvSrcList {
		if s < 0 || int(s) >= c.Layers {
			return nil, fmt.Errorf("deepseek41: kv_source_layer %d out of [0,%d)", s, c.Layers)
		}
		c.IsKv[s] = true
	}
	for _, s := range idxSrcList {
		if s < 0 || int(s) >= c.Layers {
			return nil, fmt.Errorf("deepseek41: indexer source_layer %d out of [0,%d)", s, c.Layers)
		}
		c.IsIdx[s] = true
	}
	lastKv, lastIdx := -1, -1
	for i := 0; i < c.Layers; i++ {
		r := int(ratios[i])
		if r < 0 || r > 2 {
			return nil, fmt.Errorf("deepseek41: layer %d compress_ratio=%d, want 0, 1 or 2", i, r)
		}
		c.Ratio[i] = r
		if c.IsKv[i] {
			if r == 0 {
				return nil, fmt.Errorf("deepseek41: kv source layer %d has compress_ratio 0", i)
			}
			lastKv = i
		}
		if c.IsIdx[i] {
			lastIdx = i
		}
		c.KvSrc[i], c.IdxSrc[i] = -1, -1
		if r > 0 {
			if lastKv < 0 || lastIdx < 0 {
				return nil, fmt.Errorf("deepseek41: compressed layer %d before any kv/indexer source", i)
			}
			c.KvSrc[i], c.IdxSrc[i] = lastKv, lastIdx
		}
	}
	if c.CandSrc >= 0 && (c.CandBlocks <= 0 || c.CandBlockSize <= 0 || !c.IsIdx[c.CandSrc]) {
		return nil, fmt.Errorf("deepseek41: candidate source %d blocks=%d block_size=%d isIdx=%v",
			c.CandSrc, c.CandBlocks, c.CandBlockSize, c.CandSrc < c.Layers && c.IsIdx[c.CandSrc])
	}
	// SwiGLU clamps: per-layer float arrays in the GGUF.
	clamps := func(suffix string) ([]float32, error) {
		a, ok := metadataArray(info, arch, suffix)
		if !ok {
			return make([]float32, c.Layers), nil // absent = no clamp
		}
		if len(a.Floats) < c.Layers {
			return nil, fmt.Errorf("deepseek41: %s%s has %d entries, want >= %d", arch, suffix, a.len(), c.Layers)
		}
		out := make([]float32, c.Layers)
		for i := range out {
			out[i] = float32(a.Floats[i])
		}
		return out, nil
	}
	if c.ClampExp, err = clamps(".swiglu_clamp_exp"); err != nil {
		return nil, err
	}
	if c.ClampShexp, err = clamps(".swiglu_clamp_shexp"); err != nil {
		return nil, err
	}
	// Engram / PLE.
	pleLayers, err := ints(".ple.layers")
	if err != nil {
		return nil, err
	}
	c.EngramIndex = make([]int, c.Layers)
	for i := range c.EngramIndex {
		c.EngramIndex[i] = -1
	}
	for j, l := range pleLayers {
		if l < 0 || int(l) >= c.Layers {
			return nil, fmt.Errorf("deepseek41: ple layer %d out of [0,%d)", l, c.Layers)
		}
		c.EngramLayers = append(c.EngramLayers, int(l))
		c.EngramIndex[l] = j
	}
	if len(c.EngramLayers) > 0 {
		if c.NGram < 2 || c.PLEHeads <= 0 || c.PLEDim <= 0 || c.PadToken < 0 {
			return nil, fmt.Errorf("deepseek41: ple ngram=%d heads=%d dim=%d pad=%d", c.NGram, c.PLEHeads, c.PLEDim, c.PadToken)
		}
		if c.PLEOffsets, err = ints(".ple.head_offsets"); err != nil {
			return nil, err
		}
		if c.PLEVocab, err = ints(".ple.head_vocab_sizes"); err != nil {
			return nil, err
		}
		if c.PLEMult, err = ints(".ple.layer_multipliers"); err != nil {
			return nil, err
		}
		if c.TokenMap, err = ints(".engram.token_map"); err != nil {
			return nil, err
		}
		cols := len(c.EngramLayers) * c.hashCols()
		if len(c.PLEOffsets) != cols || len(c.PLEVocab) != cols {
			return nil, fmt.Errorf("deepseek41: ple head_offsets=%d head_vocab_sizes=%d, want %d (%d layers x %d cols)",
				len(c.PLEOffsets), len(c.PLEVocab), cols, len(c.EngramLayers), c.hashCols())
		}
		if len(c.PLEMult) != len(c.EngramLayers)*c.NGram {
			return nil, fmt.Errorf("deepseek41: ple layer_multipliers=%d, want %d", len(c.PLEMult), len(c.EngramLayers)*c.NGram)
		}
		if len(c.TokenMap) != c.Vocab {
			return nil, fmt.Errorf("deepseek41: engram token_map=%d entries, want vocab %d", len(c.TokenMap), c.Vocab)
		}
		ple, ok := idx["per_layer_token_embd.weight"]
		if !ok || len(ple.Dims) != 2 || int(ple.Dims[0]) != c.PLEDim {
			return nil, fmt.Errorf("deepseek41: per_layer_token_embd.weight dims %v, want [%d rows]", ple.Dims, c.PLEDim)
		}
		c.PLETotalRows = int64(ple.Dims[1])
		for i := range c.PLEOffsets {
			if c.PLEOffsets[i] < 0 || c.PLEVocab[i] <= 0 ||
				c.PLEOffsets[i]+c.PLEVocab[i] > c.PLETotalRows {
				return nil, fmt.Errorf("deepseek41: ple head %d bucket [%d, +%d) outside table rows %d",
					i, c.PLEOffsets[i], c.PLEVocab[i], c.PLETotalRows)
			}
		}
	}
	if err := c.validateTensors(idx); err != nil {
		return nil, err
	}
	return c, nil
}

// validateTensors checks every tensor the forward will ask for, so a
// wiring mistake fails at assembly with the tensor named.
func (c *ds41Config) validateTensors(idx map[string]TensorInfo) error {
	H := uint64(c.Hidden)
	want := func(name string, dims ...uint64) error {
		t, ok := idx[name]
		if !ok {
			return fmt.Errorf("deepseek41: required tensor %s missing", name)
		}
		// GGUF dims may carry trailing 1s; compare trimmed.
		got := t.Dims
		for len(got) > len(dims) && got[len(got)-1] == 1 {
			got = got[:len(got)-1]
		}
		if len(got) != len(dims) {
			return fmt.Errorf("deepseek41: %s dims %v, want %v", name, t.Dims, dims)
		}
		for i := range dims {
			if got[i] != dims[i] {
				return fmt.Errorf("deepseek41: %s dims %v, want %v", name, t.Dims, dims)
			}
		}
		return nil
	}
	if err := want("output.weight", H, uint64(c.Vocab)); err != nil {
		return err
	}
	if err := want("output_norm.weight", H); err != nil {
		return err
	}
	qRows := uint64(c.NHead * c.HeadDim)
	groupIn := uint64(c.NHead / c.OutGroups * c.HeadDim)
	for i := 0; i < c.Layers; i++ {
		p := fmt.Sprintf("blk.%d.", i)
		for _, w := range []struct {
			name string
			dims []uint64
		}{
			{p + "attn_norm.weight", []uint64{H}},
			{p + "attn_q_a.weight", []uint64{H, uint64(c.QLora)}},
			{p + "attn_q_a_norm.weight", []uint64{uint64(c.QLora)}},
			{p + "attn_q_b.weight", []uint64{uint64(c.QLora), qRows}},
			{p + "attn_kv.weight", []uint64{H, uint64(c.HeadDim)}},
			{p + "attn_kv_a_norm.weight", []uint64{uint64(c.HeadDim)}},
			{p + "attn_output_a.weight", []uint64{groupIn, uint64(c.OutGroups * c.OutRank)}},
			{p + "attn_output_b.weight", []uint64{uint64(c.OutGroups * c.OutRank), H}},
			{p + "attn_sinks.weight", []uint64{uint64(c.NHead)}},
			{p + "hc_attn_fn.weight", []uint64{uint64(c.HC * c.Hidden), uint64(c.mixDim())}},
			{p + "hc_attn_base.weight", []uint64{uint64(c.mixDim())}},
			{p + "hc_attn_scale.weight", []uint64{3}},
			{p + "hc_ffn_fn.weight", []uint64{uint64(c.HC * c.Hidden), uint64(c.mixDim())}},
			{p + "hc_ffn_base.weight", []uint64{uint64(c.mixDim())}},
			{p + "hc_ffn_scale.weight", []uint64{3}},
			{p + "ffn_norm.weight", []uint64{H}},
			{p + "ffn_gate_inp.weight", []uint64{H, uint64(c.Experts)}},
			{p + "exp_probs_b.bias", []uint64{uint64(c.Experts)}},
			{p + "ffn_gate_exps.weight", []uint64{H, uint64(c.ExpertInter), uint64(c.Experts)}},
			{p + "ffn_up_exps.weight", []uint64{H, uint64(c.ExpertInter), uint64(c.Experts)}},
			{p + "ffn_down_exps.weight", []uint64{uint64(c.ExpertInter), H, uint64(c.Experts)}},
			{p + "ffn_gate_shexp.weight", []uint64{H, uint64(c.ExpertInter)}},
			{p + "ffn_up_shexp.weight", []uint64{H, uint64(c.ExpertInter)}},
			{p + "ffn_down_shexp.weight", []uint64{uint64(c.ExpertInter), H}},
		} {
			if err := want(w.name, w.dims...); err != nil {
				return err
			}
		}
		if c.IsKv[i] {
			if err := want(p+"attn_compressor_kv.weight", H, uint64(c.HeadDim)); err != nil {
				return err
			}
			if err := want(p+"attn_compressor_norm.weight", uint64(c.HeadDim)); err != nil {
				return err
			}
			if c.Ratio[i] > 1 {
				if err := want(p+"attn_compressor_gate.weight", H, uint64(c.HeadDim)); err != nil {
					return err
				}
			}
			if err := want(p+"indexer.attn_k.weight", uint64(c.HeadDim), uint64(c.IdxDim)); err != nil {
				return err
			}
			if err := want(p+"indexer.k_norm.weight", uint64(c.IdxDim)); err != nil {
				return err
			}
		}
		if c.IsIdx[i] {
			if err := want(p+"indexer.attn_q_b.weight", uint64(c.QLora), uint64(c.IdxHeads*c.IdxDim)); err != nil {
				return err
			}
			if err := want(p+"indexer.proj.weight", H, uint64(c.IdxHeads)); err != nil {
				return err
			}
		}
		if c.EngramIndex[i] >= 0 {
			if err := want(p+"engram_kv.weight", uint64(c.hashCols()*c.PLEDim), uint64(c.Hidden*(c.HC+1))); err != nil {
				return err
			}
			if err := want(p+"engram_gate.weight", H, uint64(c.HC)); err != nil {
				return err
			}
		}
	}
	return nil
}

// --- RoPE (interleaved pairs, tail of head) + YaRN --------------------------

// yarnFreqs returns the per-pair angular frequencies for a ropeDim-wide
// rotary tail. Plain RoPE: theta^(-2j/ropeDim). YaRN (DeepSeek's
// precompute_freqs_cis): pairs below the correction range keep their
// frequency, pairs above it are divided by factor, with a linear ramp
// between corr_dim(beta_fast) and corr_dim(beta_slow).
func yarnFreqs(ropeDim int, base, factor float64, origLen int, betaFast, betaSlow float64) []float64 {
	half := ropeDim / 2
	freqs := make([]float64, half)
	for j := 0; j < half; j++ {
		freqs[j] = math.Pow(base, -float64(2*j)/float64(ropeDim))
	}
	if factor == 1 || origLen <= 0 {
		return freqs
	}
	corrDim := func(rotations float64) float64 {
		return float64(ropeDim) * math.Log(float64(origLen)/(rotations*2*math.Pi)) /
			(2 * math.Log(base))
	}
	low := math.Floor(corrDim(betaFast))
	high := math.Ceil(corrDim(betaSlow))
	for j := 0; j < half; j++ {
		ramp := 0.0
		if high > low {
			ramp = (float64(j) - low) / (high - low)
		} else if float64(j) > low {
			ramp = 1
		}
		if ramp < 0 {
			ramp = 0
		} else if ramp > 1 {
			ramp = 1
		}
		smooth := 1 - ramp
		freqs[j] = freqs[j]/factor*(1-smooth) + freqs[j]*smooth
	}
	return freqs
}

// ropeTail rotates the last len(freqs)*2 values of x in place, as
// interleaved complex pairs (2j, 2j+1). inverse conjugates the rotation
// (attention output un-rotation).
func ropeTail(x []float32, pos int, freqs []float64, inverse bool) {
	off := len(x) - 2*len(freqs)
	if off < 0 {
		return
	}
	for j, f := range freqs {
		angle := float64(pos) * f
		c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
		if inverse {
			s = -s
		}
		a, b := x[off+2*j], x[off+2*j+1]
		x[off+2*j] = a*c - b*s
		x[off+2*j+1] = a*s + b*c
	}
}

// --- Hyper-connections -------------------------------------------------------

type hcMix struct {
	pre  []float32 // [hc] reading weights for the NEXT sublayer
	post []float32 // [hc] writing weights for this sublayer
	comb []float32 // [hc*hc] row-major, doubly stochastic-ish
}

// hcSplitSinkhorn splits raw mixes into pre/post/comb exactly as the
// reference kernel: pre = sigmoid(m*scale0+base)+eps,
// post = 2*sigmoid(m*scale1+base), comb = row-softmax(m*scale2+base)+eps
// then one column normalization and iters-1 row/column rounds, each
// dividing by sum+eps.
func hcSplitSinkhorn(mixes, scale, base []float32, hc, iters int, eps float32) hcMix {
	m := hcMix{pre: make([]float32, hc), post: make([]float32, hc), comb: make([]float32, hc*hc)}
	for j := 0; j < hc; j++ {
		m.pre[j] = sigmoid32(mixes[j]*scale[0]+base[j]) + eps
		m.post[j] = 2 * sigmoid32(mixes[hc+j]*scale[1]+base[hc+j])
		for k := 0; k < hc; k++ {
			i := 2*hc + j*hc + k
			m.comb[j*hc+k] = mixes[i]*scale[2] + base[i]
		}
	}
	for j := 0; j < hc; j++ {
		row := m.comb[j*hc : (j+1)*hc]
		maxv := row[0]
		for _, v := range row {
			if v > maxv {
				maxv = v
			}
		}
		var sum float32
		for k := range row {
			row[k] = float32(math.Exp(float64(row[k] - maxv)))
			sum += row[k]
		}
		for k := range row {
			row[k] = row[k]/sum + eps
		}
	}
	normCols := func() {
		for k := 0; k < hc; k++ {
			var sum float32
			for j := 0; j < hc; j++ {
				sum += m.comb[j*hc+k]
			}
			for j := 0; j < hc; j++ {
				m.comb[j*hc+k] /= sum + eps
			}
		}
	}
	normRows := func() {
		for j := 0; j < hc; j++ {
			var sum float32
			for k := 0; k < hc; k++ {
				sum += m.comb[j*hc+k]
			}
			for k := 0; k < hc; k++ {
				m.comb[j*hc+k] /= sum + eps
			}
		}
	}
	normCols()
	for i := 0; i < iters-1; i++ {
		normRows()
		normCols()
	}
	return m
}

// hcPre collapses streams [hc*hidden] with reading weights pre.
func hcPre(streams, pre []float32, hc, hidden int) []float32 {
	out := make([]float32, hidden)
	for j := 0; j < hc; j++ {
		s := streams[j*hidden : (j+1)*hidden]
		for i := range out {
			out[i] += pre[j] * s[i]
		}
	}
	return out
}

// hcPost expands sublayer output x back to streams:
// out[j] = post[j]*x + sum_i comb[i*hc+j] * residual[i]. Note the comb
// transpose: comb rows index the OLD stream, columns the new one.
func hcPost(x, residual, post, comb []float32, hc, hidden int) []float32 {
	out := make([]float32, hc*hidden)
	for j := 0; j < hc; j++ {
		dst := out[j*hidden : (j+1)*hidden]
		for i := range dst {
			dst[i] = post[j] * x[i]
		}
		for i := 0; i < hc; i++ {
			w := comb[i*hc+j]
			src := residual[i*hidden : (i+1)*hidden]
			for d := range dst {
				dst[d] += w * src[d]
			}
		}
	}
	return out
}

// --- Compressor / indexer selection -----------------------------------------

// compressorPool pools one complete group: per channel, softmax over
// the group's gate scores weights the values. values/gates are
// [ratio][dim] row-major. Ratio 1 is the identity (no gate tensor).
func compressorPool(values, gates []float32, ratio, dim int) []float32 {
	out := make([]float32, dim)
	if ratio == 1 {
		copy(out, values[:dim])
		return out
	}
	for ch := 0; ch < dim; ch++ {
		maxv := gates[ch]
		for u := 1; u < ratio; u++ {
			if g := gates[u*dim+ch]; g > maxv {
				maxv = g
			}
		}
		var sum, acc float64
		for u := 0; u < ratio; u++ {
			w := math.Exp(float64(gates[u*dim+ch] - maxv))
			sum += w
			acc += w * float64(values[u*dim+ch])
		}
		out[ch] = float32(acc / sum)
	}
	return out
}

// indexerScores scores every compressed row: sum over heads of
// weight[h] * relu(q[h] . key). q is [heads*dim], keys [n][dim].
func indexerScores(q, weights []float32, keys [][]float32, heads, dim int) []float32 {
	scores := make([]float32, len(keys))
	for j, key := range keys {
		var acc float64
		for h := 0; h < heads; h++ {
			qh := q[h*dim : (h+1)*dim]
			var dot float64
			for i := 0; i < dim; i++ {
				dot += float64(qh[i] * key[i])
			}
			if dot > 0 {
				acc += float64(weights[h]) * dot
			}
		}
		scores[j] = float32(acc)
	}
	return scores
}

// topKIndices returns the k highest-scored indices, ascending (the
// attention row order), ties broken by lower index. -Inf scores are
// never selected; fewer than k finite scores returns what exists.
func topKIndices(scores []float32, k int) []int {
	idx := make([]int, 0, len(scores))
	for i, s := range scores {
		if !math.IsInf(float64(s), -1) && !math.IsNaN(float64(s)) {
			idx = append(idx, i)
		}
	}
	sort.Slice(idx, func(a, b int) bool {
		if scores[idx[a]] != scores[idx[b]] {
			return scores[idx[a]] > scores[idx[b]]
		}
		return idx[a] < idx[b]
	})
	if len(idx) > k {
		idx = idx[:k]
	}
	sort.Ints(idx)
	return idx
}

// candidateBlocks max-pools scores into blocks and keeps the top
// topBlocks, always pinning the block holding the newest visible
// position. Returns a per-block keep mask.
func candidateBlocks(scores []float32, blockSize, topBlocks int) []bool {
	nBlocks := (len(scores) + blockSize - 1) / blockSize
	keep := make([]bool, nBlocks)
	if nBlocks == 0 {
		return keep
	}
	blockScore := make([]float32, nBlocks)
	for b := range blockScore {
		blockScore[b] = float32(math.Inf(-1))
		for i := b * blockSize; i < min((b+1)*blockSize, len(scores)); i++ {
			if scores[i] > blockScore[b] {
				blockScore[b] = scores[i]
			}
		}
	}
	for _, b := range topKIndices(blockScore, topBlocks) {
		keep[b] = true
	}
	keep[nBlocks-1] = true // newest visible block is pinned
	return keep
}

// --- Engram hash --------------------------------------------------------------

// engramRowIDs hashes the n-grams ending at the last position of
// history (compressed token ids, oldest first) for one engram layer.
// Missing lookback (sequence start) uses padCompressed, and once a
// lookback is missing every longer n-gram pads too.
func (c *ds41Config) engramRowIDs(layerIdx int, history []int) ([]int64, error) {
	if layerIdx < 0 || layerIdx >= len(c.EngramLayers) {
		return nil, fmt.Errorf("deepseek41: engram layer index %d", layerIdx)
	}
	if len(history) == 0 {
		return nil, fmt.Errorf("deepseek41: engram hash with empty history")
	}
	pad := c.TokenMap[c.PadToken]
	toks := make([]int64, c.NGram)
	blocked := false
	for shift := 0; shift < c.NGram; shift++ {
		pos := len(history) - 1 - shift
		if pos < 0 {
			blocked = true
		}
		if blocked {
			toks[shift] = pad
		} else {
			tok := history[pos]
			if tok < 0 || tok >= len(c.TokenMap) {
				return nil, fmt.Errorf("deepseek41: token %d outside engram token_map %d", tok, len(c.TokenMap))
			}
			toks[shift] = c.TokenMap[tok]
		}
	}
	ids := make([]int64, 0, c.hashCols())
	rolling := toks[0] * c.PLEMult[layerIdx*c.NGram]
	for i := 1; i < c.NGram; i++ {
		rolling ^= toks[i] * c.PLEMult[layerIdx*c.NGram+i]
		for h := 0; h < c.PLEHeads; h++ {
			col := layerIdx*c.hashCols() + (i-1)*c.PLEHeads + h
			ids = append(ids, c.PLEOffsets[col]+rolling%c.PLEVocab[col])
		}
	}
	return ids, nil
}

// engramGateApply adds gate[j]*value into stream j, where the gate is
// sigmoid(copysign(sqrt(max(|a|,1e-6)), a)) and a is the normalized
// dot of stream and key weighted elementwise by gateW [hc*hidden].
func engramGateApply(streams, key, value, gateW []float32, hc, hidden int, eps float32) {
	for j := 0; j < hc; j++ {
		s := streams[j*hidden : (j+1)*hidden]
		k := key[j*hidden : (j+1)*hidden]
		w := gateW[j*hidden : (j+1)*hidden]
		var msS, msK, dot float64
		for i := 0; i < hidden; i++ {
			msS += float64(s[i] * s[i])
			msK += float64(k[i] * k[i])
			dot += float64(s[i] * w[i] * k[i])
		}
		rstd := 1 / math.Sqrt(msS/float64(hidden)+float64(eps)) /
			math.Sqrt(msK/float64(hidden)+float64(eps))
		a := dot * rstd / math.Sqrt(float64(hidden))
		gate := sigmoid32(float32(math.Copysign(math.Sqrt(math.Max(math.Abs(a), 1e-6)), a)))
		for i := 0; i < hidden; i++ {
			s[i] += gate * value[i]
		}
	}
}

// --- Sparse latent attention --------------------------------------------------

// ds41Attention is one query token over shared KV rows (key == value):
// per head, softmax(q.row/sqrt(headDim)) with exp(sink) added to the
// denominator only. q is [nHead*headDim] already RoPE'd; rows are
// [headDim] latents. Output is [nHead*headDim], not yet un-rotated.
func ds41Attention(q []float32, rows [][]float32, sinks []float32, nHead, headDim int) []float32 {
	out := make([]float32, nHead*headDim)
	scale := 1 / math.Sqrt(float64(headDim))
	for h := 0; h < nHead; h++ {
		qh := q[h*headDim : (h+1)*headDim]
		scores := make([]float64, len(rows))
		maxv := float64(sinks[h])
		for j, row := range rows {
			var dot float64
			for i := 0; i < headDim; i++ {
				dot += float64(qh[i] * row[i])
			}
			scores[j] = dot * scale
			if scores[j] > maxv {
				maxv = scores[j]
			}
		}
		denom := math.Exp(float64(sinks[h]) - maxv)
		weights := make([]float64, len(rows))
		for j := range rows {
			weights[j] = math.Exp(scores[j] - maxv)
			denom += weights[j]
		}
		oh := out[h*headDim : (h+1)*headDim]
		for j, row := range rows {
			w := float32(weights[j] / denom)
			for i := 0; i < headDim; i++ {
				oh[i] += w * row[i]
			}
		}
	}
	return out
}

// --- Weight sources -----------------------------------------------------------

// ds41Source supplies matrices (quantized-resident when possible),
// vectors, and single rows (embedding / engram table / lm-head chunks).
type ds41Source interface {
	matrix(name string, rows, cols int) (weightMatrix, error)
	vector(name string, n int) ([]float32, error)
	rows(name string, start, count, cols int) ([]float32, error)
}

// ds41MatSpec is one deterministic (router-independent) matrix of a
// layer: everything the forward fetches except routed expert slices.
type ds41MatSpec struct {
	name       string
	rows, cols int
}

// layerMatrices lists a layer's deterministic matrices in forward use
// order. This is the prefetch set: while layer L computes, layer L+1's
// matrices stream from SSD/CDN into RAM, so the sequential per-matvec
// fetch (the cold-cache bottleneck: ~186MB and 200s+ per layer
// first-touch) overlaps compute instead of serialising with it.
func (c *ds41Config) layerMatrices(layer int) []ds41MatSpec {
	p := fmt.Sprintf("blk.%d.", layer)
	specs := []ds41MatSpec{}
	if c.EngramIndex[layer] >= 0 {
		specs = append(specs, ds41MatSpec{p + "engram_kv.weight",
			c.Hidden * (c.HC + 1), c.hashCols() * c.PLEDim})
	}
	specs = append(specs,
		ds41MatSpec{p + "hc_attn_fn.weight", c.mixDim(), c.HC * c.Hidden},
		ds41MatSpec{p + "attn_q_a.weight", c.QLora, c.Hidden},
		ds41MatSpec{p + "attn_q_b.weight", c.NHead * c.HeadDim, c.QLora},
		ds41MatSpec{p + "attn_kv.weight", c.HeadDim, c.Hidden},
	)
	if c.IsKv[layer] {
		specs = append(specs, ds41MatSpec{p + "attn_compressor_kv.weight", c.HeadDim, c.Hidden})
		if c.Ratio[layer] > 1 {
			specs = append(specs, ds41MatSpec{p + "attn_compressor_gate.weight", c.HeadDim, c.Hidden})
		}
		specs = append(specs, ds41MatSpec{p + "indexer.attn_k.weight", c.IdxDim, c.HeadDim})
	}
	if c.IsIdx[layer] {
		specs = append(specs,
			ds41MatSpec{p + "indexer.attn_q_b.weight", c.IdxHeads * c.IdxDim, c.QLora},
			ds41MatSpec{p + "indexer.proj.weight", c.IdxHeads, c.Hidden},
		)
	}
	specs = append(specs,
		ds41MatSpec{p + "attn_output_a.weight", c.OutGroups * c.OutRank,
			c.NHead / c.OutGroups * c.HeadDim},
		ds41MatSpec{p + "attn_output_b.weight", c.Hidden, c.OutGroups * c.OutRank},
		ds41MatSpec{p + "hc_ffn_fn.weight", c.mixDim(), c.HC * c.Hidden},
		ds41MatSpec{p + "ffn_gate_inp.weight", c.Experts, c.Hidden},
		ds41MatSpec{p + "ffn_gate_shexp.weight", c.ExpertInter, c.Hidden},
		ds41MatSpec{p + "ffn_up_shexp.weight", c.ExpertInter, c.Hidden},
		ds41MatSpec{p + "ffn_down_shexp.weight", c.Hidden, c.ExpertInter},
	)
	return specs
}

// ds41FetchStats accounts deterministic-matrix traffic: Bytes/Hits/
// Misses are SSD-cache vs CDN fetches, RamHits are served from the
// in-RAM prefetch cache with no fetch at all, FetchNs is wall time
// inside fetchTensorRaw (disk read or HTTP Range).
type ds41FetchStats struct {
	Bytes   int64
	Hits    int64
	Misses  int64
	RamHits int64
	FetchNs int64
}

type ds41CacheEntry struct {
	ready   chan struct{}
	w       weightMatrix
	err     error
	bytes   int64
	layer   int
	lastUse uint64
}

// shardDS41Source routes every load to the owning shard. Matrices go
// through a bounded in-RAM cache: prefetchLayer fills it ahead of
// compute, matrix() waits on an in-flight prefetch instead of
// refetching, and on-demand fetches insert too (a budget covering all
// 40 layers makes every later token fetch-free; a smaller budget
// still pipelines one layer ahead). Eviction is LRU but never drops
// the layer being prefetched (keepLayer), so a sequential layer scan
// cannot evict the prefetched next layer before it is used.
type shardDS41Source struct {
	set      *shardSet
	rowFetch map[string]func(start, count int) ([]float32, error)

	mu        sync.Mutex
	cache     map[string]*ds41CacheEntry
	cacheByte int64
	budget    int64 // <=0: no RAM cache, fetch every time (old behaviour)
	adaptive  bool
	keepLayer int
	clock     uint64
	stats     ds41FetchStats
	sem       chan struct{} // bounds concurrent prefetch fetches
}

func (s *shardDS41Source) fetchMatrix(name string, rows, cols int) (weightMatrix, error) {
	st, ok := s.set.tensor(name)
	if !ok {
		return weightMatrix{}, fmt.Errorf("tensor %s not in any shard", name)
	}
	start := time.Now()
	data, hit, err := s.set.fetchTensorRaw(name)
	s.mu.Lock()
	s.stats.Bytes += int64(len(data))
	s.stats.FetchNs += time.Since(start).Nanoseconds()
	if hit {
		s.stats.Hits++
	} else if err == nil {
		s.stats.Misses++
	}
	s.mu.Unlock()
	if err != nil {
		return weightMatrix{}, fmt.Errorf("%s: %w", name, err)
	}
	if q, qerr := newQuantMatrix(st.Tensor.Type, data, rows, cols); qerr == nil {
		return weightMatrix{q: q, rows: rows, cols: cols}, nil
	}
	vals, err := dequantTensor(st.Tensor, data)
	if err != nil {
		return weightMatrix{}, fmt.Errorf("%s: %w", name, err)
	}
	if len(vals) != rows*cols {
		return weightMatrix{}, fmt.Errorf("%s: %d values, want %dx%d", name, len(vals), rows, cols)
	}
	return weightMatrix{f32: vals, rows: rows, cols: cols}, nil
}

// finish publishes a fetched matrix into its cache entry and enforces
// the budget. A failed fetch removes the entry so the next caller
// retries instead of inheriting a poisoned prefetch.
func (s *shardDS41Source) finish(name string, e *ds41CacheEntry, w weightMatrix, err error) {
	s.mu.Lock()
	if err != nil {
		if s.cache[name] == e {
			delete(s.cache, name)
		}
		e.err = err
	} else {
		e.w = w
		e.bytes = int64(w.residentBytes())
		s.cacheByte += e.bytes
		s.evictLocked(e)
	}
	s.mu.Unlock()
	close(e.ready)
}

func (s *shardDS41Source) evictLocked(except *ds41CacheEntry) {
	budget := s.budget
	level := int32(0)
	if s.adaptive {
		level = nativeResources.level.Load()
		budget = resourceScaledBudget(budget, level)
	}
	for s.cacheByte > budget {
		var victimName string
		var victim *ds41CacheEntry
		for name, e := range s.cache {
			if e == except || (level == 0 && s.keepLayer >= 0 && e.layer == s.keepLayer) || e.bytes == 0 {
				continue // prefetched next layer / still in flight
			}
			select {
			case <-e.ready:
			default:
				continue
			}
			if victim == nil || e.lastUse < victim.lastUse {
				victimName, victim = name, e
			}
		}
		if victim == nil {
			return // only keepLayer/in-flight entries: allow over-budget
		}
		delete(s.cache, victimName)
		s.cacheByte -= victim.bytes
	}
}

func (s *shardDS41Source) matrix(name string, rows, cols int) (weightMatrix, error) {
	if s.budget <= 0 {
		return s.fetchMatrix(name, rows, cols)
	}
	s.mu.Lock()
	if s.cache == nil {
		s.cache = map[string]*ds41CacheEntry{}
	}
	s.evictLocked(nil)
	e, ok := s.cache[name]
	if !ok {
		e = &ds41CacheEntry{ready: make(chan struct{}), layer: -1}
		s.clock++
		e.lastUse = s.clock
		s.cache[name] = e
		s.mu.Unlock()
		w, err := s.fetchMatrix(name, rows, cols)
		s.finish(name, e, w, err)
		return w, err
	}
	s.clock++
	e.lastUse = s.clock
	s.mu.Unlock()
	<-e.ready
	if e.err != nil {
		return weightMatrix{}, e.err
	}
	if e.w.rows != rows || e.w.cols != cols {
		return weightMatrix{}, fmt.Errorf("%s: cached %dx%d, want %dx%d",
			name, e.w.rows, e.w.cols, rows, cols)
	}
	s.mu.Lock()
	s.stats.RamHits++
	s.mu.Unlock()
	return e.w, nil
}

// prefetch starts async fetches for specs not already cached. Errors
// surface when matrix() waits on the entry, exactly as an on-demand
// fetch error would.
func (s *shardDS41Source) prefetch(layer int, specs []ds41MatSpec) {
	if s.budget <= 0 {
		return
	}
	s.mu.Lock()
	if s.cache == nil {
		s.cache = map[string]*ds41CacheEntry{}
	}
	if s.sem == nil {
		s.sem = make(chan struct{}, fetchParallelWorkers())
	}
	s.keepLayer = layer
	type job struct {
		spec ds41MatSpec
		e    *ds41CacheEntry
	}
	var jobs []job
	for _, spec := range specs {
		if _, ok := s.cache[spec.name]; ok {
			continue
		}
		e := &ds41CacheEntry{ready: make(chan struct{}), layer: layer}
		s.clock++
		e.lastUse = s.clock
		s.cache[spec.name] = e
		jobs = append(jobs, job{spec, e})
	}
	s.mu.Unlock()
	for _, j := range jobs {
		go func(j job) {
			s.sem <- struct{}{}
			w, err := s.fetchMatrix(j.spec.name, j.spec.rows, j.spec.cols)
			<-s.sem
			s.finish(j.spec.name, j.e, w, err)
		}(j)
	}
}

// warmRows pulls row chunks of a tensor into the SSD cache via the
// raw row fetcher (same cache keys the dequantizing rows() path
// uses, no dequant CPU). Used to stream the 518MB LM head while the
// last layer computes instead of after it.
func (s *shardDS41Source) warmRows(name string, vocab, hidden, chunkRows int) {
	fetch, _, ok := s.set.tensorRawRowFetcher(name, hidden)
	if !ok {
		return
	}
	sem := make(chan struct{}, fetchParallelWorkers())
	var wg sync.WaitGroup
	for _, r := range lmHeadChunkRanges(vocab, chunkRows) {
		wg.Add(1)
		go func(start, count int) {
			defer wg.Done()
			sem <- struct{}{}
			_, _ = fetch(start, count) // errors surface on the real read
			<-sem
		}(r.start, r.count)
	}
	wg.Wait()
}

func (s *shardDS41Source) fetchStats() ds41FetchStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.stats
}

func (s *shardDS41Source) vector(name string, n int) ([]float32, error) {
	vals, _, err := s.set.loadTensor(name)
	if err != nil {
		return nil, err
	}
	if len(vals) != n {
		return nil, fmt.Errorf("%s: %d values, want %d", name, len(vals), n)
	}
	return vals, nil
}

func (s *shardDS41Source) rows(name string, start, count, cols int) ([]float32, error) {
	s.mu.Lock()
	if s.rowFetch == nil {
		s.rowFetch = map[string]func(int, int) ([]float32, error){}
	}
	fetch, ok := s.rowFetch[name]
	if !ok {
		var err error
		fetch, err = s.set.tensorRowFetcher(name, cols)
		if err != nil {
			s.mu.Unlock()
			return nil, err
		}
		s.rowFetch[name] = fetch
	}
	s.mu.Unlock()
	return fetch(start, count)
}

// memDS41Source serves float32 tensors from a map (tests).
type memDS41Source struct{ tensors map[string][]float32 }

func (s memDS41Source) matrix(name string, rows, cols int) (weightMatrix, error) {
	vals, ok := s.tensors[name]
	if !ok || len(vals) != rows*cols {
		return weightMatrix{}, fmt.Errorf("%s: %d values, want %dx%d", name, len(vals), rows, cols)
	}
	return weightMatrix{f32: vals, rows: rows, cols: cols}, nil
}

func (s memDS41Source) vector(name string, n int) ([]float32, error) {
	vals, ok := s.tensors[name]
	if !ok || len(vals) != n {
		return nil, fmt.Errorf("%s: %d values, want %d", name, len(vals), n)
	}
	return vals, nil
}

func (s memDS41Source) rows(name string, start, count, cols int) ([]float32, error) {
	vals, ok := s.tensors[name]
	if !ok || (start+count)*cols > len(vals) {
		return nil, fmt.Errorf("%s: rows [%d,%d) x %d beyond %d values", name, start, start+count, cols, len(vals))
	}
	return append([]float32(nil), vals[start*cols:(start+count)*cols]...), nil
}

// rowRangeMatvec dots rows [startRow, startRow+rows) of w with x
// (grouped output projection slices attn_output_a per group).
func rowRangeMatvec(w weightMatrix, startRow, rows int, x []float32) ([]float32, error) {
	if w.q != nil {
		info := ggmlTypes[w.q.typ]
		rowBytes := (w.q.cols / info.blockElems) * info.blockBytes
		sub, err := newQuantMatrix(w.q.typ,
			w.q.data[startRow*rowBytes:(startRow+rows)*rowBytes], rows, w.q.cols)
		if err != nil {
			return nil, err
		}
		return sub.matvec(x)
	}
	if w.f32 == nil || (startRow+rows)*w.cols > len(w.f32) {
		return nil, fmt.Errorf("weightMatrix rows [%d,%d) beyond %d values", startRow, startRow+rows, len(w.f32))
	}
	return matvecParallel(w.f32[startRow*w.cols:], x, rows, w.cols), nil
}

// clampedFFN is SwiGLU with the DeepSeek clamp over weightMatrices.
func clampedFFN(x []float32, gate, up, down weightMatrix, hidden, inter int, clamp float32) ([]float32, error) {
	g, err := gate.matvec(x, inter, hidden)
	if err != nil {
		return nil, err
	}
	u, err := up.matvec(x, inter, hidden)
	if err != nil {
		return nil, err
	}
	mid := make([]float32, inter)
	for i := range mid {
		mid[i] = swigluClampMid(g[i], u[i], clamp)
	}
	return down.matvec(mid, hidden, inter)
}

// --- Model --------------------------------------------------------------------

type ds41LayerWeights struct {
	attnNorm, qaNorm, kvNorm, sinks []float32
	hcAttnBase, hcAttnScale         []float32
	hcFfnBase, hcFfnScale           []float32
	ffnNorm, routerBias             []float32
	compNorm, idxKNorm              []float32
	engramGate                      []float32
}

type ds41Model struct {
	cfg      *ds41Config
	src      ds41Source
	experts  expertSource
	expCache *ds41ExpertCache                        // nil when experts are not RAM-cached (tests)
	onRoute  func(layer int, choices []ExpertChoice) // index learning/prefetch hook (index_wiring.go)
	// Small vectors are resident; matrices stream per layer per token.
	vecs         []ds41LayerWeights
	finalNorm    []float32
	headWarmOnce sync.Once // LM-head SSD warm launched at first token
	// freqs per regime, computed once.
	freqWindow []float64
	freqComp   []float64
	progress   bool
}

func newDS41Model(cfg *ds41Config, src ds41Source, experts expertSource) (*ds41Model, error) {
	if cfg == nil || src == nil || experts == nil {
		return nil, fmt.Errorf("deepseek41: nil config/source/experts")
	}
	m := &ds41Model{cfg: cfg, src: src, experts: experts,
		freqWindow: yarnFreqs(cfg.RopeDim, cfg.RopeBase, 1, 0, 0, 0),
		freqComp: yarnFreqs(cfg.RopeDim, cfg.CompressBase, cfg.YarnFactor,
			cfg.YarnOrigLen, cfg.YarnBetaFast, cfg.YarnBetaSlow),
		progress: os.Getenv("LIGHTLLAMA_PROGRESS") != "",
	}
	var err error
	if m.finalNorm, err = src.vector("output_norm.weight", cfg.Hidden); err != nil {
		return nil, err
	}
	m.vecs = make([]ds41LayerWeights, cfg.Layers)
	for i := 0; i < cfg.Layers; i++ {
		p := fmt.Sprintf("blk.%d.", i)
		v := &m.vecs[i]
		for _, f := range []struct {
			name string
			n    int
			dst  *[]float32
		}{
			{p + "attn_norm.weight", cfg.Hidden, &v.attnNorm},
			{p + "attn_q_a_norm.weight", cfg.QLora, &v.qaNorm},
			{p + "attn_kv_a_norm.weight", cfg.HeadDim, &v.kvNorm},
			{p + "attn_sinks.weight", cfg.NHead, &v.sinks},
			{p + "hc_attn_base.weight", cfg.mixDim(), &v.hcAttnBase},
			{p + "hc_attn_scale.weight", 3, &v.hcAttnScale},
			{p + "hc_ffn_base.weight", cfg.mixDim(), &v.hcFfnBase},
			{p + "hc_ffn_scale.weight", 3, &v.hcFfnScale},
			{p + "ffn_norm.weight", cfg.Hidden, &v.ffnNorm},
			{p + "exp_probs_b.bias", cfg.Experts, &v.routerBias},
		} {
			if *f.dst, err = src.vector(f.name, f.n); err != nil {
				return nil, err
			}
		}
		if cfg.IsKv[i] {
			if v.compNorm, err = src.vector(p+"attn_compressor_norm.weight", cfg.HeadDim); err != nil {
				return nil, err
			}
			if v.idxKNorm, err = src.vector(p+"indexer.k_norm.weight", cfg.IdxDim); err != nil {
				return nil, err
			}
		}
		if cfg.EngramIndex[i] >= 0 {
			if v.engramGate, err = src.vector(p+"engram_gate.weight", cfg.HC*cfg.Hidden); err != nil {
				return nil, err
			}
		}
	}
	return m, nil
}

// ds41CacheBudgetMB reads a MiB budget env var; unset/invalid keeps
// the default, 0 disables that RAM cache.
func ds41CacheBudgetMB(env string, defMB int64) int64 {
	return speedEnvMB(env, defMB)
}

// loadDS41ModelShards assembles from a merged shard set. No weight I/O
// beyond the small resident vectors. Deterministic matrices and
// routed experts get bounded RAM caches with next-layer prefetch
// (LIGHTLLAMA_DS41_CACHE_MB / LIGHTLLAMA_DS41_EXPERT_CACHE_MB, 0=off);
// budgets covering the whole model (~40 layers of deterministic
// matrices) make repeat tokens fetch-free.
func loadDS41ModelShards(set *shardSet) (*ds41Model, error) {
	if set == nil || set.Merged == nil {
		return nil, fmt.Errorf("deepseek41: nil shard set")
	}
	cfg, err := parseDS41Config(set.Merged)
	if err != nil {
		return nil, err
	}
	src := &shardDS41Source{set: set, keepLayer: -1,
		budget: ds41CacheBudgetMB("LIGHTLLAMA_DS41_CACHE_MB", 384),
		adaptive: automaticResourceBudget("LIGHTLLAMA_DS41_CACHE_MB")}
	startResourceCoordinator()
	experts := set.expertSource()
	var expCache *ds41ExpertCache
	if budget := ds41CacheBudgetMB("LIGHTLLAMA_DS41_EXPERT_CACHE_MB", 192); budget > 0 {
		expCache = newDS41ExpertCache(experts, budget)
		expCache.adaptive = automaticResourceBudget("LIGHTLLAMA_DS41_EXPERT_CACHE_MB")
		experts = expCache.source()
	}
	m, err := newDS41Model(cfg, src, experts)
	if err != nil {
		return nil, err
	}
	m.expCache = expCache
	m.onRoute = func(layer int, choices []ExpertChoice) {
		set.prefetchNextLayer(layer, choices)
	}
	return m, nil
}

// prefetchLayer starts streaming a layer's deterministic matrices and
// its predicted routed experts (previous token's choices) into RAM.
// Called for layer L+1 while layer L computes, and for layer 0 while
// the LM head runs, so fetch overlaps compute across the whole token.
func (m *ds41Model) prefetchLayer(layer int) {
	if layer < 0 || layer >= m.cfg.Layers {
		return
	}
	if s, ok := m.src.(*shardDS41Source); ok {
		s.prefetch(layer, m.cfg.layerMatrices(layer))
	}
	if m.expCache != nil {
		m.expCache.prefetchPredicted(layer)
	}
}

func (m *ds41Model) mat(name string, rows, cols int) (weightMatrix, error) {
	return m.src.matrix(name, rows, cols)
}

func (m *ds41Model) matvec(name string, rows, cols int, x []float32) ([]float32, error) {
	w, err := m.mat(name, rows, cols)
	if err != nil {
		return nil, err
	}
	return w.matvec(x, rows, cols)
}

// hcMixes derives pre/post/comb from the streams: mixes =
// hc_fn @ flatten(streams) / rms(flatten(streams)), then split/Sinkhorn.
func (m *ds41Model) hcMixes(streams []float32, layer int, attn bool) (hcMix, error) {
	cfg := m.cfg
	kind := "ffn"
	base, scale := m.vecs[layer].hcFfnBase, m.vecs[layer].hcFfnScale
	if attn {
		kind = "attn"
		base, scale = m.vecs[layer].hcAttnBase, m.vecs[layer].hcAttnScale
	}
	name := fmt.Sprintf("blk.%d.hc_%s_fn.weight", layer, kind)
	mixes, err := m.matvec(name, cfg.mixDim(), cfg.HC*cfg.Hidden, streams)
	if err != nil {
		return hcMix{}, err
	}
	var ms float64
	for _, v := range streams {
		ms += float64(v * v)
	}
	rsqrt := float32(1 / math.Sqrt(ms/float64(len(streams))+float64(cfg.Eps)))
	for i := range mixes {
		mixes[i] *= rsqrt
	}
	return hcSplitSinkhorn(mixes, scale, base, cfg.HC, cfg.HCIters, cfg.HCEps), nil
}

// --- Per-sequence state --------------------------------------------------------

type ds41CompCache struct {
	rows        [][]float32 // compressed latents, RoPE'd at group first pos
	indexKeys   [][]float32 // indexer keys, same order
	pendingKV   []float32   // ratio-2 first-of-pair projections
	pendingGate []float32
}

type ds41State struct {
	window     [][][]float32 // per layer, last Window latents
	comp       map[int]*ds41CompCache
	selection  []int  // latest indexer selection, this token
	candidates []bool // candidate block mask from CandSrc, this token
	history    []int  // token ids including current
}

func (m *ds41Model) newState() *ds41State {
	return &ds41State{
		window: make([][][]float32, m.cfg.Layers),
		comp:   map[int]*ds41CompCache{},
	}
}

func (s *ds41State) compCache(src int) *ds41CompCache {
	c, ok := s.comp[src]
	if !ok {
		c = &ds41CompCache{}
		s.comp[src] = c
	}
	return c
}

// --- Forward -------------------------------------------------------------------

// attention runs one layer's MLA for the current token. x is the
// attn_normed collapsed stream. Updates window/compressor/indexer state.
func (m *ds41Model) attention(layer int, x []float32, pos int, st *ds41State) ([]float32, error) {
	cfg := m.cfg
	p := fmt.Sprintf("blk.%d.", layer)
	freqs := m.freqWindow
	if cfg.Ratio[layer] > 0 {
		freqs = m.freqComp
	}
	qa, err := m.matvec(p+"attn_q_a.weight", cfg.QLora, cfg.Hidden, x)
	if err != nil {
		return nil, err
	}
	qr := rmsNorm(qa, m.vecs[layer].qaNorm, cfg.Eps)
	q, err := m.matvec(p+"attn_q_b.weight", cfg.NHead*cfg.HeadDim, cfg.QLora, qr)
	if err != nil {
		return nil, err
	}
	for h := 0; h < cfg.NHead; h++ {
		ropeTail(q[h*cfg.HeadDim:(h+1)*cfg.HeadDim], pos, freqs, false)
	}
	kvRaw, err := m.matvec(p+"attn_kv.weight", cfg.HeadDim, cfg.Hidden, x)
	if err != nil {
		return nil, err
	}
	kv := rmsNorm(kvRaw, m.vecs[layer].kvNorm, cfg.Eps)
	ropeTail(kv, pos, freqs, false)
	win := append(st.window[layer], kv)
	if len(win) > cfg.Window {
		win = win[len(win)-cfg.Window:]
	}
	st.window[layer] = win

	var selected []int
	var comp *ds41CompCache
	if cfg.Ratio[layer] > 0 {
		if cfg.IsKv[layer] {
			if err := m.compress(layer, x, pos, st); err != nil {
				return nil, err
			}
		}
		comp = st.compCache(cfg.KvSrc[layer])
		if cfg.IsIdx[layer] {
			sel, err := m.indexSelect(layer, x, qr, pos, comp, st)
			if err != nil {
				return nil, err
			}
			st.selection = sel
		}
		selected = st.selection
		if selected == nil && len(comp.rows) > 0 {
			return nil, fmt.Errorf("deepseek41: layer %d has compressed rows but no indexer selection", layer)
		}
	}
	rows := make([][]float32, 0, len(win)+len(selected))
	rows = append(rows, win...)
	for _, j := range selected {
		if j < 0 || j >= len(comp.rows) {
			return nil, fmt.Errorf("deepseek41: layer %d selection %d outside %d compressed rows", layer, j, len(comp.rows))
		}
		rows = append(rows, comp.rows[j])
	}
	o := ds41Attention(q, rows, m.vecs[layer].sinks, cfg.NHead, cfg.HeadDim)
	for h := 0; h < cfg.NHead; h++ {
		ropeTail(o[h*cfg.HeadDim:(h+1)*cfg.HeadDim], pos, freqs, true)
	}
	// Grouped output: per group, (heads/groups*headDim) -> rank, then
	// concat -> hidden.
	woA, err := m.mat(p+"attn_output_a.weight", cfg.OutGroups*cfg.OutRank,
		cfg.NHead/cfg.OutGroups*cfg.HeadDim)
	if err != nil {
		return nil, err
	}
	groupIn := cfg.NHead / cfg.OutGroups * cfg.HeadDim
	grouped := make([]float32, 0, cfg.OutGroups*cfg.OutRank)
	for g := 0; g < cfg.OutGroups; g++ {
		part, err := rowRangeMatvec(woA, g*cfg.OutRank, cfg.OutRank, o[g*groupIn:(g+1)*groupIn])
		if err != nil {
			return nil, fmt.Errorf("%sattn_output_a.weight group %d: %w", p, g, err)
		}
		grouped = append(grouped, part...)
	}
	return m.matvec(p+"attn_output_b.weight", cfg.Hidden, cfg.OutGroups*cfg.OutRank, grouped)
}

// compress produces one compressed latent + indexer key when the
// current token completes a group (ratio 1: every token).
func (m *ds41Model) compress(layer int, x []float32, pos int, st *ds41State) error {
	cfg := m.cfg
	p := fmt.Sprintf("blk.%d.", layer)
	ratio := cfg.Ratio[layer]
	values, err := m.matvec(p+"attn_compressor_kv.weight", cfg.HeadDim, cfg.Hidden, x)
	if err != nil {
		return err
	}
	comp := st.compCache(layer)
	var pooled []float32
	groupPos := pos
	if ratio == 1 {
		pooled = values
	} else {
		gates, err := m.matvec(p+"attn_compressor_gate.weight", cfg.HeadDim, cfg.Hidden, x)
		if err != nil {
			return err
		}
		if pos%ratio != ratio-1 {
			comp.pendingKV, comp.pendingGate = values, gates
			return nil // group incomplete: nothing becomes visible yet
		}
		if comp.pendingKV == nil {
			return fmt.Errorf("deepseek41: layer %d compressor group at pos %d without first token", layer, pos)
		}
		pooled = compressorPool(
			append(append([]float32(nil), comp.pendingKV...), values...),
			append(append([]float32(nil), comp.pendingGate...), gates...),
			ratio, cfg.HeadDim)
		comp.pendingKV, comp.pendingGate = nil, nil
		groupPos = pos - ratio + 1
	}
	latent := rmsNorm(pooled, m.vecs[layer].compNorm, cfg.Eps)
	// Indexer key from the RoPE-free latent, then RoPE both.
	ikRaw, err := m.matvec(p+"indexer.attn_k.weight", cfg.IdxDim, cfg.HeadDim, latent)
	if err != nil {
		return err
	}
	ik := rmsNorm(ikRaw, m.vecs[layer].idxKNorm, cfg.Eps)
	ropeTail(ik, groupPos, m.freqComp, false)
	row := append([]float32(nil), latent...)
	ropeTail(row, groupPos, m.freqComp, false)
	comp.rows = append(comp.rows, row)
	comp.indexKeys = append(comp.indexKeys, ik)
	return nil
}

// indexSelect scores compressed rows and returns the top-k selection.
// The candidate source also publishes its candidate block mask; later
// index sources restrict their scoring to those blocks.
func (m *ds41Model) indexSelect(layer int, x, qr []float32, pos int, comp *ds41CompCache, st *ds41State) ([]int, error) {
	cfg := m.cfg
	p := fmt.Sprintf("blk.%d.", layer)
	if len(comp.indexKeys) == 0 {
		return nil, nil
	}
	q, err := m.matvec(p+"indexer.attn_q_b.weight", cfg.IdxHeads*cfg.IdxDim, cfg.QLora, qr)
	if err != nil {
		return nil, err
	}
	for h := 0; h < cfg.IdxHeads; h++ {
		ropeTail(q[h*cfg.IdxDim:(h+1)*cfg.IdxDim], pos, m.freqComp, false)
	}
	weights, err := m.matvec(p+"indexer.proj.weight", cfg.IdxHeads, cfg.Hidden, x)
	if err != nil {
		return nil, err
	}
	scale := float32(1 / math.Sqrt(float64(cfg.IdxDim)) / math.Sqrt(float64(cfg.IdxHeads)))
	for i := range weights {
		weights[i] *= scale
	}
	scores := indexerScores(q, weights, comp.indexKeys, cfg.IdxHeads, cfg.IdxDim)
	if layer == cfg.CandSrc {
		st.candidates = candidateBlocks(scores, cfg.CandBlockSize, cfg.CandBlocks)
	} else if cfg.CandSrc >= 0 && layer > cfg.CandSrc && st.candidates != nil {
		for j := range scores {
			if b := j / cfg.CandBlockSize; b >= len(st.candidates) || !st.candidates[b] {
				scores[j] = float32(math.Inf(-1))
			}
		}
	}
	return topKIndices(scores, cfg.IdxTopK), nil
}

// engram applies the n-gram memory write for one engram layer.
func (m *ds41Model) engram(layer int, streams []float32, st *ds41State) error {
	cfg := m.cfg
	ids, err := cfg.engramRowIDs(cfg.EngramIndex[layer], st.history)
	if err != nil {
		return err
	}
	rows := make([][]float32, len(ids))
	errs := make([]error, len(ids))
	var wg sync.WaitGroup
	sem := make(chan struct{}, 8)
	for i, id := range ids {
		wg.Add(1)
		go func(i int, id int64) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			rows[i], errs[i] = m.src.rows("per_layer_token_embd.weight", int(id), 1, cfg.PLEDim)
		}(i, id)
	}
	wg.Wait()
	e := make([]float32, 0, len(ids)*cfg.PLEDim)
	for i := range ids {
		if errs[i] != nil {
			return fmt.Errorf("deepseek41: engram row %d: %w", ids[i], errs[i])
		}
		if len(rows[i]) != cfg.PLEDim {
			return fmt.Errorf("deepseek41: engram row %d has %d values, want %d", ids[i], len(rows[i]), cfg.PLEDim)
		}
		e = append(e, rows[i]...)
	}
	kv, err := m.matvec(fmt.Sprintf("blk.%d.engram_kv.weight", layer),
		cfg.Hidden*(cfg.HC+1), cfg.hashCols()*cfg.PLEDim, e)
	if err != nil {
		return err
	}
	engramGateApply(streams, kv[:cfg.HC*cfg.Hidden], kv[cfg.HC*cfg.Hidden:],
		m.vecs[layer].engramGate, cfg.HC, cfg.Hidden, cfg.Eps)
	return nil
}

// moe runs routed (sqrtsoftplus, clamped) + shared (clamped) experts.
func (m *ds41Model) moe(layer int, x []float32) ([]float32, []ExpertChoice, fetchStats, error) {
	cfg := m.cfg
	p := fmt.Sprintf("blk.%d.", layer)
	var stats fetchStats
	logits, err := m.matvec(p+"ffn_gate_inp.weight", cfg.Experts, cfg.Hidden, x)
	if err != nil {
		return nil, nil, stats, err
	}
	choices := moeRoute(logits, routerConfig{
		Mode: "sqrtsoftplus", Renorm: true, Scale: cfg.RouterScale,
		Bias: m.vecs[layer].routerBias, RenormEps: 1e-20, Clamp: cfg.ClampExp[layer],
	}, cfg.TopK)
	recordExpertTrace(layer, choices)
	if m.onRoute != nil {
		// Persistent index: record routing into ML/usage learners,
		// EV-gated next-layer SSD prefetch + retention pricing.
		m.onRoute(layer, choices)
	}
	if m.expCache != nil {
		m.expCache.record(layer, choices)
		// Schedule next layer's predicted experts now, at route
		// time, so they overlap this layer's expert fetch+compute
		// as well as the next attention block. prefetchLayer at
		// the next layer would do this anyway; prefetchPredicted
		// is idempotent (existing entries are skipped) and its
		// semaphore bounds concurrency, so the early call only
		// moves the start time.
		if layer+1 < cfg.Layers {
			m.expCache.prefetchPredicted(layer + 1)
		}
	}
	type result struct {
		out   []float32
		stats fetchStats
		err   error
	}
	// The shared expert is deterministic: fetch+compute it
	// concurrently with the routed experts instead of after them.
	// Cold, routed fetch dominates and the shared expert hides under
	// it; warm, total work is unchanged. Addition order below is
	// unchanged, so results are bit-identical.
	type sharedResult struct {
		out []float32
		err error
	}
	sharedCh := make(chan sharedResult, 1)
	go func() {
		sg, err := m.mat(p+"ffn_gate_shexp.weight", cfg.ExpertInter, cfg.Hidden)
		if err != nil {
			sharedCh <- sharedResult{nil, err}
			return
		}
		su, err := m.mat(p+"ffn_up_shexp.weight", cfg.ExpertInter, cfg.Hidden)
		if err != nil {
			sharedCh <- sharedResult{nil, err}
			return
		}
		sd, err := m.mat(p+"ffn_down_shexp.weight", cfg.Hidden, cfg.ExpertInter)
		if err != nil {
			sharedCh <- sharedResult{nil, err}
			return
		}
		out, err := clampedFFN(x, sg, su, sd, cfg.Hidden, cfg.ExpertInter, cfg.ClampShexp[layer])
		sharedCh <- sharedResult{out, err}
	}()
	results := make([]result, len(choices))
	var wg sync.WaitGroup
	for i, c := range choices {
		wg.Add(1)
		go func(i int, c ExpertChoice) {
			defer wg.Done()
			w, st, err := m.experts(layer, c.Expert)
			results[i].stats = st
			if err != nil {
				results[i].err = fmt.Errorf("layer %d expert %d: %w", layer, c.Expert, err)
				return
			}
			if w.Hidden != cfg.Hidden || !w.shapesOK() {
				results[i].err = fmt.Errorf("layer %d expert %d: bad shapes hidden=%d inter=%d", layer, c.Expert, w.Hidden, w.Inter)
				return
			}
			gate, up, down := expertMatrices(w)
			results[i].out, results[i].err = clampedFFN(x, gate, up, down,
				cfg.Hidden, cfg.ExpertInter, cfg.ClampExp[layer])
		}(i, c)
	}
	wg.Wait()
	shared := <-sharedCh
	out := make([]float32, cfg.Hidden)
	for i, c := range choices {
		stats.add(results[i].stats)
		if results[i].err != nil {
			return nil, choices, stats, results[i].err
		}
		for j := range out {
			out[j] += c.Weight * results[i].out[j]
		}
	}
	if shared.err != nil {
		return nil, choices, stats, shared.err
	}
	for j := range out {
		out[j] += shared.out[j]
	}
	return out, choices, stats, nil
}

// --- Expert RAM cache + prediction -------------------------------------------
//
// Routed experts are the one fetch the router decides at the last
// moment, but top-6 choices repeat heavily across adjacent tokens.
// This wrapper caches expert slices in RAM (bounded, LRU) and
// prefetches, during layer L, the experts layer L+1 chose on the
// previous token. A misprediction costs a wasted fetch that stays
// cached for later tokens; a hit removes the fetch from the critical
// path entirely. Stats report RAM hits vs real fetches.

type ds41ExpertEntry struct {
	ready   chan struct{}
	w       expertFFNWeights
	stats   fetchStats
	err     error
	bytes   int64
	lastUse uint64
	staged bool
	demands uint16
}

type ds41ExpertCache struct {
	inner  expertSource
	residentLoader expertSource
 gpuStage func(expertFFNWeights,time.Time)
 gpuDeadline func(int)time.Time
	stagedBytes int64
	stagePending map[[2]int]bool
 stageFlights map[[2]int]*expertStageFlight
	stageKeys map[int]map[int]bool
	stageEpoch map[int]uint64
	stageUsed, stageLost int64
	stageGateCalls uint64
	budget int64
	adaptive bool
	sem    chan struct{}

	mu       sync.Mutex
	entries  map[[2]int]*ds41ExpertEntry
	bytes    int64
	clock    uint64
	last     map[int][]int // layer -> expert ids chosen last token
	ramHits  int64
	fetched  int64
	prefetch int64
}

func expertWeightsBytes(w expertFFNWeights) int64 {
	if w.quantized() {
		return int64(w.QGate.residentBytes() + w.QUp.residentBytes() + w.QDown.residentBytes())
	}
	return int64((len(w.Gate) + len(w.Up) + len(w.Down)) * 4)
}

func newDS41ExpertCache(inner expertSource, budget int64) *ds41ExpertCache {
	return &ds41ExpertCache{inner: inner, budget: budget,
		sem: make(chan struct{}, min(8, fetchParallelWorkers())), entries: map[[2]int]*ds41ExpertEntry{},
		last: map[int][]int{}}
}

// get returns the entry for (layer, expert), creating it if absent.
// created=true means the caller owns the fetch.
func (c *ds41ExpertCache) get(layer, expert int) (*ds41ExpertEntry, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.evictLocked(nil)
	key := [2]int{layer, expert}
	e, ok := c.entries[key]
	if ok {
		c.clock++
		e.lastUse = c.clock
		if e.demands<65535 {e.demands++}
		if e.staged { e.staged=false; c.stagedBytes-=e.bytes; delete(c.stageKeys[layer],expert); c.stageUsed++; c.decayStageFeedbackLocked(); expertStageUsed.Add(1) }
		return e, false
	}
	e = &ds41ExpertEntry{ready: make(chan struct{}),demands:1}
	c.clock++
	e.lastUse = c.clock
	c.entries[key] = e
	return e, true
}

func (c *ds41ExpertCache) fill(layer, expert int, e *ds41ExpertEntry) {
	var w expertFFNWeights
 var stats fetchStats
 var err error
 if staged,st,ok:=c.joinExpertStage(layer,expert);ok {w,stats=staged,st}else{w,stats,err=c.inner(layer,expert)}
 c.mu.Lock()
	if err != nil {
		if c.entries[[2]int{layer, expert}] == e {
			delete(c.entries, [2]int{layer, expert})
		}
		e.err = err
	} else {
		e.w, e.stats = w, stats
		e.bytes = expertWeightsBytes(w)
		c.bytes += e.bytes
		c.fetched++
		c.evictLocked(e)
	}
	c.mu.Unlock()
	close(e.ready)
}

func (c *ds41ExpertCache) evictLocked(except *ds41ExpertEntry) {
	budget := c.budget
	if c.adaptive {
		budget = resourceScaledBudget(budget, nativeResources.level.Load())
	}
	for c.bytes > budget {
		var victimKey [2]int
		var victim *ds41ExpertEntry
		for k, cand := range c.entries {
			if cand == except || cand.bytes == 0 {
				continue
			}
			select {
			case <-cand.ready:
			default:
				continue
			}
			if victim == nil || (cand.staged && !victim.staged) || (cand.staged == victim.staged && cand.lastUse < victim.lastUse) {
				victimKey, victim = k, cand
			}
		}
		if victim == nil {
			break
		}
		delete(c.entries, victimKey)
		c.bytes -= victim.bytes
		if victim.staged { c.dropStageLocked(victimKey,victim) }
	}
}

func (c *ds41ExpertCache) source() expertSource {
	return func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		e, created := c.get(layer, expert)
		if created {
			c.fill(layer, expert, e)
		}
		<-e.ready
		if e.err != nil {
			return expertFFNWeights{}, e.stats, e.err
		}
		if !created {
			c.mu.Lock()
			c.ramHits++
			c.mu.Unlock()
			// Served from RAM: no slices fetched this call.
			return e.w, fetchStats{}, nil
		}
		return e.w, e.stats, nil
	}
}

// record stores a layer's choices as next token's prediction.
func (c *ds41ExpertCache) record(layer int, choices []ExpertChoice) {
	ids := make([]int, len(choices))
	for i, ch := range choices {
		ids[i] = ch.Expert
	}
	c.mu.Lock()
	c.last[layer] = ids
	c.mu.Unlock()
}

// Speculative residency uses its own adaptive share of the expert
// cache. Learn from real use vs discard; confirmed weights are preferentially
// retained and only old, infrequently used weights can be replaced.
func (c *ds41ExpertCache) stageLimitLocked(budget int64) int64 {
	if !speedEnvEnabled("LIGHTLLAMA_ADAPTIVE_EXPERT_RESIDENCY") {return budget/4}
	total:=c.stageUsed+c.stageLost
	if total<32 {return budget/16}
	precision:=float64(c.stageUsed)/float64(total)
	switch {case precision>=0.65:return budget/4;case precision>=0.40:return budget/8;case precision>=0.20:return budget/16;default:return budget/32}
}
func (c *ds41ExpertCache) dropStageLocked(key [2]int,e *ds41ExpertEntry) {
	c.stagedBytes-=e.bytes
	delete(c.stageKeys[key[0]],key[1])
	c.stageLost++
	expertStageDropped.Add(1)
	c.decayStageFeedbackLocked()
}

// Count not only speculative entries that miss their router, but also
// slow/failed reads that never become resident. In a long prefill these
// were previously invisible to adaptation and could waste nearly every
// host staging request. Periodic probes can recover when locality changes.
func (c *ds41ExpertCache) decayStageFeedbackLocked() {
	if c.stageUsed+c.stageLost>=512 {c.stageUsed/=2;c.stageLost/=2}
}
func (c *ds41ExpertCache) stageProbeAllowedLocked() bool {
	if !speedEnvEnabled("LIGHTLLAMA_STAGE_PROBE") {return true}
	c.stageGateCalls++
	total:=c.stageUsed+c.stageLost
	if total<32 {return true}
	if c.stageUsed*10<total {return c.stageGateCalls%16==0}
	if c.stageUsed*5<total {return c.stageGateCalls%4==0}
	return true
}
var stageProbeSkipped atomic.Int64

// At the exact router decision, release unused speculative weights of this
// layer immediately. An outstanding read for this epoch cannot be admitted
// after the layer has already routed. True demand still loads normally.
func (c *ds41ExpertCache) finishSpeculation(layer int,choices [][]ExpertChoice) {
	if c.residentLoader==nil {return}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.stageEpoch==nil {c.stageEpoch=map[int]uint64{}}
	c.stageEpoch[layer]++
	if len(c.stageKeys[layer])==0 {return}
	actual:=map[int]bool{}
	for _,cs:=range choices {for _,ch:=range cs {actual[ch.Expert]=true}}
	for id:=range c.stageKeys[layer] {
		if actual[id] {continue}
		key:=[2]int{layer,id}
		e:=c.entries[key]
		if e==nil || !e.staged {delete(c.stageKeys[layer],id);continue}
		delete(c.entries,key);c.bytes-=e.bytes;c.dropStageLocked(key,e)
	}
}

// A speculative admission can reclaim one genuinely cold confirmed expert,
// but not a hot one, a pending read or more bytes than it needs. The actual
// demand path is unaffected by this heuristic.
func (c *ds41ExpertCache) stageVictimLocked(need int64) ([2]int,*ds41ExpertEntry) {
	var key [2]int
	var victim *ds41ExpertEntry
	if !speedEnvEnabled("LIGHTLLAMA_ADAPTIVE_EXPERT_RESIDENCY") {return key,nil}
 // When local staging is not paying off, avoid scanning the whole
 // cache or reclaiming confirmed weights on behalf of predictions.
 // A sparse probe allows the policy to recover as workload changes.
 total:=c.stageUsed+c.stageLost
 if speedEnvEnabled("LIGHTLLAMA_STAGE_PROBE") && total>=32 && c.stageUsed*5<total && c.stageGateCalls%128!=0 {return key,nil}
	for k,e:=range c.entries {
		if e.staged || e.bytes<need || c.clock-e.lastUse<384 {continue}
		if e.demands>2 && c.clock-e.lastUse<1536 {continue}
		select {case <-e.ready:default:continue}
		if victim==nil || e.lastUse<victim.lastUse {key,victim=k,e}
	}
	return key,victim
}

// stagePredicted prepares only locally available weights. It never blocks
// demand or starts a CDN fetch. Only cold confirmed entries may be reclaimed.
func (c *ds41ExpertCache) stagePredicted(layer int, ids []int) {
	if c.residentLoader == nil || nativeResources.level.Load() > 0 { return }
	c.mu.Lock();allow:=c.stageProbeAllowedLocked();c.mu.Unlock()
	if !allow {stageProbeSkipped.Add(int64(len(ids)));return}
	for _, id := range ids {
  key := [2]int{layer,id}
  var deadline time.Time
  if c.gpuDeadline!=nil {deadline=c.gpuDeadline(layer)}
  c.mu.Lock()
  existing:=c.entries[key]
  exists:=existing!=nil||c.stagePending[key]
  if exists {
   var w expertFFNWeights
   if existing!=nil && !deadline.IsZero(){select{case <-existing.ready:if existing.err==nil{w=existing.w};default:}}
   c.mu.Unlock()
   if w.quantized()&&c.gpuStage!=nil{c.gpuStage(w,deadline)}
   continue
  }
		room := c.stagedBytes < c.stageLimitLocked(c.budget)
		if room && c.bytes>=c.budget {_,victim:=c.stageVictimLocked(1);room=victim!=nil}
		c.mu.Unlock()
		if !room { continue }
		select { case c.sem <- struct{}{}: default: return }
		c.mu.Lock()
		if c.stagePending==nil { c.stagePending=map[[2]int]bool{} }
		if c.stagePending[key] || c.entries[key]!=nil { c.mu.Unlock(); <-c.sem; continue }
		c.stagePending[key]=true
  if c.stageFlights==nil {c.stageFlights=make(map[[2]int]*expertStageFlight)}
  flight:=&expertStageFlight{done:make(chan struct{})};c.stageFlights[key]=flight
		epoch:=c.stageEpoch[layer]
		c.mu.Unlock()
		expertStageRequests.Add(1)
  go func(key [2]int,epoch uint64,flight *expertStageFlight,deadline time.Time) {
			defer func(){ c.mu.Lock(); delete(c.stagePending,key); delete(c.stageFlights,key); c.mu.Unlock(); <-c.sem }()
			w, st, err := c.residentLoader(key[0],key[1])
   flight.w,flight.stats,flight.err=w,st,err;close(flight.done)
			if err != nil { c.mu.Lock();c.stageLost++;c.decayStageFeedbackLocked();c.mu.Unlock();expertStageMisses.Add(1); return }
			size := expertWeightsBytes(w)
			c.mu.Lock()
   admitted:=false
   defer func(){c.mu.Unlock();if admitted&&c.gpuStage!=nil&&!deadline.IsZero(){c.gpuStage(w,deadline)}}()
			budget := c.budget
			if c.adaptive { budget=resourceScaledBudget(budget,nativeResources.level.Load()) }
			if c.entries[key]!=nil || size<=0 || c.stageEpoch[key[0]]!=epoch || c.stagedBytes+size>c.stageLimitLocked(budget) || nativeResources.level.Load()>0 {
				c.stageLost++;c.decayStageFeedbackLocked();expertStageDropped.Add(1); return
			}
			if need:=c.bytes+size-budget;need>0 {
				victimKey,victim:=c.stageVictimLocked(need)
				if victim==nil {c.stageLost++;c.decayStageFeedbackLocked();expertStageDropped.Add(1);return}
				delete(c.entries,victimKey);c.bytes-=victim.bytes
			}
			e := &ds41ExpertEntry{w:w,bytes:size,ready:make(chan struct{}),staged:true}
			close(e.ready)
			c.clock++; e.lastUse=c.clock
			c.entries[key]=e
			if c.stageKeys==nil {c.stageKeys=map[int]map[int]bool{}}
			if c.stageKeys[key[0]]==nil {c.stageKeys[key[0]]=map[int]bool{}}
			c.stageKeys[key[0]][key[1]]=true
			c.bytes+=size; c.stagedBytes+=size
   admitted=true
			expertStageReady.Add(1)
		}(key,epoch,flight,deadline)
	}
}

// prefetchPredicted async-fetches the experts this layer chose on the
// previous token (no-op before the first token completes the layer).
func (c *ds41ExpertCache) prefetchPredicted(layer int) {
	if c.adaptive && nativeResources.level.Load() >= 2 {
		return
	}
	c.mu.Lock()
	ids := append([]int(nil), c.last[layer]...)
	c.mu.Unlock()
	if c.residentLoader != nil { c.stagePredicted(layer,ids); return }
	for _, id := range ids {
		// A predicted expert may not reserve a cache entry if all
		// speculation workers are busy. Demand has its own path.
		select {
		case c.sem <- struct{}{}:
		default:
			return
		}
		e, created := c.get(layer, id)
		if !created {
			<-c.sem
			continue
		}
		c.mu.Lock()
		c.prefetch++
		c.mu.Unlock()
		go func(id int, e *ds41ExpertEntry) {
			defer func() { <-c.sem }()
			c.fill(layer, id, e)
		}(id, e)
	}
}

func (c *ds41ExpertCache) statsLine() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return fmt.Sprintf("expert_ram_hits=%d expert_fetched=%d expert_prefetched=%d expert_cache_mb=%.1f",
		c.ramHits, c.fetched, c.prefetch, float64(c.bytes)/(1<<20))
}

// expertMatrices views expert weights as weightMatrices either form.
func expertMatrices(w expertFFNWeights) (gate, up, down weightMatrix) {
	if w.quantized() {
		return *w.QGate, *w.QUp, *w.QDown
	}
	return weightMatrix{f32: w.Gate, rows: w.Inter, cols: w.Hidden},
		weightMatrix{f32: w.Up, rows: w.Inter, cols: w.Hidden},
		weightMatrix{f32: w.Down, rows: w.Hidden, cols: w.Inter}
}

// layerForward runs one layer: [engram] -> HC -> attention -> HC ->
// MoE -> HC, threading the lagged pre-mix. Split out of forwardToken
// so a bench can time single layers against the real shards.
func (m *ds41Model) layerForward(layer int, streams, preMix []float32, pos int, st *ds41State) ([]float32, []float32, fetchStats, error) {
	cfg := m.cfg
	var stats fetchStats
	start := time.Now()
	if cfg.EngramIndex[layer] >= 0 {
		if err := m.engram(layer, streams, st); err != nil {
			return nil, nil, stats, fmt.Errorf("layer %d engram: %w", layer, err)
		}
	}
	attnMix, err := m.hcMixes(streams, layer, true)
	if err != nil {
		return nil, nil, stats, fmt.Errorf("layer %d: %w", layer, err)
	}
	x := rmsNorm(hcPre(streams, preMix, cfg.HC, cfg.Hidden), m.vecs[layer].attnNorm, cfg.Eps)
	attnOut, err := m.attention(layer, x, pos, st)
	if err != nil {
		return nil, nil, stats, fmt.Errorf("layer %d attention: %w", layer, err)
	}
	attnDone := time.Now()
	streams = hcPost(attnOut, streams, attnMix.post, attnMix.comb, cfg.HC, cfg.Hidden)
	ffnMix, err := m.hcMixes(streams, layer, false)
	if err != nil {
		return nil, nil, stats, fmt.Errorf("layer %d: %w", layer, err)
	}
	y := rmsNorm(hcPre(streams, attnMix.pre, cfg.HC, cfg.Hidden), m.vecs[layer].ffnNorm, cfg.Eps)
	moeOut, _, mstats, err := m.moe(layer, y)
	stats.add(mstats)
	if err != nil {
		return nil, nil, stats, fmt.Errorf("layer %d moe: %w", layer, err)
	}
	streams = hcPost(moeOut, streams, ffnMix.post, ffnMix.comb, cfg.HC, cfg.Hidden)
	if m.progress && !techLogsSuppressed.Load() {
		srcStats := ""
		if s, ok := m.src.(*shardDS41Source); ok {
			fs := s.fetchStats()
			srcStats = fmt.Sprintf(" mat_bytes=%d mat_hits=%d mat_misses=%d mat_ram_hits=%d mat_fetch_s=%.2f",
				fs.Bytes, fs.Hits, fs.Misses, fs.RamHits, float64(fs.FetchNs)/1e9)
		}
		expStats := ""
		if m.expCache != nil {
			expStats = " " + m.expCache.statsLine()
		}
		fmt.Fprintf(os.Stderr, "ds41 pos=%d layer=%d/%d %.2fs attn=%.2fs moe=%.2fs expert_bytes=%d hits=%d misses=%d%s%s\n",
			pos, layer+1, cfg.Layers, time.Since(start).Seconds(),
			attnDone.Sub(start).Seconds(), time.Since(attnDone).Seconds(),
			stats.Bytes, stats.CacheHits, stats.CacheMisses, srcStats, expStats)
	}
	return streams, ffnMix.pre, stats, nil
}

// forwardToken runs one token at absolute position pos. st.history
// must already end with this token (engram hashes include it).
func (m *ds41Model) forwardToken(token, pos int, st *ds41State) ([]float32, fetchStats, error) {
	return m.forwardTokenLogits(token, pos, st, true)
}

// forwardTokenLogits is forwardToken with optional LM head. Prefill
// positions before the last prompt token never sample their logits,
// and the head is ~518 MB of row chunks read + dotted per position:
// skipping it there is the single largest prefill saving available
// without batching the trunk. State evolution is identical.
func (m *ds41Model) forwardTokenLogits(token, pos int, st *ds41State, needLogits bool) ([]float32, fetchStats, error) {
	cfg := m.cfg
	var stats fetchStats
	if token < 0 || token >= cfg.Vocab {
		return nil, stats, fmt.Errorf("deepseek41: token %d out of vocab %d", token, cfg.Vocab)
	}
	// Stream LM-head row chunks into the SSD cache under the whole
	// token (once per model), not just under the last layer: demand
	// reads join in-flight warm fetches through the chunk-cache
	// singleflight. Later tokens find the head SSD-warm.
	m.headWarmOnce.Do(func() {
		if s, ok := m.src.(*shardDS41Source); ok {
			go s.warmRows("output.weight", cfg.Vocab, cfg.Hidden, lmHeadChunkRows)
		}
	})
	emb, err := m.src.rows("token_embd.weight", token, 1, cfg.Hidden)
	if err != nil {
		return nil, stats, fmt.Errorf("embedding token %d: %w", token, err)
	}
	streams := make([]float32, cfg.HC*cfg.Hidden)
	for j := 0; j < cfg.HC; j++ {
		copy(streams[j*cfg.Hidden:], emb)
	}
	preMix := make([]float32, cfg.HC)
	preMix[0] = 1 // identity first read
	st.selection, st.candidates = nil, nil
	for layer := 0; layer < cfg.Layers; layer++ {
		telemetrySetLayer(layer, cfg.Layers)
		// Stream layer+1 (deterministic matrices + predicted experts)
		// while this layer computes.
		m.prefetchLayer(layer + 1)
		var mstats fetchStats
		var err error
		streams, preMix, mstats, err = m.layerForward(layer, streams, preMix, pos, st)
		stats.add(mstats)
		if err != nil {
			return nil, stats, err
		}
	}
	// Next token's layer 0 streams while the LM head runs.
	m.prefetchLayer(0)
	if !needLogits {
		return nil, stats, nil
	}
	h := rmsNorm(hcPre(streams, preMix, cfg.HC, cfg.Hidden), m.finalNorm, cfg.Eps)
	logits, err := ds41LMHead(h, cfg.Vocab, cfg.Hidden, lmHeadChunkRows,
		func(start, count int) ([]float32, error) {
			return m.src.rows("output.weight", start, count, cfg.Hidden)
		})
	if err != nil {
		return nil, stats, fmt.Errorf("lm-head: %w", err)
	}
	return logits, stats, nil
}

// ds41LMHead is chunkedLMHead with parallel chunk fetch+dot: the
// Q6_K head is 518MB in 127 row chunks, and fetching them one
// sequential HTTP Range at a time (~0.7MB/s/stream) would cost
// ~12min cold vs ~4min at the ~2.2MB/s multi-stream plateau;
// SSD-warm it is read+dot overlapped across chunks.
func ds41LMHead(h []float32, vocab, hidden, chunkRows int,
	fetchRows func(start, count int) ([]float32, error)) ([]float32, error) {
	if chunkRows <= 0 {
		chunkRows = lmHeadChunkRows
	}
	if len(h) != hidden {
		return nil, fmt.Errorf("lm-head: h has %d values, want hidden %d", len(h), hidden)
	}
	logits := make([]float32, vocab)
	type job struct{ start, count int }
	jobs := make(chan job)
	errs := make(chan error, 1)
	var wg sync.WaitGroup
	workers := 8
	if n := (vocab + chunkRows - 1) / chunkRows; n < workers {
		workers = n
	}
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				w, err := fetchRows(j.start, j.count)
				if err == nil && len(w) != j.count*hidden {
					err = fmt.Errorf("lm-head rows [%d,%d): %d values, want %d",
						j.start, j.start+j.count, len(w), j.count*hidden)
				}
				if err != nil {
					select {
					case errs <- err:
					default:
					}
					continue
				}
				for r := 0; r < j.count; r++ {
					var sum float64
					row := w[r*hidden : (r+1)*hidden]
					for c, v := range row {
						sum += float64(v * h[c])
					}
					logits[j.start+r] = float32(sum)
				}
			}
		}()
	}
	for _, r := range lmHeadChunkRanges(vocab, chunkRows) {
		jobs <- job{r.start, r.count}
	}
	close(jobs)
	wg.Wait()
	select {
	case err := <-errs:
		return nil, err
	default:
	}
	return logits, nil
}

// Generate prefills prompt token-by-token, then samples up to maxNew
// tokens, stopping before EOS. Same contract as archModel.Generate.
// GenerateStream is Generate plus a per-token callback: onToken runs
// for every sampled non-EOS token before the next forward, so serve can
// stream real tokens and abort (client disconnect, stop sequence) by
// returning an error. hitEOS distinguishes a natural stop from hitting
// maxNew (finish_reason stop vs length). Prefill is not interruptible:
// the first callback fires only after the whole prompt is processed.
func (m *ds41Model) GenerateStream(prompt []int, maxNew int, cfg SamplerConfig, eos []int, rng *rand.Rand, onToken func(int) error) ([]int, fetchStats, bool, error) {
	var stats fetchStats
	hitEOS := false
	if len(prompt) == 0 {
		return nil, stats, hitEOS, fmt.Errorf("deepseek41: empty prompt")
	}
	if maxNew < 0 {
		return nil, stats, hitEOS, fmt.Errorf("deepseek41: maxNew=%d", maxNew)
	}
	if rng == nil {
		seed := cfg.Seed
		if seed < 0 {
			seed = 1
		}
		rng = rand.New(rand.NewSource(seed))
	}
	isEOS := map[int]bool{}
	for _, id := range eos {
		if id >= 0 {
			isEOS[id] = true
		}
	}
	st := m.newState()
	history := append([]int(nil), prompt...)
	m.prefetchLayer(0)
	var logits []float32
	for pos, token := range prompt {
		telemetrySetPrefill(pos, 1)
		st.history = append(st.history, token)
		var err error
		var fstats fetchStats
		logits, fstats, err = m.forwardTokenLogits(token, pos, st, pos == len(prompt)-1)
		stats.add(fstats)
		if err != nil {
			return nil, stats, hitEOS, fmt.Errorf("prefill pos %d: %w", pos, err)
		}
		if m.progress && !techLogsSuppressed.Load() {
			fmt.Fprintf(os.Stderr, "ds41 prefill %d/%d done expert_bytes=%d hits=%d misses=%d\n",
				pos+1, len(prompt), stats.Bytes, stats.CacheHits, stats.CacheMisses)
		}
	}
	generated := []int{}
	pos := len(prompt)
	for len(generated) < maxNew {
		next := sampleLogits(logits, cfg, history, rng)
		if next < 0 {
			return generated, stats, hitEOS, fmt.Errorf("deepseek41: sampler returned %d", next)
		}
		if isEOS[next] {
			hitEOS = true
			break
		}
		generated = append(generated, next)
		if onToken != nil {
			if err := onToken(next); err != nil {
				return generated, stats, hitEOS, err
			}
		}
		history = append(history, next)
		if len(generated) >= maxNew {
			break
		}
		st.history = append(st.history, next)
		var err error
		var fstats fetchStats
		logits, fstats, err = m.forwardToken(next, pos, st)
		stats.add(fstats)
		if err != nil {
			return generated, stats, hitEOS, fmt.Errorf("decode pos %d: %w", pos, err)
		}
		pos++
	}
	return generated, stats, hitEOS, nil
}

// Generate is GenerateStream without streaming (CLI/tests).
func (m *ds41Model) Generate(prompt []int, maxNew int, cfg SamplerConfig, eos []int, rng *rand.Rand) ([]int, fetchStats, error) {
	out, stats, _, err := m.GenerateStream(prompt, maxNew, cfg, eos, rng, nil)
	return out, stats, err
}
