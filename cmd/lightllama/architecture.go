package main

// Architecture assembly: embedding -> per-layer attention/FFN-or-MoE ->
// final norm -> lm-head, for the Qwen / DeepSeek / Muse-Glimmer families
// (and any GGUF with the same tensor layout), built only from the pieces
// that already exist: rmsNorm, ropeHalf, attentionGQA, ffn, moeForward +
// cdnExpertSource, loadTensorRemote / cacheChunkSized / fetchRange,
// dequantTensor and sampleLogits.
//
// The assembly is presence-driven, not name-driven: the tensor table says
// what a layer is (dense vs MoE, QK-norms, biases, post-norms, shared
// expert, gated shared expert, router bias, tied embeddings), metadata
// supplies scalars (head counts, eps, RoPE base, expert top-k, router
// mode/scale) and family defaults only fill metadata gaps. Anything the
// pieces cannot execute exactly fails at assembly time with the offending
// tensor/key named, instead of producing confident garbage:
//   - MLA attention (DeepSeek V2/V3 attn_kv_a_mqa / attn_q_a / ...),
//   - SSM / hybrid / fused-QKV / gated-attention / attention-sink layers,
//   - YaRN RoPE scaling (linear scaling is implemented),
//   - attention logit softcapping (final logit softcapping is),
//   - split GGUFs whose later shards are not mapped (block_count > layers
//     present in the tensor table),
//   - per-layer-varying head counts (typed metadata arrays exist now,
//     but head geometry is still scalar). Sliding-window patterns ARE
//     implemented: per-layer SWA/NoPE for Glimmer, see glimmer.go.
//
// Memory shape (HormigaAI): mapping a model loads nothing. Dense/resident
// projection matrices (attention, router, shared expert, dense FFN) load
// lazily per layer on first use and stay resident in their on-disk GGML
// encoding, dotted block-by-block by the quantized matvec in qmatvec.go —
// resident RAM is the quantized size, not 4 bytes/weight. Only vectors
// (norms, biases) dequantize to float32; they are hidden-sized. Routed
// experts are fetched per token through expertSource and likewise stay
// quantized; the embedding is fetched one row per token and the lm-head
// is streamed in quantized row chunks, so neither vocab-sized matrix is
// ever materialized whole (unless a row is not ggml-block-aligned, where
// the fallback is one whole-tensor dequantized load).

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/dunkelness/lightllama/internal/gpu"
)

// archConfig is everything the forward pass needs that is not a weight.
// Tensor shapes are authoritative for Hidden/Vocab/Layers; metadata only
// fills what shapes cannot say (head split, eps, RoPE, router semantics).
type archConfig struct {
	Arch   string // general.architecture, raw
	Family string // "qwen" | "deepseek" | "glimmer" | "generic"

	Hidden int
	Layers int
	Vocab  int

	NHead     int
	NKVHead   int
	HeadDim   int
	RopeDim   int // <= HeadDim; partial RoPE rotates only this prefix
	RopeBase  float64
	RopeScale float64 // linear scaling factor; 1 = none
	Eps       float32 // RMSNorm epsilon

	SlidingWindow   int     // 0 = full attention
	SlidingPattern  []bool  // per-layer SWA (Glimmer [1,1,1,0]*13); nil = every layer slides
	PostNormEps     float32 // post-attention/post-FFN norm eps; 0 = Eps (Glimmer: 1e-8)
	CenteredNorms   bool    // block norms are centered, gain stored already +1-shifted (Glimmer GGUF)
	EmbedNorm       bool    // weightless RMSNorm on embedding rows (Glimmer)
	QKScale         float32 // extra Q multiplier after QK-norm; 1 = none/absorbed in q_norm weight
	LogitScale      float32 // multiplies logits before FinalSoftcap; 1 = none (Glimmer: 0.19611613)
	RopeInterleaved bool    // ggml NORM adjacent-pair RoPE (Glimmer) vs NeoX half-split

	ExpertCount   int // 0 = dense-only model
	ExpertTopK    int
	ExpertInter   int
	SharedExperts int // metadata count, informational
	LeadingDense  int // DeepSeek leading_dense_block_count, informational

	RouterMode   string // "softmax" (Qwen) | "sigmoid" (DeepSeek noaux_tc)
	RouterRenorm bool
	RouterScale  float32 // routed_scaling_factor / expert_weights_scale

	EmbedScale   float32 // multiplies embedding rows; 1 unless metadata says
	FinalSoftcap float32 // 0 = none
	Tied         bool    // no output.weight: lm-head reuses token_embd
}

func (c archConfig) String() string {
	pat := ""
	if c.SlidingPattern != nil {
		n := 0
		for _, s := range c.SlidingPattern {
			if s {
				n++
			}
		}
		pat = fmt.Sprintf(" swa_layers=%d/%d", n, len(c.SlidingPattern))
	}
	return fmt.Sprintf("arch=%s family=%s hidden=%d layers=%d vocab=%d heads=%d/%d head_dim=%d rope_dim=%d rope_base=%g eps=%g experts=%d topk=%d router=%s renorm=%v scale=%g tied=%v sliding=%d%s post_eps=%g centered=%v embed_norm=%v qk_scale=%g logit_scale=%g rope_interleaved=%v",
		c.Arch, c.Family, c.Hidden, c.Layers, c.Vocab, c.NHead, c.NKVHead, c.HeadDim,
		c.RopeDim, c.RopeBase, c.Eps, c.ExpertCount, c.ExpertTopK, c.RouterMode,
		c.RouterRenorm, c.RouterScale, c.Tied, c.SlidingWindow, pat, c.PostNormEps,
		c.CenteredNorms, c.EmbedNorm, c.QKScale, c.LogitScale, c.RopeInterleaved)
}

// --- GGUF metadata access -------------------------------------------------
//
// Keys are "<arch>.<suffix>". The exact arch-prefixed key wins; otherwise a
// deterministic suffix scan (the arch string in the file and the key prefix
// occasionally disagree). tokenizer./general. keys never match a suffix.

func archMeta(info *GGUFInfo, arch, suffix string) (string, bool) {
	if arch != "" {
		if v, ok := info.Metadata[arch+suffix]; ok {
			return v, true
		}
	}
	keys := make([]string, 0, len(info.Metadata))
	for k := range info.Metadata {
		if strings.HasSuffix(k, suffix) &&
			!strings.HasPrefix(k, "tokenizer.") && !strings.HasPrefix(k, "general.") {
			keys = append(keys, k)
		}
	}
	if len(keys) == 0 {
		return "", false
	}
	sort.Strings(keys)
	return info.Metadata[keys[0]], true
}

func archMetaInt(info *GGUFInfo, arch, suffix string, fallback int) int {
	if v, ok := archMeta(info, arch, suffix); ok {
		if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil {
			return n
		}
	}
	return fallback
}

func archMetaFloat(info *GGUFInfo, arch, suffix string, fallback float64) float64 {
	if v, ok := archMeta(info, arch, suffix); ok {
		if f, err := strconv.ParseFloat(strings.TrimSpace(v), 64); err == nil {
			return f
		}
	}
	return fallback
}

// archMetaBool reports (value, present). GGUF bools reach us as "1"/"0"
// (engine.go reads them as uint8); "true"/"false" accepted too.
func archMetaBool(info *GGUFInfo, arch, suffix string) (bool, bool) {
	v, ok := archMeta(info, arch, suffix)
	if !ok {
		return false, false
	}
	return v == "1" || v == "true", true
}

// archMetaIsArray detects metadata the parser could only keep as
// "array[n] first=..." — per-layer values we cannot faithfully apply.
func archMetaIsArray(info *GGUFInfo, arch, suffix string) bool {
	v, ok := archMeta(info, arch, suffix)
	return ok && strings.HasPrefix(v, "array[")
}

func tensorIndex(info *GGUFInfo) map[string]TensorInfo {
	idx := make(map[string]TensorInfo, len(info.Tensors))
	for _, t := range info.Tensors {
		for len(t.Dims) > 1 && t.Dims[len(t.Dims)-1] == 1 {
			t.Dims = t.Dims[:len(t.Dims)-1]
		}
		idx[t.Name] = t
	}
	return idx
}

// unsupportedTensors maps tensor-name fragments to why assembly refuses
// them. Silently ignoring any of these would change the math.
var unsupportedTensors = []struct{ fragment, why string }{
	{"attn_kv_a_mqa", "MLA attention (DeepSeek V2/V3 style) not implemented"},
	{"attn_kv_b", "MLA attention (DeepSeek V2/V3 style) not implemented"},
	{"attn_q_a", "MLA attention (DeepSeek V2/V3 style) not implemented"},
	{"attn_q_b", "MLA attention (DeepSeek V2/V3 style) not implemented"},
	{"ssm_", "SSM/hybrid layers not implemented"},
	{"shortconv", "hybrid convolution layers not implemented"},
	{"attn_qkv", "fused QKV tensor not implemented (want attn_q/k/v)"},
	{"attn_sinks", "attention sinks not implemented"},
}

// parseArchConfig derives the config from metadata + tensor shapes and
// refuses architectures the existing kernels cannot execute exactly.
func parseArchConfig(info *GGUFInfo) (archConfig, error) {
	if info == nil {
		return archConfig{}, fmt.Errorf("architecture: nil GGUF info")
	}
	cfg := archConfig{Arch: info.Metadata["general.architecture"], RopeScale: 1, EmbedScale: 1, RouterScale: 1, QKScale: 1, LogitScale: 1}
	switch a := strings.ToLower(cfg.Arch); {
	case strings.Contains(a, "qwen"):
		cfg.Family = "qwen"
	case strings.Contains(a, "deepseek"):
		cfg.Family = "deepseek"
	case strings.Contains(a, "glimmer") || strings.Contains(a, "muse"):
		cfg.Family = "glimmer"
	default:
		cfg.Family = "generic"
	}
	if strings.EqualFold(cfg.Arch, "qwen4exp") {
		// Hyper-connection trunk: assembled by loadQwen4ModelShards
		// (qwen4exp.go), never by this generic residual-stream path.
		return cfg, fmt.Errorf("architecture qwen4exp: use the qwen4exp trunk assembly (hyper-connections/QSA/PLE), not the generic architecture path")
	}
	if strings.EqualFold(cfg.Arch, "deepseek41") {
		// Hyper-connection streams + shared-KV MLA + compressed/indexed
		// attention + Engram: assembled by loadDS41ModelShards
		// (deepseek41.go), never by this generic path.
		return cfg, fmt.Errorf("architecture deepseek41: use the deepseek41 assembly (hyper-connections/MLA/indexer/engram), not the generic architecture path")
	}
	idx := tensorIndex(info)
	for _, t := range info.Tensors {
		for _, u := range unsupportedTensors {
			if strings.Contains(t.Name, u.fragment) {
				return cfg, fmt.Errorf("architecture %s: tensor %s: %s", cfg.Arch, t.Name, u.why)
			}
		}
	}
	embd, ok := idx["token_embd.weight"]
	embd.Dims = matrixDims(embd.Dims) // GGUF 1-padding, as prewarm sees it
	if !ok || len(embd.Dims) != 2 {
		return cfg, fmt.Errorf("architecture %s: token_embd.weight missing or dims %v, want [hidden vocab]", cfg.Arch, embd.Dims)
	}
	cfg.Hidden, cfg.Vocab = int(embd.Dims[0]), int(embd.Dims[1])
	if cfg.Hidden <= 0 || cfg.Vocab <= 0 {
		return cfg, fmt.Errorf("architecture %s: token_embd dims %v", cfg.Arch, embd.Dims)
	}
	if out, ok := idx["output.weight"]; ok {
		if len(out.Dims) != 2 || int(out.Dims[0]) != cfg.Hidden || int(out.Dims[1]) != cfg.Vocab {
			return cfg, fmt.Errorf("architecture %s: output.weight dims %v, want [%d %d]", cfg.Arch, out.Dims, cfg.Hidden, cfg.Vocab)
		}
	} else {
		cfg.Tied = true
	}
	// Layers present vs block_count: a split GGUF mapped shard-1-only (the
	// current qwen4/deepseek aliases) shows fewer blk.* than block_count.
	maxLayer := -1
	for _, t := range info.Tensors {
		var layer int
		if _, err := fmt.Sscanf(t.Name, "blk.%d.", &layer); err == nil && layer > maxLayer {
			maxLayer = layer
		}
	}
	if maxLayer < 0 {
		return cfg, fmt.Errorf("architecture %s: no blk.* tensors in mapped GGUF", cfg.Arch)
	}
	cfg.Layers = maxLayer + 1
	if bc := archMetaInt(info, cfg.Arch, ".block_count", 0); bc > 0 && bc != cfg.Layers {
		return cfg, fmt.Errorf("architecture %s: block_count=%d but %d layers in tensor table (split GGUF shard not mapped?)", cfg.Arch, bc, cfg.Layers)
	}
	for _, suffix := range []string{".attention.head_count", ".attention.head_count_kv", ".attention.key_length", ".attention.sliding_window"} {
		if archMetaIsArray(info, cfg.Arch, suffix) {
			return cfg, fmt.Errorf("architecture %s: metadata %s%s is per-layer array; hybrid layer patterns not implemented", cfg.Arch, cfg.Arch, suffix)
		}
	}
	// Head geometry: metadata first, tensor shapes as cross-check/fallback.
	q, qok := idx["blk.0.attn_q.weight"]
	k, kok := idx["blk.0.attn_k.weight"]
	if !qok || !kok || len(q.Dims) != 2 || len(k.Dims) != 2 {
		return cfg, fmt.Errorf("architecture %s: blk.0 attn_q/attn_k missing or bad dims (q=%v k=%v)", cfg.Arch, q.Dims, k.Dims)
	}
	qRows, kRows := int(q.Dims[1]), int(k.Dims[1])
	cfg.HeadDim = archMetaInt(info, cfg.Arch, ".attention.key_length", 0)
	if cfg.HeadDim == 0 {
		if qn, ok := idx["blk.0.attn_q_norm.weight"]; ok && len(qn.Dims) == 1 {
			cfg.HeadDim = int(qn.Dims[0]) // Qwen3-style per-head QK-norm
		}
	}
	cfg.NHead = archMetaInt(info, cfg.Arch, ".attention.head_count", 0)
	cfg.NKVHead = archMetaInt(info, cfg.Arch, ".attention.head_count_kv", 0)
	if cfg.HeadDim == 0 && cfg.NHead > 0 && qRows%cfg.NHead == 0 {
		cfg.HeadDim = qRows / cfg.NHead
	}
	if cfg.HeadDim <= 0 || qRows%cfg.HeadDim != 0 || kRows%cfg.HeadDim != 0 {
		return cfg, fmt.Errorf("architecture %s: cannot derive head_dim (q rows=%d k rows=%d metadata head_dim=%d n_head=%d)", cfg.Arch, qRows, kRows, cfg.HeadDim, cfg.NHead)
	}
	if cfg.NHead == 0 {
		cfg.NHead = qRows / cfg.HeadDim
	}
	if cfg.NKVHead == 0 {
		cfg.NKVHead = kRows / cfg.HeadDim
	}
	if cfg.NHead*cfg.HeadDim != qRows || cfg.NKVHead*cfg.HeadDim != kRows || cfg.NHead%cfg.NKVHead != 0 {
		return cfg, fmt.Errorf("architecture %s: heads %d/%d x head_dim %d inconsistent with q/k rows %d/%d", cfg.Arch, cfg.NHead, cfg.NKVHead, cfg.HeadDim, qRows, kRows)
	}
	cfg.RopeDim = archMetaInt(info, cfg.Arch, ".rope.dimension_count", cfg.HeadDim)
	if cfg.RopeDim <= 0 || cfg.RopeDim > cfg.HeadDim || cfg.RopeDim%2 != 0 {
		return cfg, fmt.Errorf("architecture %s: rope dimension_count=%d, want even in (0,%d]", cfg.Arch, cfg.RopeDim, cfg.HeadDim)
	}
	cfg.RopeBase = archMetaFloat(info, cfg.Arch, ".rope.freq_base", 10000)
	if cfg.RopeBase <= 0 {
		return cfg, fmt.Errorf("architecture %s: rope freq_base=%g", cfg.Arch, cfg.RopeBase)
	}
	if typ, ok := archMeta(info, cfg.Arch, ".rope.scaling.type"); ok {
		factor := archMetaFloat(info, cfg.Arch, ".rope.scaling.factor", 1)
		switch strings.ToLower(strings.TrimSpace(typ)) {
		case "", "none":
		case "linear":
			if factor <= 0 {
				return cfg, fmt.Errorf("architecture %s: rope linear scaling factor=%g", cfg.Arch, factor)
			}
			cfg.RopeScale = factor
		default: // yarn and friends: freq-dependent ramp, not implemented
			if factor != 1 {
				return cfg, fmt.Errorf("architecture %s: rope scaling type %q factor %g not implemented (only linear)", cfg.Arch, typ, factor)
			}
		}
	}
	epsDefault := 1e-5
	if cfg.Family == "qwen" || cfg.Family == "deepseek" {
		epsDefault = 1e-6
	}
	cfg.Eps = float32(archMetaFloat(info, cfg.Arch, ".attention.layer_norm_rms_epsilon", epsDefault))
	cfg.SlidingWindow = archMetaInt(info, cfg.Arch, ".attention.sliding_window", 0)
	if cfg.SlidingWindow < 0 {
		cfg.SlidingWindow = 0
	}
	if v := archMetaFloat(info, cfg.Arch, ".attn_logit_softcapping", 0); v > 0 {
		return cfg, fmt.Errorf("architecture %s: attn_logit_softcapping=%g not implemented", cfg.Arch, v)
	}
	cfg.FinalSoftcap = float32(archMetaFloat(info, cfg.Arch, ".final_logit_softcapping", 0))
	if v := archMetaFloat(info, cfg.Arch, ".embedding_scale", 0); v > 0 {
		cfg.EmbedScale = float32(v)
	}
	// Sliding-window pattern (Glimmer SWA/NoPE hybrid). A pattern with
	// no window, or a window pattern we cannot read exactly, is an
	// assembly error, not a guess (see glimmer.go).
	pat, err := parseSlidingPattern(info, cfg)
	if err != nil {
		return cfg, err
	}
	if pat != nil && cfg.SlidingWindow <= 0 {
		return cfg, fmt.Errorf("architecture %s: sliding_window_pattern present but attention.sliding_window=%d", cfg.Arch, cfg.SlidingWindow)
	}
	cfg.SlidingPattern = pat
	// Logit scale: applied before the softcap. Glimmer stores
	// logit_scale=0.19611613; some converters call it output_multiplier.
	if v := archMetaFloat(info, cfg.Arch, ".logit_scale", 0); v > 0 {
		cfg.LogitScale = float32(v)
	} else if v := archMetaFloat(info, cfg.Arch, ".output_multiplier", 0); v > 0 {
		cfg.LogitScale = float32(v)
	}
	// QK scale: only when metadata carries it. The Glimmer GGUF has no
	// such key because 3.87 is absorbed into attn_q_norm.weight;
	// applying it here as well would square the factor.
	for _, suffix := range []string{".attention.qk_scale_factor", ".qk_scale_factor", ".attention.qk_scale"} {
		if v := archMetaFloat(info, cfg.Arch, suffix, 0); v > 0 {
			cfg.QKScale = float32(v)
			break
		}
	}
	if cfg.Family == "glimmer" {
		// Centered block norms (gain stored +1-shifted), weightless
		// embedding norm, post-norm eps 1e-8, NORM-layout RoPE on the
		// sliding layers only. See glimmer.go for the full contract.
		cfg.CenteredNorms = true
		cfg.EmbedNorm = true
		cfg.RopeInterleaved = true
		cfg.PostNormEps = float32(archMetaFloat(info, cfg.Arch, ".attention.post_norm_rms_epsilon",
			archMetaFloat(info, cfg.Arch, ".post_norm_eps", 1e-8)))
	}
	// MoE scalars. Expert geometry comes from the expert tensors when the
	// metadata is absent; top-k cannot be guessed.
	for _, t := range info.Tensors {
		if expertRe.MatchString(t.Name) && len(t.Dims) == 3 {
			if cfg.ExpertCount == 0 {
				cfg.ExpertCount = int(t.Dims[2])
			}
			if strings.Contains(t.Name, "ffn_gate_exps") && cfg.ExpertInter == 0 {
				cfg.ExpertInter = int(t.Dims[1])
			}
		}
	}
	if n := archMetaInt(info, cfg.Arch, ".expert_count", 0); n > 0 {
		cfg.ExpertCount = n
	}
	cfg.ExpertTopK = archMetaInt(info, cfg.Arch, ".expert_used_count", 0)
	cfg.SharedExperts = archMetaInt(info, cfg.Arch, ".expert_shared_count", 0)
	cfg.LeadingDense = archMetaInt(info, cfg.Arch, ".leading_dense_block_count", 0)
	if cfg.ExpertCount > 0 && cfg.ExpertTopK <= 0 {
		return cfg, fmt.Errorf("architecture %s: %d experts but no expert_used_count metadata; top-k cannot be guessed", cfg.Arch, cfg.ExpertCount)
	}
	// Router semantics: explicit metadata > family default. A router bias
	// tensor (exp_probs_b) additionally forces sigmoid in assembleArch
	// unless expert_gating_func said otherwise.
	cfg.RouterMode = "softmax"
	cfg.RouterRenorm = true
	switch {
	case cfg.Family == "deepseek":
		cfg.RouterMode = "sigmoid"
	case strings.Contains(strings.ToLower(cfg.Arch), "qwen2"):
		cfg.RouterRenorm = false // Qwen2-MoE: raw softmax top-k weights
	}
	if gf := archMetaInt(info, cfg.Arch, ".expert_gating_func", 0); gf != 0 {
		switch gf {
		case 1:
			cfg.RouterMode = "softmax"
		case 2:
			cfg.RouterMode = "sigmoid"
		default:
			return cfg, fmt.Errorf("architecture %s: expert_gating_func=%d unknown (1=softmax 2=sigmoid)", cfg.Arch, gf)
		}
	}
	if v, ok := archMetaBool(info, cfg.Arch, ".expert_weights_norm"); ok {
		cfg.RouterRenorm = v
	}
	if v := archMetaFloat(info, cfg.Arch, ".expert_weights_scale", 0); v > 0 {
		cfg.RouterScale = float32(v)
	} else if v := archMetaFloat(info, cfg.Arch, ".routed_scaling_factor", 0); v > 0 {
		cfg.RouterScale = float32(v)
	}
	return cfg, nil
}

// --- assembled model --------------------------------------------------------

// tensorGetter loads one resident tensor by name (CDN/SSD or in-memory),
// dequantized. Used for vectors (norms/biases) and as the matrix fallback.
type tensorGetter func(name string) ([]float32, error)

// rawTensorGetter loads one resident tensor's raw GGML bytes plus its
// header, for quantized-resident matrices. Nil means the source only has
// float32 tensors (in-memory models); matrices then stay float32.
type rawTensorGetter func(name string) (TensorInfo, []byte, error)

type pendingTensor struct {
	name string
	dst  *[]float32    // vector destination (exactly one of dst/mdst)
	mdst *weightMatrix // matrix destination
	want int           // element count
	rows int           // matrix shape when mdst != nil
	cols int
}

type archLayer struct {
	MoE bool

	AttnNorm, PostAttnNorm []float32
	Wq, Wk, Wv, Wo         weightMatrix
	AttnGate               weightMatrix // optional (Glimmer gated attention)
	Bq, Bk, Bv, Bo         []float32    // optional (Qwen2-style)
	QNorm, KNorm, VNorm    []float32    // optional per-head norms (Qwen3-style)
	FFNNorm, PostFFNNorm   []float32

	// Dense FFN (MoE=false).
	Gate, Up, Down weightMatrix
	Inter          int

	// MoE FFN (MoE=true). Experts themselves come from archModel.Experts.
	Router     weightMatrix
	RouterBias []float32 // exp_probs_b, optional
	RouterCfg  routerConfig
	Shared     *expertFFNWeights
	SharedGate []float32 // optional sigmoid gate (Qwen2-MoE shared expert)

	sharedGateW, sharedUpW, sharedDownW weightMatrix
	sharedInter                         int
	pending                             []pendingTensor
	loaded                              bool
	loadOnce                            sync.Once
	loadErr                             error
}

// loadOne loads a single pending tensor into its destination.
func (l *archLayer) loadOne(p pendingTensor, get tensorGetter, getRaw rawTensorGetter) error {
	if p.mdst != nil && getRaw != nil {
		// Quantized-resident: keep the GGML bytes, never expand
		// the layer to float32. Only a row-alignment failure
		// (cols not a block multiple) falls back to dequant.
		t, data, err := getRaw(p.name)
		if err != nil {
			return fmt.Errorf("%s: %w", p.name, err)
		}
		if q, qerr := newQuantMatrix(t.Type, data, p.rows, p.cols); qerr == nil {
			*p.mdst = weightMatrix{q: q, rows: p.rows, cols: p.cols}
			return nil
		}
		vals, err := dequantTensor(t, data)
		if err != nil {
			return fmt.Errorf("%s: %w", p.name, err)
		}
		if len(vals) != p.want {
			return fmt.Errorf("%s: %d values, want %d", p.name, len(vals), p.want)
		}
		*p.mdst = weightMatrix{f32: vals, rows: p.rows, cols: p.cols}
		return nil
	}
	vals, err := get(p.name)
	if err != nil {
		return fmt.Errorf("%s: %w", p.name, err)
	}
	if len(vals) != p.want {
		return fmt.Errorf("%s: %d values, want %d", p.name, len(vals), p.want)
	}
	if p.mdst != nil {
		*p.mdst = weightMatrix{f32: vals, rows: p.rows, cols: p.cols}
	} else {
		*p.dst = vals
	}
	return nil
}

func (l *archLayer) ensureLoaded(get tensorGetter, getRaw rawTensorGetter) error {
	if l.loaded {
		return l.loadErr
	}
	l.loadOnce.Do(func() {
		// Fetch the layer's tensors concurrently (bounded) on the
		// remote/quantized path: sequential HTTP Range fetches made
		// first-token latency pure CDN round-trips (measured ~3 MB/s
		// aggregate on the Glimmer alias, CPU idle). Peak RAM is
		// unchanged — every tensor ends resident in the layer either
		// way — and destinations are distinct, so assignment is
		// race-free. The float32/in-memory path stays sequential:
		// parallel dequant fallbacks would multiply peak RAM.
		workers := 1
		if getRaw != nil {
			// 8 (was 4, matching qwen4exp's LIGHTLLAMA_FETCH_PARALLEL
			// default): trunk tensors are latency-bound Range fetches
			// on a cold cache and SSD reads when hot; destinations are
			// distinct and peak RAM is unchanged either way.
			workers = 8
			if v := os.Getenv("LIGHTLLAMA_FETCH_PARALLEL"); v != "" {
				if n, err := strconv.Atoi(v); err == nil && n >= 1 && n <= 16 {
					workers = n
				}
			}
		}
		if workers > len(l.pending) {
			workers = len(l.pending)
		}
		if workers <= 1 {
			for _, p := range l.pending {
				if err := l.loadOne(p, get, getRaw); err != nil {
					l.loadErr = err
					return
				}
			}
		} else {
			errs := make([]error, len(l.pending))
			sem := make(chan struct{}, workers)
			var wg sync.WaitGroup
			for i, p := range l.pending {
				wg.Add(1)
				go func(i int, p pendingTensor) {
					defer wg.Done()
					sem <- struct{}{}
					defer func() { <-sem }()
					errs[i] = l.loadOne(p, get, getRaw)
				}(i, p)
			}
			wg.Wait()
			for _, err := range errs {
				if err != nil {
					l.loadErr = err
					return
				}
			}
		}
		l.loaded = true
		if l.sharedInter > 0 {
			l.Shared = &expertFFNWeights{QGate: &l.sharedGateW, QUp: &l.sharedUpW, QDown: &l.sharedDownW,
				Hidden: l.sharedGateW.cols, Inter: l.sharedInter}
		}
	})
	return l.loadErr
}

// unload drops resident weights (quantized bytes or float32 vectors);
// pending specs remain so the layer can reload from SSD chunk cache.
// HormigaAI: RAM for context/ops, weights stream from SSD/CDN instead of
// accumulating every layer.
func (l *archLayer) unload() {
	for _, p := range l.pending {
		if p.mdst != nil {
			*p.mdst = weightMatrix{}
		} else {
			*p.dst = nil
		}
	}
	l.Shared = nil
	l.loaded = false
	l.loadOnce = sync.Once{}
	l.loadErr = nil
}

// residentBytes is the RAM the loaded layer's weights occupy (quantized
// bytes on the remote path, float32 on the in-memory path).
func (l *archLayer) residentBytes() int64 {
	var n int64
	for _, p := range l.pending {
		if p.mdst != nil {
			n += int64(p.mdst.residentBytes())
		} else {
			n += int64(len(*p.dst)) * 4
		}
	}
	return n
}

// layerPrefetchMaxBytes bounds next-layer trunk prefetch: prefetching
// holds two layers resident, so it only runs when the current layer
// (same shape as the next in every real GGUF) is at most this big.
// Glimmer's dense layer is ~200 MB quantized; 384 MiB keeps the pair
// under ~768 MiB while still covering giant dense models. Override
// with LIGHTLLAMA_LAYER_PREFETCH_MAX_MB; LIGHTLLAMA_LAYER_PREFETCH=0
// disables prefetch entirely.
func layerPrefetchMaxBytes() int64 {
	if v := os.Getenv("LIGHTLLAMA_LAYER_PREFETCH_MAX_MB"); v != "" {
		if mb, err := strconv.Atoi(v); err == nil && mb >= 0 {
			return int64(mb) << 20
		}
	}
	return 384 << 20
}

// startLayerPrefetch begins loading layer next in the background so its
// CDN/SSD fetch overlaps the current layer's compute, instead of
// serializing fetch-then-compute per layer (on a cold cache the fetch
// of a 10.7 GB dense model is most of first-token latency, and even
// SSD-hot the read+alloc of ~200 MB/layer is pure stall). Returns a
// channel receiving the load error, or nil when prefetch is off:
// in-memory/float32 sources (prefetch would dequantize a whole extra
// layer to float32), small models that stay resident anyway, layers
// over the byte bound, or the kill switch. The caller must drain the
// channel before using or unloading that layer, and before returning,
// so no goroutine outlives the forward that started it.
func (m *archModel) startLayerPrefetch(next int, cur *archLayer) chan error {
	if m.getRaw == nil || len(m.Layers) <= 8 || next < 0 || next >= len(m.Layers) {
		return nil
	}
	if !speedEnvEnabled("LIGHTLLAMA_LAYER_PREFETCH") {
		return nil
	}
	if cur == nil || !cur.loaded || cur.residentBytes() > layerPrefetchMaxBytes() {
		return nil
	}
	if m.Layers[next].loaded {
		return nil
	}
	ch := make(chan error, 1)
	go func() { ch <- m.Layers[next].ensureLoaded(m.get, m.getRaw) }()
	return ch
}

// startNextTokenPrefetch begins loading layer 0 for the NEXT token
// while the current token's LM head (and sampling, and the next
// embedding fetch) runs — the generic-arch counterpart of
// qwen4exp/deepseek41 prefetchLayer(0) under the head. Unlike
// startLayerPrefetch there is no two-layers-resident peak to bound:
// the last layer has already been unloaded, so this holds exactly
// the one layer demand would load anyway, just earlier. No-op when
// layers stay resident (small/keepResident models: layer 0 is
// already loaded), on the float32 source, or with the kill switch.
// The channel is stashed in pendingLayer0; a second call while one
// is pending (or layer 0 already loaded) does nothing.
func (m *archModel) startNextTokenPrefetch() {
	if m.getRaw == nil || m.keepResident || len(m.Layers) <= 8 || m.pendingLayer0 != nil {
		return
	}
	if !speedEnvEnabled("LIGHTLLAMA_LAYER_PREFETCH") {
		return
	}
	if m.Layers[0].loaded {
		return
	}
	ch := make(chan error, 1)
	m.pendingLayer0 = ch
	go func() { ch <- m.Layers[0].ensureLoaded(m.get, m.getRaw) }()
}

// takeLayer0Prefetch returns the pending next-token layer-0 load, if
// any, clearing the stash. When none is pending it starts one now
// (cold first token: the load still overlaps the final-norm and
// embedding fetches the caller is about to do) and returns that.
// Nil when prefetch is off/resident: the caller demand-loads.
func (m *archModel) takeLayer0Prefetch() chan error {
	if m.pendingLayer0 == nil {
		m.startNextTokenPrefetch()
	}
	ch := m.pendingLayer0
	m.pendingLayer0 = nil
	return ch
}

type archModel struct {
	Cfg     archConfig
	Layers  []*archLayer
	Experts expertSource // nil for dense-only models

	// KVQuant/KVMax configure NewKV: Quant "" (f32) | "q8_0" | "q4_0";
	// KVMax 0 = sliding window from metadata, else unbounded. KVMax is
	// an upper bound (the CLI context plan): a smaller sliding window
	// still wins on sliding layers, KVMax caps the global layers.
	KVQuant string
	KVMax   int

	finalNorm []float32
	embedRow  func(token int) ([]float32, error)
	lmHead    func(h []float32) ([]float32, error) // h is final-normed
	get       tensorGetter
	getRaw    rawTensorGetter // nil = float32-only source
	loadOnce  sync.Once
	loadErr   error

	// Speed hooks (fase5), nil = off. prefetchNext is called after a
	// layer routes during single-token Forward: it records the choices
	// and warms the predicted experts of layer+1 (fetch_cache.go,
	// admission-controlled, LIGHTLLAMA_PREFETCH=0 disables scheduling).
	// recordChoices only records (batched prefill: scheduling a union
	// of every position's routing would waste CDN bytes).
	prefetchNext  func(layer int, choices []ExpertChoice)
	recordChoices func(layer int, choices []ExpertChoice)

	// warmHead, when set, starts streaming LM-head row chunks into
	// the SSD cache in the background (once, closure-guarded), so
	// the head fetch overlaps trunk compute instead of starting
	// after the last layer. Generic-arch counterpart of qwen4exp's
	// warmHead / deepseek41's warmRows; wired by loadArchModel for
	// the aligned quantized head. Demand chunk reads join in-flight
	// warm fetches through the chunk-cache singleflight.
	warmHead func()

	// pendingLayer0 is a next-token layer-0 load started under the
	// previous token's LM head (startNextTokenPrefetch), drained at
	// the start of the next forward/prefill. Buffered, so the load
	// goroutine never blocks on a caller that stops generating; the
	// layer simply stays resident until then. Same single-sequence
	// assumption as the rest of archModel (layers unload per token,
	// so concurrent forwards on one model were never safe).
	pendingLayer0 chan error

	// Prompt-KV cache (generic counterpart of qwen4exp's prompt
	// cache): the KV after cachedIDs were fed, plus the step that
	// state produced. Chat re-encodes the full history every turn,
	// so the new prompt usually extends cachedIDs; reusing the KV
	// and prefilling only the suffix is bit-identical to a full
	// re-prefill (generic arch state is KV only — SSM/hybrid layers
	// are rejected in parseArchConfig) and removes most of TTFT on
	// multi-turn chat. Valid only under the KVQuant/KVMax it was
	// built with (the context plan can change per turn). Guarded by
	// promptMu TryLock: a concurrent generation runs uncached.
	// LIGHTLLAMA_PROMPT_CACHE=0 disables (shared with qwen4exp).
	promptMu      sync.Mutex
	cachedKV      []*KVCache
	cachedIDs     []int
	cachedStep    archStep
	cachedKVQuant string
	cachedKVMax   int

	// keepResident: small dense model whose whole quantized tensor
	// set fits the resident budget (keepDenseResident). Layers (and
	// the lm-head, wired by the loaders) stay in RAM across tokens
	// instead of unload/reload per token — the >8-layer streaming
	// rule exists for giants, and applying it to a 24-layer 0.5B
	// re-read its entire trunk from SSD/CDN cache every token.
	keepResident bool
}

// residentDenseBudget bounds whole-model quantized residency for
// small dense GGUFs. Default 1 GiB (covers 0.5-1.5B-class quants
// whole, head included); LIGHTLLAMA_RESIDENT_MAX_MB overrides,
// 0 disables residency (old streaming behaviour everywhere).
func residentDenseBudget() int64 {
	if v := os.Getenv("LIGHTLLAMA_RESIDENT_MAX_MB"); v != "" {
		if mb, err := strconv.Atoi(v); err == nil && mb >= 0 {
			return int64(mb) << 20
		}
	}
	return 1 << 30
}

// keepDenseResident reports whether this model should stay resident:
// dense only (MoE experts keep streaming by design), quantized-raw
// source only (float32 expansion would multiply the estimate), and
// the sum of every tensor's on-disk bytes within budget. Unknown
// tensor types (tensorBytes 0) refuse residency rather than guess.
func keepDenseResident(info *GGUFInfo, cfg archConfig, hasRaw bool) bool {
	if !hasRaw || cfg.ExpertCount > 0 || info == nil {
		return false
	}
	budget := residentDenseBudget()
	if budget <= 0 {
		return false
	}
	var total int64
	for _, t := range info.Tensors {
		n := int64(tensorBytes(t))
		if n <= 0 {
			return false
		}
		total += n
		if total > budget {
			return false
		}
	}
	return total > 0
}

// shouldUnloadLayers is the per-token layer streaming rule: only
// deep models stream, and never a resident small dense model.
func (m *archModel) shouldUnloadLayers() bool {
	return len(m.Layers) > 8 && !m.keepResident
}

// residentLMHead loads the head matrix once (quantized, via getRaw)
// and dots it in RAM per token, instead of streaming vocab/1024
// row chunks through the chunk cache/local file every token (149
// chunk reads per token for a 152k vocab). Any load/shape failure
// falls back to the chunked head permanently for this session: the
// streamed path is always correct, residency is only speed.
func residentLMHead(getRaw rawTensorGetter, headName string, vocab, hidden int,
	fallback func(h []float32) ([]float32, error)) func(h []float32) ([]float32, error) {
	var q *quantMatrix
	var loadOnce sync.Once
	return func(h []float32) ([]float32, error) {
		loadOnce.Do(func() {
			t, data, err := getRaw(headName)
			if err != nil {
				return
			}
			if m, err := newQuantMatrix(t.Type, data, vocab, hidden); err == nil {
				q = m
			}
		})
		if q == nil {
			return fallback(h)
		}
		return q.matvec(h)
	}
}

// assembleArch validates every layer against the tensor table and wires
// lazy resident loads. It performs no I/O itself: get/embedRow/lmHead/
// experts are the caller's sources (CDN or in-memory).
func assembleArch(info *GGUFInfo, cfg archConfig, get tensorGetter, getRaw rawTensorGetter, experts expertSource,
	embedRow func(int) ([]float32, error), lmHead func([]float32) ([]float32, error)) (*archModel, error) {
	if get == nil || embedRow == nil || lmHead == nil {
		return nil, fmt.Errorf("architecture %s: nil weight source", cfg.Arch)
	}
	idx := tensorIndex(info)
	m := &archModel{Cfg: cfg, Experts: experts, embedRow: embedRow, lmHead: lmHead, get: get, getRaw: getRaw,
		keepResident: keepDenseResident(info, cfg, getRaw != nil)}
	if _, ok := idx["output_norm.weight"]; !ok {
		return nil, fmt.Errorf("architecture %s: output_norm.weight missing", cfg.Arch)
	}
	// want registers a required tensor, validating its GGUF dims against
	// the config; opt does the same only when the tensor exists.
	want := func(l *archLayer, name string, dims []uint64, dst *[]float32) error {
		t, ok := idx[name]
		if !ok {
			return fmt.Errorf("architecture %s: required tensor %s missing", cfg.Arch, name)
		}
		if len(t.Dims) != len(dims) {
			return fmt.Errorf("architecture %s: %s dims %v, want %v", cfg.Arch, name, t.Dims, dims)
		}
		n := 1
		for i, d := range dims {
			if t.Dims[i] != d {
				return fmt.Errorf("architecture %s: %s dims %v, want %v", cfg.Arch, name, t.Dims, dims)
			}
			n *= int(d)
		}
		l.pending = append(l.pending, pendingTensor{name: name, dst: dst, want: n})
		return nil
	}
	opt := func(l *archLayer, name string, dims []uint64, dst *[]float32) error {
		if _, ok := idx[name]; !ok {
			return nil
		}
		return want(l, name, dims, dst)
	}
	// wantMat/optMat register a [cols rows] projection matrix: resident
	// quantized when the source offers raw bytes, float32 otherwise.
	wantMat := func(l *archLayer, name string, dims []uint64, dst *weightMatrix) error {
		t, ok := idx[name]
		if !ok {
			return fmt.Errorf("architecture %s: required tensor %s missing", cfg.Arch, name)
		}
		if len(dims) != 2 || len(t.Dims) != 2 || t.Dims[0] != dims[0] || t.Dims[1] != dims[1] {
			return fmt.Errorf("architecture %s: %s dims %v, want %v", cfg.Arch, name, t.Dims, dims)
		}
		cols, rows := int(dims[0]), int(dims[1])
		l.pending = append(l.pending, pendingTensor{name: name, mdst: dst, want: rows * cols, rows: rows, cols: cols})
		return nil
	}
	optMat := func(l *archLayer, name string, dims []uint64, dst *weightMatrix) error {
		if _, ok := idx[name]; !ok {
			return nil
		}
		return wantMat(l, name, dims, dst)
	}
	H := uint64(cfg.Hidden)
	qRows, kvRows := uint64(cfg.NHead*cfg.HeadDim), uint64(cfg.NKVHead*cfg.HeadDim)
	for i := 0; i < cfg.Layers; i++ {
		p := fmt.Sprintf("blk.%d.", i)
		l := &archLayer{}
		steps := []func() error{
			func() error { return opt(l, p+"attn_norm.weight", []uint64{H}, &l.AttnNorm) },
			func() error { return opt(l, p+"post_attention_norm.weight", []uint64{H}, &l.PostAttnNorm) },
			func() error { return wantMat(l, p+"attn_q.weight", []uint64{H, qRows}, &l.Wq) },
			func() error { return wantMat(l, p+"attn_k.weight", []uint64{H, kvRows}, &l.Wk) },
			func() error { return wantMat(l, p+"attn_v.weight", []uint64{H, kvRows}, &l.Wv) },
			func() error { return wantMat(l, p+"attn_output.weight", []uint64{qRows, H}, &l.Wo) },
			func() error { return optMat(l, p+"attn_gate.weight", []uint64{H, qRows}, &l.AttnGate) },
			func() error { return opt(l, p+"attn_q.bias", []uint64{qRows}, &l.Bq) },
			func() error { return opt(l, p+"attn_k.bias", []uint64{kvRows}, &l.Bk) },
			func() error { return opt(l, p+"attn_v.bias", []uint64{kvRows}, &l.Bv) },
			func() error { return opt(l, p+"attn_output.bias", []uint64{H}, &l.Bo) },
			func() error { return opt(l, p+"attn_q_norm.weight", []uint64{uint64(cfg.HeadDim)}, &l.QNorm) },
			func() error { return opt(l, p+"attn_k_norm.weight", []uint64{uint64(cfg.HeadDim)}, &l.KNorm) },
			func() error { return opt(l, p+"attn_v_norm.weight", []uint64{uint64(cfg.HeadDim)}, &l.VNorm) },
			func() error { return opt(l, p+"ffn_norm.weight", []uint64{H}, &l.FFNNorm) },
			// Glimmer spells it post_ffw_norm; other converters
			// post_ffn_norm. Exactly one is registered: silently
			// ignoring the real name dropped the norm entirely.
			func() error {
				if _, ok := idx[p+"post_ffw_norm.weight"]; ok {
					return opt(l, p+"post_ffw_norm.weight", []uint64{H}, &l.PostFFNNorm)
				}
				return opt(l, p+"post_ffn_norm.weight", []uint64{H}, &l.PostFFNNorm)
			},
		}
		for _, step := range steps {
			if err := step(); err != nil {
				return nil, err
			}
		}
		if idx[p+"attn_norm.weight"].Name == "" && idx[p+"post_attention_norm.weight"].Name == "" {
			return nil, fmt.Errorf("architecture %s: layer %d has neither attn_norm nor post_attention_norm", cfg.Arch, i)
		}
		if idx[p+"ffn_norm.weight"].Name == "" && idx[p+"post_ffn_norm.weight"].Name == "" && idx[p+"post_ffw_norm.weight"].Name == "" {
			return nil, fmt.Errorf("architecture %s: layer %d has neither ffn_norm nor post_ffn_norm/post_ffw_norm", cfg.Arch, i)
		}
		_, hasExperts := idx[p+"ffn_gate_exps.weight"]
		_, hasDense := idx[p+"ffn_gate.weight"]
		switch {
		case hasExperts:
			l.MoE = true
			if experts == nil {
				return nil, fmt.Errorf("architecture %s: layer %d is MoE but no expert source given", cfg.Arch, i)
			}
			if cfg.ExpertCount <= 0 || cfg.ExpertTopK <= 0 {
				return nil, fmt.Errorf("architecture %s: layer %d MoE but expert_count/topk unknown", cfg.Arch, i)
			}
			for _, suffix := range []string{"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"} {
				t, ok := idx[p+suffix]
				if !ok || len(t.Dims) != 3 || int(t.Dims[2]) != cfg.ExpertCount {
					return nil, fmt.Errorf("architecture %s: %s dims %v, want [.. .. %d]", cfg.Arch, p+suffix, t.Dims, cfg.ExpertCount)
				}
			}
			l.RouterCfg = routerConfig{Mode: cfg.RouterMode, Renorm: cfg.RouterRenorm, Scale: cfg.RouterScale}
			if err := wantMat(l, p+"ffn_gate_inp.weight", []uint64{H, uint64(cfg.ExpertCount)}, &l.Router); err != nil {
				return nil, err
			}
			if err := opt(l, p+"exp_probs_b.bias", []uint64{uint64(cfg.ExpertCount)}, &l.RouterBias); err != nil {
				return nil, err
			}
			if _, hasBias := idx[p+"exp_probs_b.bias"]; hasBias &&
				archMetaInt(info, cfg.Arch, ".expert_gating_func", 0) == 0 {
				l.RouterCfg.Mode = "sigmoid" // DeepSeek noaux_tc signature
			}
			// Shared expert: all-or-none gate/up/down, optional sigmoid gate.
			sg, hasShared := idx[p+"ffn_gate_shexp.weight"]
			if hasShared {
				if len(sg.Dims) != 2 || int(sg.Dims[0]) != cfg.Hidden {
					return nil, fmt.Errorf("architecture %s: %s dims %v, want [%d inter]", cfg.Arch, sg.Name, sg.Dims, cfg.Hidden)
				}
				l.sharedInter = int(sg.Dims[1])
				si := uint64(l.sharedInter)
				for _, s := range []struct {
					name string
					dims []uint64
					dst  *weightMatrix
				}{
					{p + "ffn_gate_shexp.weight", []uint64{H, si}, &l.sharedGateW},
					{p + "ffn_up_shexp.weight", []uint64{H, si}, &l.sharedUpW},
					{p + "ffn_down_shexp.weight", []uint64{si, H}, &l.sharedDownW},
				} {
					if err := wantMat(l, s.name, s.dims, s.dst); err != nil {
						return nil, err
					}
				}
				// Shared gate is [hidden] in some conversions, [hidden 1]
				// in others; accept both, same values either way.
				if gt, ok := idx[p+"ffn_gate_inp_shexp.weight"]; ok {
					dims := []uint64{H}
					if len(gt.Dims) == 2 {
						dims = []uint64{H, 1}
					}
					if err := want(l, p+"ffn_gate_inp_shexp.weight", dims, &l.SharedGate); err != nil {
						return nil, err
					}
				}
			}
		case hasDense:
			gate := idx[p+"ffn_gate.weight"]
			if len(gate.Dims) != 2 || int(gate.Dims[0]) != cfg.Hidden {
				return nil, fmt.Errorf("architecture %s: %s dims %v, want [%d inter]", cfg.Arch, gate.Name, gate.Dims, cfg.Hidden)
			}
			l.Inter = int(gate.Dims[1])
			inter := uint64(l.Inter)
			for _, s := range []struct {
				name string
				dims []uint64
				dst  *weightMatrix
			}{
				{p + "ffn_gate.weight", []uint64{H, inter}, &l.Gate},
				{p + "ffn_up.weight", []uint64{H, inter}, &l.Up},
				{p + "ffn_down.weight", []uint64{inter, H}, &l.Down},
			} {
				if err := wantMat(l, s.name, s.dims, s.dst); err != nil {
					return nil, err
				}
			}
		default:
			return nil, fmt.Errorf("architecture %s: layer %d has neither dense ffn_gate nor MoE ffn_gate_exps (non-SwiGLU FFN?)", cfg.Arch, i)
		}
		m.Layers = append(m.Layers, l)
	}
	return m, nil
}

// archModelFromTensors assembles from dequantized in-memory tensors
// (tests, local files already loaded). Expert weights still come from the
// expertSource, exactly as in the CDN path.
func archModelFromTensors(info *GGUFInfo, tensors map[string][]float32, experts expertSource) (*archModel, error) {
	cfg, err := parseArchConfig(info)
	if err != nil {
		return nil, err
	}
	embd, ok := tensors["token_embd.weight"]
	if !ok || len(embd) != cfg.Vocab*cfg.Hidden {
		return nil, fmt.Errorf("architecture %s: token_embd.weight %d values, want %d", cfg.Arch, len(embd), cfg.Vocab*cfg.Hidden)
	}
	head := embd
	if !cfg.Tied {
		head, ok = tensors["output.weight"]
		if !ok || len(head) != cfg.Vocab*cfg.Hidden {
			return nil, fmt.Errorf("architecture %s: output.weight %d values, want %d", cfg.Arch, len(head), cfg.Vocab*cfg.Hidden)
		}
	}
	get := func(name string) ([]float32, error) {
		vals, ok := tensors[name]
		if !ok {
			return nil, fmt.Errorf("tensor %s not in provided weight map", name)
		}
		return vals, nil
	}
	embedRow := func(token int) ([]float32, error) {
		return append([]float32(nil), embd[token*cfg.Hidden:(token+1)*cfg.Hidden]...), nil
	}
	lmHead := func(h []float32) ([]float32, error) {
		return matvecParallel(head, h, cfg.Vocab, cfg.Hidden), nil
	}
	return assembleArch(info, cfg, get, nil, experts, embedRow, lmHead)
}

// --- CDN assembly -----------------------------------------------------------

// tensorRowBytes returns the on-disk size of one [hidden] row of a
// [hidden rows] tensor and whether rows are ggml-block-aligned (so a row
// range can be fetched/dequantized independently).
func tensorRowBytes(t TensorInfo, hidden int) (int64, bool) {
	gi, ok := ggmlTypes[t.Type]
	if !ok || hidden%gi.blockElems != 0 {
		return 0, false
	}
	return int64(hidden/gi.blockElems) * int64(gi.blockBytes), true
}

// tensorRowFetcher fetches/dequantizes row ranges of a [hidden rows]
// tensor (embedding / lm-head) by HTTP Range through the SSD chunk cache.
// Unaligned rows fall back to one whole-tensor load, sliced in RAM.
func tensorRowFetcher(m Model, info *GGUFInfo, t TensorInfo, hidden int) func(start, count int) ([]float32, error) {
	rowBytes, aligned := tensorRowBytes(t, hidden)
	if !aligned {
		var once sync.Once
		var whole []float32
		var wholeErr error
		return func(start, count int) ([]float32, error) {
			once.Do(func() { whole, _, wholeErr = loadTensorRemote(m, info, t) })
			if wholeErr != nil {
				return nil, wholeErr
			}
			if (start+count)*hidden > len(whole) {
				return nil, fmt.Errorf("%s: rows [%d,%d) beyond %d values", t.Name, start, start+count, len(whole))
			}
			return append([]float32(nil), whole[start*hidden:(start+count)*hidden]...), nil
		}
	}
	return func(start, count int) ([]float32, error) {
		length := int64(count) * rowBytes
		byteStart := info.DataStart + int64(t.Offset) + int64(start)*rowBytes
		key := rowChunkCacheKey(m, t.Name, start, count, byteStart, length)
		data, _, err := fetchModelChunk(m, key, byteStart, length)
		if err != nil {
			return nil, err
		}
		slice := TensorInfo{Name: t.Name, Dims: []uint64{uint64(hidden), uint64(count)}, Type: t.Type}
		return dequantTensor(slice, data)
	}
}

// lmHeadChunkWorkers bounds parallel LM-head chunk fetch+dot: up to
// LIGHTLLAMA_FETCH_PARALLEL streams (the same knob as every other
// fetch path), but never more than ~64 MiB of chunk buffers in
// flight, so a wide-hidden float32 chunk cannot multiply peak RAM.
// 1 keeps the old one-chunk-ahead pipeline.
func lmHeadChunkWorkers(chunkBytes int64, ranges int) int {
	workers := fetchParallelWorkers()
	if chunkBytes > 0 {
		if byMem := int((64 << 20) / chunkBytes); byMem < workers {
			workers = byMem
		}
	}
	if workers > ranges {
		workers = ranges
	}
	if workers < 1 {
		workers = 1
	}
	return workers
}

// chunkedLMHead computes logits streaming the head matrix in row
// chunks: peak extra RAM is the in-flight chunks (bounded by
// lmHeadChunkWorkers), never vocab x hidden. Chunks fetch+dequant+
// dot in parallel — sequential chunk fetches made a cold head pure
// single-stream CDN latency after the trunk (deepseek41's ds41LMHead
// already parallelises for exactly this reason; the generic path
// did not). Each worker dots its chunk serially (matvec: same
// per-row dotF32 grouping as matvecParallel), so logits are
// bit-identical; workers write disjoint logit ranges. The first
// error by chunk order is returned, and no new chunk fetch starts
// after an error.
func chunkedLMHead(h []float32, vocab, hidden, chunkRows int,
	fetchRows func(start, count int) ([]float32, error)) ([]float32, error) {
	ranges := lmHeadChunkRanges(vocab, chunkRows)
	logits := make([]float32, vocab)
	workers := lmHeadChunkWorkers(int64(chunkRows)*int64(hidden)*4, len(ranges))
	if workers <= 1 {
		for _, r := range ranges {
			start, count := r.start, r.count
			w, err := fetchRows(start, count)
			if err != nil {
				return nil, err
			}
			if len(w) != count*hidden {
				return nil, fmt.Errorf("lm-head rows [%d,%d): %d values, want %d", start, start+count, len(w), count*hidden)
			}
			copy(logits[start:], matvecParallel(w, h, count, hidden))
		}
		return logits, nil
	}
	errs := make([]error, len(ranges))
	jobs := make(chan int)
	var wg sync.WaitGroup
	var minFailed atomic.Int64
	minFailed.Store(int64(len(ranges)))
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for idx := range jobs {
				if int64(idx) > minFailed.Load() {
					continue
				}
				r := ranges[idx]
				w, err := fetchRows(r.start, r.count)
				if err == nil && len(w) != r.count*hidden {
					err = fmt.Errorf("lm-head rows [%d,%d): %d values, want %d", r.start, r.start+r.count, len(w), r.count*hidden)
				}
				if err != nil {
					errs[idx] = err
					for {
						cur := minFailed.Load()
						if int64(idx) >= cur || minFailed.CompareAndSwap(cur, int64(idx)) {
							break
						}
					}
					continue
				}
				copy(logits[r.start:], matvec(w, h, r.count, hidden))
			}
		}()
	}
	for idx := range ranges {
		jobs <- idx
	}
	close(jobs)
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return logits, nil
}

// rawRowFetcher fetches the raw GGML bytes of rows [start,start+count)
// of a [hidden rows] tensor, without dequantizing.
type rawRowFetcher func(start, count int) ([]byte, error)

// tensorRawRowFetcher is tensorRowFetcher without the dequant step, for
// the quantized lm-head. ok=false when rows are not block-aligned.
func tensorRawRowFetcher(m Model, info *GGUFInfo, t TensorInfo, hidden int) (rawRowFetcher, bool) {
	rowBytes, aligned := tensorRowBytes(t, hidden)
	if !aligned {
		return nil, false
	}
	return func(start, count int) ([]byte, error) {
		length := int64(count) * rowBytes
		byteStart := info.DataStart + int64(t.Offset) + int64(start)*rowBytes
		// Same cache key as tensorRowFetcher: raw and dequantized row
		// loads share SSD chunks.
		key := rowChunkCacheKey(m, t.Name, start, count, byteStart, length)
		data, _, err := fetchModelChunk(m, key, byteStart, length)
		return data, err
	}, true
}

// chunkedLMHeadQuantized is chunkedLMHead over raw quantized row
// chunks: each chunk is dotted block-by-block (qmatvec.go), so peak
// RAM is the in-flight chunks of GGML bytes (bounded by
// lmHeadChunkWorkers) plus logits, never chunkRows*hidden float32.
// Chunks fetch+dot in parallel (up to LIGHTLLAMA_FETCH_PARALLEL
// streams): the previous one-chunk-ahead pipeline still fetched the
// whole head over a single CDN stream, so a cold Glimmer-class head
// (198 chunks, ~578 MB) serialised after the trunk at single-stream
// rate while ds41LMHead already used 8. Each worker dots its chunk
// serially via quantMatrix.rowDot — the exact per-row arithmetic
// q.matvec runs — so logits are bit-identical, and workers write
// disjoint logit ranges. With one worker the old one-ahead pipeline
// (parallel matvec per chunk) is kept. First error by chunk order
// wins; no new chunk fetch starts after an error.
func chunkedLMHeadQuantized(h []float32, vocab, hidden, chunkRows int, typ uint32,
	fetchRaw rawRowFetcher, namespace ...uint64) ([]float32, error) {
	if chunkRows <= 0 {
		chunkRows = lmHeadChunkRows
	}
	if len(h) != hidden {
		return nil, fmt.Errorf("lm-head: h has %d values, want hidden %d", len(h), hidden)
	}
	ranges := lmHeadChunkRanges(vocab, chunkRows)
	logits := make([]float32, vocab)
	var chunkBytes int64
	if gi, ok := ggmlTypes[typ]; ok && gi.blockElems > 0 {
		chunkBytes = int64(chunkRows) * int64(hidden/gi.blockElems) * int64(gi.blockBytes)
	}
	workers := lmHeadChunkWorkers(chunkBytes, len(ranges))
	// The old parallel head path bypassed GPU dispatch completely.
	// Keep the identical chunk/cache keys, but encode several resident
	// projections into one Metal command and write contiguous logits.
	if d := gpuDispatcherFor(); d != nil && speedEnvEnabled("LIGHTLLAMA_METAL_HEAD_BATCH") {
		if _, ok := d.grouped(); ok && gpu.MatVecSupportedTypeFor(d.backend.Kind(), typ) &&
			chunkBytes > 0 && int64(chunkRows)*int64(hidden) >= d.minElems {
			if len(namespace)>0 && namespace[0]!=0 && d.backend.Kind()==gpu.KindMetal &&
                speedEnvEnabled("LIGHTLLAMA_METAL_HEAD_MERGE") && speedEnvEnabled("LIGHTLLAMA_METAL_STABLE_WEIGHTS") &&
                nativeResources.level.Load()==0 && chunkBytes<=32<<20 && len(ranges)>1 {
                return mergedLMHeadQuantized(d,h,logits,ranges,typ,hidden,chunkBytes,workers,fetchRaw,namespace[0])
            }
			return groupedLMHeadQuantized(d, h, logits, ranges, typ, hidden, chunkBytes, workers, fetchRaw,namespace...)
		}
	}
	if workers <= 1 {
		// One chunk ahead: fetch of chunk i+1 runs while chunk i dots.
		type chunkResult struct {
			data []byte
			err  error
		}
		fetchAsync := func(r rowRange) chan chunkResult {
			ch := make(chan chunkResult, 1)
			go func() {
				data, err := fetchRaw(r.start, r.count)
				ch <- chunkResult{data, err}
			}()
			return ch
		}
		var next chan chunkResult
		if len(ranges) > 0 {
			next = fetchAsync(ranges[0])
		}
		for i, r := range ranges {
			res := <-next
			if i+1 < len(ranges) {
				next = fetchAsync(ranges[i+1])
			}
			if res.err != nil {
				return nil, res.err
			}
			q, err := newQuantMatrix(typ, res.data, r.count, hidden)
			if err != nil {
				return nil, fmt.Errorf("lm-head rows [%d,%d): %w", r.start, r.start+r.count, err)
			}
			part, err := q.matvec(h)
			if err != nil {
				return nil, err
			}
			copy(logits[r.start:], part)
		}
		return logits, nil
	}
	errs := make([]error, len(ranges))
	jobs := make(chan int)
	var wg sync.WaitGroup
	var minFailed atomic.Int64
	minFailed.Store(int64(len(ranges)))
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for idx := range jobs {
				if int64(idx) > minFailed.Load() {
					continue
				}
				r := ranges[idx]
				data, err := fetchRaw(r.start, r.count)
				var q *quantMatrix
				if err == nil {
					q, err = newQuantMatrix(typ, data, r.count, hidden)
					if err != nil {
						err = fmt.Errorf("lm-head rows [%d,%d): %w", r.start, r.start+r.count, err)
					}
				}
				if err != nil {
					errs[idx] = err
					for {
						cur := minFailed.Load()
						if int64(idx) >= cur || minFailed.CompareAndSwap(cur, int64(idx)) {
							break
						}
					}
					continue
				}
				// Two rows interleaved (rowRangeDot), like every other
				// matvec: the head is ~15% of decode parameters and was
				// the one large projection still dotting single rows,
				// leaving the f64 accumulator latency chain unhidden.
				// Per-row grouping is unchanged: bit-identical logits.
				scratchLen := max(q.info.blockElems, scalarChunkElems)
				scratch := make([]float32, 2*scratchLen)
				q.rowRangeDot(0, r.count, h, logits[r.start:r.start+r.count],
					scratch[:scratchLen], scratch[scratchLen:])
			}
		}()
	}
	for idx := range ranges {
		jobs <- idx
	}
	close(jobs)
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return logits, nil
}

// Combine contiguous raw rows into a single resident matrix per group
// rather than encoding dozens of tiny kernels. The original source
// chunks/SSD keys are unchanged. Only the first invocation allocates
// the merged bytes; stable identity avoids future CPU copies entirely.
// The bounded cold allocation is at most 64 MiB and real output rows
// always retain their original order.
func mergedLMHeadQuantized(d *gpuDispatcher,h,logits []float32,ranges []rowRange,typ uint32,hidden int,chunkBytes int64,workers int,fetchRaw rawRowFetcher,ns uint64)([]float32,error) {
 gi,ok:=ggmlTypes[typ]
 if !ok||gi.blockElems<=0||hidden%gi.blockElems!=0||chunkBytes<=0 {return nil,fmt.Errorf("lm-head merged: unsupported geometry")}
 rowBytes:=hidden/gi.blockElems*gi.blockBytes
 groupSize:=min(64,max(1,int((64<<20)/chunkBytes)))
 // Once every merged extent is resident, combine the entire LM head
 // into one command. No extra weight upload, no extra logits copy.
 if ns!=0 && speedEnvEnabled("LIGHTLLAMA_METAL_HEAD_WIDE") && len(ranges)>groupSize {
  wide:=make([]rowRange,0,(len(ranges)+groupSize-1)/groupSize)
  contiguous:=true
  for base:=0;base<len(ranges);base+=groupSize {
   group:=ranges[base:min(base+groupSize,len(ranges))]
   first,last:=group[0],group[len(group)-1]
   merged:=rowRange{start:first.start,count:last.start+last.count-first.start}
   if len(wide)>0 && wide[len(wide)-1].start+wide[len(wide)-1].count!=merged.start {contiguous=false;break}
   wide=append(wide,merged)
  }
  if contiguous && len(wide)>1 && len(wide)<=64 && wide[0].start==0 && wide[len(wide)-1].start+wide[len(wide)-1].count==len(logits) {
   started:=time.Now()
   if d.tryResidentHead(ns,typ,hidden,wide,h,logits) {
    mergedHeadGroups.Add(int64(len(wide)));mergedHeadRows.Add(int64(len(logits)))
    recordCompute(time.Since(started),int64(len(logits))*int64(hidden))
    return logits,nil
   }
  }
 }
 for base:=0;base<len(ranges);base+=groupSize {
  group:=ranges[base:min(base+groupSize,len(ranges))]
  first,last:=group[0],group[len(group)-1]
  merged:=rowRange{start:first.start,count:last.start+last.count-first.start}
  dst:=logits[merged.start:merged.start+merged.count]
  started:=time.Now()
  if d.tryResidentHead(ns,typ,hidden,[]rowRange{merged},h,dst) {
   mergedHeadGroups.Add(1);mergedHeadRows.Add(int64(merged.count))
   recordCompute(time.Since(started),int64(len(dst))*int64(hidden));continue
  }
  data:=make([]byte,merged.count*rowBytes)
  errs:=make([]error,len(group))
  var wg sync.WaitGroup
  for w:=0;w<max(1,min(workers,len(group)));w++ {
   wg.Add(1)
   go func(w int){defer wg.Done();for j:=w;j<len(group);j+=max(1,min(workers,len(group))){
    r:=group[j]
    b,err:=fetchRaw(r.start,r.count)
    if err==nil && len(b)!=r.count*rowBytes {err=fmt.Errorf("lm-head merged rows %d: %d bytes, want %d",r.start,len(b),r.count*rowBytes)}
    if err!=nil {errs[j]=err;continue}
    offset:=(r.start-merged.start)*rowBytes
    copy(data[offset:offset+len(b)],b)
   }}(w)
  }
  wg.Wait()
  for _,err:=range errs {if err!=nil {return nil,err}}
  q,err:=newQuantMatrix(typ,data,merged.count,hidden)
  if err!=nil {return nil,err}
  q.gpuIdentity=gpuWeightIdentity{ns,-1,merged.start,0}
  started=time.Now()
  gpuOK:=d.tryMatVec(q,h,dst)
  if gpuOK {gpuOK=d.verifyOnce(gpuVerificationKey{op:7,g:typ},func()bool{return gpuCheckRows(q,h,dst)})}
  if !gpuOK {q.matvecCPUInto(h,dst,0)} else {mergedHeadGroups.Add(1);mergedHeadRows.Add(int64(merged.count))}
  recordCompute(time.Since(started),int64(len(dst))*int64(hidden))
 }
 return logits,nil
}

// groupedLMHeadQuantized preserves the prewarm/fetch chunk boundaries,
// bounds transient reads to 64 MiB, and uses at most 16 projections
// per GPU command. A refused batch is recomputed from its already
// fetched weights on CPU; errors never leave half a logits vector.
func groupedLMHeadQuantized(d *gpuDispatcher, h, logits []float32, ranges []rowRange,
	typ uint32, hidden int, chunkBytes int64, workers int, fetchRaw rawRowFetcher,namespace ...uint64) ([]float32, error) {
	var ns uint64;if len(namespace)>0 {ns=namespace[0]}
	groupSize := min(16, max(1, int((64<<20)/chunkBytes)))
	for base := 0; base < len(ranges); {
        // Warm resident head ranges require no host staging. Use up to
        // four times the original chunk group (256 MiB/64 ranges) in
        // one command; on a partial hit keep the bounded cold path.
        if ns!=0 && chunkBytes>0 && speedEnvEnabled("LIGHTLLAMA_METAL_HEAD_WIDE") {
            wideSize:=min(64,max(groupSize,int((256<<20)/chunkBytes)))
            wide:=ranges[base:min(base+wideSize,len(ranges))]
            if len(wide)>groupSize {
                lo,last:=wide[0].start,wide[len(wide)-1]
                dst:=logits[lo:last.start+last.count]
                started:=time.Now()
                if d.tryResidentHead(ns,typ,hidden,wide,h,dst) {
                    recordCompute(time.Since(started),int64(len(dst))*int64(hidden))
                    base+=len(wide);continue
                }
            }
        }
		group := ranges[base:min(base+groupSize, len(ranges))]
        base+=len(group)
		lo:=group[0].start;last:=group[len(group)-1];dst:=logits[lo:last.start+last.count]
		started:=time.Now()
		if d.tryResidentHead(ns,typ,hidden,group,h,dst) {recordCompute(time.Since(started),int64(len(dst))*int64(hidden));continue}
		mats := make([]*quantMatrix, len(group))
		errs := make([]error, len(group))
		// The fetch cache already deduplicates reads and bounds CDN
		// concurrency; this group has an independent per-head worker cap.
		jobs := make(chan int)
		var wg sync.WaitGroup
		for i := 0; i < min(workers, len(group)); i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for j := range jobs {
					r := group[j]
					data, err := fetchRaw(r.start, r.count)
					if err == nil {
						mats[j], err = newQuantMatrix(typ, data, r.count, hidden)
						if err==nil && ns!=0 {mats[j].gpuIdentity=gpuWeightIdentity{ns,-1,r.start,0}}
					}
					errs[j] = err
				}
			}()
		}
		for j := range group {
			jobs <- j
		}
		close(jobs)
		wg.Wait()
		for _, err := range errs {
			if err != nil {
				return nil, err
			}
		}
		start := time.Now()
		ok := len(mats) > 1 && d.tryBatch(mats, h, dst)
		if len(mats) == 1 {
			ok = d.tryMatVec(mats[0], h, dst)
		}
		if !ok {
			for j, q := range mats {
				r := group[j]
				q.matvecCPUInto(h, logits[r.start:r.start+r.count], 0)
			}
		}
		recordCompute(time.Since(start), int64(len(dst))*int64(hidden))
	}
	return logits, nil
}

// loadArchModel maps a remote GGUF into an archModel. It performs no
// weight I/O: resident tensors load per layer on first Forward, experts
// per routed token, embedding rows and lm-head chunks per token, all
// through the SSD chunk cache. Embedding/head dequantizability is checked
// up front so an IQ-quantized embedding fails here, not mid-generation.
func loadArchModel(m Model, info *GGUFInfo) (*archModel, error) {
	cfg, err := parseArchConfig(info)
	if err != nil {
		return nil, err
	}
	idx := tensorIndex(info)
	embd := idx["token_embd.weight"]
	if err := validateDequant(embd); err != nil {
		return nil, fmt.Errorf("architecture %s: token_embd.weight: %w", cfg.Arch, err)
	}
	headTensor := embd
	if !cfg.Tied {
		headTensor = idx["output.weight"]
		if err := validateDequant(headTensor); err != nil {
			return nil, fmt.Errorf("architecture %s: output.weight: %w", cfg.Arch, err)
		}
	}
	get := func(name string) ([]float32, error) {
		t, ok := idx[name]
		if !ok {
			return nil, fmt.Errorf("tensor %s not in mapped GGUF", name)
		}
		vals, _, err := loadTensorRemote(m, info, t)
		return vals, err
	}
	getRaw := func(name string) (TensorInfo, []byte, error) {
		t, ok := idx[name]
		if !ok {
			return TensorInfo{}, nil, fmt.Errorf("tensor %s not in mapped GGUF", name)
		}
		data, _, err := fetchTensorRawRemote(m, info, t)
		return t, data, err
	}
	embedRows := tensorRowFetcher(m, info, embd, cfg.Hidden)
	embedRow := func(token int) ([]float32, error) { return embedRows(token, 1) }
	var lmHead func(h []float32) ([]float32, error)
	var warmHead func()
	if headRaw, aligned := tensorRawRowFetcher(m, info, headTensor, cfg.Hidden); aligned {
		lmHead = func(h []float32) ([]float32, error) {
			return chunkedLMHeadQuantized(h, cfg.Vocab, cfg.Hidden, lmHeadChunkRows, headTensor.Type, headRaw)
		}
		if !keepDenseResident(info, cfg, true) {
			// Stream head chunks into the SSD cache under trunk
			// compute from the first forward (qwen4exp/deepseek41
			// already do this; generic arch started the head only
			// after the last layer). Raw chunks only: warming via
			// the dequantizing fetcher would burn CPU discarding
			// float32. Resident models load the whole head once
			// instead, so warming chunks there would duplicate it.
			var headOnce sync.Once
			warmHead = func() {
				headOnce.Do(func() {
					go func() {
						sem := make(chan struct{}, fetchParallelWorkers())
						var wg sync.WaitGroup
						for _, r := range lmHeadChunkRanges(cfg.Vocab, lmHeadChunkRows) {
							wg.Add(1)
							go func(start, count int) {
								defer wg.Done()
								sem <- struct{}{}
								defer func() { <-sem }()
								_, _ = headRaw(start, count)
							}(r.start, r.count)
						}
						wg.Wait()
					}()
				})
			}
		}
	} else {
		headRows := tensorRowFetcher(m, info, headTensor, cfg.Hidden)
		lmHead = func(h []float32) ([]float32, error) {
			return chunkedLMHead(h, cfg.Vocab, cfg.Hidden, lmHeadChunkRows, headRows)
		}
	}
	if keepDenseResident(info, cfg, true) {
		headName := "token_embd.weight"
		if !cfg.Tied {
			headName = "output.weight"
		}
		lmHead = residentLMHead(getRaw, headName, cfg.Vocab, cfg.Hidden, lmHead)
	}
	var experts expertSource
	if cfg.ExpertCount > 0 {
		experts = cdnExpertSource(m, info)
	}
	model, err := assembleArch(info, cfg, get, getRaw, experts, embedRow, lmHead)
	if err != nil {
		return nil, err
	}
	model.warmHead = warmHead
	if cfg.ExpertCount > 0 {
		// Single-file counterpart of the shard hook decode.go installs
		// for loadArchModelShards.
		model.prefetchNext = func(layer int, choices []ExpertChoice) {
			defaultExpertFetchCache().PrefetchNextLayer(m, info, layer, choices)
		}
		model.recordChoices = defaultExpertFetchCache().RecordChoices
	}
	return model, nil
}

// --- forward ----------------------------------------------------------------

func (m *archModel) NewKV() []*KVCache {
	kv := make([]*KVCache, len(m.Layers))
	for i := range kv {
		// Per-layer cap: sliding layers keep the window, global
		// (NoPE) layers keep everything — both bounded above by an
		// explicit KVMax (the applied context plan). KVMax must not
		// widen a sliding layer past its window: that would change
		// the model's attention semantics, not just its memory.
		max := m.Cfg.kvMaxForLayer(i)
		if m.KVMax > 0 && (max <= 0 || m.KVMax < max) {
			max = m.KVMax
		}
		kv[i] = &KVCache{Quant: m.KVQuant, Max: max}
	}
	return kv
}

type archStep struct {
	Hidden  []float32        // residual stream after the last layer
	Logits  []float32        // vocab logits (softcapped if configured)
	Choices [][]ExpertChoice // per layer; nil entry = dense layer
	Stats   fetchStats       // expert fetch accounting for this token
}

// Forward runs one token at absolute position pos. kv must come from
// NewKV and is appended in place, one entry per layer. On error the KV
// may already hold this token in earlier layers: discard it, do not retry
// the same position with the same cache.
func (m *archModel) Forward(token, pos int, kv []*KVCache) (archStep, error) {
	return m.forward(token, pos, kv, true)
}

func (m *archModel) ensureFinalNorm() error {
	cfg := m.Cfg
	m.loadOnce.Do(func() {
		vals, err := m.get("output_norm.weight")
		if err != nil {
			m.loadErr = err
			return
		}
		if len(vals) != cfg.Hidden {
			m.loadErr = fmt.Errorf("output_norm.weight: %d values, want %d", len(vals), cfg.Hidden)
			return
		}
		m.finalNorm = vals
	})
	return m.loadErr
}

// embedState returns the residual-stream input for one token.
func (m *archModel) embedState(token int) ([]float32, error) {
	cfg := m.Cfg
	if token < 0 || token >= cfg.Vocab {
		return nil, fmt.Errorf("architecture %s: token %d out of vocab %d", cfg.Arch, token, cfg.Vocab)
	}
	row, err := m.embedRow(token)
	if err != nil {
		return nil, fmt.Errorf("embedding token %d: %w", token, err)
	}
	return m.embedStateRow(token, row)
}

// embedStateRow is embedState from an already-fetched row (prefill
// dedupes repeated prompt tokens to one row fetch). The row is
// copied before scale/norm, so positions sharing a token never share
// a residual state.
func (m *archModel) embedStateRow(token int, row []float32) ([]float32, error) {
	cfg := m.Cfg
	if len(row) != cfg.Hidden {
		return nil, fmt.Errorf("embedding token %d: %d values, want %d", token, len(row), cfg.Hidden)
	}
	x := append([]float32(nil), row...)
	if cfg.EmbedNorm {
		// Glimmer: weightless RMSNorm on the embedding row instead
		// of an embedding scale.
		x = rmsNorm(x, nil, cfg.Eps)
	} else if cfg.EmbedScale != 1 {
		for i := range x {
			x[i] *= cfg.EmbedScale
		}
	}
	return x, nil
}

// finishStep applies final norm + lm-head to a completed residual state.
func (m *archModel) finishStep(step *archStep, x []float32) error {
	cfg := m.Cfg
	step.Hidden = x
	h := rmsNorm(x, m.finalNorm, cfg.Eps)
	logits, err := m.lmHead(h)
	if err != nil {
		return fmt.Errorf("lm-head: %w", err)
	}
	if len(logits) != cfg.Vocab {
		return fmt.Errorf("lm-head: %d logits, want vocab %d", len(logits), cfg.Vocab)
	}
	// Logit scale first, then softcap (Glimmer: 20*tanh(v*0.19611613/20)).
	applyLogitScaleSoftcap(logits, cfg.LogitScale, cfg.FinalSoftcap)
	step.Logits = logits
	return nil
}

// forward is Forward with optional logits. wantLogits=false skips the
// lm-head entirely: during prefill only the last prompt position's
// logits are sampled from, and the head is a vocab x hidden streamed
// matvec (plus its chunk fetches) per token — pure waste at every
// earlier position. Hidden/Choices/Stats are still filled.
func (m *archModel) forward(token, pos int, kv []*KVCache, wantLogits bool) (archStep, error) {
	var step archStep
	cfg := m.Cfg
	if pos < 0 {
		return step, fmt.Errorf("architecture %s: negative position %d", cfg.Arch, pos)
	}
	if len(kv) != len(m.Layers) {
		return step, fmt.Errorf("architecture %s: KV cache has %d layers, want %d (use NewKV)", cfg.Arch, len(kv), len(m.Layers))
	}
	if m.warmHead != nil {
		m.warmHead() // LM-head chunks stream under trunk compute
	}
	// Layer 0 loads (or is already loading from under the previous
	// token's LM head) while the final-norm and embedding rows
	// fetch, instead of serialising embed -> layer-0 fetch.
	prefetch := m.takeLayer0Prefetch()
	if err := m.ensureFinalNorm(); err != nil {
		m.pendingLayer0 = prefetch // keep for a retry; buffered, no leak
		return step, err
	}
	x, err := m.embedState(token)
	if err != nil {
		m.pendingLayer0 = prefetch
		return step, err
	}
	step.Choices = make([][]ExpertChoice, len(m.Layers))
	for i, l := range m.Layers {
		telemetrySetLayer(i, len(m.Layers))
		if prefetch != nil {
			if err := <-prefetch; err != nil {
				return step, fmt.Errorf("layer %d: %w", i, err)
			}
			prefetch = nil
		} else if err := l.ensureLoaded(m.get, m.getRaw); err != nil {
			return step, fmt.Errorf("layer %d: %w", i, err)
		}
		// Fetch layer i+1 while layer i computes (bounded, see
		// startLayerPrefetch); drained at the top of the next
		// iteration or before any error return below.
		prefetch = m.startLayerPrefetch(i+1, l)
		choices, stats, err := m.layerForward(x, l, i, kv[i], pos)
		if m.shouldUnloadLayers() {
			l.unload()
		}
		step.Stats.add(stats)
		if err != nil {
			if prefetch != nil {
				<-prefetch
			}
			return step, fmt.Errorf("layer %d: %w", i, err)
		}
		step.Choices[i] = choices
		// Next-layer expert prefetch / choice recording already
		// fired inside layerForward at route time (before this
		// layer's expert fetch), not here after the whole layer.
	}
	// Next token's layer 0 streams under the LM head / sampling.
	m.startNextTokenPrefetch()
	if !wantLogits {
		step.Hidden = x
		return step, nil
	}
	if err := m.finishStep(&step, x); err != nil {
		return step, err
	}
	return step, nil
}

// archPrefillChunk bounds positions per layerForwardBatch call: the
// matmat projections decode each quantized block once per chunk
// instead of once per position, and 32 keeps the transposed batch and
// per-worker sums cache-resident (see matmatChunk in qmatvec.go).
const archPrefillChunk = 32

// prefillBatch prefills the whole prompt layer-major: each layer's trunk
// loads once for all positions instead of once per position (Forward
// unloads every layer after every token on >8-layer models, so a
// 152-token chat template re-read the entire trunk from SSD 152 times),
// the projections run as matmat over position chunks (each quantized
// block decoded once per chunk, not once per position — the dense
// giant's real prefill bottleneck: measured 8.6x on Glimmer's FFN gate
// at n=32), expert slices are grouped by expert, the next layer's
// fetch overlaps this layer's compute, and the lm-head runs only for
// the last position. Numerically identical to token-by-token Forward:
// per layer, positions append to that layer's KV in order, so attention
// at position p sees exactly positions <= p, and matmat accumulation
// per position matches matvec bit for bit. Extra RAM is len(prompt)
// residual states (152 x 6656 x 4 B = 4 MB for Glimmer) plus one
// chunk's projection buffers. On error the KV is partially filled:
// discard it, as with Forward.
func (m *archModel) prefillBatch(prompt []int, kv []*KVCache, progress bool, genStart time.Time) (archStep, error) {
	return m.prefillBatchAt(prompt, kv, 0, progress, genStart)
}

// prefillBatchAt is prefillBatch for a prompt suffix whose first
// token sits at absolute position pos0, with kv already holding
// positions [0,pos0) (prompt-KV reuse in GenerateStream). RoPE and
// attention see absolute positions exactly as a full prefill would.
func (m *archModel) prefillBatchAt(prompt []int, kv []*KVCache, pos0 int, progress bool, genStart time.Time) (archStep, error) {
	var step archStep
	if len(kv) != len(m.Layers) {
		return step, fmt.Errorf("architecture %s: KV cache has %d layers, want %d (use NewKV)", m.Cfg.Arch, len(kv), len(m.Layers))
	}
	if m.warmHead != nil {
		m.warmHead() // LM-head chunks stream under the whole prefill
	}
	// Layer 0 loads while embeddings fetch (or is already loading
	// from under the previous token's LM head).
	prefetch := m.takeLayer0Prefetch()
	if err := m.ensureFinalNorm(); err != nil {
		m.pendingLayer0 = prefetch
		return step, err
	}
	// Embeddings: independent row fetches, bounded-parallel (they
	// were serial CDN/SSD round trips before layer 0 even started),
	// deduped by token so a repeated prompt token fetches+dequantizes
	// its row once. States are per-position copies in prompt order;
	// the first error by position is returned.
	states := make([][]float32, len(prompt))
	{
		distinct := []int{}
		seen := map[int]bool{}
		for _, token := range prompt {
			if !seen[token] {
				seen[token] = true
				distinct = append(distinct, token)
			}
		}
		rows := make([][]float32, len(distinct))
		rowErrs := make([]error, len(distinct))
		workers := fetchParallelWorkers()
		if workers > len(distinct) {
			workers = len(distinct)
		}
		sem := make(chan struct{}, workers)
		var wg sync.WaitGroup
		for i, token := range distinct {
			wg.Add(1)
			go func(i, token int) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()
				if token < 0 || token >= m.Cfg.Vocab {
					rowErrs[i] = fmt.Errorf("architecture %s: token %d out of vocab %d", m.Cfg.Arch, token, m.Cfg.Vocab)
					return
				}
				row, err := m.embedRow(token)
				if err != nil {
					rowErrs[i] = fmt.Errorf("embedding token %d: %w", token, err)
					return
				}
				rows[i] = row
			}(i, token)
		}
		wg.Wait()
		rowOf := make(map[int]int, len(distinct))
		for i, token := range distinct {
			rowOf[token] = i
		}
		for pos, token := range prompt {
			i := rowOf[token]
			if rowErrs[i] != nil {
				m.pendingLayer0 = prefetch
				return step, fmt.Errorf("prefill pos %d: %w", pos, rowErrs[i])
			}
			x, err := m.embedStateRow(token, rows[i])
			if err != nil {
				m.pendingLayer0 = prefetch
				return step, fmt.Errorf("prefill pos %d: %w", pos, err)
			}
			states[pos] = x
		}
	}
	telemetrySetPrefill(pos0, len(prompt))
	step.Choices = make([][]ExpertChoice, len(m.Layers))
	for i, l := range m.Layers {
		telemetrySetLayer(i, len(m.Layers))
		if prefetch != nil {
			if err := <-prefetch; err != nil {
				return step, fmt.Errorf("prefill layer %d: %w", i, err)
			}
			prefetch = nil
		} else if err := l.ensureLoaded(m.get, m.getRaw); err != nil {
			return step, fmt.Errorf("prefill layer %d: %w", i, err)
		}
		prefetch = m.startLayerPrefetch(i+1, l)
		for start := 0; start < len(prompt); start += archPrefillChunk {
			end := start + archPrefillChunk
			if end > len(prompt) {
				end = len(prompt)
			}
			choicesAll, stats, err := m.layerForwardBatch(states[start:end], l, i, kv[i], pos0+start)
			step.Stats.add(stats)
			if err != nil {
				if prefetch != nil {
					<-prefetch
				}
				if m.shouldUnloadLayers() {
					l.unload()
				}
				return step, fmt.Errorf("prefill pos %d layer %d: %w", pos0+start, i, err)
			}
			if end == len(prompt) && len(choicesAll) > 0 {
				choices := choicesAll[len(choicesAll)-1]
				step.Choices[i] = choices
				if m.recordChoices != nil && len(choices) > 0 {
					// Last position's routing is the predictor
					// seed for the first decode token.
					m.recordChoices(i, choices)
				}
			}
		}
		if m.shouldUnloadLayers() {
			l.unload()
		}
		if progress {
			fmt.Fprintf(os.Stderr, "generate: prefill layer %d/%d (%d tokens) elapsed=%.1fs\n",
				i+1, len(m.Layers), len(prompt), time.Since(genStart).Seconds())
		}
	}
	// First decode token's layer 0 streams under the LM head.
	m.startNextTokenPrefetch()
	if err := m.finishStep(&step, states[len(states)-1]); err != nil {
		return step, err
	}
	return step, nil
}

// layerForwardBatch is layerForward for a chunk of positions sharing
// one loaded layer: q/k/v/gate/output/router/FFN projections run as
// matmat (quantized blocks decoded once for the chunk), while norms,
// RoPE, KV appends and attention stay per position in order, so the
// result is bit-identical to layerForward per position. xs is mutated
// in place (residual stream); pos0 is the absolute position of xs[0].
// Returns per-position expert choices (nil entries on dense layers).
func (m *archModel) layerForwardBatch(xs [][]float32, l *archLayer, layer int, kv *KVCache, pos0 int) ([][]ExpertChoice, fetchStats, error) {
	var stats fetchStats
	cfg := m.Cfg
	n := len(xs)
	// Attention sub-block: norm every position, project as matmat.
	hs := make([][]float32, n)
	for p, x := range xs {
		hs[p] = x
		if l.AttnNorm != nil {
			hs[p] = cfg.blockNorm(x, l.AttnNorm, false)
		}
	}
	qs, err := l.Wq.matmat(hs, cfg.NHead*cfg.HeadDim, cfg.Hidden)
	if err != nil {
		return nil, stats, fmt.Errorf("attn_q: %w", err)
	}
	ks, err := l.Wk.matmat(hs, cfg.NKVHead*cfg.HeadDim, cfg.Hidden)
	if err != nil {
		return nil, stats, fmt.Errorf("attn_k: %w", err)
	}
	vs, err := l.Wv.matmat(hs, cfg.NKVHead*cfg.HeadDim, cfg.Hidden)
	if err != nil {
		return nil, stats, fmt.Errorf("attn_v: %w", err)
	}
	var gates [][]float32
	if l.AttnGate.present() {
		gates, err = l.AttnGate.matmat(hs, cfg.NHead*cfg.HeadDim, cfg.Hidden)
		if err != nil {
			return nil, stats, fmt.Errorf("attn_gate: %w", err)
		}
	}
	useRoPE := cfg.layerRoPE(layer)
	attns := make([][]float32, n)
	for p := 0; p < n; p++ {
		pos := pos0 + p
		q, k, v := qs[p], ks[p], vs[p]
		addBias(q, l.Bq)
		addBias(k, l.Bk)
		addBias(v, l.Bv)
		for head := 0; head < cfg.NHead; head++ {
			headQ := q[head*cfg.HeadDim : (head+1)*cfg.HeadDim]
			if l.QNorm != nil {
				copy(headQ, rmsNorm(headQ, l.QNorm, cfg.Eps))
			}
			if cfg.QKScale != 1 {
				for i := range headQ {
					headQ[i] *= cfg.QKScale
				}
			}
			if useRoPE {
				m.ropeHead(headQ, pos)
			}
		}
		for head := 0; head < cfg.NKVHead; head++ {
			ksHead := k[head*cfg.HeadDim : (head+1)*cfg.HeadDim]
			if l.KNorm != nil {
				copy(ksHead, rmsNorm(ksHead, l.KNorm, cfg.Eps))
			}
			if useRoPE {
				m.ropeHead(ksHead, pos)
			}
			if l.VNorm != nil {
				vsHead := v[head*cfg.HeadDim : (head+1)*cfg.HeadDim]
				copy(vsHead, rmsNorm(vsHead, l.VNorm, cfg.Eps))
			}
		}
		kv.Append(k, v)
		attn := attentionGQA(q, kv, cfg.NHead, cfg.NKVHead, cfg.HeadDim)
		if gates != nil {
			if err := applyAttnGate(attn, gates[p]); err != nil {
				return nil, stats, err
			}
		}
		attns[p] = attn
	}
	attnOuts, err := l.Wo.matmat(attns, cfg.Hidden, cfg.NHead*cfg.HeadDim)
	if err != nil {
		return nil, stats, fmt.Errorf("attn_output: %w", err)
	}
	for p, x := range xs {
		attnOut := attnOuts[p]
		addBias(attnOut, l.Bo)
		if l.PostAttnNorm != nil {
			attnOut = cfg.blockNorm(attnOut, l.PostAttnNorm, true)
		}
		for i := range x {
			x[i] += attnOut[i]
		}
	}
	// FFN / MoE sub-block.
	hs = make([][]float32, n)
	for p, x := range xs {
		hs[p] = x
		if l.FFNNorm != nil {
			hs[p] = cfg.blockNorm(x, l.FFNNorm, false)
		}
	}
	var ffnOuts [][]float32
	choicesAll := make([][]ExpertChoice, n)
	if l.MoE {
		routerCfg := l.RouterCfg
		routerCfg.Bias = l.RouterBias
		logitsAll, err := l.Router.matmat(hs, cfg.ExpertCount, cfg.Hidden)
		if err != nil {
			return nil, stats, fmt.Errorf("ffn_gate_inp: %w", err)
		}
		// Shared expert is deterministic/resident: run it
		// concurrently with routed fetch+compute (qwen4exp and
		// deepseek41 already do; generic arch serialised it after
		// the routed experts, leaving CPU idle through the fetch
		// and then paying the full shared FFN). Addition order
		// below is unchanged: bit-identical.
		type sharedResult struct {
			outs [][]float32
			err  error
		}
		var sharedCh chan sharedResult
		if l.Shared != nil {
			sharedCh = make(chan sharedResult, 1)
			go func() {
				outs, err := l.Shared.runBatch(hs)
				sharedCh <- sharedResult{outs, err}
			}()
		}
		outs, ch, st, err := moeForwardLogitsBatch(hs, logitsAll, cfg.ExpertTopK, layer, routerCfg, m.Experts)
		stats.add(st)
		if err != nil {
			if sharedCh != nil {
				<-sharedCh
			}
			return ch, stats, err
		}
		choicesAll, ffnOuts = ch, outs
		if sharedCh != nil {
			shared := <-sharedCh
			if shared.err != nil {
				return choicesAll, stats, fmt.Errorf("shared expert: %w", shared.err)
			}
			sharedAll := shared.outs
			for p := range xs {
				weight := float32(1)
				if l.SharedGate != nil { // Qwen2-MoE gated shared expert
					var dot float64
					for i := range hs[p] {
						if i < len(l.SharedGate) {
							dot += float64(l.SharedGate[i] * hs[p][i])
						}
					}
					weight = float32(1 / (1 + math.Exp(-dot)))
				}
				for i := range ffnOuts[p] {
					ffnOuts[p][i] += weight * sharedAll[p][i]
				}
			}
		}
	} else {
		outs, err := ffnWeightMatricesBatch(hs, l.Gate, l.Up, l.Down, cfg.Hidden, l.Inter)
		if err != nil {
			return nil, stats, err
		}
		ffnOuts = outs
	}
	for p, x := range xs {
		ffnOut := ffnOuts[p]
		if l.PostFFNNorm != nil {
			ffnOut = cfg.blockNorm(ffnOut, l.PostFFNNorm, true)
		}
		for i := range x {
			x[i] += ffnOut[i]
		}
	}
	return choicesAll, stats, nil
}

func addBias(dst, bias []float32) {
	for i := range dst {
		if i < len(bias) {
			dst[i] += bias[i]
		}
	}
}

// ropeHead applies RoPE to the first RopeDim values of one head:
// interleaved adjacent pairs (ggml NORM) for Glimmer, half-split (NeoX)
// otherwise. Scale 1 reuses ropeHalf; linear scaling needs a fractional
// position.
func (m *archModel) ropeHead(head []float32, pos int) {
	cfg := m.Cfg
	if cfg.RopeInterleaved {
		ropeInterleavedInPlace(head[:cfg.RopeDim], pos, cfg.RopeBase, cfg.RopeScale)
		return
	}
	if cfg.RopeScale == 1 {
		copy(head[:cfg.RopeDim], ropeHalf(head[:cfg.RopeDim], pos, cfg.RopeBase))
		return
	}
	x := head[:cfg.RopeDim]
	half := len(x) / 2
	effPos := float64(pos) / cfg.RopeScale
	orig := append([]float32(nil), x...)
	for i := 0; i < half; i++ {
		freq := math.Pow(cfg.RopeBase, -float64(2*i)/float64(len(x)))
		angle := effPos * freq
		c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
		x[i] = orig[i]*c - orig[i+half]*s
		x[i+half] = orig[i]*s + orig[i+half]*c
	}
}

// layerForward runs one block in place on x: pre-norm (or post-norm when
// only post norms exist) GQA attention with QK/V norms, biases and RoPE,
// then dense SwiGLU or routed MoE + shared expert.
func (m *archModel) layerForward(x []float32, l *archLayer, layer int, kv *KVCache, pos int) ([]ExpertChoice, fetchStats, error) {
	var stats fetchStats
	cfg := m.Cfg
	// Attention sub-block.
	h := x
	if l.AttnNorm != nil {
		h = cfg.blockNorm(x, l.AttnNorm, false)
	}
	q, err := l.Wq.matvec(h, cfg.NHead*cfg.HeadDim, cfg.Hidden)
	if err != nil {
		return nil, stats, fmt.Errorf("attn_q: %w", err)
	}
	k, err := l.Wk.matvec(h, cfg.NKVHead*cfg.HeadDim, cfg.Hidden)
	if err != nil {
		return nil, stats, fmt.Errorf("attn_k: %w", err)
	}
	v, err := l.Wv.matvec(h, cfg.NKVHead*cfg.HeadDim, cfg.Hidden)
	if err != nil {
		return nil, stats, fmt.Errorf("attn_v: %w", err)
	}
	addBias(q, l.Bq)
	addBias(k, l.Bk)
	addBias(v, l.Bv)
	// Glimmer global layers are NoPE: no rotation at all there.
	useRoPE := cfg.layerRoPE(layer)
	for head := 0; head < cfg.NHead; head++ {
		hs := q[head*cfg.HeadDim : (head+1)*cfg.HeadDim]
		if l.QNorm != nil {
			copy(hs, rmsNorm(hs, l.QNorm, cfg.Eps))
		}
		if cfg.QKScale != 1 {
			// Explicit qk_scale_factor from metadata. Absent in the
			// Glimmer GGUF, where 3.87 lives in attn_q_norm.weight.
			for i := range hs {
				hs[i] *= cfg.QKScale
			}
		}
		if useRoPE {
			m.ropeHead(hs, pos)
		}
	}
	for head := 0; head < cfg.NKVHead; head++ {
		ks := k[head*cfg.HeadDim : (head+1)*cfg.HeadDim]
		if l.KNorm != nil {
			copy(ks, rmsNorm(ks, l.KNorm, cfg.Eps))
		}
		if useRoPE {
			m.ropeHead(ks, pos)
		}
		if l.VNorm != nil {
			vs := v[head*cfg.HeadDim : (head+1)*cfg.HeadDim]
			copy(vs, rmsNorm(vs, l.VNorm, cfg.Eps))
		}
	}
	kv.Append(k, v)
	attn := attentionGQA(q, kv, cfg.NHead, cfg.NKVHead, cfg.HeadDim)
	if l.AttnGate.present() {
		gate, err := l.AttnGate.matvec(h, cfg.NHead*cfg.HeadDim, cfg.Hidden)
		if err != nil {
			return nil, stats, fmt.Errorf("attn_gate: %w", err)
		}
		if err := applyAttnGate(attn, gate); err != nil {
			return nil, stats, err
		}
	}
	attnOut, err := l.Wo.matvec(attn, cfg.Hidden, cfg.NHead*cfg.HeadDim)
	if err != nil {
		return nil, stats, fmt.Errorf("attn_output: %w", err)
	}
	addBias(attnOut, l.Bo)
	if l.PostAttnNorm != nil {
		attnOut = cfg.blockNorm(attnOut, l.PostAttnNorm, true)
	}
	for i := range x {
		x[i] += attnOut[i]
	}
	// FFN / MoE sub-block.
	h = x
	if l.FFNNorm != nil {
		h = cfg.blockNorm(x, l.FFNNorm, false)
	}
	var ffnOut []float32
	var choices []ExpertChoice
	if l.MoE {
		routerCfg := l.RouterCfg
		routerCfg.Bias = l.RouterBias
		// Shared expert concurrently with router + routed
		// fetch/compute (see layerForwardBatch); addition order
		// unchanged, bit-identical.
		type sharedResult struct {
			out []float32
			err error
		}
		var sharedCh chan sharedResult
		if l.Shared != nil {
			sharedCh = make(chan sharedResult, 1)
			go func() {
				out, err := l.Shared.run(h)
				sharedCh <- sharedResult{out, err}
			}()
		}
		logits, err := l.Router.matvec(h, cfg.ExpertCount, cfg.Hidden)
		if err != nil {
			if sharedCh != nil {
				<-sharedCh
			}
			return nil, stats, fmt.Errorf("ffn_gate_inp: %w", err)
		}
		// Schedule next-layer predicted-expert prefetch at route
		// time, before this layer's expert fetch, so it overlaps
		// fetch+compute+next attention instead of starting after
		// the whole MoE block. Prediction input (this layer's
		// choices) is identical; only the start time moves.
		onRoute := func(choices []ExpertChoice) {
			if len(choices) == 0 {
				return
			}
			if m.prefetchNext != nil && layer+1 < len(m.Layers) {
				m.prefetchNext(layer, choices)
			} else if m.recordChoices != nil {
				// Last layer: no next layer to warm, but its
				// routing is next token's prediction input.
				m.recordChoices(layer, choices)
			}
		}
		out, ch, st, err := moeForwardLogitsOnRoute(h, logits, cfg.ExpertTopK, layer, routerCfg, m.Experts, onRoute)
		stats.add(st)
		if err != nil {
			if sharedCh != nil {
				<-sharedCh
			}
			return ch, stats, err
		}
		choices, ffnOut = ch, out
		if sharedCh != nil {
			sharedRes := <-sharedCh
			if sharedRes.err != nil {
				return choices, stats, fmt.Errorf("shared expert: %w", sharedRes.err)
			}
			shared := sharedRes.out
			weight := float32(1)
			if l.SharedGate != nil { // Qwen2-MoE gated shared expert
				var dot float64
				for i := range h {
					if i < len(l.SharedGate) {
						dot += float64(l.SharedGate[i] * h[i])
					}
				}
				weight = float32(1 / (1 + math.Exp(-dot)))
			}
			for i := range ffnOut {
				ffnOut[i] += weight * shared[i]
			}
		}
	} else {
		out, err := ffnWeightMatrices(h, l.Gate, l.Up, l.Down, cfg.Hidden, l.Inter)
		if err != nil {
			return nil, stats, err
		}
		ffnOut = out
	}
	if l.PostFFNNorm != nil {
		ffnOut = cfg.blockNorm(ffnOut, l.PostFFNNorm, true)
	}
	for i := range x {
		x[i] += ffnOut[i]
	}
	return choices, stats, nil
}

// Generate prefills the prompt layer-major (prefillBatch; token-by-token
// with LIGHTLLAMA_PREFILL_BATCH=0 or a 1-token prompt), then samples up
// to maxNew tokens with sampleLogits, stopping before an EOS token (EOS
// itself is not returned). Returns generated tokens and total expert
// fetch stats across prefill+decode.
// GenerateStream is Generate plus a per-token callback: onToken runs
// for every sampled non-EOS token before the next forward, so serve can
// stream real tokens and abort (client disconnect, stop sequence) by
// returning an error. hitEOS distinguishes a natural stop from hitting
// maxNew (finish_reason stop vs length). Prefill is not interruptible:
// the first callback fires only after the whole prompt is processed.
func (m *archModel) GenerateStream(prompt []int, maxNew int, cfg SamplerConfig, eos []int, rng *rand.Rand, onToken func(int) error) ([]int, fetchStats, bool, error) {
	var stats fetchStats
	hitEOS := false
	if len(prompt) == 0 {
		return nil, stats, hitEOS, fmt.Errorf("architecture %s: empty prompt", m.Cfg.Arch)
	}
	if maxNew < 0 {
		return nil, stats, hitEOS, fmt.Errorf("architecture %s: maxNew=%d", m.Cfg.Arch, maxNew)
	}
	if rng == nil {
		seed := cfg.Seed
		if seed < 0 {
			seed = 1
		}
		rng = rand.New(rand.NewSource(seed))
	}
	isEOS := make(map[int]bool, len(eos))
	for _, id := range eos {
		if id >= 0 {
			isEOS[id] = true
		}
	}
	// Prompt-KV reuse: only when this generation can hold the
	// cached KV exclusively; a concurrent generation runs uncached.
	// Reuse requires the exact fed prefix and the same KVQuant/KVMax
	// the cache was built under — anything else is a full prefill.
	cacheOn := promptCacheEnabled() && m.promptMu.TryLock()
	if cacheOn {
		defer m.promptMu.Unlock()
	}
	kv := m.NewKV()
	history := append([]int(nil), prompt...)
	var step archStep
	var err error
	reused := 0
	prefill := prompt
	if cacheOn && m.cachedKV != nil && len(m.cachedIDs) > 0 &&
		m.cachedKVQuant == m.KVQuant && m.cachedKVMax == m.KVMax &&
		hasPrefixIDs(prompt, m.cachedIDs) {
		kv = m.cachedKV
		reused = len(m.cachedIDs)
		prefill = prompt[reused:]
		step = m.cachedStep
		recordPromptCache(reused)
	}
	// fedIDs/step always describe kv exactly (for the cache
	// write-back); stateOK=false after any mid-forward error, when
	// kv may hold a partial token and must be discarded.
	fedIDs := append([]int(nil), prompt[:reused]...)
	stateOK := true
	if cacheOn {
		defer func() {
			if stateOK && len(fedIDs) > 0 && len(fedIDs) <= promptCacheMaxTokens() {
				m.cachedKV, m.cachedIDs, m.cachedStep = kv, append([]int(nil), fedIDs...), step
				m.cachedKVQuant, m.cachedKVMax = m.KVQuant, m.KVMax
			} else {
				m.cachedKV, m.cachedIDs, m.cachedStep = nil, nil, archStep{}
			}
		}()
	}
	// LIGHTLLAMA_PROGRESS=1: per-token stderr progress. A 30B dense
	// prefill on a small VM is minutes per token; without this the run
	// is indistinguishable from a hang/OOM.
	progress := progressEnabled()
	genStart := time.Now()
	if len(prefill) > 1 && prefillBatchEnabled() {
		step, err = m.prefillBatchAt(prefill, kv, reused, progress, genStart)
		stats.add(step.Stats)
		if err != nil {
			stateOK = false
			return nil, stats, hitEOS, err
		}
		fedIDs = append(fedIDs, prefill...)
	} else {
		for i, token := range prefill {
			pos := reused + i
			telemetrySetPrefill(pos, 1)
			// Logits only at the last prompt position: earlier
			// positions never sample, so their lm-head is waste.
			step, err = m.forward(token, pos, kv, pos == len(prompt)-1)
			stats.add(step.Stats)
			if err != nil {
				stateOK = false
				return nil, stats, hitEOS, fmt.Errorf("prefill pos %d: %w", pos, err)
			}
			fedIDs = append(fedIDs, token)
			if progress {
				fmt.Fprintf(os.Stderr, "generate: prefill %d/%d elapsed=%.1fs\n", pos+1, len(prompt), time.Since(genStart).Seconds())
			}
		}
	}
	generated := []int{}
	pos := len(prompt)
	for len(generated) < maxNew {
		next := sampleLogits(step.Logits, cfg, history, rng)
		if next < 0 {
			return generated, stats, hitEOS, fmt.Errorf("architecture %s: sampler returned %d", m.Cfg.Arch, next)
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
		step, err = m.Forward(next, pos, kv)
		stats.add(step.Stats)
		if err != nil {
			stateOK = false
			return generated, stats, hitEOS, fmt.Errorf("decode pos %d: %w", pos, err)
		}
		fedIDs = append(fedIDs, next)
		if progress {
			fmt.Fprintf(os.Stderr, "generate: decode token=%d generated=%d elapsed=%.1fs\n", next, len(generated), time.Since(genStart).Seconds())
		}
		pos++
	}
	return generated, stats, hitEOS, nil
}

// Generate is GenerateStream without streaming (CLI/tests).
func (m *archModel) Generate(prompt []int, maxNew int, cfg SamplerConfig, eos []int, rng *rand.Rand) ([]int, fetchStats, error) {
	out, stats, _, err := m.GenerateStream(prompt, maxNew, cfg, eos, rng, nil)
	return out, stats, err
}

// Same geometry as mergedLMHeadQuantized; immutable source keys remain unchanged.
func mergedHeadRanges(vocab,hidden int,typ uint32)([]rowRange,bool){
 gi,ok:=ggmlTypes[typ];if !ok||gi.blockElems<=0||hidden<=0||hidden%gi.blockElems!=0{return nil,false}
 chunkBytes:=int64(lmHeadChunkRows)*int64(hidden/gi.blockElems)*int64(gi.blockBytes)
 if chunkBytes<=0||chunkBytes>32<<20{return nil,false}
 groupSize:=min(64,max(1,int((64<<20)/chunkBytes)))
 ranges:=lmHeadChunkRanges(vocab,lmHeadChunkRows);if len(ranges)<2{return nil,false}
 merged:=make([]rowRange,0,(len(ranges)+groupSize-1)/groupSize)
 for i:=0;i<len(ranges);i+=groupSize {first,last:=ranges[i],ranges[min(i+groupSize,len(ranges))-1];merged=append(merged,rowRange{first.start,last.start+last.count-first.start})}
 return merged,true
}
