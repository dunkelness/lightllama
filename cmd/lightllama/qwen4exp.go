package main

// Qwen4 (qwen4exp) trunk assembly: hyper-connections + hybrid
// Gated-DeltaNet/QSA layers + PLE n-gram embedding + routed MoE.
//
// This is the assembly architecture.go deliberately refuses: there is no
// single residual stream and no output_norm. The residual is hc parallel
// streams of width Hidden (flat layout stream-major: stream s occupies
// [s*Hidden,(s+1)*Hidden), matching the GGUF [8192] norm gammas loaded
// as [n_embd, hc] by llama.cpp). Per trunk layer, in order:
//
//	if PLE layer: residual += ple(residual, token, predecessors)
//	mixed, inject = hcMix(residual, hc_attn_*)
//	residual = hcCombine(residual, mixer(mixed), inject)   // SSM or QSA
//	mixed, inject = hcMix(residual, hc_ffn_*)
//	residual = hcCombine(residual, moe(mixed), inject)
//	final: logits = output.weight @ hcMix(residual, output_hc_*)  (no inject)
//
// Formulas follow the llama.cpp qwen4exp graph (build_hc_mix /
// build_hc_combine / build_layer_attn / build_qsa_sel / build_ple),
// cross-checked against the real Qwen4-35B-A3B UD-IQ1_S header:
// hidden 2048, hc 4, low_rank 256, 41 blocks = 40 trunk + 1 MTP (blk.40,
// not executed here), 30 recurrent + 10 QSA layers, 16 Q heads / 2 KV
// heads x 256 with interleaved [q|gate] per head, partial IMRoPE on the
// first 64 dims (sections 11/11/10/0; text positions are equal on all
// axes, so this is plain NeoX half-split RoPE on that prefix), indexer
// 4 heads x 128, compress ratio 4, budget 2048, PLE on layer 1 only
// (ngram 3, 16 heads x 128 over a 160,003,584-row IQ4_NL table in
// shard 2), 256 experts top-8 + sigmoid-gated shared expert.
//
// Memory shape (HormigaAI): assembly performs no weight I/O. Resident
// weights are loaded per layer per token through the tensor getter and
// dropped after the layer (dequantized f32 residency of all 40 layers
// would be ~7 GiB, more than the target machines have); routed experts
// come through expertSource, embedding/PLE rows are single-row fetches,
// and the lm-head streams in row chunks. Dense projections load through
// getMatrix: quantized-resident (qmatvec.go, raw GGML bytes, bit-identical
// to dequantize-then-matvec) when the source supplies raw bytes, f32
// otherwise (in-memory fixtures, unaligned rows).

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

// qwen4Config is everything the trunk forward needs that is not a weight.
type qwen4Config struct {
	Hidden  int
	Vocab   int
	Layers  int // trunk layers (block_count - nextn_predict_layers)
	Blocks  int // block_count as written in the file
	NextN   int // MTP blocks at the end, not executed
	Eps     float32
	HC      int // hyper-connection streams
	LowRank int // HC down-projection width

	NHead     int
	NKVHead   int
	HeadDim   int
	RopeDim   int
	RopeBase  float64
	Sections  [4]int // IMRoPE sections, sum = RopeDim/2
	Recurrent []bool // per trunk layer
	Compress  []int  // per trunk layer QSA compress ratio, 0 = dense

	IndexerHeads int
	IndexerDim   int
	IndexerTopK  int // token budget; blocks kept = top_k / ratio

	SSM ssmConfig

	ExpertCount int
	ExpertTopK  int
	ExpertInter int
	SharedInter int
	Router      routerConfig

	PLE *pleConfig // nil when the file carries no PLE
}

func (c qwen4Config) hcDim() int { return c.HC * c.Hidden }

func (c qwen4Config) String() string {
	ple := "none"
	if c.PLE != nil {
		ple = fmt.Sprintf("layer%d", c.PLE.Layer)
	}
	return fmt.Sprintf("arch=qwen4exp hidden=%d layers=%d/%d vocab=%d hc=%d low_rank=%d heads=%d/%d head_dim=%d rope_dim=%d experts=%d topk=%d indexer=%dx%d top_k=%d ple=%s",
		c.Hidden, c.Layers, c.Blocks, c.Vocab, c.HC, c.LowRank, c.NHead, c.NKVHead,
		c.HeadDim, c.RopeDim, c.ExpertCount, c.ExpertTopK, c.IndexerHeads, c.IndexerDim, c.IndexerTopK, ple)
}

// pleConfig is the PLE n-gram hash embedding geometry + hash constants.
type pleConfig struct {
	Layer       int
	NGram       int // 3: orders 2 and 3 are hashed
	HeadsPer    int // heads per order (8)
	Heads       int // (NGram-1)*HeadsPer (16)
	HeadDim     int // row width (128); Heads*HeadDim must equal Hidden
	ConvKernel  int // dilated depthwise conv taps (4), dilation = NGram
	EOS         int // window-reset token (248044)
	ImageToken  int // stand-in for image positions (text path: unused)
	Multipliers []uint64
	Offsets     []uint64
	VocabSizes  []uint64
	TableRows   uint64
}

// qwen4Sources are the weight sources assembly wires together. get loads
// one resident tensor dequantized; pleRow fetches one row of the PLE
// table (never the whole 11.5 GiB tensor).
type qwen4Sources struct {
	get      tensorGetter
	getRaw   rawTensorGetter // optional; nil = float32-only source
	experts  expertSource
	embedRow func(token int) ([]float32, error)
	lmHead   func(h []float32) ([]float32, error)
 lmHeadMulti func([][]float32)([][]float32,bool)
	pleRow   func(row uint64) ([]float32, error)
	// prefetchExperts, when set, records this layer's routing and
	// warms the predicted experts of layer+1 (shard-aware SSD
	// prefetch). Used only when no expert RAM cache is wired.
	prefetchExperts func(layer int, choices []ExpertChoice)
	prefetchExpertsMode func(layer int,choices []ExpertChoice,decode bool)
	prefetchFar func([]lookaheadForecast,int64,bool)int64
 prefetchTokenRoutes func([tokenRouteLayers][]int) int64
 skipFarScore func(int)bool
	// recordExperts, when set, records the LAST layer's routing
	// into the persistent index learners (no next layer to warm).
	recordExperts func(layer int, choices []ExpertChoice)
	// warmHead, when set, starts streaming LM-head row chunks into
	// the SSD cache in the background (once), so the head fetch
	// overlaps trunk compute instead of serialising after it.
	warmHead func()
}

type qwen4Model struct {
	Cfg qwen4Config
	src qwen4Sources
	// rawCache is the bounded RAM cache over getRaw (trunk tensors);
	// nil when LIGHTLLAMA_QWEN4_CACHE_MB=0 or no raw source.
	rawCache *qwen4RawCache
	// expCache is the routed-expert RAM cache with next-layer
	// prediction (same machinery as deepseek41); nil in tests and
	// when LIGHTLLAMA_QWEN4_EXPERT_CACHE_MB=0.
	expCache *ds41ExpertCache
	gpuExpertNamespace uint64
	gpuTrunkNamespace uint64
	gpuTrunkMu sync.Mutex
	gpuTrunkIDs map[string]int
	lookahead *expertLookahead
	prefillTuneMu sync.Mutex
	prefillTune prefillChunkTuner
 specTuneMu sync.Mutex
 specTune speculativeCostPolicy
 specConsensusTune,specSuccessorTune,specLearnedTune,specCheapTune,specContextTune speculativeCostPolicy
 specLearned specTransitionLearner
 specContext specContextLearner
 vectorMu sync.Mutex
 vectors map[string][]float32
 vectorBytes int
 earlySpecTuneMu sync.Mutex
 earlySpecTune speculativeCostPolicy
 earlyLearner earlyDraftLearner
 earlyRoutes earlyExpertRoutes
 tokenRoutes tokenRouteHints
 tokenRouteCDNBusy atomic.Bool
 residencyClock gpuResidencyClock
	// Prompt-prefix state cache (exact reuse across chat turns):
	// the state after cachedIDs were fed, plus the step (logits)
	// that state produced. A new prompt with cachedIDs as a strict
	// prefix prefills only the suffix; bit-identical to re-prefilling
	// the whole history because the state is exactly the one the
	// full prefill would have built. Guarded by stateMu (TryLock:
	// a concurrent generation simply runs uncached).
	stateMu     sync.Mutex
	cachedState *qwen4State
	cachedIDs   []int
	cachedStep  qwen4Step
	// A rollback point inside the preceding prompt, on the same state.
	// QSA arrays are append-only; only mutable SSM/PLE data is copied.
	cachedPromptIDs []int
	cachedPromptSnap *qwen4StateSnapshot
	cachedPromptStep qwen4Step // exact end checkpoint logits, if available
	cachedStableIDs []int
	cachedStableSnap *qwen4StateSnapshot
 cachedDecodeIDs []int
 cachedDecodeSnap *qwen4StateSnapshot
}

// --- config parsing ---------------------------------------------------------

func qwen4RequireTensor(idx map[string]TensorInfo, name string, dims ...uint64) error {
	t, ok := idx[name]
	if !ok {
		return fmt.Errorf("architecture qwen4exp: required tensor %s missing", name)
	}
	// GGUF writers sometimes pad trailing 1 dims; tensorIndex already
	// trims them, so compare exact after trimming the expectation too.
	want := dims
	for len(want) > 1 && want[len(want)-1] == 1 {
		want = want[:len(want)-1]
	}
	if len(t.Dims) != len(want) {
		return fmt.Errorf("architecture qwen4exp: %s dims %v, want %v", name, t.Dims, dims)
	}
	for i := range want {
		if t.Dims[i] != want[i] {
			return fmt.Errorf("architecture qwen4exp: %s dims %v, want %v", name, t.Dims, dims)
		}
	}
	return nil
}

// parseQwen4Config derives the trunk config from metadata (typed arrays
// included) + tensor shapes and validates every trunk tensor's shape.
// Anything it cannot execute exactly fails here with the key/tensor
// named, instead of producing plausible garbage mid-generation.
func parseQwen4Config(info *GGUFInfo) (qwen4Config, error) {
	var cfg qwen4Config
	if info == nil {
		return cfg, fmt.Errorf("architecture qwen4exp: nil GGUF info")
	}
	arch := info.Metadata["general.architecture"]
	if arch != "qwen4exp" {
		return cfg, fmt.Errorf("architecture %s: not qwen4exp", arch)
	}
	idx := tensorIndex(info)
	embd, ok := idx["token_embd.weight"]
	if !ok || len(embd.Dims) != 2 {
		return cfg, fmt.Errorf("architecture qwen4exp: token_embd.weight missing or dims %v, want [hidden vocab]", embd.Dims)
	}
	cfg.Hidden, cfg.Vocab = int(embd.Dims[0]), int(embd.Dims[1])
	if cfg.Hidden <= 0 || cfg.Vocab <= 0 {
		return cfg, fmt.Errorf("architecture qwen4exp: token_embd dims %v", embd.Dims)
	}
	if err := qwen4RequireTensor(idx, "output.weight", uint64(cfg.Hidden), uint64(cfg.Vocab)); err != nil {
		return cfg, err
	}
	if v := archMetaInt(info, arch, ".embedding_length", cfg.Hidden); v != cfg.Hidden {
		return cfg, fmt.Errorf("architecture qwen4exp: embedding_length=%d but token_embd hidden=%d", v, cfg.Hidden)
	}
	cfg.Blocks = archMetaInt(info, arch, ".block_count", 0)
	if cfg.Blocks <= 0 {
		return cfg, fmt.Errorf("architecture qwen4exp: block_count missing; trunk/MTP split cannot be guessed")
	}
	cfg.NextN = archMetaInt(info, arch, ".nextn_predict_layers", 0)
	if cfg.NextN < 0 || cfg.NextN >= cfg.Blocks {
		return cfg, fmt.Errorf("architecture qwen4exp: nextn_predict_layers=%d with block_count=%d", cfg.NextN, cfg.Blocks)
	}
	cfg.Layers = cfg.Blocks - cfg.NextN
	cfg.Eps = float32(archMetaFloat(info, arch, ".attention.layer_norm_rms_epsilon", 0))
	if cfg.Eps <= 0 {
		return cfg, fmt.Errorf("architecture qwen4exp: attention.layer_norm_rms_epsilon=%g, want > 0", cfg.Eps)
	}
	cfg.HC = archMetaInt(info, arch, ".hyper_connection.count", 0)
	cfg.LowRank = archMetaInt(info, arch, ".hyper_connection.low_rank", 0)
	if cfg.HC <= 1 {
		return cfg, fmt.Errorf("architecture qwen4exp: hyper_connection.count=%d, want > 1", cfg.HC)
	}
	if cfg.LowRank <= 0 {
		return cfg, fmt.Errorf("architecture qwen4exp: hyper_connection.low_rank=%d, want > 0", cfg.LowRank)
	}
	cfg.NHead = archMetaInt(info, arch, ".attention.head_count", 0)
	cfg.NKVHead = archMetaInt(info, arch, ".attention.head_count_kv", 0)
	cfg.HeadDim = archMetaInt(info, arch, ".attention.key_length", 0)
	if v := archMetaInt(info, arch, ".attention.value_length", cfg.HeadDim); v != cfg.HeadDim {
		return cfg, fmt.Errorf("architecture qwen4exp: attention value_length=%d != key_length=%d", v, cfg.HeadDim)
	}
	if cfg.NHead <= 0 || cfg.NKVHead <= 0 || cfg.HeadDim <= 0 || cfg.NHead%cfg.NKVHead != 0 {
		return cfg, fmt.Errorf("architecture qwen4exp: heads %d/%d head_dim %d inconsistent", cfg.NHead, cfg.NKVHead, cfg.HeadDim)
	}
	cfg.RopeDim = archMetaInt(info, arch, ".rope.dimension_count", 0)
	cfg.RopeBase = archMetaFloat(info, arch, ".rope.freq_base", 0)
	if cfg.RopeDim <= 0 || cfg.RopeDim > cfg.HeadDim || cfg.RopeDim%2 != 0 || cfg.RopeBase <= 0 {
		return cfg, fmt.Errorf("architecture qwen4exp: rope dimension_count=%d freq_base=%g head_dim=%d", cfg.RopeDim, cfg.RopeBase, cfg.HeadDim)
	}
	if secs, present, err := metadataArrayInts(info, arch, ".rope.dimension_sections"); err != nil {
		return cfg, err
	} else if present {
		if len(secs) != 4 {
			return cfg, fmt.Errorf("architecture qwen4exp: rope.dimension_sections has %d entries, want 4", len(secs))
		}
		sum := int64(0)
		for i, s := range secs {
			if s < 0 {
				return cfg, fmt.Errorf("architecture qwen4exp: rope.dimension_sections[%d]=%d", i, s)
			}
			cfg.Sections[i] = int(s)
			sum += s
		}
		if sum != int64(cfg.RopeDim/2) {
			return cfg, fmt.Errorf("architecture qwen4exp: rope sections %v sum %d, want rope_dim/2=%d", cfg.Sections, sum, cfg.RopeDim/2)
		}
	} else {
		cfg.Sections = [4]int{cfg.RopeDim / 2, 0, 0, 0}
	}

	// Per-layer pattern: typed arrays are authoritative. recurrent_layers
	// covers all blocks (MTP included) in the real file; a trunk-length
	// array is accepted too. Without it, fall back to the
	// full_attention_interval pattern llama.cpp uses, but only when the
	// tensor table agrees (ssm_a presence) on every trunk layer.
	rec, recPresent, err := metadataArrayInts(info, arch, ".attention.recurrent_layers")
	if err != nil {
		return cfg, err
	}
	cfg.Recurrent = make([]bool, cfg.Layers)
	if recPresent {
		if len(rec) != cfg.Blocks && len(rec) != cfg.Layers {
			return cfg, fmt.Errorf("architecture qwen4exp: attention.recurrent_layers has %d entries, want block_count=%d or trunk=%d", len(rec), cfg.Blocks, cfg.Layers)
		}
		for i := 0; i < cfg.Layers; i++ {
			if rec[i] != 0 && rec[i] != 1 {
				return cfg, fmt.Errorf("architecture qwen4exp: recurrent_layers[%d]=%d, want 0/1", i, rec[i])
			}
			cfg.Recurrent[i] = rec[i] == 1
		}
	} else {
		interval := archMetaInt(info, arch, ".full_attention_interval", 0)
		if interval <= 0 {
			return cfg, fmt.Errorf("architecture qwen4exp: neither recurrent_layers array nor full_attention_interval; layer pattern cannot be guessed")
		}
		for i := 0; i < cfg.Layers; i++ {
			cfg.Recurrent[i] = (i+1)%interval != 0
		}
	}
	for i := 0; i < cfg.Layers; i++ {
		if got := isSSMLayer(info, i); got != cfg.Recurrent[i] {
			return cfg, fmt.Errorf("architecture qwen4exp: layer %d recurrent=%v in metadata but ssm_a presence=%v", i, cfg.Recurrent[i], got)
		}
	}
	comp, compPresent, err := metadataArrayInts(info, arch, ".attention.compress_ratios")
	if err != nil {
		return cfg, err
	}
	cfg.Compress = make([]int, cfg.Layers)
	if compPresent {
		if len(comp) != cfg.Blocks && len(comp) != cfg.Layers {
			return cfg, fmt.Errorf("architecture qwen4exp: attention.compress_ratios has %d entries, want block_count=%d or trunk=%d", len(comp), cfg.Blocks, cfg.Layers)
		}
		for i := 0; i < cfg.Layers; i++ {
			if comp[i] < 0 {
				return cfg, fmt.Errorf("architecture qwen4exp: compress_ratios[%d]=%d", i, comp[i])
			}
			cfg.Compress[i] = int(comp[i])
			if cfg.Recurrent[i] && cfg.Compress[i] != 0 {
				return cfg, fmt.Errorf("architecture qwen4exp: recurrent layer %d has compress_ratio=%d", i, cfg.Compress[i])
			}
		}
	}
	anyQSA := false
	for i := 0; i < cfg.Layers; i++ {
		if !cfg.Recurrent[i] && cfg.Compress[i] > 0 {
			anyQSA = true
		}
		if _, hasIndexer := idx[fmt.Sprintf("blk.%d.indexer.q_proj.weight", i)]; hasIndexer && cfg.Compress[i] == 0 {
			return cfg, fmt.Errorf("architecture qwen4exp: layer %d has indexer tensors but compress_ratio=0; refusing to ignore QSA selection", i)
		}
	}
	if anyQSA {
		cfg.IndexerHeads = archMetaInt(info, arch, ".attention.indexer.head_count", 0)
		cfg.IndexerDim = archMetaInt(info, arch, ".attention.indexer.key_length", 0)
		cfg.IndexerTopK = archMetaInt(info, arch, ".attention.indexer.top_k", 0)
		if cfg.IndexerHeads <= 0 || cfg.IndexerDim <= 0 || cfg.IndexerTopK <= 0 {
			return cfg, fmt.Errorf("architecture qwen4exp: indexer heads=%d dim=%d top_k=%d, want all > 0", cfg.IndexerHeads, cfg.IndexerDim, cfg.IndexerTopK)
		}
		if cfg.RopeDim > cfg.IndexerDim {
			return cfg, fmt.Errorf("architecture qwen4exp: rope_dim=%d exceeds indexer dim=%d", cfg.RopeDim, cfg.IndexerDim)
		}
		for i := 0; i < cfg.Layers; i++ {
			if r := cfg.Compress[i]; r == 1 || (r > 0 && cfg.IndexerTopK%r != 0) {
				return cfg, fmt.Errorf("architecture qwen4exp: layer %d compress_ratio=%d must be > 1 and divide indexer top_k=%d", i, r, cfg.IndexerTopK)
			}
		}
	}

	anySSM := false
	for _, r := range cfg.Recurrent {
		anySSM = anySSM || r
	}
	if anySSM {
		ssm, err := parseSSMConfig(info)
		if err != nil {
			return cfg, err
		}
		if ssm.Hidden != cfg.Hidden {
			return cfg, fmt.Errorf("architecture qwen4exp: ssm hidden=%d != model hidden=%d", ssm.Hidden, cfg.Hidden)
		}
		cfg.SSM = ssm
	}

	cfg.ExpertCount = archMetaInt(info, arch, ".expert_count", 0)
	cfg.ExpertTopK = archMetaInt(info, arch, ".expert_used_count", 0)
	cfg.ExpertInter = archMetaInt(info, arch, ".expert_feed_forward_length", 0)
	cfg.SharedInter = archMetaInt(info, arch, ".expert_shared_feed_forward_length", cfg.ExpertInter)
	if cfg.ExpertCount <= 0 || cfg.ExpertTopK <= 0 || cfg.ExpertTopK > cfg.ExpertCount || cfg.ExpertInter <= 0 || cfg.SharedInter <= 0 {
		return cfg, fmt.Errorf("architecture qwen4exp: experts=%d topk=%d inter=%d shared_inter=%d inconsistent",
			cfg.ExpertCount, cfg.ExpertTopK, cfg.ExpertInter, cfg.SharedInter)
	}
	cfg.Router = routerConfig{Mode: "softmax", Renorm: true, Scale: 1}
	if gf := archMetaInt(info, arch, ".expert_gating_func", 0); gf != 0 {
		switch gf {
		case 1:
			cfg.Router.Mode = "softmax"
		case 2:
			cfg.Router.Mode = "sigmoid"
		default:
			return cfg, fmt.Errorf("architecture qwen4exp: expert_gating_func=%d unknown (1=softmax 2=sigmoid)", gf)
		}
	}
	if v, ok := archMetaBool(info, arch, ".expert_weights_norm"); ok {
		cfg.Router.Renorm = v
	}
	if v := archMetaFloat(info, arch, ".expert_weights_scale", 0); v > 0 {
		cfg.Router.Scale = float32(v)
	}

	ple, err := parsePLEConfig(info, &cfg, idx)
	if err != nil {
		return cfg, err
	}
	cfg.PLE = ple

	if err := validateQwen4Tensors(info, &cfg, idx); err != nil {
		return cfg, err
	}
	return cfg, nil
}

func parsePLEConfig(info *GGUFInfo, cfg *qwen4Config, idx map[string]TensorInfo) (*pleConfig, error) {
	arch := "qwen4exp"
	layers, present, err := metadataArrayInts(info, arch, ".ple.layers")
	if err != nil {
		return nil, err
	}
	_, hasTable := idx["per_layer_token_embd.weight"]
	if !present {
		if hasTable {
			return nil, fmt.Errorf("architecture qwen4exp: per_layer_token_embd.weight present but ple.layers metadata absent; refusing to ignore PLE")
		}
		return nil, nil
	}
	if len(layers) != 1 {
		return nil, fmt.Errorf("architecture qwen4exp: ple.layers has %d entries, only one PLE layer is supported", len(layers))
	}
	ple := &pleConfig{Layer: int(layers[0])}
	if ple.Layer < 0 || ple.Layer >= cfg.Layers {
		return nil, fmt.Errorf("architecture qwen4exp: ple layer %d outside trunk 0..%d", ple.Layer, cfg.Layers-1)
	}
	if !cfg.Recurrent[ple.Layer] {
		return nil, fmt.Errorf("architecture qwen4exp: ple layer %d is not a recurrent layer", ple.Layer)
	}
	ple.NGram = archMetaInt(info, arch, ".ple.ngram_size", 0)
	ple.HeadsPer = archMetaInt(info, arch, ".ple.heads_per_ngram", 0)
	ple.ConvKernel = archMetaInt(info, arch, ".ple.conv_kernel", 0)
	ple.EOS = archMetaInt(info, arch, ".ple.eos_token_id", -1)
	ple.ImageToken = archMetaInt(info, arch, ".ple.image_token_id", ple.EOS)
	ple.HeadDim = archMetaInt(info, arch, ".embedding_length_per_layer_input", 0)
	if ple.NGram < 2 || ple.HeadsPer <= 0 || ple.ConvKernel <= 0 || ple.EOS < 0 || ple.HeadDim <= 0 {
		return nil, fmt.Errorf("architecture qwen4exp: ple ngram=%d heads_per=%d conv_kernel=%d eos=%d head_dim=%d inconsistent",
			ple.NGram, ple.HeadsPer, ple.ConvKernel, ple.EOS, ple.HeadDim)
	}
	ple.Heads = (ple.NGram - 1) * ple.HeadsPer
	if ple.Heads*ple.HeadDim != cfg.Hidden {
		return nil, fmt.Errorf("architecture qwen4exp: ple heads %d x head_dim %d = %d, want hidden=%d (ple_key/value input)",
			ple.Heads, ple.HeadDim, ple.Heads*ple.HeadDim, cfg.Hidden)
	}
	mults, ok, err := metadataArrayUints(info, arch, ".ple.layer_multipliers")
	if err != nil {
		return nil, err
	}
	if !ok || len(mults) < ple.NGram {
		return nil, fmt.Errorf("architecture qwen4exp: ple.layer_multipliers has %d entries, want at least ngram_size=%d", len(mults), ple.NGram)
	}
	ple.Multipliers = mults[:ple.NGram]
	offsets, ok, err := metadataArrayUints(info, arch, ".ple.head_offsets")
	if err != nil {
		return nil, err
	}
	if !ok || len(offsets) != ple.Heads {
		return nil, fmt.Errorf("architecture qwen4exp: ple.head_offsets has %d entries, want heads=%d", len(offsets), ple.Heads)
	}
	sizes, ok, err := metadataArrayUints(info, arch, ".ple.head_vocab_sizes")
	if err != nil {
		return nil, err
	}
	if !ok || len(sizes) != ple.Heads {
		return nil, fmt.Errorf("architecture qwen4exp: ple.head_vocab_sizes has %d entries, want heads=%d", len(sizes), ple.Heads)
	}
	ple.Offsets, ple.VocabSizes = offsets, sizes
	table, ok := idx["per_layer_token_embd.weight"]
	if !ok || len(table.Dims) != 2 || int(table.Dims[0]) != ple.HeadDim {
		return nil, fmt.Errorf("architecture qwen4exp: per_layer_token_embd.weight dims %v, want [%d rows]", table.Dims, ple.HeadDim)
	}
	ple.TableRows = table.Dims[1]
	for h := 0; h < ple.Heads; h++ {
		if ple.VocabSizes[h] == 0 || ple.Offsets[h]+ple.VocabSizes[h] > ple.TableRows {
			return nil, fmt.Errorf("architecture qwen4exp: ple head %d range [%d,%d) outside table rows=%d",
				h, ple.Offsets[h], ple.Offsets[h]+ple.VocabSizes[h], ple.TableRows)
		}
	}
	return ple, nil
}

// validateQwen4Tensors checks every trunk tensor shape against the
// config. MTP tensors (blk.<Layers>.*) are deliberately not validated:
// the trunk never reads them.
func validateQwen4Tensors(info *GGUFInfo, cfg *qwen4Config, idx map[string]TensorInfo) error {
	H, hcDim := uint64(cfg.Hidden), uint64(cfg.hcDim())
	lr, hc := uint64(cfg.LowRank), uint64(cfg.HC)
	if err := qwen4RequireTensor(idx, "output_hc_norm.weight", hcDim); err != nil {
		return err
	}
	if err := qwen4RequireTensor(idx, "output_hc_down.weight", hcDim, lr); err != nil {
		return err
	}
	if err := qwen4RequireTensor(idx, "output_hc_up.weight", lr, hcDim); err != nil {
		return err
	}
	for i := 0; i < cfg.Layers; i++ {
		p := fmt.Sprintf("blk.%d.", i)
		for _, sub := range []string{"attn", "ffn"} {
			if err := qwen4RequireTensor(idx, p+"hc_"+sub+"_norm.weight", hcDim); err != nil {
				return err
			}
			if err := qwen4RequireTensor(idx, p+"hc_"+sub+"_down_inject.weight", hcDim, lr+hc); err != nil {
				return err
			}
			if err := qwen4RequireTensor(idx, p+"hc_"+sub+"_up.weight", lr, hcDim); err != nil {
				return err
			}
		}
		if cfg.Recurrent[i] {
			if err := validateSSMLayer(info, cfg.SSM, i); err != nil {
				return err
			}
		} else {
			qRows := uint64(cfg.NHead * cfg.HeadDim)
			kvRows := uint64(cfg.NKVHead * cfg.HeadDim)
			// attn_q rows are [q|gate] interleaved per head: 2x qRows.
			if err := qwen4RequireTensor(idx, p+"attn_q.weight", H, 2*qRows); err != nil {
				return err
			}
			if err := qwen4RequireTensor(idx, p+"attn_k.weight", H, kvRows); err != nil {
				return err
			}
			if err := qwen4RequireTensor(idx, p+"attn_v.weight", H, kvRows); err != nil {
				return err
			}
			if err := qwen4RequireTensor(idx, p+"attn_output.weight", qRows, H); err != nil {
				return err
			}
			if err := qwen4RequireTensor(idx, p+"attn_q_norm.weight", uint64(cfg.HeadDim)); err != nil {
				return err
			}
			if err := qwen4RequireTensor(idx, p+"attn_k_norm.weight", uint64(cfg.HeadDim)); err != nil {
				return err
			}
			if cfg.Compress[i] > 0 {
				if err := qwen4RequireTensor(idx, p+"indexer.q_proj.weight", H, uint64(cfg.IndexerHeads*cfg.IndexerDim)); err != nil {
					return err
				}
				if err := qwen4RequireTensor(idx, p+"indexer.k_proj.weight", H, uint64(cfg.IndexerDim)); err != nil {
					return err
				}
				if err := qwen4RequireTensor(idx, p+"indexer.q_norm.weight", uint64(cfg.IndexerDim)); err != nil {
					return err
				}
				if err := qwen4RequireTensor(idx, p+"indexer.k_norm.weight", uint64(cfg.IndexerDim)); err != nil {
					return err
				}
			}
		}
		if cfg.PLE != nil && cfg.PLE.Layer == i {
			if err := qwen4RequireTensor(idx, p+"ple_key.weight", H, hcDim); err != nil {
				return err
			}
			if err := qwen4RequireTensor(idx, p+"ple_value.weight", H, H); err != nil {
				return err
			}
			for _, n := range []string{"ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"} {
				if err := qwen4RequireTensor(idx, p+n, hcDim); err != nil {
					return err
				}
			}
			if err := qwen4RequireTensor(idx, p+"ple_conv1d.weight", uint64(cfg.PLE.ConvKernel), hcDim); err != nil {
				return err
			}
		}
		// Routed MoE + gated shared expert on every trunk layer.
		if err := qwen4RequireTensor(idx, p+"ffn_gate_inp.weight", H, uint64(cfg.ExpertCount)); err != nil {
			return err
		}
		if err := qwen4RequireTensor(idx, p+"ffn_gate_exps.weight", H, uint64(cfg.ExpertInter), uint64(cfg.ExpertCount)); err != nil {
			return err
		}
		if err := qwen4RequireTensor(idx, p+"ffn_up_exps.weight", H, uint64(cfg.ExpertInter), uint64(cfg.ExpertCount)); err != nil {
			return err
		}
		if err := qwen4RequireTensor(idx, p+"ffn_down_exps.weight", uint64(cfg.ExpertInter), H, uint64(cfg.ExpertCount)); err != nil {
			return err
		}
		if err := qwen4RequireTensor(idx, p+"ffn_gate_shexp.weight", H, uint64(cfg.SharedInter)); err != nil {
			return err
		}
		if err := qwen4RequireTensor(idx, p+"ffn_up_shexp.weight", H, uint64(cfg.SharedInter)); err != nil {
			return err
		}
		if err := qwen4RequireTensor(idx, p+"ffn_down_shexp.weight", uint64(cfg.SharedInter), H); err != nil {
			return err
		}
		if err := qwen4RequireTensor(idx, p+"ffn_gate_inp_shexp.weight", H); err != nil {
			return err
		}
	}
	return nil
}

// --- hyper-connections ------------------------------------------------------

// hcWeights is one HC mixer. DownInject is the merged
// [down(LowRank) | inject(HC)] projection; the final output mixer has
// only LowRank rows and no inject (HasInject=false).
type hcWeights struct {
	Norm       []float32    // [hcDim], grouped per stream
	DownInject weightMatrix // [(LowRank+HC) x hcDim] or [LowRank x hcDim]
	Up         weightMatrix // [hcDim x LowRank]
	HasInject  bool
}

func (m *qwen4Model) loadHC(prefix string, hasInject bool) (hcWeights, error) {
	cfg := m.Cfg
	var w hcWeights
	w.HasInject = hasInject
	rows := cfg.LowRank
	downName := prefix + "_down.weight"
	if hasInject {
		rows += cfg.HC
		downName = prefix + "_down_inject.weight"
	}
	var err error
	if w.Norm, err = m.getChecked(prefix+"_norm.weight", cfg.hcDim()); err != nil {
		return w, err
	}
	if w.DownInject, err = m.getMatrix(downName, rows, cfg.hcDim()); err != nil {
		return w, err
	}
	if w.Up, err = m.getMatrix(prefix+"_up.weight", cfg.hcDim(), cfg.LowRank); err != nil {
		return w, err
	}
	return w, nil
}

var qwen4VectorCacheHits atomic.Int64

func (m *qwen4Model) getChecked(name string, want int) ([]float32, error) {
 // The raw cache retains quantized bytes; these tiny immutable vectors
 // otherwise require dequantization and cache locking on every layer.
 cached:=m.src.getRaw!=nil && want>0 && want<=65536 &&
  (strings.Contains(name,"norm") || strings.HasSuffix(name,"ffn_gate_inp_shexp.weight") || strings.HasSuffix(name,"ple_conv1d.weight") || strings.HasSuffix(name,"ssm_conv1d.weight") || strings.HasSuffix(name,"ssm_dt.bias") || strings.HasSuffix(name,"ssm_a")) &&
  speedEnvEnabled("LIGHTLLAMA_QWEN4_VECTOR_CACHE")
 if cached {
  m.vectorMu.Lock()
  if nativeResources.level.Load()!=0 {m.vectors=nil;m.vectorBytes=0;cached=false}
  v:=m.vectors[name]
  m.vectorMu.Unlock()
  if cached&&len(v)==want{qwen4VectorCacheHits.Add(1);return v,nil}
 }
	// Vectors (norms, gates) are small but numerous and were re-read
	// from SSD + dequantized every token through src.get, bypassing
	// the trunk RAM cache. Serve them from the cached raw bytes when
	// available; any raw/dequant failure falls back to src.get, so a
	// partial raw source keeps its old semantics.
	if m.src.getRaw != nil {
		if t, data, err := m.src.getRaw(name); err == nil {
			if vals, derr := dequantTensor(t, data); derr == nil && len(vals) == want {
    if cached {
     m.vectorMu.Lock()
     if nativeResources.level.Load()==0 && m.vectors[name]==nil && m.vectorBytes+len(vals)*4<=16<<20 {
      if m.vectors==nil{m.vectors=make(map[string][]float32)}
      m.vectors[name]=vals;m.vectorBytes+=len(vals)*4
     }
     m.vectorMu.Unlock()
    }
				return vals, nil
			}
		}
	}
	vals, err := m.src.get(name)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	if len(vals) != want {
		return nil, fmt.Errorf("%s: %d values, want %d", name, len(vals), want)
	}
	return vals, nil
}

// SSM vectors were bypassing the model's raw/vector cache entirely.
 // Only the four immutable vectors are served through getChecked; large
 // matrices still use the original lazy resident/raw path.
func (m *qwen4Model) loadSSM(layer int)(ssmWeights,error) {
 cfg:=m.Cfg.SSM
 get:=m.src.get
 if m.src.getRaw!=nil && speedEnvEnabled("LIGHTLLAMA_QWEN4_VECTOR_CACHE") && speedEnvEnabled("LIGHTLLAMA_QWEN4_SSM_VECTOR_CACHE") {
  get=func(name string)([]float32,error){
   switch {
   case strings.HasSuffix(name,"ssm_conv1d.weight"):return m.getChecked(name,cfg.ConvKernel*cfg.convChannels())
   case strings.HasSuffix(name,"ssm_dt.bias"),strings.HasSuffix(name,"ssm_a"):return m.getChecked(name,cfg.ValueHeads)
   case strings.HasSuffix(name,"ssm_norm.weight"):return m.getChecked(name,cfg.StateSize)
   default:return m.src.get(name)
   }
  }
 }
 return loadSSMWeightsRaw(nil,cfg,layer,get,m.src.getRaw,m.gpuTrunkNamespace)
}

// getMatrix loads one projection matrix quantized-resident when raw
// bytes are available (mirrors archLayer.loadOne: only a row-alignment
// failure falls back to dequantizing the same bytes).
func (m *qwen4Model) getMatrix(name string, rows, cols int) (weightMatrix, error) {
	if m.src.getRaw!=nil && m.gpuTrunkNamespace!=0 {
		m.gpuTrunkMu.Lock()
		id,ok:=m.gpuTrunkIDs[name]
		m.gpuTrunkMu.Unlock()
		if ok {
			if w,ready:=residentTrunkMatrix(gpuWeightIdentity{m.gpuTrunkNamespace,-2,id,0},rows,cols,
				func()(weightMatrix,error){return m.getMatrixHost(name,rows,cols)});ready{return w,nil}
		}
	}
	return m.getMatrixHost(name,rows,cols)
}

func (m *qwen4Model) getMatrixHost(name string, rows, cols int) (weightMatrix, error) {
	if m.src.getRaw != nil {
		t, data, err := m.src.getRaw(name)
		if err != nil {
			return weightMatrix{}, fmt.Errorf("%s: %w", name, err)
		}
		if q, qerr := newQuantMatrix(t.Type, data, rows, cols); qerr == nil {
            // Immutable shard-backed trunk weights use model-local IDs.
            // Raw cache eviction no longer changes GPU identity or pins the
            // old Go slice merely to keep the Metal allocation alive.
            if m.gpuTrunkNamespace!=0 && speedEnvEnabled("LIGHTLLAMA_METAL_STABLE_WEIGHTS") {
                m.gpuTrunkMu.Lock()
                if m.gpuTrunkIDs==nil {m.gpuTrunkIDs=map[string]int{}}
                id,ok:=m.gpuTrunkIDs[name];if !ok {id=len(m.gpuTrunkIDs)+1;m.gpuTrunkIDs[name]=id}
                m.gpuTrunkMu.Unlock()
                q.gpuIdentity=gpuWeightIdentity{m.gpuTrunkNamespace,-2,id,0}
            }
			return weightMatrix{q: q, rows: rows, cols: cols}, nil
		}
		vals, err := dequantTensor(t, data)
		if err != nil {
			return weightMatrix{}, fmt.Errorf("%s: %w", name, err)
		}
		if len(vals) != rows*cols {
			return weightMatrix{}, fmt.Errorf("%s: %d values, want %dx%d", name, len(vals), rows, cols)
		}
		return weightMatrix{f32: vals, rows: rows, cols: cols}, nil
	}
	vals, err := m.getChecked(name, rows*cols)
	if err != nil {
		return weightMatrix{}, err
	}
	return weightMatrix{f32: vals, rows: rows, cols: cols}, nil
}

// groupedRMSNorm normalizes each HC stream separately with its own
// gamma slice: out[s*H+i] = rms_norm(x[s*H:(s+1)*H])[i] * w[s*H+i].
// The converter already folded the (1+w) zero-centred gammas.
func groupedRMSNorm(x, w []float32, hidden, hc int, eps float32) []float32 {
	out := make([]float32, len(x))
	for s := 0; s < hc; s++ {
  rmsNormInto(out[s*hidden:(s+1)*hidden],x[s*hidden:(s+1)*hidden],w[s*hidden:(s+1)*hidden],eps)
	}
	return out
}

// hcMix reduces the hc streams to one Hidden vector and returns the raw
// (pre-sigmoid, already 1/hc-scaled) inject weights:
//
//	xn     = grouped_rms_norm(residual, norm)
//	lo     = silu((down @ xn) / hc)
//	gate   = up @ lo
//	mixed  = mean_s sigmoid(gate_s) * xn_s
//	inject = (inject_w @ xn) / hc        (nil for the final mixer)
func (m *qwen4Model) hcMix(residual []float32, w hcWeights) (mixed, inject []float32, err error) {
	mixedAll, injectAll, err := m.hcMixBatch([][]float32{residual}, w)
	if err != nil {
		return nil, nil, err
	}
	return mixedAll[0], injectAll[0], nil
}

// hcMixBatch is hcMix for a prefill chunk: the down/inject and up
// projections are matmats over all positions (each weight block
// decoded once per chunk, not once per token); norms and gating are
// per position, unchanged. Bit-identical to hcMix per position.
func (m *qwen4Model) hcMixBatch(residuals [][]float32, w hcWeights) (mixedAll, injectAll [][]float32, err error) {
	cfg := m.Cfg
	xnAll := make([][]float32, len(residuals))
	for p, residual := range residuals {
		if len(residual) != cfg.hcDim() {
			return nil, nil, fmt.Errorf("qwen4exp hc: residual %d has %d values, want hc_dim=%d", p, len(residual), cfg.hcDim())
		}
		xnAll[p] = groupedRMSNorm(residual, w.Norm, cfg.Hidden, cfg.HC, cfg.Eps)
	}
	rows := cfg.LowRank
	if w.HasInject {
		rows += cfg.HC
	}
 invHC:=float32(1)/float32(cfg.HC)
 var gateAll [][]float32
 if len(xnAll)==1 && speedEnvEnabled("LIGHTLLAMA_METAL_HC_FUSED"){
  tail:=0;if w.HasInject{tail=cfg.HC}
  if d:=projectionDispatcher([]weightMatrix{w.DownInject,w.Up});d!=nil{
   if gate,raw,ok:=d.runHCMix(w.DownInject,w.Up,xnAll[0],cfg.LowRank,tail,invHC);ok{
    for i:=range raw{raw[i]*=invHC}
    gateAll=[][]float32{gate};injectAll=[][]float32{raw}
   }
  }
 }
 if gateAll==nil && len(xnAll)>=2 && len(xnAll)<=4 && speedEnvEnabled("LIGHTLLAMA_METAL_HC_MULTI"){
  tail:=0;if w.HasInject{tail=cfg.HC}
  if d:=projectionDispatcher([]weightMatrix{w.DownInject,w.Up});d!=nil{
   if g,raw,ok:=d.runHCMixMulti(w.DownInject,w.Up,xnAll,cfg.LowRank,tail,invHC);ok{
    for i:=range raw{for j:=range raw[i]{raw[i][j]*=invHC}}
    gateAll,injectAll=g,raw
   }
  }
 }
 if gateAll==nil{
	loInjectAll, err := w.DownInject.matmat(xnAll, rows, cfg.hcDim())
	if err != nil {
		return nil, nil, err
	}
	loAll := make([][]float32, len(residuals))
	injectAll = make([][]float32, len(residuals))
	for p := range residuals {
		loAll[p] = make([]float32, cfg.LowRank)
		for i := range loAll[p] {
			loAll[p][i] = silu(loInjectAll[p][i] * invHC)
		}
		if w.HasInject {
			injectAll[p] = make([]float32, cfg.HC)
			for s := range injectAll[p] {
				injectAll[p][s] = loInjectAll[p][cfg.LowRank+s] * invHC
			}
		}
	}
	gateAll, err = w.Up.matmat(loAll, cfg.hcDim(), cfg.LowRank)
	if err != nil {
		return nil, nil, err
	}
 }

	mixedAll = make([][]float32, len(residuals))
	for p := range residuals {
		mixed := make([]float32, cfg.Hidden)
		for s := 0; s < cfg.HC; s++ {
			gs := gateAll[p][s*cfg.Hidden : (s+1)*cfg.Hidden]
			xs := xnAll[p][s*cfg.Hidden : (s+1)*cfg.Hidden]
			for i := range mixed {
				mixed[i] += sigmoid32(gs[i]) * xs[i]
			}
		}
		for i := range mixed {
			mixed[i] *= invHC
		}
		mixedAll[p] = mixed
	}
	return mixedAll, injectAll, nil
}

// hcCombine scatters a block output back into every stream:
// residual_s += 2*sigmoid(inject_s) * blockOut. The factor 2 centres
// the weight on 1, so zero inject is a plain residual add per stream.
func (m *qwen4Model) hcCombine(residual, blockOut, inject []float32) error {
	cfg := m.Cfg
	if len(residual) != cfg.hcDim() || len(blockOut) != cfg.Hidden || len(inject) != cfg.HC {
		return fmt.Errorf("qwen4exp hc combine: residual=%d block=%d inject=%d, want %d/%d/%d",
			len(residual), len(blockOut), len(inject), cfg.hcDim(), cfg.Hidden, cfg.HC)
	}
	for s := 0; s < cfg.HC; s++ {
		w := 2 * sigmoid32(inject[s])
		rs := residual[s*cfg.Hidden : (s+1)*cfg.Hidden]
		for i := range rs {
			rs[i] += w * blockOut[i]
		}
	}
	return nil
}

// --- QSA attention ----------------------------------------------------------

// qsaState is one QSA layer's cache: post-norm/RoPE K and V per token,
// plus the raw (pre-norm, pre-RoPE) indexer key per token. Positions are
// the absolute sequence positions, in append order.
type qsaState struct {
	K, V   [][]float32
	IdxRaw [][]float32
	// Completed blocks are immutable over appends; their normalized/rotated
	// keys can be reused exactly. Rollback truncates this derived cache.
	IdxPooled [][]float32
	Pos    []int
}

// ropePartial applies NeoX half-split RoPE to the first RopeDim values
// of one head and leaves the rest untouched. For text, IMRoPE positions
// are equal on the t/h/w axes, so the section split does not change the
// angles; the sections are still validated at assembly.
func (m *qwen4Model) ropePartial(head []float32, pos int) {
	cfg := m.Cfg
	copy(head[:cfg.RopeDim], ropeHalf(head[:cfg.RopeDim], pos, cfg.RopeBase))
}

// qsaSelect picks the token indices (into the cache, ascending) that the
// current query attends to: the top IndexerTopK/Compress complete
// blocks by indexer score, plus the incomplete tail block in full.
// Below the budget every complete block fits and the result is exactly
// dense attention. idxRaw includes the current token (appended first),
// qIdx is the normed+roped indexer query [IndexerHeads*IndexerDim],
// and kNorm is the indexer key norm applied to pooled keys.
func (m *qwen4Model) qsaSelect(layer int, st *qsaState, qIdx, kNorm []float32) []int {
	cfg := m.Cfg
	n := len(st.IdxRaw)
	ratio := cfg.Compress[layer]
	all := func() []int {
		out := make([]int, n)
		for i := range out {
			out[i] = i
		}
		return out
	}
	if ratio <= 0 || n == 0 {
		return all()
	}
	complete := n / ratio
	keepBlocks := cfg.IndexerTopK / ratio
	if complete <= keepBlocks {
		return all()
	}
	scores := make([]float32, complete)
	cachePooled := speedEnvEnabled("LIGHTLLAMA_QSA_POOLED_CACHE")
	scale := float32(1 / math.Sqrt(float64(cfg.IndexerDim)))
	for b := 0; b < complete; b++ {
		var pooled []float32
		if cachePooled && b < len(st.IdxPooled) {
			pooled = st.IdxPooled[b]
		} else {
			pooled = make([]float32, cfg.IndexerDim)
			for j := 0; j < ratio; j++ {
				raw := st.IdxRaw[b*ratio+j]
				for i := range pooled {
					pooled[i] += raw[i] / float32(ratio)
				}
			}
			pooled = rmsNorm(pooled, kNorm, cfg.Eps)
			m.ropePartial(pooled, st.Pos[b*ratio]) // block-start position
			if cachePooled {
				st.IdxPooled = append(st.IdxPooled, pooled)
			}
		}
		var score float32
		for h := 0; h < cfg.IndexerHeads; h++ {
			qh := qIdx[h*cfg.IndexerDim : (h+1)*cfg.IndexerDim]
			var dot float32
			for i := range pooled {
				dot += qh[i] * pooled[i]
			}
			if dot > 0 { // relu per head, then sum
				score += dot
			}
		}
		scores[b] = score * scale
	}
	blocks := make([]int, complete)
	for b := range blocks {
		blocks[b] = b
	}
	sort.Slice(blocks, func(a, b int) bool {
		if scores[blocks[a]] != scores[blocks[b]] {
			return scores[blocks[a]] > scores[blocks[b]]
		}
		return blocks[a] < blocks[b] // deterministic ties
	})
	selected := make([]int, 0, cfg.IndexerTopK+ratio)
	for _, b := range blocks[:keepBlocks] {
		for j := 0; j < ratio; j++ {
			selected = append(selected, b*ratio+j)
		}
	}
	for i := complete * ratio; i < n; i++ { // incomplete tail, always kept
		selected = append(selected, i)
	}
	sort.Ints(selected)
	return selected
}

type qsaWeights struct {
	Wq, Wk, Wv, Wo  weightMatrix
	QNorm, KNorm    []float32
	IdxQ, IdxK      weightMatrix
	IdxQNorm, IdxKN []float32
}

func (m *qwen4Model) loadQSA(layer int) (qsaWeights, error) {
	cfg := m.Cfg
	p := fmt.Sprintf("blk.%d.", layer)
	var w qsaWeights
	var err error
	qRows, kvRows := cfg.NHead*cfg.HeadDim, cfg.NKVHead*cfg.HeadDim
	if w.Wq, err = m.getMatrix(p+"attn_q.weight", 2*qRows, cfg.Hidden); err != nil {
		return w, err
	}
	if w.Wk, err = m.getMatrix(p+"attn_k.weight", kvRows, cfg.Hidden); err != nil {
		return w, err
	}
	if w.Wv, err = m.getMatrix(p+"attn_v.weight", kvRows, cfg.Hidden); err != nil {
		return w, err
	}
	if w.Wo, err = m.getMatrix(p+"attn_output.weight", cfg.Hidden, qRows); err != nil {
		return w, err
	}
	if w.QNorm, err = m.getChecked(p+"attn_q_norm.weight", cfg.HeadDim); err != nil {
		return w, err
	}
	if w.KNorm, err = m.getChecked(p+"attn_k_norm.weight", cfg.HeadDim); err != nil {
		return w, err
	}
	if cfg.Compress[layer] > 0 {
		if w.IdxQ, err = m.getMatrix(p+"indexer.q_proj.weight", cfg.IndexerHeads*cfg.IndexerDim, cfg.Hidden); err != nil {
			return w, err
		}
		if w.IdxK, err = m.getMatrix(p+"indexer.k_proj.weight", cfg.IndexerDim, cfg.Hidden); err != nil {
			return w, err
		}
		if w.IdxQNorm, err = m.getChecked(p+"indexer.q_norm.weight", cfg.IndexerDim); err != nil {
			return w, err
		}
		if w.IdxKN, err = m.getChecked(p+"indexer.k_norm.weight", cfg.IndexerDim); err != nil {
			return w, err
		}
	}
	return w, nil
}

// qsaStep runs one token of gated QSA attention. x is the HC-mixed
// stream. The indexer reads the same x; its raw key is cached before
// selection so the current token sits in the tail (or completes a
// block), exactly as the reference groups visible tokens.
func (m *qwen4Model) qsaStep(layer int, x []float32, pos int, st *qsaState) ([]float32, error) {
	w, err := m.loadQSA(layer)
	if err != nil {
		return nil, err
	}
	out, err := m.qsaBatch(layer, [][]float32{x}, []int{pos}, st, w)
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

// qsaBatch is qsaStep for a prefill chunk with weights already loaded:
// indexer/Q/K/V/Wo projections are matmats over all positions, while
// cache appends, QSA selection and attention step position by
// position in order, so position p attends to exactly the cache a
// token-by-token run would have built (causality is in the append
// order, not in the projections). Bit-identical to qsaStep per token.
func (m *qwen4Model) qsaBatch(layer int, xs [][]float32, poss []int, st *qsaState, w qsaWeights) ([][]float32, error) {
	cfg := m.Cfg
	if len(xs) != len(poss) {
		return nil, fmt.Errorf("qwen4exp qsa layer %d: %d inputs but %d positions", layer, len(xs), len(poss))
	}
	var idxRawAll, qIdxAll [][]float32
 var qFullAll,kAll,vAll [][]float32
	var err error
 // All five projections share the exact same input. Use one resident
 // command per bounded position group; keep causal state updates below.
 if cfg.Compress[layer]>0 && speedEnvEnabled("LIGHTLLAMA_METAL_QSA_WIDE") {
  ws:=[]weightMatrix{w.IdxK,w.IdxQ,w.Wq,w.Wk,w.Wv}
  out,ok:=runTrunkProjectionBatch(ws,xs)
  if !ok && len(xs)==2 {out,ok=runTrunkSmallBatch(ws,xs,2)}
  if ok{
   idxRawAll,qIdxAll,qFullAll,kAll,vAll=out[0],out[1],out[2],out[3],out[4]
   gpuQSAWideGroups.Add(int64(len(xs)))
  }
 }
	// Independent projections of the same input can share one command.
	// Keep the original single-projection path on any shape/type/cache miss.
	if cfg.Compress[layer] > 0 && idxRawAll==nil {
		group:=[]weightMatrix{w.IdxK,w.IdxQ}
		if len(xs)==1 {
			if out,ok:=runTrunkSmallBatch(group,xs,1);ok {
				idxRawAll,qIdxAll=out[0],out[1]
			}
		}
		if idxRawAll==nil {
			if idxRawAll, err = w.IdxK.matmat(xs, cfg.IndexerDim, cfg.Hidden); err != nil {return nil,err}
			if qIdxAll, err = w.IdxQ.matmat(xs, cfg.IndexerHeads*cfg.IndexerDim, cfg.Hidden); err != nil {return nil,err}
		}
	}
	if qFullAll==nil {
  if out,ok:=runTrunkProjectionBatch([]weightMatrix{w.Wq,w.Wk,w.Wv},xs);ok {
   qFullAll,kAll,vAll=out[0],out[1],out[2]
  }
 }
	if qFullAll==nil {
		qFullAll,err=w.Wq.matmat(xs,2*cfg.NHead*cfg.HeadDim,cfg.Hidden);if err!=nil{return nil,err}
		kAll,err=w.Wk.matmat(xs,cfg.NKVHead*cfg.HeadDim,cfg.Hidden);if err!=nil{return nil,err}
		vAll,err=w.Wv.matmat(xs,cfg.NKVHead*cfg.HeadDim,cfg.Hidden);if err!=nil{return nil,err}
	}
	attnAll := make([][]float32, len(xs))
	for p := range xs {
		pos := poss[p]
		selected := []int(nil)
		if cfg.Compress[layer] > 0 {
			st.IdxRaw = append(st.IdxRaw, idxRawAll[p])
			st.Pos = append(st.Pos, pos)
			qIdx := qIdxAll[p]
			for h := 0; h < cfg.IndexerHeads; h++ {
				head := qIdx[h*cfg.IndexerDim : (h+1)*cfg.IndexerDim]
				copy(head, rmsNorm(head, w.IdxQNorm, cfg.Eps))
				m.ropePartial(head, pos)
			}
			selected = m.qsaSelect(layer, st, qIdx, w.IdxKN)
		} else {
			st.Pos = append(st.Pos, pos)
			for i := range st.Pos {
				selected = append(selected, i)
			}
		}
		qFull := qFullAll[p]
		q := make([]float32, cfg.NHead*cfg.HeadDim)
		gate := make([]float32, cfg.NHead*cfg.HeadDim)
		for h := 0; h < cfg.NHead; h++ {
			copy(q[h*cfg.HeadDim:(h+1)*cfg.HeadDim], qFull[h*2*cfg.HeadDim:h*2*cfg.HeadDim+cfg.HeadDim])
			copy(gate[h*cfg.HeadDim:(h+1)*cfg.HeadDim], qFull[h*2*cfg.HeadDim+cfg.HeadDim:(h+1)*2*cfg.HeadDim])
			head := q[h*cfg.HeadDim : (h+1)*cfg.HeadDim]
			copy(head, rmsNorm(head, w.QNorm, cfg.Eps))
			m.ropePartial(head, pos)
		}
		k, v := kAll[p], vAll[p]
		for h := 0; h < cfg.NKVHead; h++ {
			head := k[h*cfg.HeadDim : (h+1)*cfg.HeadDim]
			copy(head, rmsNorm(head, w.KNorm, cfg.Eps))
			m.ropePartial(head, pos)
		}
		st.K = append(st.K, k)
		st.V = append(st.V, v)
		attn := attentionGQASelected(q, st.K, st.V, selected, cfg.NHead, cfg.NKVHead, cfg.HeadDim)
		for i := range attn { // sigmoid output gate, before wo
			attn[i] *= sigmoid32(gate[i])
		}
		attnAll[p] = attn
	}
	return w.Wo.matmat(attnAll, cfg.Hidden, cfg.NHead*cfg.HeadDim)
}

// attentionGQASelected is attentionGQA over an explicit index subset of
// the cache (QSA selection), in the given order.
func attentionGQASelected(q []float32, K, V [][]float32, selected []int, nHead, nKVHead, headDim int) []float32 {
	out := make([]float32, nHead*headDim)
	if len(selected) == 0 || nHead <= 0 || nKVHead <= 0 || headDim <= 0 || nHead%nKVHead != 0 {
		return out
	}
	group := nHead / nKVHead
	scale := float32(1 / math.Sqrt(float64(headDim)))
	for head := 0; head < nHead; head++ {
		kvHead := head / group
		qh := q[head*headDim : (head+1)*headDim]
		scores := make([]float32, len(selected))
		for si, ci := range selected {
			kv := K[ci][kvHead*headDim : (kvHead+1)*headDim]
			var sum float64
			for j := range qh {
				sum += float64(qh[j] * kv[j])
			}
			scores[si] = float32(sum) * scale
		}
		weights := softmax(scores)
		for si, ci := range selected {
			vv := V[ci][kvHead*headDim : (kvHead+1)*headDim]
			// axpyF32: NEON/AVX, bit-identical to the scalar loop
			// (separate mul/add roundings, dot_simd.go).
			axpyF32(out[head*headDim:(head+1)*headDim], weights[si], vv)
		}
	}
	return out
}

// --- PLE n-gram embedding ---------------------------------------------------

// pleHashRows computes the table row for every PLE head for one token.
// prev holds predecessor tokens oldest-first (only the last NGram-1 are
// read; missing entries count as EOS). An EOS predecessor cuts the
// window: it and everything before it read as EOS. The token's own EOS
// does not cut its own window. For order n (2..NGram) and its heads:
//
//	mixed = (t0*m0) ^ (t1*m1) ^ ... ^ (t[n-1]*m[n-1])   (uint64 wrap)
//	row   = offset[h] + mixed % vocab_size[h]
func (c *pleConfig) hashRows(token int, prev []int) []uint64 {
	ctx := make([]int, c.NGram)
	ctx[0] = token
	cut := false
	for s := 1; s < c.NGram; s++ {
		t := -1
		if s <= len(prev) {
			t = prev[len(prev)-s]
		}
		if cut || t < 0 || t == c.EOS {
			cut = true
			ctx[s] = c.EOS
		} else {
			ctx[s] = t
		}
	}
	rows := make([]uint64, c.Heads)
	for n := 2; n <= c.NGram; n++ {
		mixed := uint64(ctx[0]) * c.Multipliers[0]
		for j := 1; j < n; j++ {
			mixed ^= uint64(ctx[j]) * c.Multipliers[j]
		}
		base := (n - 2) * c.HeadsPer
		for g := 0; g < c.HeadsPer; g++ {
			h := base + g
			rows[h] = c.Offsets[h] + mixed%c.VocabSizes[h]
		}
	}
	return rows
}

// pleState is the dilated-conv history: (kernel-1)*ngram normalized
// gated vectors, oldest first, zero at sequence start.
type pleState struct {
	History [][]float32
}

func newPLEState(cfg qwen4Config) *pleState {
	hist := (cfg.PLE.ConvKernel - 1) * cfg.PLE.NGram
	st := &pleState{History: make([][]float32, hist)}
	for i := range st.History {
		st.History[i] = make([]float32, cfg.hcDim())
	}
	return st
}

type pleWeights struct {
	Key, Value                   weightMatrix
	NormKey, NormQuery, NormConv []float32
	Conv                         []float32 // [kernel, hcDim], tap-fast per channel
}

func (m *qwen4Model) loadPLE(layer int) (pleWeights, error) {
	cfg := m.Cfg
	p := fmt.Sprintf("blk.%d.", layer)
	var w pleWeights
	var err error
	if w.Key, err = m.getMatrix(p+"ple_key.weight", cfg.hcDim(), cfg.Hidden); err != nil {
		return w, err
	}
	if w.Value, err = m.getMatrix(p+"ple_value.weight", cfg.Hidden, cfg.Hidden); err != nil {
		return w, err
	}
	if w.NormKey, err = m.getChecked(p+"ple_norm_key.weight", cfg.hcDim()); err != nil {
		return w, err
	}
	if w.NormQuery, err = m.getChecked(p+"ple_norm_query.weight", cfg.hcDim()); err != nil {
		return w, err
	}
	if w.NormConv, err = m.getChecked(p+"ple_norm_conv.weight", cfg.hcDim()); err != nil {
		return w, err
	}
	if w.Conv, err = m.getChecked(p+"ple_conv1d.weight", cfg.PLE.ConvKernel*cfg.hcDim()); err != nil {
		return w, err
	}
	return w, nil
}

// pleStep adds the PLE contribution into the wide residual (in place)
// before the PLE layer's HC mixer:
//
//	emb   = concat of hashed table rows, head-major        [Hidden]
//	key   = grouped_norm(ple_key @ emb, ple_norm_key)      [hcDim]
//	query = grouped_norm(residual, ple_norm_query)         [hcDim]
//	gate_s = sigmoid(sign(dot_s) * sqrt(max(|dot_s|,1e-6))),
//	         dot_s = (key_s . query_s) / sqrt(Hidden)
//	gated_s = gate_s * (ple_value @ emb)                   [hcDim]
//	conv  = silu(dilated depthwise conv1d(grouped_norm(gated, ple_norm_conv)))
//	residual += gated + conv
//
// The conv tap k reads (kernel-1-k)*ngram tokens back; history is the
// normalized gated vectors of previous tokens.
func (m *qwen4Model) pleStep(residual []float32, token int, prev []int, st *pleState, preloaded ...[]float32) error {
	cfg := m.Cfg
	w, err := m.loadPLE(cfg.PLE.Layer)
	if err != nil {
		return err
	}
	var emb []float32
	if len(preloaded)>0 {emb=preloaded[0]} else {
		emb,err=m.pleEmb(token,prev)
		if err!=nil {return err}
	}
 if speedEnvEnabled("LIGHTLLAMA_METAL_PLE_PAIR") {
  if out,ok:=runTrunkSmallBatch([]weightMatrix{w.Key,w.Value},[][]float32{emb},1);ok{
   gpuPLEPairGroups.Add(1);return m.pleApply(residual,out[0][0],out[1][0],w,st)
  }
 }
	keyRaw, err := w.Key.matvec(emb, cfg.hcDim(), cfg.Hidden)
	if err != nil {
		return err
	}
	value, err := w.Value.matvec(emb, cfg.Hidden, cfg.Hidden)
	if err != nil {
		return err
	}
	return m.pleApply(residual, keyRaw, value, w, st)
}

// PLE rows are independent exact n-gram lookups, not speculative
// expert choices. Fetch decode heads in parallel; the layer-major
// prefill already has a bounded pool across positions.
var pleFetchNS,pleJoinNS,pleRowsFetched atomic.Int64
type pleFetchResult struct {emb []float32; err error}
func (m *qwen4Model) pleEmb(token int,prev []int,serial ...bool) ([]float32,error) {
 started:=time.Now()
 defer func(){pleFetchNS.Add(int64(time.Since(started)))}()
 cfg:=m.Cfg
 ple:=cfg.PLE
 if m.src.pleRow==nil {return nil,fmt.Errorf("architecture qwen4exp: PLE layer %d but no per-layer table row source",ple.Layer)}
 rows:=ple.hashRows(token,prev)
 emb:=make([]float32,cfg.Hidden)
 errs:=make([]error,len(rows))
 fetch:=func(h int) {
  row:=rows[h]
  vals,err:=m.src.pleRow(row)
  pleRowsFetched.Add(1)
  if err!=nil {errs[h]=fmt.Errorf("ple head %d row %d: %w",h,row,err);return}
  if len(vals)!=ple.HeadDim {errs[h]=fmt.Errorf("ple head %d row %d: %d values, want head_dim=%d",h,row,len(vals),ple.HeadDim);return}
  copy(emb[h*ple.HeadDim:(h+1)*ple.HeadDim],vals)
 }
 workers:=min(len(rows),max(1,fetchParallelWorkers()))
 if !speedEnvEnabled("LIGHTLLAMA_PLE_PARALLEL") || len(serial)>0 && serial[0] {workers=1}
 if workers<=1 {
  for h:=range rows {fetch(h);if errs[h]!=nil {return nil,errs[h]}}
 } else {
  var wg sync.WaitGroup
  for w:=0;w<workers;w++ {wg.Add(1);go func(w int){defer wg.Done();for h:=w;h<len(rows);h+=workers {fetch(h)}}(w)}
  wg.Wait()
  for _,err:=range errs {if err!=nil {return nil,err}}
 }
 return emb,nil
}

// pleBatch is pleStep for a prefill chunk with weights already loaded:
// hashed-row fetches run concurrently (16 heads x chunk positions of
// small Range reads, previously serialized per token), ple_key and
// ple_value are matmats over the chunk, and the gate/conv core steps
// position by position (conv history is sequential state). prevBefore
// is the predecessor window before tokens[0]. Bit-identical to pleStep
// per token with the window advancing.
func (m *qwen4Model) pleBatch(residuals [][]float32, tokens, prevBefore []int, st *pleState, w pleWeights) error {
	if len(residuals) != len(tokens) {
		return fmt.Errorf("qwen4exp ple: %d residuals but %d tokens", len(residuals), len(tokens))
	}
	embs, err := m.pleBatchEmbeddings(tokens, prevBefore)
	if err != nil { return err }
	return m.pleBatchApply(residuals, tokens, embs, st, w)
}

type pleBatchResult struct { embs [][]float32; err error }

// Exact independent row fetch: no model state is mutated.
func (m *qwen4Model) pleBatchEmbeddings(tokens,prevBefore []int)([][]float32,error){
 return m.pleBatchEmbeddingsCached(tokens,prevBefore,nil)
}
func (m *qwen4Model) pleBatchEmbeddingsCached(tokens,prevBefore []int,cache *prefillExactRows[uint64]) ([][]float32,error) {
 if !speedEnvEnabled("LIGHTLLAMA_PREFILL_EXACT_ROWS") {return m.pleBatchEmbeddingsLegacy(tokens,prevBefore)}
 ple:=m.Cfg.PLE
 if ple==nil || m.src.pleRow==nil {return nil,fmt.Errorf("missing PLE row source")}
 context:=append(append([]int(nil),prevBefore...),tokens...)
 keys:=make([]uint64,0,len(tokens)*ple.Heads)
 for p,token:=range tokens {keys=append(keys,ple.hashRows(token,context[:len(prevBefore)+p])...)}
 rows,err:=exactPrefillRows(keys,ple.HeadDim,cache,func(row uint64)([]float32,error){
  started:=time.Now();defer func(){pleFetchNS.Add(int64(time.Since(started)))}()
  pleRowsFetched.Add(1);return m.src.pleRow(row)
 },&prefillPLERowsAvoided)
 if err!=nil{return nil,err}
 embs:=make([][]float32,len(tokens))
 for p:=range tokens {
  embs[p]=make([]float32,m.Cfg.Hidden)
  for h:=0;h<ple.Heads;h++{copy(embs[p][h*ple.HeadDim:(h+1)*ple.HeadDim],rows[p*ple.Heads+h])}
 }
 return embs,nil
}

func (m *qwen4Model) pleBatchEmbeddingsLegacy(tokens, prevBefore []int) ([][]float32, error) {
	embs := make([][]float32, len(tokens))
	errs := make([]error, len(tokens))
	workers := fetchParallelWorkers()
	if workers > len(tokens) {
		workers = len(tokens)
	}
	sem := make(chan struct{}, workers)
	var wg sync.WaitGroup
	for p, token := range tokens {
		wg.Add(1)
		go func(p, token int) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			prev := append(append([]int(nil), prevBefore...), tokens[:p]...)
			embs[p], errs[p] = m.pleEmb(token, prev, true)
		}(p, token)
	}
	wg.Wait()
	for p, err := range errs {
		if err != nil {
			return nil, fmt.Errorf("ple pos %d: %w", p, err)
		}
	}
	return embs, nil
}

func (m *qwen4Model) pleBatchApply(residuals [][]float32, tokens []int, embs [][]float32, st *pleState, w pleWeights, after ...func(int,*pleState)) error {
	cfg := m.Cfg
 if len(embs)==len(tokens) && speedEnvEnabled("LIGHTLLAMA_METAL_PLE_PAIR") {
  if out,ok:=runTrunkProjectionBatch([]weightMatrix{w.Key,w.Value},embs);ok{
   gpuPLEPairGroups.Add(int64(len(tokens)))
   for p:=range tokens {
    if err:=m.pleApply(residuals[p],out[0][p],out[1][p],w,st);err!=nil{return fmt.Errorf("ple pos %d: %w",p,err)}
    if len(after)>0 && after[0]!=nil{after[0](p,st)}
   }
   return nil
  }
 }
	keyAll, err := w.Key.matmat(embs, cfg.hcDim(), cfg.Hidden)
	if err != nil {
		return err
	}
	valueAll, err := w.Value.matmat(embs, cfg.Hidden, cfg.Hidden)
	if err != nil {
		return err
	}
	for p := range tokens {
		if err := m.pleApply(residuals[p], keyAll[p], valueAll[p], w, st); err != nil {
			return fmt.Errorf("ple pos %d: %w", p, err)
		}
		if len(after)>0 && after[0]!=nil {after[0](p,st)}
	}
	return nil
}

// pleApply is the sequential PLE core: gate from key/query, dilated
// conv over the carried history, residual update, history roll.
// keyRaw/value are this token's ple_key/ple_value projection outputs.
func (m *qwen4Model) pleApply(residual, keyRaw, value []float32, w pleWeights, st *pleState) error {
	cfg := m.Cfg
	ple := cfg.PLE
	key := groupedRMSNorm(keyRaw, w.NormKey, cfg.Hidden, cfg.HC, cfg.Eps)
	query := groupedRMSNorm(residual, w.NormQuery, cfg.Hidden, cfg.HC, cfg.Eps)
	gated := make([]float32, cfg.hcDim())
	invSqrtH := 1 / math.Sqrt(float64(cfg.Hidden))
	for s := 0; s < cfg.HC; s++ {
		var dot float64
		ks := key[s*cfg.Hidden : (s+1)*cfg.Hidden]
		qs := query[s*cfg.Hidden : (s+1)*cfg.Hidden]
		for i := range ks {
			dot += float64(ks[i] * qs[i])
		}
		dot *= invSqrtH
		signed := math.Copysign(math.Sqrt(math.Max(math.Abs(dot), 1e-6)), dot)
		gate := sigmoid32(float32(signed))
		gs := gated[s*cfg.Hidden : (s+1)*cfg.Hidden]
		for i := range gs {
			gs[i] = gate * value[i]
		}
	}
	normalized := groupedRMSNorm(gated, w.NormConv, cfg.Hidden, cfg.HC, cfg.Eps)
	convOut := make([]float32, cfg.hcDim())
	kern, dil := ple.ConvKernel, ple.NGram
	for c := 0; c < cfg.hcDim(); c++ {
		var sum float32
		for k := 0; k < kern; k++ {
			back := (kern - 1 - k) * dil
			var in float32
			if back == 0 {
				in = normalized[c]
			} else {
				in = st.History[len(st.History)-back][c]
			}
			sum += w.Conv[c*kern+k] * in
		}
		convOut[c] = silu(sum)
	}
	for i := range residual {
		residual[i] += gated[i] + convOut[i]
	}
	if len(st.History) > 0 {
		copy(st.History, st.History[1:])
		st.History[len(st.History)-1] = normalized
	}
	return nil
}

// fetchParallelWorkers bounds concurrent CDN Range fetches
// (LIGHTLLAMA_FETCH_PARALLEL, default 8, same knob as archLayer).
// Sequential fetches measured ~2.5 MB/s aggregate on this alias: a
// first token is ~2 GB of dense+expert slices, so layer tensors are
// prefetched concurrently into the SSD chunk cache and the real loads
// then hit it. Prefetch errors are ignored; the load that needs the
// tensor surfaces them with its name.
func fetchParallelWorkers() int {
	workers := 8
	if v := os.Getenv("LIGHTLLAMA_FETCH_PARALLEL"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 1 && n <= 16 {
			workers = n
		}
	}
	return workers
}

func (m *qwen4Model) layerTensorNames(layer int) []string {
	cfg := m.Cfg
	p := fmt.Sprintf("blk.%d.", layer)
	names := []string{}
	for _, sub := range []string{"attn", "ffn"} {
		names = append(names, p+"hc_"+sub+"_norm.weight",
			p+"hc_"+sub+"_down_inject.weight", p+"hc_"+sub+"_up.weight")
	}
	if cfg.Recurrent[layer] {
		names = append(names, ssmLayerTensors(layer)...)
	} else {
		names = append(names, p+"attn_q.weight", p+"attn_k.weight", p+"attn_v.weight",
			p+"attn_output.weight", p+"attn_q_norm.weight", p+"attn_k_norm.weight")
		if cfg.Compress[layer] > 0 {
			names = append(names, p+"indexer.q_proj.weight", p+"indexer.k_proj.weight",
				p+"indexer.q_norm.weight", p+"indexer.k_norm.weight")
		}
	}
	if cfg.PLE != nil && cfg.PLE.Layer == layer {
		names = append(names, p+"ple_key.weight", p+"ple_value.weight",
			p+"ple_norm_key.weight", p+"ple_norm_query.weight",
			p+"ple_norm_conv.weight", p+"ple_conv1d.weight")
	}
	return append(names, p+"ffn_gate_inp.weight", p+"ffn_gate_shexp.weight",
		p+"ffn_up_shexp.weight", p+"ffn_down_shexp.weight", p+"ffn_gate_inp_shexp.weight")
}

// --- trunk RAM cache --------------------------------------------------------
//
// qwen4RawCache is the qwen4exp counterpart of deepseek41's
// shardDS41Source cache: a bounded, singleflight, LRU RAM cache over
// the raw trunk tensors, filled ahead of compute by prefetchLayer.
// Before this, prefetchLayer synchronously re-read the whole layer
// trunk from the SSD chunk cache and discarded it, then the real
// loads read it again — every token paid the trunk SSD read twice,
// serialised before the layer could start, warm or cold. Now layer
// L+1 streams into RAM while layer L computes (CDN-cold or SSD-warm),
// demand joins an in-flight fetch instead of duplicating it, and a
// budget covering the trunk makes repeat tokens fetch-free. Eviction
// never drops the layer being prefetched (keepLayer), so a sequential
// layer scan cannot evict the next layer before it is used; evicting
// an in-use entry is harmless (callers hold the byte slice).
// LIGHTLLAMA_QWEN4_CACHE_MB bounds it (0 = off; default is
// RAM-adaptive — 1408 MiB on a 16 GB Apple Silicon host, enough
// for whole-trunk residency, 128 MiB elsewhere: see
// ramCacheDefaultsMB in speed.go).

type qwen4RawEntry struct {
	ready   chan struct{}
	t       TensorInfo
	data    []byte
	err     error
	layer   int
	lastUse uint64
}

type qwen4RawCache struct {
	inner  rawTensorGetter
	budget int64
	adaptive bool
	sem    chan struct{} // bounds concurrent prefetch fetches
	prefetchStop chan struct{} // cancels queued work for an obsolete layer

	mu        sync.Mutex
	entries   map[string]*qwen4RawEntry
	bytes     int64
	keepLayer int
	clock     uint64
	hits      int64
	fetches   int64
}

func newQwen4RawCache(inner rawTensorGetter, budget int64) *qwen4RawCache {
	return &qwen4RawCache{inner: inner, budget: budget,
		sem:     make(chan struct{}, fetchParallelWorkers()),
		entries: map[string]*qwen4RawEntry{}, keepLayer: -1}
}

// entryFor returns the entry for name, creating it if absent.
// created=true means the caller owns the fetch.
func (c *qwen4RawCache) entryFor(name string, layer int) (*qwen4RawEntry, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.evictLocked(nil)
	c.clock++
	if e, ok := c.entries[name]; ok {
		e.lastUse = c.clock
		if layer >= 0 {
			e.layer = layer // adopt into the prefetched layer's protection
		}
		return e, false
	}
	e := &qwen4RawEntry{ready: make(chan struct{}), layer: layer, lastUse: c.clock}
	c.entries[name] = e
	return e, true
}

func (c *qwen4RawCache) fill(name string, e *qwen4RawEntry) {
	t, data, err := c.inner(name)
	c.mu.Lock()
	if err != nil {
		if c.entries[name] == e {
			delete(c.entries, name)
		}
		e.err = err
	} else {
		e.t, e.data = t, data
		c.bytes += int64(len(data))
		c.fetches++
		c.evictLocked(e)
	}
	c.mu.Unlock()
	close(e.ready)
}

func (c *qwen4RawCache) evictLocked(except *qwen4RawEntry) {
	budget := c.budget
	level := int32(0)
	if c.adaptive {
		level = nativeResources.level.Load()
		budget = resourceScaledBudget(budget, level)
	}
	for c.bytes > budget {
		var victimName string
		var victim *qwen4RawEntry
		for name, e := range c.entries {
			if e == except || (level == 0 && c.keepLayer >= 0 && e.layer == c.keepLayer) || e.data == nil {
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
		delete(c.entries, victimName)
		c.bytes -= int64(len(victim.data))
	}
}

// get is the demand path (rawTensorGetter shape): RAM hit, join an
// in-flight prefetch, or fetch now. Returned bytes are shared and
// read-only, like the SSD chunk cache's.
func (c *qwen4RawCache) get(name string) (TensorInfo, []byte, error) {
	e, created := c.entryFor(name, -1)
	if created {
		c.fill(name, e)
	}
	<-e.ready
	if e.err != nil {
		return TensorInfo{}, nil, e.err
	}
	if !created {
		c.mu.Lock()
		c.hits++
		c.mu.Unlock()
	}
	return e.t, e.data, nil
}

// prefetch starts async fetches for names not already cached. Errors
// surface when get waits on the entry, exactly as an on-demand fetch
// error would.
func (c *qwen4RawCache) prefetch(layer int, names []string) {
 c.mu.Lock()
 if c.prefetchStop!=nil {close(c.prefetchStop);c.prefetchStop=nil}
 c.keepLayer=layer
 if (c.adaptive && nativeResources.level.Load()>=2) || !prefetchEnabled(){c.mu.Unlock();return}
 if speedEnvEnabled("LIGHTLLAMA_TRUNK_PREFETCH_HOT_SKIP"){
  // Mark the whole hot layer in one cache critical section. No
  // worker semaphore, goroutine or entryFor lock per cached tensor.
  missing:=make([]string,0,len(names))
  for _,name:=range names{
   if e:=c.entries[name];e!=nil{
    c.clock++;e.lastUse=c.clock;e.layer=layer
    trunkPrefetchHotSkipped.Add(1)
   }else{missing=append(missing,name)}
  }
  names=missing
 }
 if len(names)==0{c.mu.Unlock();return}
 stop:=make(chan struct{})
 c.prefetchStop=stop
 c.mu.Unlock()
	// Keep filling the next layer as workers free up, instead of
	// dropping every tensor after the first wave. Cancel unstarted
	// work when a newer layer arrives. Demand never waits on a
	// queued task: only a task with its worker reserved enters the cache.
	go func() {
		for _, name := range names {
			if c.adaptive && nativeResources.level.Load() >= 2 { return }
			select {
			case c.sem <- struct{}{}:
			case <-stop: return
			}
			select {
			case <-stop:
				<-c.sem
				return
			default:
			}
			e, created := c.entryFor(name, layer)
			if !created {
				<-c.sem
				continue
			}
			go func(name string, e *qwen4RawEntry) {
				defer func() { <-c.sem }()
				c.fill(name, e)
			}(name, e)
		}
	}()
}

func (c *qwen4RawCache) statsLine() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return fmt.Sprintf("trunk_ram_hits=%d trunk_fetched=%d trunk_cache_mb=%.1f",
		c.hits, c.fetches, float64(c.bytes)/(1<<20))
}

// prefetchLayer starts streaming a layer's deterministic trunk into
// the RAM cache (or, with the cache disabled, into the SSD chunk
// cache) without blocking: called for layer L+1 while layer L
// computes, for layer 0 at token start, and for layer 0 again while
// the LM head runs. Demand loads join in-flight fetches through the
// cache singleflight, so nothing is fetched twice.
func (m *qwen4Model) prefetchLayer(layer int) {
	if layer < 0 || layer >= m.Cfg.Layers || m.src.getRaw == nil {
		return
	}
	names := m.layerTensorNames(layer)
	// Don't read a duplicate host copy of a verified GPU-only trunk.
	// If the buffer is evicted before demand, its proxy reloads exact bytes.
	if m.gpuTrunkNamespace!=0 && speedEnvEnabled("LIGHTLLAMA_METAL_TRUNK_DIRECT") && speedEnvEnabled("LIGHTLLAMA_METAL_STABLE_WEIGHTS") {
  if d:=activeGPUDispatcher.Load();d!=nil && d.backend.Kind()==gpu.KindMetal && !d.disabled.Load() {
   m.gpuTrunkMu.Lock()
   keep:=make([]string,0,len(names))
   var ssmNames []string
   if m.Cfg.Recurrent[layer]{ssmNames=ssmLayerTensors(layer)}
   // Advisory prefetch must not queue behind a Metal upload. Batch
   // all residency probes under one opportunistic cache acquisition.
   nonblocking:=speedEnvEnabled("LIGHTLLAMA_TRUNK_PREFETCH_NONBLOCK")
   locked:=false
   if nonblocking{locked=d.mu.TryLock()}else{d.mu.Lock();locked=true}
   for _,name:=range names{
    id,ok:=m.gpuTrunkIDs[name]
    identity:=gpuWeightIdentity{m.gpuTrunkNamespace,-2,id,0}
    if !ok && len(ssmNames)>0{
     for _,part:=range []int{0,1,6}{if name==ssmNames[part]{identity=gpuWeightIdentity{m.gpuTrunkNamespace,layer,-1,part};ok=true;break}}
    }
    if ok && !locked{trunkPrefetchBusySkipped.Add(1);continue}
    if ok && d.residentTrunkAvailableLocked(identity,0,0){gpuTrunkPrefetchSkipped.Add(1);continue}
    keep=append(keep,name)
   }
   if locked{d.mu.Unlock()}
   m.gpuTrunkMu.Unlock()
   names=keep
  }
	}
	if m.rawCache != nil {
		m.rawCache.prefetch(layer, names)
		return
	}
	workers := fetchParallelWorkers()
	if workers > len(names) {
		workers = len(names)
	}
	if workers <= 1 {
		return
	}
	sem := make(chan struct{}, workers)
	for _, name := range names {
		go func(name string) {
			sem <- struct{}{}
			defer func() { <-sem }()
			_, _, _ = m.src.getRaw(name) // warm SSD cache; load surfaces errors
		}(name)
	}
}

// afterMoE records a layer's routing and warms the predicted experts
// of the next layer (previous token's choices for that layer) while
// the rest of this layer / the next attention block computes. With
// the expert RAM cache the prediction lands in RAM; otherwise the
// shard-aware SSD prefetch hook does it. Also appends to the router
// trace when LIGHTLLAMA_EXPERT_TRACE is set.
func (m *qwen4Model) afterMoE(layer int, choices []ExpertChoice,decode ...bool) {
	m.afterMoEForecast(layer, choices, len(decode)>0 && decode[0], true)
}
func (m *qwen4Model) afterMoEForecast(layer int, choices []ExpertChoice, decode, forecast bool) {
	if len(choices) == 0 {
		return
	}
	recordExpertTrace(layer, choices)
	if m.expCache != nil {
		m.expCache.record(layer, choices)
		if forecast && m.expCache.residentLoader == nil && prefetchEnabled() && layer+1 < m.Cfg.Layers {
			m.expCache.prefetchPredicted(layer + 1)
		}
	}
	// Always record into the persistent index learners and warm the
	// EV-gated predicted slices on SSD (index_wiring.go). Demand
	// joins these prefetches through the chunk-cache singleflight,
	// so the RAM expert cache above does not double-pull CDN bytes.
	// Last layer has no next layer to warm: record only.
	if forecast && layer+1 < m.Cfg.Layers {
		if m.src.prefetchExpertsMode!=nil {m.src.prefetchExpertsMode(layer,choices,decode)} else if m.src.prefetchExperts != nil {
			m.src.prefetchExperts(layer, choices)
		}
	} else if m.src.recordExperts != nil {
		m.src.recordExperts(layer, choices)
	}
}

// --- trunk forward ----------------------------------------------------------

type qwen4State struct {
	SSM  []*ssmState // per trunk layer, nil on QSA layers
	QSA  []*qsaState // per trunk layer, nil on recurrent layers
	PLE  *pleState   // nil when no PLE
	Prev []int       // last NGram-1 tokens, oldest first (PLE window)
	Pos  int
}

func (m *qwen4Model) NewState() *qwen4State {
	cfg := m.Cfg
	st := &qwen4State{SSM: make([]*ssmState, cfg.Layers), QSA: make([]*qsaState, cfg.Layers)}
	for i := 0; i < cfg.Layers; i++ {
		if cfg.Recurrent[i] {
			st.SSM[i] = newSSMState(cfg.SSM)
		} else {
			st.QSA[i] = &qsaState{}
		}
	}
	if cfg.PLE != nil {
		st.PLE = newPLEState(cfg)
	}
	return st
}

type qwen4Step struct {
	Residual []float32 // wide hc residual after the last trunk layer
	Mixed    []float32 // final HC mixer output (the output norm)
	Logits   []float32
	Choices  [][]ExpertChoice
	Stats    fetchStats
	Early earlyDraftSignature // optional draft-only sketch
}

// qwen4MoEWeights is one layer's router + sigmoid-gated shared expert,
// loaded once per layer (per token in decode, per chunk in prefill).
type qwen4MoEWeights struct {
	router, gate, up, down weightMatrix
	sharedGate             []float32
}

func (m *qwen4Model) loadMoE(layer int) (qwen4MoEWeights, error) {
	cfg := m.Cfg
	p := fmt.Sprintf("blk.%d.", layer)
	var w qwen4MoEWeights
	var err error
	if w.router, err = m.getMatrix(p+"ffn_gate_inp.weight", cfg.ExpertCount, cfg.Hidden); err != nil {
		return w, err
	}
	if w.gate, err = m.getMatrix(p+"ffn_gate_shexp.weight", cfg.SharedInter, cfg.Hidden); err != nil {
		return w, err
	}
	if w.up, err = m.getMatrix(p+"ffn_up_shexp.weight", cfg.SharedInter, cfg.Hidden); err != nil {
		return w, err
	}
	if w.down, err = m.getMatrix(p+"ffn_down_shexp.weight", cfg.Hidden, cfg.SharedInter); err != nil {
		return w, err
	}
	if w.sharedGate, err = m.getChecked(p+"ffn_gate_inp_shexp.weight", cfg.Hidden); err != nil {
		return w, err
	}
	return w, nil
}

// moeStep runs one layer's routed MoE + sigmoid-gated shared expert.
func (m *qwen4Model) moeStep(layer int, x []float32, frames ...*expertLookaheadFrame) ([]float32, []ExpertChoice, fetchStats, error) {
	var stats fetchStats
	w, err := m.loadMoE(layer)
	if err != nil {
		return nil, nil, stats, err
	}
	outs, choicesAll, stats, err := m.moeBatch(layer, [][]float32{x}, w, frames...)
	if err != nil {
		var choices []ExpertChoice
		if len(choicesAll) > 0 {
			choices = choicesAll[0]
		}
		return nil, choices, stats, err
	}
	return outs[0], choicesAll[0], stats, nil
}

// moeBatch is moeStep for a prefill chunk with weights already loaded:
// router and shared-expert projections are matmats, routed experts are
// grouped by expert (moeForwardLogitsBatch: one fetch + one matmat
// per distinct expert, not per position). Bit-identical per position.
func (m *qwen4Model) moeBatch(layer int, xs [][]float32, w qwen4MoEWeights, frames ...*expertLookaheadFrame) ([][]float32, [][]ExpertChoice, fetchStats, error) {
	return m.moeBatchMode(layer,xs,w,true,frames...)
}

func (m *qwen4Model) moeBatchMode(layer int,xs [][]float32,w qwen4MoEWeights,learn bool,frames ...*expertLookaheadFrame)([][]float32,[][]ExpertChoice,fetchStats,error){
	cfg := m.Cfg
	var stats fetchStats
	logitsAll, err := w.router.matmat(xs, cfg.ExpertCount, cfg.Hidden)
	if err != nil {
		return nil, nil, stats, err
	}
	// The shared expert is deterministic: run it concurrently with
	// the routed experts' fetch+compute instead of after them. Cold,
	// routed fetch dominates and the shared compute hides under it;
	// warm, total work is unchanged. Addition order is unchanged, so
	// results are bit-identical.
	type sharedResult struct {
		outs [][]float32
		err  error
	}
	sharedCh := make(chan sharedResult, 1)
	// Decode (one position): the routed pool already fields one
	// serial expert per core (8 experts, 8 cores on M1); giving
	// the shared expert computeWorkers()/4=2 more workers made 10
	// runnable compute goroutines for 8 cores, so routed experts
	// queued behind shared grabs and thrashed caches. One worker
	// makes the shared expert a ninth equal job — same total work,
	// no oversubscription. Prefill batches keep the wider budget:
	// there the shared matmat is chunk-wide and routed experts are
	// grouped, so parallelism is not already saturated per core.
	sharedWorkers := max(1, computeWorkers()/4)
	if len(xs) == 1 {
		sharedWorkers = 1
	}

	// Fire next-layer expert prediction at route time (last
	// position's choices, the same input afterMoE used after the
	// whole MoE block) so predicted fetches overlap this layer's
	// routed fetch+compute and the next attention/SSM block.
	var routeWG sync.WaitGroup
    var asyncFrame *expertLookaheadFrame
    if len(frames)>0 && frames[0]!=nil && speedEnvEnabled("LIGHTLLAMA_ROUTE_PLAN_OVERLAP") {asyncFrame=frames[0]}
	routeStarted:=false
 onRoute := func(choicesAll [][]ExpertChoice) {
  if routeStarted{return};routeStarted=true
		if !learn {
			// speculative candidates are not actual generated routes yet.
			if m.expCache!=nil {m.expCache.finishSpeculation(layer,choicesAll)}
			return
		}
		if len(choicesAll) > 0 {
			choices := append([]ExpertChoice(nil), choicesAll[len(choicesAll)-1]...)
			// Index prediction/retention can be costly (local range
			// probes, ranking, cache locks). Overlap it with demand
			// fetch and compute; the bounded queue keeps learning in
			// layer order without waiting at every layer boundary.
			if len(frames)>0 && frames[0]!=nil { frames[0].noteRouted(layer) }
			work:=func() {
				if m.expCache!=nil {m.expCache.finishSpeculation(layer,choicesAll)}
				// Once the next router has already run, forecasting its
				// route cannot hide a miss. Keep exact training in order.
				forecast:=asyncFrame==nil || m.src.recordExperts==nil || !asyncFrame.nextRoutePassed(layer)
				if !forecast { routePlanStaleSkipped.Add(1) }
				m.afterMoEForecast(layer, choices,len(xs)==1,forecast)
				if m.lookahead!=nil && len(frames)>0 && frames[0]!=nil {
					allow:=prefetchEnabled()&&nativeResources.level.Load()==0
     if allow&&len(xs)==1&&m.src.skipFarScore!=nil&&m.src.skipFarScore(layer){allow=false;lookaheadWarmScoreSkipped.Add(1)}
     plans:=m.lookahead.observe(frames[0],layer,choicesAll,allow)
					if m.src.prefetchFar!=nil {
						capBytes:=int64(48<<20);if len(xs)>1 {capBytes=96<<20}
						frames[0].cdnPlannedBytes+=m.src.prefetchFar(plans,max(0,capBytes-frames[0].cdnPlannedBytes),len(xs)==1)
					}
				}
			}
            if asyncFrame!=nil {asyncFrame.startRoutePlan(work)} else {
                routeWG.Add(1);go func(){defer routeWG.Done();work()}()
            }
		}
	}
	var outs [][]float32
 var choicesAll [][]ExpertChoice
 var shared sharedResult
 // Warm decode: the same shared FFN can join any verified resident
 // subset while the rest load. When no group is available, start the
 // original parallel shared path. Preserve the actual router order.
 startShared:=func(){go func(){
  o,e:=ffnWeightMatricesBatchW(xs,w.gate,w.up,w.down,cfg.Hidden,cfg.SharedInter,sharedWorkers)
  sharedCh<-sharedResult{o,e}
 }()}
 if len(xs)==1 && speedEnvEnabled("LIGHTLLAMA_METAL_MOE_SHARED") {
  if d:=gpuDispatcherFor();d!=nil && d.mixedMoESupported() && w.gate.trunk!=nil && w.up.trunk!=nil && w.down.trunk!=nil {
   choices:=moeRoute(logitsAll[0],cfg.Router,cfg.ExpertTopK)
   ids:=make([]int,len(choices));unique:=true
   for i,c:=range choices{
    ids[i]=c.Expert
    if c.Expert<0{unique=false}
    for _,id:=range ids[:i]{if id==c.Expert{unique=false}}
   }
   if unique && len(ids)>0 && len(ids)<=8 {
    ca:=[][]ExpertChoice{choices}
    sharedWeights:=[]weightMatrix{w.gate,w.up,w.down}
    if speedEnvEnabled("LIGHTLLAMA_METAL_MOE_SHARED_PARTIAL"){
     choicesAll=ca;d.observeExpertHeat(m.gpuExpertNamespace,layer,ca);onRoute(ca)
     batch:=&sharedDecodeBatch{weights:sharedWeights,fallback:startShared}
     fs,result,errs:=moeReadyExpertBatchesShared(d,xs[0],layer,ids,m.src.experts,m.gpuExpertNamespace,batch)
     out:=make([]float32,cfg.Hidden)
     for i,c:=range choices{stats.add(fs[i]);if errs[i]!=nil {if err==nil{err=errs[i]};continue};axpyF32(out,c.Weight,result[i])}
     outs=[][]float32{out}
     if batch.result!=nil{shared.outs=[][]float32{batch.result}}else{shared=<-sharedCh}
    }else if result,ok:=d.tryResidentSharedMoE(m.gpuExpertNamespace,layer,ids,sharedWeights,xs[0],func(){onRoute(ca)});ok{
     choicesAll=ca;d.observeExpertHeat(m.gpuExpertNamespace,layer,ca)
     out:=make([]float32,cfg.Hidden)
     for i,c:=range choices{axpyF32(out,c.Weight,result[i])}
     outs=[][]float32{out};shared.outs=[][]float32{result[len(ids)]}
    }
   }
  }
 }
 if outs==nil {
  if d:=gpuDispatcherFor();len(xs)>=2&&len(xs)<=4&&d!=nil&&d.mixedMoEInputsSupported()&&w.gate.trunk!=nil&&w.up.trunk!=nil&&w.down.trunk!=nil&&speedEnvEnabled("LIGHTLLAMA_METAL_MOE_SPEC_SHARED") {
   batch:=&sharedSpecBatch{weights:[]weightMatrix{w.gate,w.up,w.down},results:make([][]float32,len(xs))}
   outs,choicesAll,stats,err=moeForwardLogitsBatchShared(xs,logitsAll,cfg.ExpertTopK,layer,cfg.Router,m.src.experts,onRoute,batch,m.gpuExpertNamespace)
   if err==nil{
    var missing [][]float32;var positions []int
    for p,x:=range xs{if batch.results[p]==nil{missing=append(missing,x);positions=append(positions,p)}}
    if len(missing)>0{
     result,e:=ffnWeightMatricesBatchW(missing,w.gate,w.up,w.down,cfg.Hidden,cfg.SharedInter,sharedWorkers)
     shared.err=e;if e==nil{for i,p:=range positions{batch.results[p]=result[i]}}
    }
    shared.outs=batch.results
   }
  }else{
   startShared()
   outs,choicesAll,stats,err=moeForwardLogitsBatchOnRoute(xs,logitsAll,cfg.ExpertTopK,layer,cfg.Router,m.src.experts,onRoute,m.gpuExpertNamespace)
   shared=<-sharedCh
  }
 }
 routeWG.Wait()
	if err != nil {
		return nil, choicesAll, stats, err
	}
	if shared.err != nil {
		return nil, choicesAll, stats, shared.err
	}
	sharedAll := shared.outs
	for p, x := range xs {
		var dot float64
		for i := range x {
			dot += float64(w.sharedGate[i] * x[i])
		}
		weight := sigmoid32(float32(dot))
		for i := range outs[p] {
			outs[p][i] += weight * sharedAll[p][i]
		}
	}
	return outs, choicesAll, stats, nil
}

// Forward runs one token at the state's next position. On error the
// state may already hold this token in earlier layers: discard it.
func (m *qwen4Model) Forward(token int, st *qwen4State) (qwen4Step, error) {
	var step qwen4Step
	cfg := m.Cfg
	if token < 0 || token >= cfg.Vocab {
		return step, fmt.Errorf("architecture qwen4exp: token %d out of vocab %d", token, cfg.Vocab)
	}
	if st == nil || len(st.SSM) != cfg.Layers || len(st.QSA) != cfg.Layers {
		return step, fmt.Errorf("architecture qwen4exp: state does not match %d trunk layers (use NewState)", cfg.Layers)
	}
 // Token ID and predecessor are known before any layer computes.
 // Train only after a successful ordinary forward (never on a guessed route).
 routeHintOn:=tokenRouteHintEnabled()
 var routeHintKey tokenRouteKey
 var routeHints [tokenRouteLayers][]int
 if routeHintOn {routeHintKey=makeTokenRouteKey(token,st.Prev);routeHints=m.stageTokenRouteHints(routeHintKey)}
	if m.src.warmHead != nil {
		m.src.warmHead() // LM-head chunks stream under trunk compute
	}
	// The token and predecessor window are already known here. Start
	// exact PLE reads before embedding/attention; never modify state
	// from the worker, and drain it on every early return.
	var pleFuture chan pleFetchResult
	if cfg.PLE!=nil && speedEnvEnabled("LIGHTLLAMA_PLE_OVERLAP") {
		prev:=append([]int(nil),st.Prev...)
		pleFuture=make(chan pleFetchResult,1)
		ch:=pleFuture
		go func(){emb,err:=m.pleEmb(token,prev);ch<-pleFetchResult{emb,err};close(ch)}()
		defer func(){if pleFuture!=nil {<-pleFuture}}()
	}
	m.prefetchLayer(0)
	row, err := m.src.embedRow(token)
	if err != nil {
		return step, fmt.Errorf("embedding token %d: %w", token, err)
	}
	if len(row) != cfg.Hidden {
		return step, fmt.Errorf("embedding token %d: %d values, want hidden=%d", token, len(row), cfg.Hidden)
	}
	residual := make([]float32, cfg.hcDim())
	for s := 0; s < cfg.HC; s++ {
		copy(residual[s*cfg.Hidden:(s+1)*cfg.Hidden], row)
	}
	step.Choices = make([][]ExpertChoice, cfg.Layers)
	var frame expertLookaheadFrame
 probeLayer:=qwen4ProbeLayer(st.Pos,cfg.Layers)
 earlyExit:=qwen4EarlyExit(cfg.Layers)
 var probeResidual []float32
	defer frame.waitRoutePlan()
	for layer := 0; layer < cfg.Layers; layer++ {
		telemetrySetLayer(layer, cfg.Layers)
  if gpuResidencyEnabled(){m.residencyClock.note(layer)}
		m.prefetchLayer(layer + 1) // stream next trunk under this layer
		p := fmt.Sprintf("blk.%d.", layer)
		if cfg.PLE != nil && cfg.PLE.Layer == layer {
			var pleErr error
			if pleFuture!=nil {
				started:=time.Now();result:=<-pleFuture;pleJoinNS.Add(int64(time.Since(started)));pleFuture=nil
				if result.err!=nil {return step,fmt.Errorf("layer %d ple: %w",layer,result.err)}
				pleErr=m.pleStep(residual,token,st.Prev,st.PLE,result.emb)
			} else {pleErr=m.pleStep(residual,token,st.Prev,st.PLE)}
			if pleErr!=nil {return step,fmt.Errorf("layer %d ple: %w",layer,pleErr)}
		}
		attnHC, err := m.loadHC(p+"hc_attn", true)
		if err != nil {
			return step, fmt.Errorf("layer %d: %w", layer, err)
		}
		mixed, inject, err := m.hcMix(residual, attnHC)
		if err != nil {
			return step, fmt.Errorf("layer %d: %w", layer, err)
		}
		var branch []float32
		if cfg.Recurrent[layer] {
			w, err := m.loadSSM(layer)
			if err != nil {
				return step, fmt.Errorf("layer %d: %w", layer, err)
			}
			l, err := newSSMLayer(cfg.SSM, w)
			if err != nil {
				return step, fmt.Errorf("layer %d: %w", layer, err)
			}
			branch, err = l.Step(mixed, st.SSM[layer])
			if err != nil {
				return step, fmt.Errorf("layer %d ssm: %w", layer, err)
			}
		} else {
			branch, err = m.qsaStep(layer, mixed, st.Pos, st.QSA[layer])
			if err != nil {
				return step, fmt.Errorf("layer %d qsa: %w", layer, err)
			}
		}
		if err := m.hcCombine(residual, branch, inject); err != nil {
			return step, fmt.Errorf("layer %d: %w", layer, err)
		}
		ffnHC, err := m.loadHC(p+"hc_ffn", true)
		if err != nil {
			return step, fmt.Errorf("layer %d: %w", layer, err)
		}
		mixed, inject, err = m.hcMix(residual, ffnHC)
		if err != nil {
			return step, fmt.Errorf("layer %d: %w", layer, err)
		}
		branch, choices, stats, err := m.moeStep(layer, mixed, &frame)
		step.Stats.add(stats)
		step.Choices[layer] = choices
		if err != nil {
			return step, fmt.Errorf("layer %d moe: %w", layer, err)
		}
		// afterMoE already fired at route time inside moeBatch.
		if err := m.hcCombine(residual, branch, inject); err != nil {
			return step, fmt.Errorf("layer %d: %w", layer, err)
		}
  if layer==probeLayer {probeResidual=append([]float32(nil),residual...)}
  if layer+1==earlyExit {step.Early=earlySignature(token,residual)}
	}
	step.Residual = residual
	m.prefetchLayer(0) // next token's trunk streams under the LM head
	if m.expCache!=nil && prefetchEnabled() {
  if !m.stageEarlyRoutes(step.Choices) {m.expCache.prefetchPredicted(0)}
 }
	headHC, err := m.loadHC("output_hc", false)
	if err != nil {
		return step, err
	}
	mixed, _, err := m.hcMix(residual, headHC)
	if err != nil {
		return step, err
	}
	step.Mixed = mixed
	logits, err := m.src.lmHead(mixed)
	if err != nil {
		return step, fmt.Errorf("lm-head: %w", err)
	}
	if len(logits) != cfg.Vocab {
		return step, fmt.Errorf("lm-head: %d logits, want vocab %d", len(logits), cfg.Vocab)
	}
	step.Logits = logits
 if probeResidual!=nil {m.probeIntermediateHead(probeResidual,headHC,logits)}
	if cfg.PLE != nil {
		st.Prev = append(st.Prev, token)
		if keep := cfg.PLE.NGram - 1; len(st.Prev) > keep {
			st.Prev = append([]int(nil), st.Prev[len(st.Prev)-keep:]...)
		}
	}
 if routeHintOn {m.observeTokenRouteHints(routeHintKey,routeHints,step.Choices)}
	st.Pos++
	return step, nil
}

// qwen4PrefillChunkSize bounds positions per layer-major chunk. The
// chunk holds one wide residual per position (hcDim float32: 32 KiB
// on the real model) plus per-phase intermediates (largest: SSM qkvz
// 12288 float32/position), so 32 positions stay in single-digit MiB
// while a chat template (~23 tokens) fits in one chunk. Longer
// prompts reload each layer's trunk once per chunk instead of once
// per token. A var so tests can exercise chunk boundaries.
var qwen4PrefillChunkSize = 32

// Batch more long-prompt positions while memory is healthy. Preserve the
// small-batch/test/speculative decode path and never alter model state.
func (m *qwen4Model) adaptivePrefillChunk(base,total int,collect bool) int {
	if collect || m.src.prefetchFar==nil || !speedEnvEnabled("LIGHTLLAMA_ADAPTIVE_PREFILL") {return base}
	if v:=os.Getenv("LIGHTLLAMA_PREFILL_CHUNK");v!="" {if n,err:=strconv.Atoi(v);err==nil && n>=1 && n<=128 {return n}}
	switch nativeResources.level.Load(){case 2:return min(8,base);case 1:return min(16,base)}
	mem,_:=hostProfile()
	if total>64 && mem>=15<<30 {return max(base,64)}
	return base
}

// prefillBatch prefills the whole prompt layer-major (fase6), the
// qwen4exp counterpart of archModel.prefillBatch. Token-by-token
// Forward reloaded every layer's trunk from the SSD chunk cache at
// every prompt position, re-decoded every quantized block per
// position, re-fetched hot expert slices per position, and ran the
// vocab x hidden lm-head at every position. Here, per chunk of
// positions and per layer: trunk weights load once, every projection
// (HC down/up, SSM qkvz/beta_alpha/out, QSA indexer/Q/K/V/Wo, PLE
// key/value, router, shared expert) is a matmat decoding each block
// once for the chunk, routed experts are grouped by expert (one fetch
// + matmat per distinct expert), and the lm-head runs only on the
// last prompt position. Sequential state (SSM conv/delta, QSA cache
// appends + selection, PLE conv history) still steps position by
// position in order inside each layer, so the result — logits,
// residual, choices, and every state — is bit-identical to Forward
// per token (pinned by TestQwen4PrefillBatchMatchesSequential).
// Extra RAM is one chunk of residuals/intermediates plus one layer's
// weights. On error the state is partially advanced: discard it.
func (m *qwen4Model) prefillBatch(prompt []int, st *qwen4State, progress bool, genStart time.Time) (qwen4Step, error) {
	step, _, err := m.prefillBatchCollect(prompt, st, progress, genStart, false)
	return step, err
}

// prefillBatchCollect is prefillBatch; with collect=true it also
// returns one step per position of the LAST chunk (logits after
// each position), which speculative verification needs. The trunk
// still runs layer-major once per chunk; only the head runs per
// collected position.
func (m *qwen4Model) prefillBatchCollect(prompt []int, st *qwen4State, progress bool, genStart time.Time, collect bool, checkpoint ...func()) (qwen4Step, []qwen4Step, error) {
	return m.prefillBatchJournal(prompt,st,progress,genStart,collect,nil,checkpoint...)
}

func (m *qwen4Model) prefillBatchJournal(prompt []int, st *qwen4State, progress bool, genStart time.Time, collect bool, journal *qwen4SpecJournal, checkpoint ...func()) (qwen4Step, []qwen4Step, error) {
	var step qwen4Step
	var collected []qwen4Step
	cfg := m.Cfg
	earlyExit := qwen4EarlyExit(cfg.Layers)
	if len(prompt) == 0 {
		return step, nil, fmt.Errorf("architecture qwen4exp: empty prompt")
	}
	if st == nil || len(st.SSM) != cfg.Layers || len(st.QSA) != cfg.Layers {
		return step, nil, fmt.Errorf("architecture qwen4exp: state does not match %d trunk layers (use NewState)", cfg.Layers)
	}
	for pos, token := range prompt {
		if token < 0 || token >= cfg.Vocab {
			return step, nil, fmt.Errorf("architecture qwen4exp: prefill pos %d token %d out of vocab %d", pos, token, cfg.Vocab)
		}
	}
	chunkSize := qwen4PrefillChunkSize
	if chunkSize <= 0 {
		chunkSize = 32
	}
	if m.src.warmHead != nil {
		m.src.warmHead() // LM-head chunks stream under the whole prefill
	}
	m.prefetchLayer(0)
	step.Choices = make([][]ExpertChoice, cfg.Layers)
	var frame expertLookaheadFrame
	defer frame.waitRoutePlan()
	var pleBatchFuture chan pleBatchResult
	pleFutureStart,pleFutureEnd:=-1,-1
	var tuner prefillChunkTuner
	var tuned bool
	if !collect && speedEnvEnabled("LIGHTLLAMA_PREFILL_AUTOTUNE") {
		m.prefillTuneMu.Lock();tuner=m.prefillTune;m.prefillTuneMu.Unlock()
	}
	embeddingCache:=newPrefillExactRows[int]()
	pleCache:=newPrefillExactRows[uint64]()
	startPLE:=func(start,end int,prev []int){
		pleBatchFuture=make(chan pleBatchResult,1)
		pleFutureStart,pleFutureEnd=start,end
		ch:=pleBatchFuture
		go func(tokens,previous []int){embs,err:=m.pleBatchEmbeddingsCached(tokens,previous,pleCache);ch<-pleBatchResult{embs,err}}(prompt[start:end],append([]int(nil),prev...))
	}
	// Drain any worker before returning, including errors in trunk loading.
	defer func() { if pleBatchFuture != nil { <-pleBatchFuture } }()
	for chunkStart := 0; chunkStart < len(prompt); {
		base:=m.adaptivePrefillChunk(chunkSize,len(prompt),collect)
		// Experiment only on long, real Metal prefills. Explicit chunk sizes,
		// CPU/reference paths and speculative verification stay pinned.
		canTune:=!collect && base>=64 && len(prompt)>=512 && os.Getenv("LIGHTLLAMA_PREFILL_CHUNK")=="" && speedEnvEnabled("LIGHTLLAMA_PREFILL_AUTOTUNE")
		if d:=activeGPUDispatcher.Load();d==nil || !d.moeSupported(){canTune=false}
		actualChunkSize:=tuner.choose(base,canTune,int(nativeResources.level.Load()))
		chunkStarted:=time.Now()
		chunkEnd := chunkStart + actualChunkSize
		if chunkEnd > len(prompt) {
			chunkEnd = len(prompt)
		}
		chunk := prompt[chunkStart:chunkEnd]
		if !collect {prefillChunkCount.Add(1);prefillPositionCount.Add(int64(len(chunk)))}
		frame.waitRoutePlan()
		frame=expertLookaheadFrame{}
		lastChunk := chunkEnd == len(prompt)
		startPos := st.Pos
		prevBefore := append([]int(nil), st.Prev...)
  var tokenBatch *tokenRouteBatch
  if !collect && tokenRouteHintEnabled() {
   tokenBatch=m.startTokenRouteBatch(chunk,prevBefore)
  }else if collect&&tokenRouteHintEnabled()&&gpuResidencyDraftEnabled(){
   m.stageDraftTokenRoutes(chunk,prevBefore)
  }
		// All prompt IDs and their predecessor windows are exact. Overlap
		// PLE page reads with embeddings and the early trunk, one chunk
		// at a time; the existing shared fetch gate bounds network IO.
		if cfg.PLE != nil && cfg.PLE.Layer >= 0 && cfg.PLE.Layer < cfg.Layers && speedEnvEnabled("LIGHTLLAMA_PLE_PREFILL_OVERLAP") && speedEnvEnabled("LIGHTLLAMA_PLE_OVERLAP") {
			if pleBatchFuture!=nil && pleFutureStart!=chunkStart {<-pleBatchFuture;pleBatchFuture=nil}
			if pleBatchFuture==nil {startPLE(chunkStart,chunkEnd,prevBefore)}
		}

		// Journals are only valid for a single verifier chunk.
		if journal!=nil && (chunkStart!=0 || !lastChunk) {journal=nil}
		var residuals [][]float32
        if speedEnvEnabled("LIGHTLLAMA_PREFILL_EXACT_ROWS") {
         rows,err:=exactPrefillRows(chunk,cfg.Hidden,embeddingCache,m.src.embedRow,&prefillEmbeddingRowsAvoided)
         if err!=nil{return step,nil,fmt.Errorf("prefill embeddings at %d: %w",chunkStart,err)}
         residuals=make([][]float32,len(chunk))
         for i,row:=range rows {
          residual:=make([]float32,cfg.hcDim())
          for h:=0;h<cfg.HC;h++{copy(residual[h*cfg.Hidden:(h+1)*cfg.Hidden],row)}
          residuals[i]=residual
         }
        } else {
		// Embeddings: independent row fetches, bounded-parallel.
		residuals = make([][]float32, len(chunk))
		embErrs := make([]error, len(chunk))
		workers := fetchParallelWorkers()
		if workers > len(chunk) {
			workers = len(chunk)
		}
		sem := make(chan struct{}, workers)
		var wg sync.WaitGroup
		for i, token := range chunk {
			wg.Add(1)
			go func(i, token int) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()
				row, err := m.src.embedRow(token)
				if err != nil {
					embErrs[i] = fmt.Errorf("embedding token %d: %w", token, err)
					return
				}
				if len(row) != cfg.Hidden {
					embErrs[i] = fmt.Errorf("embedding token %d: %d values, want hidden=%d", token, len(row), cfg.Hidden)
					return
				}
				residual := make([]float32, cfg.hcDim())
				for s := 0; s < cfg.HC; s++ {
					copy(residual[s*cfg.Hidden:(s+1)*cfg.Hidden], row)
				}
				residuals[i] = residual
			}(i, token)
		}
		wg.Wait()
		for i, err := range embErrs {
			if err != nil {
				return step, nil, fmt.Errorf("prefill pos %d: %w", chunkStart+i, err)
			}
		}

        }

		if !collect {
			telemetrySetPrefill(chunkStart, len(chunk))
		}
		var collectedChoices [][][]ExpertChoice
		var earlySigs []earlyDraftSignature
		if lastChunk && earlyExit>0 {earlySigs=make([]earlyDraftSignature,len(chunk))}
		if collect && lastChunk {
			collectedChoices=make([][][]ExpertChoice,len(chunk))
			for i:=range collectedChoices{collectedChoices[i]=make([][]ExpertChoice,cfg.Layers)}
		}
		for layer := 0; layer < cfg.Layers; layer++ {
			telemetrySetLayer(layer, cfg.Layers)
  if gpuResidencyEnabled(){m.residencyClock.note(layer)}
			m.prefetchLayer(layer + 1) // stream next trunk under this layer
			p := fmt.Sprintf("blk.%d.", layer)
			// Load the layer's whole trunk once for the chunk.
			var pleW pleWeights
			if cfg.PLE != nil && cfg.PLE.Layer == layer {
				var err error
				if pleW, err = m.loadPLE(layer); err != nil {
					return step, nil, fmt.Errorf("prefill layer %d: %w", layer, err)
				}
			}
			attnHC, err := m.loadHC(p+"hc_attn", true)
			if err != nil {
				return step, nil, fmt.Errorf("prefill layer %d: %w", layer, err)
			}
			var ssm *ssmLayer
			var qsaW qsaWeights
			if cfg.Recurrent[layer] {
				w, err := m.loadSSM(layer)
				if err != nil {
					return step, nil, fmt.Errorf("prefill layer %d: %w", layer, err)
				}
				if ssm, err = newSSMLayer(cfg.SSM, w); err != nil {
					return step, nil, fmt.Errorf("prefill layer %d: %w", layer, err)
				}
			} else if qsaW, err = m.loadQSA(layer); err != nil {
				return step, nil, fmt.Errorf("prefill layer %d: %w", layer, err)
			}
			ffnHC, err := m.loadHC(p+"hc_ffn", true)
			if err != nil {
				return step, nil, fmt.Errorf("prefill layer %d: %w", layer, err)
			}
			moeW, err := m.loadMoE(layer)
			if err != nil {
				return step, nil, fmt.Errorf("prefill layer %d: %w", layer, err)
			}

			if cfg.PLE != nil && cfg.PLE.Layer == layer {
				var err error
				var afterPLE func(int,*pleState)
				if journal!=nil {afterPLE=journal.capturePLE}
				if pleBatchFuture != nil {
					started := time.Now()
					result := <-pleBatchFuture
					plePrefillJoinNS.Add(int64(time.Since(started)))
					pleBatchFuture = nil
					embs,joinErr:=m.joinPLEPrefill(chunk,prevBefore,pleFutureEnd-pleFutureStart,result,pleCache)
					err=joinErr
					if err==nil{err=m.pleBatchApply(residuals,chunk,embs,st.PLE,pleW,afterPLE)}
				} else {
					var embs [][]float32
					embs,err=m.pleBatchEmbeddingsCached(chunk,prevBefore,pleCache)
					if err==nil{err=m.pleBatchApply(residuals,chunk,embs,st.PLE,pleW,afterPLE)}
				}
				if err != nil { return step, nil, fmt.Errorf("prefill layer %d ple: %w", layer, err) }
				// Exact next-chunk PLE rows can be fetched while the current trunk
				// executes. Under autotuning, the already-known base prefix
				// is retained even if the next chosen chunk grows or shrinks.
				if !collect && !lastChunk && nativeResources.level.Load()==0 &&
					speedEnvEnabled("LIGHTLLAMA_PLE_PREFILL_PIPELINE") && speedEnvEnabled("LIGHTLLAMA_PLE_PREFILL_OVERLAP") && speedEnvEnabled("LIGHTLLAMA_PLE_OVERLAP") {
					window:=append(append([]int(nil),prevBefore...),chunk...)
					if keep:=cfg.PLE.NGram-1;len(window)>keep {window=window[len(window)-keep:]}
					startPLE(chunkEnd,min(len(prompt),chunkEnd+base),window)
				}
			}
			mixed, injects, err := m.hcMixBatch(residuals, attnHC)
			if err != nil {
				return step, nil, fmt.Errorf("prefill layer %d: %w", layer, err)
			}
			var branch [][]float32
			if cfg.Recurrent[layer] {
				var afterSSM func(int,*ssmState)
				if journal!=nil {afterSSM=func(p int,state *ssmState){journal.captureSSM(layer,p,state)}}
				branch, err = ssm.StepBatch(mixed, st.SSM[layer],afterSSM)
				if err != nil {
					return step, nil, fmt.Errorf("prefill layer %d ssm: %w", layer, err)
				}
			} else {
				poss := make([]int, len(chunk))
				for i := range chunk {
					poss[i] = startPos + i
				}
				branch, err = m.qsaBatch(layer, mixed, poss, st.QSA[layer], qsaW)
				if err != nil {
					return step, nil, fmt.Errorf("prefill layer %d qsa: %w", layer, err)
				}
			}
			for i := range chunk {
				if err := m.hcCombine(residuals[i], branch[i], injects[i]); err != nil {
					return step, nil, fmt.Errorf("prefill layer %d: %w", layer, err)
				}
			}
			mixed, injects, err = m.hcMixBatch(residuals, ffnHC)
			if err != nil {
				return step, nil, fmt.Errorf("prefill layer %d: %w", layer, err)
			}
			branch, choicesAll, stats, err := m.moeBatchMode(layer, mixed, moeW, !collect,&frame)
			step.Stats.add(stats)
			if err != nil {
				return step, nil, fmt.Errorf("prefill layer %d moe: %w", layer, err)
			}
   if tokenBatch!=nil {tokenBatch.capture(layer,choicesAll)}
			// Next-layer prediction already fired at route time
			// inside moeBatch (last position's routing).
			if lastChunk {
				step.Choices[layer] = choicesAll[len(choicesAll)-1]
				if collect {for i:=range collectedChoices{collectedChoices[i][layer]=choicesAll[i]}}
			}
			for i := range chunk {
				if err := m.hcCombine(residuals[i], branch[i], injects[i]); err != nil {
					return step, nil, fmt.Errorf("prefill layer %d: %w", layer, err)
				}
			}
			if layer+1==earlyExit && len(earlySigs)>0 {
				if collect {for i,token:=range chunk {earlySigs[i]=earlySignature(token,residuals[i])}} else {i:=len(chunk)-1;earlySigs[i]=earlySignature(chunk[i],residuals[i])}
			}
			if progress {
				extra := ""
				if m.rawCache != nil {
					extra += " " + m.rawCache.statsLine()
				}
				if m.expCache != nil {
					extra += " " + m.expCache.statsLine()
				}
				fmt.Fprintf(os.Stderr, "qwen4exp prefill layer=%d/%d chunk_pos=%d-%d/%d elapsed=%.1fs fetch_bytes=%d hits=%d misses=%d%s\n",
					layer+1, cfg.Layers, chunkStart+1, chunkEnd, len(prompt),
					time.Since(genStart).Seconds(), step.Stats.Bytes, step.Stats.CacheHits, step.Stats.CacheMisses, extra)
			}
		}

  if tokenBatch!=nil {m.finishTokenRouteBatch(tokenBatch)}
		// Include planning in non-final chunk timings. Only the final
        // plan overlaps the output head, as in Forward; deferred wait
        // still drains all learning before the request returns.
        if !lastChunk {frame.waitRoutePlan()}
		if cfg.PLE != nil {
			window := append(prevBefore, chunk...)
			if keep := cfg.PLE.NGram - 1; len(window) > keep {
				window = window[len(window)-keep:]
			}
			st.Prev = append([]int(nil), window...)
		}
		st.Pos += len(chunk)
		if journal!=nil {journal.finish(st,prevBefore,chunk,cfg)}
		// Last complete chunk before the final template suffix; no
		// extra model forward or output projection is required.
		if !lastChunk && chunkEnd+max(actualChunkSize, func() int {if canTune{return tuner.size+32};return actualChunkSize}()) >= len(prompt) && len(checkpoint) > 0 {
			checkpoint[0]()
		}

		m.prefetchLayer(0) // next chunk/token trunk under head+embedding
		if lastChunk && !collect && m.expCache!=nil && prefetchEnabled() {m.stageEarlyRoutes(step.Choices)}
		if lastChunk {
			headHC, err := m.loadHC("output_hc", false)
			if err != nil {
				return step, nil, err
			}
			positions := []int{len(residuals) - 1}
			if collect {
				positions = positions[:0]
				for i := range residuals {
					positions = append(positions, i)
				}
			}
			mixeds:=make([][]float32,len(positions))
   for i,pi:=range positions {
    mixed,_,err:=m.hcMix(residuals[pi],headHC);if err!=nil{return step,nil,err};mixeds[i]=mixed
   }
   var batch [][]float32
   if collect && len(mixeds)>1 && m.src.lmHeadMulti!=nil {
    if logits,ok:=m.src.lmHeadMulti(mixeds);ok && len(logits)==len(mixeds){batch=logits}
   }
   for i,pi:=range positions {
    mixed:=mixeds[i]
    var logits []float32
    if batch!=nil {logits=batch[i]}else{logits,err=m.src.lmHead(mixed);if err!=nil{return step,nil,fmt.Errorf("lm-head: %w",err)}}
    if len(logits)!=cfg.Vocab{return step,nil,fmt.Errorf("lm-head: %d logits, want vocab %d",len(logits),cfg.Vocab)}
    var sig earlyDraftSignature
    if len(earlySigs)>0 {sig=earlySigs[pi]}
    if collect {collected=append(collected,qwen4Step{Residual:residuals[pi],Mixed:mixed,Logits:logits,Choices:collectedChoices[pi],Early:sig})}
    step.Residual,step.Mixed,step.Logits,step.Early=residuals[pi],mixed,logits,sig
   }
		}
		if canTune && nativeResources.level.Load()==0 {
			tuner.observe(len(chunk),time.Since(chunkStarted),len(prompt)-chunkEnd);tuned=true
		}
		chunkStart=chunkEnd
	}
	if tuned && nativeResources.level.Load()==0 {
		// Store only the last confirmed size, not an unmeasured trial.
		tuner.finish()
		m.prefillTuneMu.Lock();m.prefillTune=tuner;m.prefillTuneMu.Unlock()
	}
	return step, collected, nil
}

// Generate prefills the prompt layer-major (prefillBatch; token-by-token
// Forward when LIGHTLLAMA_PREFILL_BATCH=0 or a single-token prompt), then
// samples up to maxNew
// tokens, stopping before an EOS token (not returned).
// GenerateStream is Generate plus a per-token callback: onToken runs
// for every sampled non-EOS token before the next forward, so serve can
// stream real tokens and abort (client disconnect, stop sequence) by
// returning an error. hitEOS distinguishes a natural stop from hitting
// maxNew (finish_reason stop vs length). Prefill is not interruptible:
// the first callback fires only after the whole prompt is processed.
// --- prompt-prefix cache + exact speculative decode ------------------------
//
// Prompt cache: chat re-encodes the full history every turn, so the
// new prompt almost always extends the tokens already fed into the
// cached state. Reusing that state and prefilling only the suffix
// is bit-identical to a full re-prefill (same state construction,
// same order) and removes most of TTFT on multi-turn chat.
// LIGHTLLAMA_PROMPT_CACHE=0 disables; the retained state is capped
// by LIGHTLLAMA_PROMPT_CACHE_MAX_TOKENS (default 8192: QSA K/V/idx
// retention is ~46 KiB/token on the real model).
//
// Speculative: LIGHTLLAMA_SPECULATIVE=ngram|auto (default off).
// Greedy-only (temperature<=0): an n-gram draft from the history is
// verified in one batched prefill against sampleLogits at every
// position, so accepted output is exactly the greedy sequence —
// never an approximation. A mismatch restores the pre-verify state
// snapshot and falls through to the normal single-token step.
// With sampling (temperature>0), history proposals are guesses only.
// Draw once from the target sampler at each verified position and
// preserve any unmatched draw across rollback, so the RNG is not
// advanced twice and the target distribution is unchanged.
// auto additionally disables itself for the rest of the generation
// if acceptance stays under 50% after 8 rounds; adaptive draft lengths.

func promptCacheEnabled() bool { return speedEnvEnabled("LIGHTLLAMA_PROMPT_CACHE") }

func promptCacheMaxTokens() int {
	if v := strings.TrimSpace(os.Getenv("LIGHTLLAMA_PROMPT_CACHE_MAX_TOKENS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			return n
		}
	}
	return 8192
}

func speculativeMode() string {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("LIGHTLLAMA_SPECULATIVE"))) {
	case "ngram", "on", "1", "true":
		return "ngram"
	case "auto":
		return "auto"
	}
	return ""
}

// ngramDraft proposes up to k continuation tokens: the tokens that
// followed the most recent previous occurrence of history's last
// 3 tokens (falling back to last 2). Pure history lookup, no model.
func ngramDraft(history []int, k int) []int {
	if k <= 0 || len(history) < 4 {
		return nil
	}
	for _, order := range []int{3, 2} {
		if len(history) < order+1 {
			continue
		}
		suffix := history[len(history)-order:]
		for i := len(history) - order - 1; i >= 0; i-- {
			match := true
			for j := 0; j < order; j++ {
				if history[i+j] != suffix[j] {
					match = false
					break
				}
			}
			if match {
				end := i + order + k
				if end > len(history)-order {
					end = len(history) - order
				}
				if end > i+order {
					return append([]int(nil), history[i+order:end]...)
				}
			}
		}
	}
	return nil
}

// ngramDraftKnown uses the already sampled first token to reject bad
// drafts before copying recurrent state or running a speculative batch.
// Search a bounded suffix of history, longest context first. Continuations
// must end before the current suffix (no copying unknown overlapping data).
func ngramDraftKnown(history []int,k,next int) []int {
    if k<2 || len(history)<5 {return nil}
    const maxSearch=4096
    from:=max(0,len(history)-maxSearch)
    maxOrder:=min(8,(len(history)-2)/2)
    bestOrder,bestStart:=0,-1
    // Each candidate successor is visited once. Backward comparison
    // finds the longest legal suffix, with the most recent tie winner.
    for start:=len(history)-4;start>=from+2;start--{
        if history[start]!=next{continue}
        bound:=min(maxOrder,start-from,len(history)-start-2)
        if bound<=bestOrder || bound<2{continue}
        order:=0
        for order<bound && history[start-order-1]==history[len(history)-order-1]{order++}
        if order>=2 && order>bestOrder{
            bestOrder,bestStart=order,start
            if order==maxOrder{break}
        }
    }
    if bestStart>=0{
        end:=min(bestStart+k,len(history)-bestOrder)
        return append([]int(nil),history[bestStart:end]...)
    }
    return nil
}

// qwen4StateSnapshot is a restorable copy of the mutable state:
// SSM/PLE buffers are copied (mutated in place by a forward), QSA
// caches only grow by append so their lengths suffice.
type qwen4StateSnapshot struct {
	ssmConv  [][]float32
	ssmDelta [][]float32
	ssmSteps []int
	qsaLen   []int
	pleHist  [][]float32
	prev     []int
	pos      int
}

// Mutable snapshot payload (KV rows are shared by prefix length).
func snapshotRetainedBytes(s *qwen4StateSnapshot)int64{
 if s==nil{return 0}
 var bytes int64
 for _,rows:=range [][][]float32{s.ssmConv,s.ssmDelta,s.pleHist}{
  bytes+=int64(cap(rows))*24
  for _,row:=range rows{bytes+=int64(cap(row))*4}
 }
 return bytes+int64(cap(s.ssmSteps)+cap(s.qsaLen)+cap(s.prev))*8
}

func (m *qwen4Model) snapshotState(st *qwen4State, snap *qwen4StateSnapshot) *qwen4StateSnapshot {
	if snap == nil {
		snap = &qwen4StateSnapshot{
			ssmConv: make([][]float32, len(st.SSM)), ssmDelta: make([][]float32, len(st.SSM)),
			ssmSteps: make([]int, len(st.SSM)), qsaLen: make([]int, len(st.QSA)),
		}
	}
	for i, ss := range st.SSM {
		if ss == nil {
			continue
		}
		snap.ssmConv[i] = append(snap.ssmConv[i][:0], ss.Conv...)
		snap.ssmDelta[i] = append(snap.ssmDelta[i][:0], ss.Delta...)
		snap.ssmSteps[i] = ss.Steps
	}
	for i, qs := range st.QSA {
		if qs != nil {
			snap.qsaLen[i] = len(qs.K)
		}
	}
	if st.PLE != nil {
		if len(snap.pleHist) != len(st.PLE.History) {
			snap.pleHist = make([][]float32, len(st.PLE.History))
		}
		for i, row := range st.PLE.History {
			snap.pleHist[i] = append(snap.pleHist[i][:0], row...)
		}
	}
	snap.prev = append(snap.prev[:0], st.Prev...)
	snap.pos = st.Pos
	return snap
}

func (m *qwen4Model) restoreState(st *qwen4State, snap *qwen4StateSnapshot) {
	for i, ss := range st.SSM {
		if ss == nil {
			continue
		}
		copy(ss.Conv, snap.ssmConv[i])
		copy(ss.Delta, snap.ssmDelta[i])
		ss.Steps = snap.ssmSteps[i]
	}
	for i, qs := range st.QSA {
		if qs == nil {
			continue
		}
		n := snap.qsaLen[i]
		// Release rejected speculative KV/index allocations before truncating.
		clear(qs.K[n:])
		clear(qs.V[n:])
		// Dense (uncompressed) QSA has no raw index rows.
		idxN := min(n, len(qs.IdxRaw))
		clear(qs.IdxRaw[idxN:])
		qs.K, qs.V, qs.IdxRaw, qs.Pos = qs.K[:n], qs.V[:n], qs.IdxRaw[:idxN], qs.Pos[:n]
		if ratio := m.Cfg.Compress[i]; ratio > 0 {
			blocks := min(len(qs.IdxPooled), idxN/ratio)
			clear(qs.IdxPooled[blocks:])
			qs.IdxPooled = qs.IdxPooled[:blocks]
		} else {
			qs.IdxPooled = nil
		}
	}
	if st.PLE != nil {
		for i, row := range st.PLE.History {
			copy(row, snap.pleHist[i])
		}
	}
	st.Prev = append(st.Prev[:0], snap.prev...)
	st.Pos = snap.pos
}

func hasPrefixIDs(ids, prefix []int) bool {
	if len(prefix) > len(ids) {
		return false
	}
	for i, id := range prefix {
		if ids[i] != id {
			return false
		}
	}
	return true
}

func (m *qwen4Model) GenerateStream(prompt []int, maxNew int, cfg SamplerConfig, eos []int, rng *rand.Rand, onToken func(int) error) ([]int, fetchStats, bool, error) {
	var stats fetchStats
	hitEOS := false
	if m.lookahead!=nil {defer m.lookahead.flushCounts()}
 if tokenRouteHintEnabled(){defer m.tokenRoutes.flushStore()}
	if len(prompt) == 0 {
		return nil, stats, hitEOS, fmt.Errorf("architecture qwen4exp: empty prompt")
	}
	if maxNew < 0 {
		return nil, stats, hitEOS, fmt.Errorf("architecture qwen4exp: maxNew=%d", maxNew)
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
	// Prompt-prefix cache: only when this generation can hold the
	// state exclusively; a concurrent generation runs uncached.
	cacheOn := promptCacheEnabled() && m.stateMu.TryLock()
	if cacheOn {
		defer m.stateMu.Unlock()
	}
	var st *qwen4State
	reused := 0
	var step qwen4Step
	var err error
	progress := progressEnabled()
	genStart := time.Now()
	history := append([]int(nil), prompt...)
	prefill := prompt
	if cacheOn && m.cachedState != nil && len(m.cachedIDs) > 0 && hasPrefixIDs(prompt, m.cachedIDs) {
		st = m.cachedState
		reused = len(m.cachedIDs)
		prefill = prompt[reused:]
		step = m.cachedStep
		recordPromptCache(reused)
 } else if cacheOn && m.cachedState!=nil && m.cachedDecodeSnap!=nil &&
  len(prompt)>len(m.cachedDecodeIDs) && hasPrefixIDs(prompt,m.cachedDecodeIDs) {
  // A rendered tool call may change only the trailing tokens. Restore
  // an exact checkpoint inside the generated response, not its start.
  st=m.cachedState
  m.restoreState(st,m.cachedDecodeSnap)
  reused=len(m.cachedDecodeIDs)
  prefill=prompt[reused:]
  recordPromptCache(reused)
  decodeCheckpointHits.Add(1)
	} else if cacheOn && m.cachedState != nil && m.cachedPromptSnap != nil &&
		len(m.cachedPromptIDs) > 0 && (len(prompt) > len(m.cachedPromptIDs) || (len(prompt)==len(m.cachedPromptIDs)&&len(m.cachedPromptStep.Logits)==m.Cfg.Vocab)) &&
		hasPrefixIDs(prompt, m.cachedPromptIDs) {
		// History re-encoding (thinking tags, invalid tool output or
		// whitespace) can diverge after a shared prompt. Rewind the
		// exact state instead of prefilling thousands of old tokens.
		st = m.cachedState
		m.restoreState(st, m.cachedPromptSnap)
		reused = len(m.cachedPromptIDs)
		prefill = prompt[reused:]
		if len(prefill)==0 {step=m.cachedPromptStep}
		recordPromptCache(reused)
	} else if cacheOn && m.cachedState != nil && m.cachedStableSnap != nil &&
		len(m.cachedStableIDs) > 0 && len(prompt) > len(m.cachedStableIDs) &&
		hasPrefixIDs(prompt, m.cachedStableIDs) {
		st = m.cachedState
		m.restoreState(st, m.cachedStableSnap)
		reused = len(m.cachedStableIDs)
		prefill = prompt[reused:]
		recordPromptCache(reused)
	} else {
		st = m.NewState()
	}
	// Keep a second, earlier exact checkpoint when the memory budget
	// permits. It survives small changes at the agent/template boundary.
	var stableIDs []int
	var stableSnap *qwen4StateSnapshot
	if cacheOn && reused > 0 {
		for _, candidate := range []struct{ ids []int; snap *qwen4StateSnapshot }{
			{m.cachedPromptIDs, m.cachedPromptSnap}, {m.cachedStableIDs, m.cachedStableSnap}, {m.cachedDecodeIDs,m.cachedDecodeSnap},
		} {
			if candidate.snap != nil && len(candidate.ids) > len(stableIDs) &&
				len(candidate.ids) <= reused && hasPrefixIDs(prompt, candidate.ids) {
				stableIDs, stableSnap = candidate.ids, candidate.snap
			}
		}
	}
	var checkpointIDs []int
	var checkpointSnap *qwen4StateSnapshot
	var checkpointStep qwen4Step
 var decodeIDs []int
 var decodeSnap *qwen4StateSnapshot
	checkpoint := func() {
		if !cacheOn || st.Pos <= 0 || st.Pos > len(prompt) || st.Pos > promptCacheMaxTokens() {
			return
		}
		// Bound additional copies of mutable state. KV is not duplicated.
		var floats int64
		for _, ss := range st.SSM {
			if ss != nil { floats += int64(len(ss.Conv)+len(ss.Delta)) }
		}
		if st.PLE != nil {
			for _, row := range st.PLE.History { floats += int64(len(row)) }
		}
		if limit := speedEnvMB("LIGHTLLAMA_PROMPT_CHECKPOINT_MB", 128); limit <= 0 || floats*4 > limit ||
			!speedEnvEnabled("LIGHTLLAMA_PROMPT_CHECKPOINT") {
			return
		}
		checkpointIDs = append([]int(nil), prompt[:st.Pos]...)
		// Retain the prior exact prefix only if both snapshots fit the
		// existing budget; never keep a duplicate at the same position.
		limit := speedEnvMB("LIGHTLLAMA_PROMPT_CHECKPOINT_MB", 128)
		if stableSnap!=nil && len(stableIDs)==st.Pos && hasPrefixIDs(prompt,stableIDs) {
   checkpointSnap=stableSnap
   stableIDs,stableSnap=nil,nil
  }else{
   if stableSnap!=nil && (floats*8>limit || len(stableIDs)>=st.Pos){stableIDs,stableSnap=nil,nil}
   checkpointSnap=m.snapshotState(st,checkpointSnap)
  }
 }
	// Drop the old rollback copy once it has been consumed.
	if cacheOn {
		m.cachedPromptIDs, m.cachedPromptSnap = nil, nil
		m.cachedPromptStep=qwen4Step{}
		m.cachedStableIDs, m.cachedStableSnap = nil, nil
  m.cachedDecodeIDs,m.cachedDecodeSnap=nil,nil
	}
	// fedIDs/step always describe the state exactly (for the cache
	// write-back); stateOK=false after any mid-forward error.
	fedIDs := append([]int(nil), prompt[:reused]...)
	stateOK := true
	saveCache := func() {
		if !cacheOn {
			return
		}
		if stateOK && len(fedIDs) > 0 && len(fedIDs) <= promptCacheMaxTokens() {
			m.cachedState, m.cachedIDs, m.cachedStep = st, append([]int(nil), fedIDs...), step
			m.cachedPromptIDs, m.cachedPromptSnap = checkpointIDs, checkpointSnap
			m.cachedPromptStep=checkpointStep
   m.cachedDecodeIDs,m.cachedDecodeSnap=decodeIDs,decodeSnap
			if checkpointSnap == nil && stableSnap != nil {
				m.cachedPromptIDs, m.cachedPromptSnap = stableIDs, stableSnap
			} else {
				m.cachedStableIDs, m.cachedStableSnap = stableIDs, stableSnap
			}
		} else {
			m.cachedState, m.cachedIDs, m.cachedStep = nil, nil, qwen4Step{}
			m.cachedPromptIDs, m.cachedPromptSnap = nil, nil
			m.cachedPromptStep=qwen4Step{}
			m.cachedStableIDs, m.cachedStableSnap = nil, nil
  m.cachedDecodeIDs,m.cachedDecodeSnap=nil,nil
		}
	}
	prefillReusedCount.Add(int64(reused))
	if len(prefill) > 0 {
		prefillStart:=time.Now()
		if len(prefill) > 1 && prefillBatchEnabled() {
			step, _, err = m.prefillBatchCollect(prefill, st, progress, genStart, false, checkpoint)
			stats.add(step.Stats)
			if err != nil {
				stateOK = false
				saveCache()
				return nil, stats, hitEOS, err
			}
		} else {
			for pos, token := range prefill {
				telemetrySetPrefill(reused+pos, 1)
				prefillChunkCount.Add(1);prefillPositionCount.Add(1)
				step, err = m.Forward(token, st)
				stats.add(step.Stats)
				if err != nil {
					stateOK = false
					saveCache()
					return nil, stats, hitEOS, fmt.Errorf("prefill pos %d: %w", reused+pos, err)
				}
			}
		}
		fedIDs = append(fedIDs, prefill...)
		prefillTotalNS.Add(int64(time.Since(prefillStart)))
	}
	if checkpointSnap == nil { checkpoint() }
 // Preserve the full prompt for long agent turns, including exact logits;
 // keep the preceding rollback checkpoint only if both fit the same cap.
 // No KV copy: snapshots hold recurrent state plus QSA prefix lengths.
 if cacheOn && checkpointSnap!=nil && speedEnvEnabled("LIGHTLLAMA_PROMPT_END_CHECKPOINT") &&
  len(step.Logits)==m.Cfg.Vocab && st.Pos==len(prompt) && nativeResources.level.Load()==0 {
  var floats int64
  for _,ss:=range st.SSM{if ss!=nil{floats+=int64(len(ss.Conv)+len(ss.Delta))}}
  if st.PLE!=nil{for _,row:=range st.PLE.History{floats+=int64(len(row))}}
  limit:=speedEnvMB("LIGHTLLAMA_PROMPT_CHECKPOINT_MB",128)
  logitsBytes:=int64(len(step.Logits))*4
  if len(prompt)>=256 && len(checkpointIDs)<len(prompt) && st.Pos<=promptCacheMaxTokens() &&
   floats*8+logitsBytes<=limit {
   stableIDs,stableSnap=checkpointIDs,checkpointSnap
   checkpointIDs=append([]int(nil),prompt...)
   checkpointSnap=m.snapshotState(st,nil)
  }
  if len(checkpointIDs)==len(prompt) && floats*4+logitsBytes<=limit {
   if stableSnap!=nil&&floats*8+logitsBytes>limit {stableIDs,stableSnap=nil,nil}
   checkpointStep=qwen4Step{Logits:append([]float32(nil),step.Logits...),Early:step.Early}
  }
 }
 // Keep at most one rolling exact decode snapshot, without copying
 // KV rows. Charge the real retained capacities to the same budget.
 // Never displace the prompt/template checkpoints to make room.
 checkpointDecode:=func(){
  if nativeResources.level.Load()!=0{decodeIDs,decodeSnap=nil,nil;return}
  if !cacheOn || !speedEnvEnabled("LIGHTLLAMA_PROMPT_DECODE_CHECKPOINT") || !speedEnvEnabled("LIGHTLLAMA_PROMPT_CHECKPOINT") ||
   checkpointSnap==nil || st.Pos!=len(fedIDs) || st.Pos>promptCacheMaxTokens(){return}
  interval:=max(8,min(512,int(gpuEnvInt64("LIGHTLLAMA_PROMPT_DECODE_CHECKPOINT_TOKENS",64))))
  last:=len(prompt);if len(decodeIDs)>last{last=len(decodeIDs)}
  if st.Pos-last<interval{return}
  limit:=speedEnvMB("LIGHTLLAMA_PROMPT_CHECKPOINT_MB",128)
  fixed:=snapshotRetainedBytes(checkpointSnap)+snapshotRetainedBytes(stableSnap)+int64(cap(checkpointStep.Logits))*4
  // Existing rolling snapshot can be overwritten; its shape is fixed
  // by this model. Account for allocation slack conservatively.
  estimate:=snapshotRetainedBytes(checkpointSnap)
  if limit<=0 || fixed+estimate>limit{return}
  candidate:=m.snapshotState(st,decodeSnap)
  if fixed+snapshotRetainedBytes(candidate)>limit{decodeIDs,decodeSnap=nil,nil;return}
  decodeSnap=candidate;decodeIDs=append(decodeIDs[:0],fedIDs...)
 }
	specMode := speculativeMode()
 // The cost-controlled greedy verifier is safe to try on a native GPU.
 // Explicit off remains off; CPU runs train but do not speculate by default.
 if strings.TrimSpace(os.Getenv("LIGHTLLAMA_SPECULATIVE"))=="" {
  if d:=activeGPUDispatcher.Load();d!=nil&&d.moeSupported(){specMode="auto"}
 }
	stochastic:=cfg.sanitized().Temperature>0
 specOn := specMode != "" && (!stochastic || speedEnvEnabled("LIGHTLLAMA_SPEC_SAMPLED"))
	var specCost,consensusCost,successorCost,learnedCost,cheapCost,contextCost speculativeCostPolicy
 if specMode=="auto" {
  m.specTuneMu.Lock();specCost,consensusCost,successorCost,learnedCost,cheapCost,contextCost=m.specTune,m.specConsensusTune,m.specSuccessorTune,m.specLearnedTune,m.specCheapTune,m.specContextTune;m.specTuneMu.Unlock()
  defer func(){m.specTuneMu.Lock();m.specTune,m.specConsensusTune,m.specSuccessorTune,m.specLearnedTune,m.specCheapTune,m.specContextTune=specCost,consensusCost,successorCost,learnedCost,cheapCost,contextCost;m.specTuneMu.Unlock()}()
 }
	earlyExit:=qwen4EarlyExit(m.Cfg.Layers)
 earlyLearnOn:=earlyExit>0&&(!stochastic||speedEnvEnabled("LIGHTLLAMA_SPEC_SAMPLED_LEARNING"))
 earlyOn:=specOn&&earlyLearnOn&&!stochastic&&earlySplitEnabled()
 cheapOn:=specMode=="auto"&&specOn&&earlyLearnOn&&speedEnvEnabled("LIGHTLLAMA_SPEC_EARLY_CHEAP")
 if earlyLearnOn{defer m.earlyLearner.flushStore()}
 var earlyCost speculativeCostPolicy
 if earlyOn{
  m.earlySpecTuneMu.Lock();earlyCost=m.earlySpecTune;m.earlySpecTuneMu.Unlock()
  defer func(){m.earlySpecTuneMu.Lock();m.earlySpecTune=earlyCost;m.earlySpecTuneMu.Unlock()}()
 }
 draftLimit:=4
	var snap *qwen4StateSnapshot
 var journalReuse *qwen4SpecJournal
	generated := []int{}
 // A verifier can draw a real target token then reject the proposed
 // continuation. Replay that target draw after rollback (including
 // the no-journal case) rather than advancing the RNG a second time.
 var pendingSamples []int
 normalCalibration:=0
 lastNormalAt:=0
 learnDraft:=specMode=="auto" && specOn && speedEnvEnabled("LIGHTLLAMA_SPEC_LEARNED")
 if learnDraft{defer m.specLearned.flushStore()}
 contextOn:=learnDraft&&speedEnvEnabled("LIGHTLLAMA_SPEC_CONTEXT")
 if contextOn{defer m.specContext.flush();if contextCost.limit==0{contextCost.limit=4}}
 emit :=  func(next int) error {
  if contextOn{m.specContext.observe(generated,next)}
  if learnDraft && len(generated)>=2 {m.specLearned.observe(generated[len(generated)-2],generated[len(generated)-1],next)}
		generated = append(generated, next)
		history = append(history, next)
		if onToken != nil {
			return onToken(next)
		}
		return nil
	}
	for len(generated) < maxNew {
		replaying:=len(pendingSamples)>0
  var next int
  if replaying{next=pendingSamples[0];pendingSamples=pendingSamples[1:]}else{next=sampleLogits(step.Logits,cfg,history,rng)}
  if next < 0 {
			saveCache()
			return generated, stats, hitEOS, fmt.Errorf("architecture qwen4exp: sampler returned %d", next)
		}
		if earlyLearnOn && len(generated)>0 {m.earlyLearner.observe(step.Early,next)}
		if isEOS[next] {
			hitEOS = true
			break
		}
		triedNgram:=false
		// Exact speculative round: draft must start with the token
		// target sampling already chose, then every following draft
		// token must equal the actual target draw at its verified position.
		if nativeResources.level.Load()!=0 {journalReuse=nil}
  // Auto mode never delays delivery of the first token for a draft.
  calibrate:=specMode=="auto"&&speedEnvEnabled("LIGHTLLAMA_SPEC_CALIBRATE")&&(normalCalibration<2||len(generated)-lastNormalAt>=24)
  if calibrate&&specOn&&len(generated)>0 {specCalibrationSkips.Add(1)}
  if specOn && !calibrate && !replaying && (specMode!="auto" || len(generated)>0) && nativeResources.level.Load()==0 && len(generated)+1 < maxNew {
            // A costly weak proposal must not suppress a profitable exact
            // context match. Tick cooldowns per generated step, then use
            // the cost and length policy belonging to the actual draft.
            cost:=&specCost
            sourceLearning:=speedEnvEnabled("LIGHTLLAMA_SPEC_SOURCE_LEARNING")
            if specMode=="auto"{
             draftLimit=specCost.draftLimit()
             if sourceLearning{draftLimit=max(draftLimit,consensusCost.draftLimit(),learnedCost.draftLimit())}
            }
            draft,source:=adaptiveNgramDraftSource(history,min(draftLimit,maxNew-len(generated)),next,specMode=="auto")
            if contextOn&&contextCost.cooldown==0{
             if proposal:=m.specContext.draft(generated,next,min(contextCost.draftLimit(),maxNew-len(generated),max(2,min(4,int(gpuEnvInt64("LIGHTLLAMA_SPEC_CONTEXT_MAX",4))))));len(proposal)>len(draft){draft,source=proposal,5}
            }
            if learnDraft && len(draft)<2 && learnedCost.cooldown==0 {
             draft=m.specLearned.draft(history,next,min(learnedCost.draftLimit(),maxNew-len(generated)));if len(draft)>=2{source=3}
            }
            if cheapOn&&len(draft)<2&&cheapCost.cooldown==0{
             draft=m.earlyLearner.cheapDraft(next,min(cheapCost.draftLimit(),maxNew-len(generated)));if len(draft)>=2{source=4}
            }
            if source==5{cost=&contextCost}else if source==4{cost=&cheapCost}else if source==3{cost=&learnedCost}else if sourceLearning{if source==1{cost=&consensusCost}else if source==2{cost=&successorCost}}
            allowed:=true
            if specMode=="auto"{
             for _,p:=range []*speculativeCostPolicy{&specCost,&consensusCost,&successorCost,&learnedCost,&cheapCost,&contextCost}{
              if p==cost && len(draft)>=2{allowed=p.allow()}else if p.cooldown>0{p.cooldown--;specCooldownSkips.Add(1)}
             }
             if len(draft)>cost.draftLimit(){draft=draft[:cost.draftLimit()]}
            }
            if len(draft)>=2 && allowed {
				// Truncate at an EOS draft token: generation would
				// stop there, never emit or feed it.
				for i, d := range draft {
					if i > 0 && isEOS[d] {
						draft = draft[:i]
						break
					}
				}
				if len(draft) >= 2 {
					triedNgram=true
					trialStart:=time.Now()
                    qwenSpecTimedTrials.Add(1)
					snap = m.snapshotState(st, snap)
					var journal *qwen4SpecJournal
					if speedEnvEnabled("LIGHTLLAMA_SPEC_PARTIAL") {
						journal=newQwen4SpecJournal(st,snap,len(draft),speedEnvMB("LIGHTLLAMA_SPEC_CHECKPOINT_MB",64),journalReuse)
      journalReuse=journal
					}
					verifyStart:=time.Now()
                    qwenSpecPrepNS.Add(int64(verifyStart.Sub(trialStart)))
                    vStep, collected, vErr := m.prefillBatchJournal(draft, st, false, genStart, true,journal)
                    qwenSpecForwardNS.Add(int64(time.Since(verifyStart)))
                    sampleStart:=time.Now()
					stats.add(vStep.Stats)
					verified:=0
     var sampled []int
					if vErr==nil && len(collected)==len(draft) {
						// The first token was sampled by the full target before
						// drafting. Check every later token with its own prefix.
						verified=1
						hist:=append(append([]int(nil),history...),draft[0])
						for i:=0;i+1<len(draft);i++ {
							target:=sampleLogits(collected[i].Logits,cfg,hist,rng)
       if stochastic{sampled=append(sampled,target)}
							// The prefix up to i is exact, even if its proposed successor is wrong.
							if earlyLearnOn&&target>=0&&target==draft[i+1]{m.earlyLearner.observe(collected[i].Early,target)}
							if target!=draft[i+1]{break}
							verified++
							hist=append(hist,draft[i+1])
						}
					}
					qwenSpecSampleNS.Add(int64(time.Since(sampleStart)))
                    accepted:=verified
                    rollbackStart:=time.Now()
					if accepted!=len(draft){
						var partial *qwen4StateSnapshot
						accepted,partial=journal.checkpoint(verified)
						if partial!=nil{m.restoreState(st,partial)}else{m.restoreState(st,snap)}
					}
					qwenSpecRollbackNS.Add(int64(time.Since(rollbackStart)))
                    postStart:=time.Now()
                    qwenSpecCommitted.Add(int64(accepted))
                    if stochastic && len(sampled)>0{
      // accepted includes the first (previously sampled) token.
      // All subsequent draws, including the first mismatch or EOS,
      // are genuine target draws for precisely this causal prefix.
      pendingSamples=append(pendingSamples[:0],sampled[min(len(sampled),max(0,accepted-1)):]...)
      sampledSpecTrials.Add(1)
      sampledSpecReplays.Add(int64(len(pendingSamples)))
     }
     if specMode=="auto"&&accepted==0{cost.observeVerified(len(draft),accepted,time.Since(trialStart))}
					if source==5{contextSpecTrials.Add(1);contextSpecAccepted.Add(int64(max(0,accepted-1)))}
     if source==4{cheapSpecTrials.Add(1);cheapSpecAccepted.Add(int64(max(0,accepted-1)))}
     if source==3{learnedSpecTrials.Add(1);learnedSpecAccepted.Add(int64(max(0,accepted-1)))}
     recordSpeculative(len(draft),accepted)
					if accepted>0{
						step=collected[accepted-1]
						// Train only from the last actually accepted route, as
						// ordinary batched prefill does. Rejected guesses never
						// enter the persistent predictor's transition counts.
						for layer,choices:=range step.Choices {m.afterMoEForecast(layer,choices,true,false)}
						if m.expCache!=nil && prefetchEnabled(){m.stageEarlyRoutes(step.Choices)}
      if tokenRouteHintEnabled() {m.learnAcceptedTokenRoutes(fedIDs,draft[:accepted],collected[:accepted])}
						fedIDs=append(fedIDs,draft[:accepted]...)
      checkpointDecode()
      if specMode=="auto"{cost.observeVerified(len(draft),accepted,time.Since(trialStart))}
                        qwenSpecPostNS.Add(int64(time.Since(postStart)))
						for _,d:=range draft[:accepted]{
							if err:=emit(d);err!=nil{saveCache();return generated,stats,hitEOS,err}
						}
						continue
					}
					qwenSpecPostNS.Add(int64(time.Since(postStart)))
                    // No exact prefix checkpoint: normal single-token fallback.
				}
			}
		}
		// If there is no useful history draft, try a two-token
		// intermediate proposal without recomputing its early layers.
		if earlyOn&&!calibrate&&!replaying&&!triedNgram&&nativeResources.level.Load()==0&&len(generated)+1<maxNew&&earlyCost.samples>=2&&len(generated)%16>=2&&(m.earlyLearner.mayPredict(next)||os.Getenv("LIGHTLLAMA_SPEC_EARLY_HEAD")=="1")&&earlyCost.allow(){
			started:=time.Now()
			snap=m.snapshotState(st,snap)
			ids,verified,fs,drafted:=m.tryEarlySpec(st,snap,next,history,cfg,isEOS,rng,earlyExit)
			stats.add(fs)
			if len(ids)==0{earlyCost.observeVerified(2,0,time.Since(started))}
			if drafted==2{recordSpeculative(2,len(ids))}
			if len(ids)>0{
				step=verified
				for layer,choices:=range step.Choices{m.afterMoEForecast(layer,choices,true,false)}
				if m.expCache!=nil&&prefetchEnabled(){m.stageEarlyRoutes(step.Choices)}
    if tokenRouteHintEnabled() && len(ids)>0 {
     prefix:=fedIDs
     if len(ids)>1 {prefix=ids[:len(ids)-1]}
     m.tokenRoutes.observe(makeTokenRouteKey(ids[len(ids)-1],prefix),step.Choices)
     tokenRouteLearned.Add(1)
    }
				fedIDs=append(fedIDs,ids...)
    checkpointDecode()
    earlyCost.observeVerified(2,len(ids),time.Since(started))
				for _,id:=range ids{if err:=emit(id);err!=nil{saveCache();return generated,stats,hitEOS,err}}
				continue
			}
		}
		if err := emit(next); err != nil {
			saveCache()
			return generated, stats, hitEOS, err
		}
		if len(generated) >= maxNew {
			break
		}
		normalStart:=time.Now()
		step, err = m.Forward(next, st)

		stats.add(step.Stats)
		if err != nil {
			stateOK = false
			saveCache()
			return generated, stats, hitEOS, fmt.Errorf("decode pos %d: %w", st.Pos, err)
		}
		fedIDs = append(fedIDs, next)
  checkpointDecode()
  elapsed:=time.Since(normalStart)
  qwenNormalNS.Add(int64(elapsed));qwenNormalCount.Add(1)
  normalCalibration++;lastNormalAt=len(generated)
  if specMode=="auto"{specCost.observeNormal(elapsed);consensusCost.observeNormal(elapsed);successorCost.observeNormal(elapsed);learnedCost.observeNormal(elapsed);cheapCost.observeNormal(elapsed);contextCost.observeNormal(elapsed)}
  if earlyOn{earlyCost.observeNormal(elapsed)}
	}
	saveCache()
	return generated, stats, hitEOS, nil
}

// Generate is GenerateStream without streaming (CLI/tests).
func (m *qwen4Model) Generate(prompt []int, maxNew int, cfg SamplerConfig, eos []int, rng *rand.Rand) ([]int, fetchStats, error) {
	out, stats, _, err := m.GenerateStream(prompt, maxNew, cfg, eos, rng, nil)
	return out, stats, err
}

// --- assembly ---------------------------------------------------------------

func assembleQwen4(info *GGUFInfo, src qwen4Sources) (*qwen4Model, error) {
	cfg, err := parseQwen4Config(info)
	if err != nil {
		return nil, err
	}
	if src.get == nil || src.experts == nil || src.embedRow == nil || src.lmHead == nil {
		return nil, fmt.Errorf("architecture qwen4exp: nil weight source")
	}
	if cfg.PLE != nil && src.pleRow == nil {
		return nil, fmt.Errorf("architecture qwen4exp: PLE layer %d but no per-layer table row source", cfg.PLE.Layer)
	}
	m := &qwen4Model{Cfg: cfg, src: src}
	if src.prefetchFar!=nil && speedEnvEnabled("LIGHTLLAMA_ML_LOOKAHEAD") {m.lookahead=newExpertLookahead(cfg.Layers,cfg.ExpertCount,int(gpuEnvInt64("LIGHTLLAMA_LOOKAHEAD_LAYERS",4)))}
	if src.getRaw != nil {
		if budget := speedEnvMB("LIGHTLLAMA_QWEN4_CACHE_MB", defaultRAMCaches().TrunkMB); budget > 0 {
			m.rawCache = newQwen4RawCache(src.getRaw, budget)
			m.rawCache.adaptive = automaticResourceBudget("LIGHTLLAMA_QWEN4_CACHE_MB")
			startResourceCoordinator()
			m.src.getRaw = m.rawCache.get
		}
	}
	return m, nil
}

// loadQwen4ModelShards maps a split qwen4exp GGUF into a trunk model:
// config/tokenizer from the merged view, every weight from its owning
// shard (the PLE table lives alone in shard 2 of the real model).
// Assembly performs no weight I/O beyond dequantizability checks.
func loadQwen4ModelShards(set *shardSet) (*qwen4Model, error) {
	if limit := applyMemoryLimitDefaults(); limit > 0 {
		techLogf("qwen4exp: resident RAM caches (trunk=%dMiB expert=%dMiB fetch=%dMiB defaults) + Go soft memory limit %d MiB\n",
			defaultRAMCaches().TrunkMB, defaultRAMCaches().ExpertMB, defaultRAMCaches().FetchMB, limit>>20)
	}
	if set == nil || set.Merged == nil {
		return nil, fmt.Errorf("architecture qwen4exp: nil shard set")
	}
	info := set.Merged
	cfg, err := parseQwen4Config(info)
	if err != nil {
		return nil, err
	}
	for _, name := range []string{"token_embd.weight", "output.weight", "per_layer_token_embd.weight"} {
		if name == "per_layer_token_embd.weight" && cfg.PLE == nil {
			continue
		}
		st, ok := set.tensor(name)
		if !ok {
			return nil, fmt.Errorf("architecture qwen4exp: %s not in any of %d shard(s) of %s", name, len(set.Files), set.Model.File)
		}
		if err := validateDequant(st.Tensor); err != nil {
			return nil, fmt.Errorf("architecture qwen4exp: %s (shard %d/%d %s): %w", name, st.Shard+1, len(set.Files), st.File, err)
		}
	}
	get := func(name string) ([]float32, error) {
		vals, _, err := set.loadTensor(name)
		return vals, err
	}
	getRaw := func(name string) (TensorInfo, []byte, error) {
		st, ok := set.tensor(name)
		if !ok {
			return TensorInfo{}, nil, fmt.Errorf("tensor %s not in any of %d shard(s) of %s", name, len(set.Files), set.Model.File)
		}
		data, _, err := set.fetchTensorRaw(name)
		return st.Tensor, data, err
	}
	embedRows, err := set.tensorRowFetcher("token_embd.weight", cfg.Hidden)
	if err != nil {
		return nil, err
	}
	// Routed experts get the same bounded RAM cache + next-layer
	// prediction as deepseek41 (LIGHTLLAMA_QWEN4_EXPERT_CACHE_MB,
	// RAM-adaptive default, 0 = off): repeat picks across tokens stop
	// re-reading SSD, and predicted experts stream in under the
	// previous layer. With the cache off, afterMoE falls back to
	// shard-aware SSD prefetch of the predicted slices.
	experts := set.expertSource()
	var expCache *ds41ExpertCache
	if budget := speedEnvMB("LIGHTLLAMA_QWEN4_EXPERT_CACHE_MB", defaultRAMCaches().ExpertMB); budget > 0 {
		expCache = newDS41ExpertCache(experts, budget)
		expCache.residentLoader = set.residentExpertSource()
		expCache.adaptive = automaticResourceBudget("LIGHTLLAMA_QWEN4_EXPERT_CACHE_MB")
		startResourceCoordinator()
		experts = expCache.source()
	}
	src := qwen4Sources{
		get:      get,
		getRaw:   getRaw,
		experts:  experts,
		embedRow: func(token int) ([]float32, error) { return embedRows(token, 1) },
		prefetchExperts: func(layer int, choices []ExpertChoice) {
			if expCache != nil { set.prefetchNextLayerPlan(layer, choices, expCache.stagePredicted) } else { set.prefetchNextLayer(layer, choices) }
		},
		prefetchExpertsMode:func(layer int,choices []ExpertChoice,decode bool){
			if expCache!=nil {set.prefetchNextLayerPlan(layer,choices,expCache.stagePredicted,decode)} else {set.prefetchNextLayerPlan(layer,choices,nil,decode)}
		},
		skipFarScore:func(layer int)bool{
   return speedEnvEnabled("LIGHTLLAMA_METAL_FAR_SCORE_SKIP")&&speedEnvEnabled("LIGHTLLAMA_METAL_WARM_PLAN")&&set.index!=nil&&set.index.skipWarmFarPlan(layer)
  },
  prefetchTokenRoutes: set.prefetchTokenRouteHints,
  prefetchFar: func(plans []lookaheadForecast,remaining int64,decode bool) int64 {
			if expCache!=nil {return set.prefetchLookahead(plans,expCache.stagePredicted,remaining,decode)};return set.prefetchLookahead(plans,nil,remaining,decode)
		},
		recordExperts: func(layer int, choices []ExpertChoice) {
			set.recordChoices(layer, choices)
		},
	}
	if headRaw, headType, aligned := set.tensorRawRowFetcher("output.weight", cfg.Hidden); aligned {
		headNamespace:=nextGPUWeightNamespace.Add(1)
		var headOnce sync.Once
		// Warm the SSD cache for all head chunks concurrently, in the
		// background from the first forward: sequential chunk fetches
		// dominated first-token latency, and waiting for the warm to
		// finish before dotting serialised fetch after trunk compute.
		// Demand chunk reads join in-flight warm fetches through the
		// chunk-cache singleflight, so nothing is pulled twice.
		src.warmHead = func() {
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
		src.lmHead = func(h []float32) ([]float32, error) {
			return chunkedLMHeadQuantized(h, cfg.Vocab, cfg.Hidden, lmHeadChunkRows, headType, headRaw,headNamespace)
		}
  src.lmHeadMulti=func(xs [][]float32)([][]float32,bool){
   if !speedEnvEnabled("LIGHTLLAMA_METAL_SPEC_HEAD_MULTI") || !speedEnvEnabled("LIGHTLLAMA_METAL_HEAD_MERGE") || !speedEnvEnabled("LIGHTLLAMA_METAL_STABLE_WEIGHTS") || !speedEnvEnabled("LIGHTLLAMA_METAL_HEAD_BATCH"){return nil,false}
   d:=activeGPUDispatcher.Load();if d==nil{return nil,false}
   ranges,ok:=mergedHeadRanges(cfg.Vocab,cfg.Hidden,headType)
   if !ok{return nil,false}
   return d.tryResidentHeadMulti(headNamespace,headType,cfg.Hidden,cfg.Vocab,ranges,xs)
  }
	} else {
		headRows, err := set.tensorRowFetcher("output.weight", cfg.Hidden)
		if err != nil {
			return nil, err
		}
		src.lmHead = func(h []float32) ([]float32, error) {
			return chunkedLMHead(h, cfg.Vocab, cfg.Hidden, lmHeadChunkRows, headRows)
		}
	}
	if cfg.PLE != nil {
		pleRows, err := set.tensorRowFetcher("per_layer_token_embd.weight", cfg.PLE.HeadDim)
		if err != nil {
			return nil, err
		}
		src.pleRow = func(row uint64) ([]float32, error) {
			if row >= cfg.PLE.TableRows {
				return nil, fmt.Errorf("ple row %d outside table rows=%d", row, cfg.PLE.TableRows)
			}
			return pleRows(int(row), 1)
		}
	}
	m, err := assembleQwen4(info, src)
	if err != nil {
		return nil, err
	}
	m.expCache = expCache
 // Dequantized embedding/PLE rows are immutable for this model. Reuse
 // actual token/row IDs across decode positions and chat turns; never
 // cache a contextual hidden state under a token-only key.
 if speedEnvEnabled("LIGHTLLAMA_MODEL_EXACT_ROWS") {
  emb:=newModelExactRows[int](4<<20,cfg.Hidden)
  embed:=m.src.embedRow
  m.src.embedRow=func(token int)([]float32,error){return emb.get(token,embed,&modelEmbeddingHits)}
  if cfg.PLE!=nil {
   ple:=newModelExactRows[uint64](4<<20,cfg.PLE.HeadDim)
   row:=m.src.pleRow
   m.src.pleRow=func(id uint64)([]float32,error){return ple.get(id,row,&modelPLEHits)}
  }
 }
 if m.lookahead!=nil {m.lookahead.attachStore(lookaheadStorePath(set.Model))}
 m.tokenRoutes.attachStore(tokenRouteStorePath(set,cfg),cfg.Vocab,cfg.ExpertCount,cfg.Layers,cfg.ExpertTopK)
 if exit:=qwen4EarlyExit(cfg.Layers);exit>0&&speedEnvEnabled("LIGHTLLAMA_SPEC_LEARN_PERSIST"){
  m.earlyLearner.attachStore(earlyDraftStorePath(set.Model,exit,cfg.Vocab,cfg.Hidden,cfg.Layers),cfg.Vocab)
 }
	if speedEnvEnabled("LIGHTLLAMA_SPEC_LEARN_PERSIST")&&speedEnvEnabled("LIGHTLLAMA_SPEC_LEARNED_PERSIST")&&speedEnvEnabled("LIGHTLLAMA_SPEC_LEARNED"){m.specLearned.attachStore(specTransitionStorePath(set.Model,cfg.Vocab,cfg.Hidden,cfg.Layers),cfg.Vocab);if speedEnvEnabled("LIGHTLLAMA_SPEC_CONTEXT"){m.specContext.attach(specContextPath(set.Model,cfg.Vocab,cfg.Hidden,cfg.Layers),cfg.Vocab)}}
 m.gpuExpertNamespace=set.gpuNamespace.Load()
 if expCache!=nil&&gpuResidencyEnabled(){
  expCache.gpuDeadline=func(layer int)time.Time{return m.residencyClock.deadline(layer,cfg.Layers)}
  expCache.gpuStage=func(w expertFFNWeights,deadline time.Time){if d:=activeGPUDispatcher.Load();d!=nil{d.queueResidency(w,deadline)}}
 }
	m.gpuTrunkNamespace=nextGPUWeightNamespace.Add(1)
	return m, nil
}

// isQwen4Exp reports whether the merged header is a qwen4exp model, for
// decode wiring. The trunk assembly above replaces parseArchConfig,
// which refuses this architecture by design.
func isQwen4Exp(info *GGUFInfo) bool {
	return info != nil && strings.EqualFold(info.Metadata["general.architecture"], "qwen4exp")
}
