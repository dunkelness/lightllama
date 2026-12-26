package main

// Encoder (bert / nomic-bert) embedding models: the real bidirectional
// forward, not a causal pass and not feature hashing.
//
// Layouts executed exactly as llama.cpp's bert graph (src/models/bert.cpp)
// and the HF reference define them:
//
//   bert (bge-*, MiniLM, e5-style GGUFs):
//     token_embd + token_types row 0 + position_embd[pos]
//     -> LayerNorm(token_embd_norm)
//     per layer (post-norm): bidirectional MHA (attn_q/k/v or fused
//     attn_qkv, biases when present) -> +residual
//     -> LayerNorm(attn_output_norm)
//     -> GELU-erf FFN (ffn_up -> ffn_down, biases when present)
//     -> +residual -> LayerNorm(layer_output_norm)
//
//   nomic-bert (nomic-embed-text v1/v1.5):
//     token_embd + token_types row 0 (no position table)
//     -> LayerNorm(token_embd_norm)
//     per layer (post-norm): bidirectional MHA with NeoX half-split RoPE
//     on Q/K (rope.freq_base, 1000 in the published GGUFs), no biases in
//     the published files (presence-driven either way)
//     -> +residual -> LayerNorm(attn_output_norm)
//     -> SwiGLU FFN silu(ffn_gate) * ffn_up -> ffn_down
//     -> +residual -> LayerNorm(layer_output_norm)
//
// Pooling (mean/cls/last) is the caller's, from <arch>.pooling_type,
// applied to these final states and L2-normalised (embeddings.go).
// Mean pooling includes the [CLS]/[SEP] positions, matching
// SentenceTransformers with an all-ones attention mask.
//
// Honesty boundaries, all named errors rather than approximations:
//   - only bert and nomic-bert assemble here. jina-bert-v2/v3,
//     modern-bert, neo-bert, eurobert, nomic-bert-moe etc. have
//     different graphs (ALiBi, MoE FFN, extra norms) and are refused
//     by name until their forward exists.
//   - the tensor inventory is closed: any tensor outside the layout
//     above fails assembly naming it, because silently ignoring a
//     weight changes the vector. The one exception is a pooling/
//     classification head (cls.*, dense_2/dense_3): assembly succeeds
//     so the session exists, but embedding reports it unavailable
//     (embedBlocker) instead of pooling past a head it did not run.
//   - pooling_type none/rank likewise assembles and is refused at
//     embed time as errEmbedUnavailable, not faked as mean.
//   - token type ids are always 0 (single sequence, "Sentence A"),
//     exactly as llama.cpp hardcodes them; there is no pair input in
//     the embedding APIs to carry a second segment.

import (
	"context"
	"fmt"
	"math"
	"strings"
	"sync"
)

// isEncoderArch reports whether general.architecture is an encoder
// embedding architecture this file executes.
func isEncoderArch(info *GGUFInfo) bool {
	if info == nil {
		return false
	}
	switch strings.ToLower(info.Metadata["general.architecture"]) {
	case "bert", "nomic-bert":
		return true
	}
	return false
}

type encoderConfig struct {
	Arch    string
	Hidden  int
	Layers  int
	Vocab   int
	NHead   int
	NKVHead int
	HeadDim int
	Inter   int
	Context int // declared context_length; 0 = undeclared
	PosRows int // bert position_embd rows; 0 for nomic-bert
	Eps     float32

	Rope     bool    // nomic-bert: RoPE on Q/K instead of a position table
	RopeBase float64 // rope.freq_base (nomic default 1000)
	SwiGLU   bool    // nomic-bert: silu(gate)*up; bert: GELU(up)

	Pooling     string // mean|cls|last (undeclared defaults to mean)
	PoolingErr  string // pooling_type none/rank/unknown: embed-time refusal
	HeadBlocker string // cls/dense head present: embed-time refusal
}

func (c encoderConfig) String() string {
	return fmt.Sprintf("arch=%s encoder hidden=%d layers=%d vocab=%d heads=%d/%d head_dim=%d inter=%d context=%d eps=%g rope=%v rope_base=%g swiglu=%v pooling=%s",
		c.Arch, c.Hidden, c.Layers, c.Vocab, c.NHead, c.NKVHead, c.HeadDim, c.Inter, c.Context, c.Eps, c.Rope, c.RopeBase, c.SwiGLU, c.Pooling)
}

// parseEncoderConfig derives the config from metadata + tensor shapes
// and validates the closed tensor inventory. It performs no I/O.
func parseEncoderConfig(info *GGUFInfo) (encoderConfig, error) {
	if info == nil {
		return encoderConfig{}, fmt.Errorf("encoder: nil GGUF info")
	}
	arch := strings.ToLower(info.Metadata["general.architecture"])
	cfg := encoderConfig{Arch: arch}
	switch arch {
	case "bert":
	case "nomic-bert":
		cfg.Rope, cfg.SwiGLU = true, true
		cfg.RopeBase = archMetaFloat(info, arch, ".rope.freq_base", 1000)
		if cfg.RopeBase <= 0 {
			return cfg, fmt.Errorf("architecture %s: rope freq_base=%g", arch, cfg.RopeBase)
		}
	default:
		return cfg, fmt.Errorf("architecture %s: not an encoder architecture with a native forward (bert, nomic-bert)", arch)
	}
	idx := tensorIndex(info)
	embd, ok := idx["token_embd.weight"]
	embd.Dims = matrixDims(embd.Dims)
	if !ok || len(embd.Dims) != 2 {
		return cfg, fmt.Errorf("architecture %s: token_embd.weight missing or dims %v, want [hidden vocab]", arch, embd.Dims)
	}
	cfg.Hidden, cfg.Vocab = int(embd.Dims[0]), int(embd.Dims[1])
	if cfg.Hidden <= 0 || cfg.Vocab <= 0 {
		return cfg, fmt.Errorf("architecture %s: token_embd dims %v", arch, embd.Dims)
	}
	if n := archMetaInt(info, arch, ".embedding_length", 0); n > 0 && n != cfg.Hidden {
		return cfg, fmt.Errorf("architecture %s: embedding_length=%d but token_embd hidden=%d", arch, n, cfg.Hidden)
	}
	maxLayer := -1
	for _, t := range info.Tensors {
		var layer int
		if _, err := fmt.Sscanf(t.Name, "blk.%d.", &layer); err == nil && layer > maxLayer {
			maxLayer = layer
		}
	}
	if maxLayer < 0 {
		return cfg, fmt.Errorf("architecture %s: no blk.* tensors in mapped GGUF", arch)
	}
	cfg.Layers = maxLayer + 1
	if bc := archMetaInt(info, arch, ".block_count", 0); bc > 0 && bc != cfg.Layers {
		return cfg, fmt.Errorf("architecture %s: block_count=%d but %d layers in tensor table (split GGUF shard not mapped?)", arch, bc, cfg.Layers)
	}
	cfg.Context = archMetaInt(info, arch, ".context_length", 0)
	// Head geometry: metadata first, tensor shapes as cross-check.
	qRows, kvRows := cfg.Hidden, cfg.Hidden
	if q, ok := idx["blk.0.attn_q.weight"]; ok && len(q.Dims) == 2 {
		qRows = int(q.Dims[1])
		if int(q.Dims[0]) != cfg.Hidden {
			return cfg, fmt.Errorf("architecture %s: blk.0.attn_q.weight dims %v, want [%d rows]", arch, q.Dims, cfg.Hidden)
		}
	}
	if k, ok := idx["blk.0.attn_k.weight"]; ok && len(k.Dims) == 2 {
		kvRows = int(k.Dims[1])
	}
	cfg.NHead = archMetaInt(info, arch, ".attention.head_count", 0)
	cfg.NKVHead = archMetaInt(info, arch, ".attention.head_count_kv", 0)
	cfg.HeadDim = archMetaInt(info, arch, ".attention.key_length", 0)
	if cfg.HeadDim == 0 && cfg.NHead > 0 && qRows%cfg.NHead == 0 {
		cfg.HeadDim = qRows / cfg.NHead
	}
	if cfg.NHead == 0 && cfg.HeadDim > 0 && qRows%cfg.HeadDim == 0 {
		cfg.NHead = qRows / cfg.HeadDim
	}
	if cfg.NHead <= 0 || cfg.HeadDim <= 0 || cfg.NHead*cfg.HeadDim != qRows {
		return cfg, fmt.Errorf("architecture %s: cannot derive head geometry (q rows=%d head_count=%d key_length=%d); refusing to guess", arch, qRows, cfg.NHead, cfg.HeadDim)
	}
	if cfg.NKVHead == 0 {
		if kvRows%cfg.HeadDim != 0 {
			return cfg, fmt.Errorf("architecture %s: attn_k rows=%d not a multiple of head_dim=%d", arch, kvRows, cfg.HeadDim)
		}
		cfg.NKVHead = kvRows / cfg.HeadDim
	}
	if cfg.NKVHead <= 0 || cfg.NKVHead*cfg.HeadDim != kvRows || cfg.NHead%cfg.NKVHead != 0 {
		return cfg, fmt.Errorf("architecture %s: heads %d/%d x head_dim %d inconsistent with q/k rows %d/%d", arch, cfg.NHead, cfg.NKVHead, cfg.HeadDim, qRows, kvRows)
	}
	if cfg.Rope && cfg.HeadDim%2 != 0 {
		return cfg, fmt.Errorf("architecture %s: head_dim=%d odd, RoPE needs even", arch, cfg.HeadDim)
	}
	up, ok := idx["blk.0.ffn_up.weight"]
	if !ok || len(up.Dims) != 2 || int(up.Dims[0]) != cfg.Hidden {
		return cfg, fmt.Errorf("architecture %s: blk.0.ffn_up.weight missing or dims %v, want [%d inter]", arch, up.Dims, cfg.Hidden)
	}
	cfg.Inter = int(up.Dims[1])
	if n := archMetaInt(info, arch, ".feed_forward_length", 0); n > 0 && n != cfg.Inter {
		return cfg, fmt.Errorf("architecture %s: feed_forward_length=%d but ffn_up inter=%d", arch, n, cfg.Inter)
	}
	// LayerNorm epsilon: metadata, else the HF config defaults
	// (bert 1e-12, nomic-bert 1e-5). A declared non-positive value is
	// an error, never silently replaced.
	epsDefault := 1e-12
	if arch == "nomic-bert" {
		epsDefault = 1e-5
	}
	eps := archMetaFloat(info, arch, ".attention.layer_norm_epsilon", 0)
	if eps == 0 {
		eps = archMetaFloat(info, arch, ".attention.layer_norm_eps", 0)
	}
	if eps == 0 {
		eps = epsDefault
	}
	if eps < 0 {
		return cfg, fmt.Errorf("architecture %s: layer_norm_epsilon=%g", arch, eps)
	}
	cfg.Eps = float32(eps)
	// Pooling: declared value wins; none/rank/unknown is recorded for
	// the embed-time refusal, undeclared defaults to mean.
	pooling, declared, err := ggufPooling(info)
	switch {
	case err != nil:
		cfg.PoolingErr = strings.TrimPrefix(err.Error(), errEmbedUnavailable.Error()+": ")
	case declared:
		cfg.Pooling = pooling
	default:
		cfg.Pooling = "mean"
	}
	if pos, ok := idx["position_embd.weight"]; ok {
		if arch == "nomic-bert" {
			return cfg, fmt.Errorf("architecture %s: position_embd.weight present but nomic-bert positions come from RoPE; refusing to ignore a weight", arch)
		}
		dims := matrixDims(pos.Dims)
		if len(dims) != 2 || int(dims[0]) != cfg.Hidden {
			return cfg, fmt.Errorf("architecture %s: position_embd.weight dims %v, want [%d positions]", arch, pos.Dims, cfg.Hidden)
		}
		cfg.PosRows = int(dims[1])
	} else if arch == "bert" {
		return cfg, fmt.Errorf("architecture %s: position_embd.weight missing (bert positions are learned)", arch)
	}
	if tt, ok := idx["token_types.weight"]; ok {
		dims := matrixDims(tt.Dims)
		if len(dims) != 2 || int(dims[0]) != cfg.Hidden || dims[1] == 0 {
			return cfg, fmt.Errorf("architecture %s: token_types.weight dims %v, want [%d types]", arch, tt.Dims, cfg.Hidden)
		}
	}
	// Closed tensor inventory.
	for _, t := range info.Tensors {
		if encoderTensorKnown(cfg, t.Name) {
			continue
		}
		switch t.Name {
		case "cls.weight", "cls.bias", "cls.output.weight", "cls.output.bias",
			"cls_norm.weight", "cls_norm.bias",
			"dense_2.weight", "dense_2.bias", "dense_3.weight", "dense_3.bias":
			if cfg.HeadBlocker == "" {
				cfg.HeadBlocker = fmt.Sprintf("tensor %s: pooling/classification head after the encoder trunk is not executed, so a pooled vector would not be the model's vector", t.Name)
			}
			continue
		}
		return cfg, fmt.Errorf("architecture %s: tensor %s is outside the %s encoder layout; refusing to ignore it", arch, t.Name, arch)
	}
	return cfg, nil
}

// encoderTensorKnown is the closed inventory parseEncoderConfig checks.
func encoderTensorKnown(cfg encoderConfig, name string) bool {
	switch name {
	case "token_embd.weight", "token_types.weight", "position_embd.weight",
		"token_embd_norm.weight", "token_embd_norm.bias":
		return true
	}
	var layer int
	var rest string
	if _, err := fmt.Sscanf(name, "blk.%d.%s", &layer, &rest); err != nil || layer < 0 || layer >= cfg.Layers {
		return false
	}
	switch rest {
	case "attn_q.weight", "attn_q.bias", "attn_k.weight", "attn_k.bias",
		"attn_v.weight", "attn_v.bias", "attn_qkv.weight", "attn_qkv.bias",
		"attn_q_norm.weight", "attn_q_norm.bias",
		"attn_k_norm.weight", "attn_k_norm.bias",
		"attn_output.weight", "attn_output.bias",
		"attn_output_norm.weight", "attn_output_norm.bias",
		"ffn_up.weight", "ffn_up.bias", "ffn_down.weight", "ffn_down.bias",
		"layer_output_norm.weight", "layer_output_norm.bias":
		return true
	case "ffn_gate.weight", "ffn_gate.bias":
		return cfg.SwiGLU // bert FFN is GELU(up); a gate there is another graph
	}
	return false
}

type encoderLayer struct {
	archLayer // pending/loaded machinery + Wq/Wk/Wv/Wo/Bq/Bk/Bv/Bo/QNorm/KNorm/Gate/Up/Down

	QKV  weightMatrix // fused alternative to Wq/Wk/Wv
	Bqkv []float32

	QNormB, KNormB    []float32
	AttnOutNorm       []float32
	AttnOutNormB      []float32
	UpB, GateB, DownB []float32
	LayerOutNorm      []float32
	LayerOutNormB     []float32
}

type encoderModel struct {
	Cfg    encoderConfig
	Layers []*encoderLayer

	get      tensorGetter
	getRaw   rawTensorGetter // nil = float32-only source
	embedRow func(token int) ([]float32, error)
	posRow   func(pos int) ([]float32, error) // bert only

	loadOnce   sync.Once
	loadErr    error
	embNorm    []float32
	embNormB   []float32
	typeRow    []float32 // token_types row 0; nil when the tensor is absent
	hasTypeRow bool
	// Presence recorded at assembly so ensureGlobals can tell an
	// absent optional bias from a broken load.
	hasEmbNormBias bool
}

// assembleEncoder validates every layer against the tensor table and
// wires lazy resident loads (quantized when getRaw is offered, exactly
// like the causal trunk). It performs no I/O itself.
func assembleEncoder(info *GGUFInfo, cfg encoderConfig, get tensorGetter, getRaw rawTensorGetter,
	embedRow, posRow func(int) ([]float32, error)) (*encoderModel, error) {
	if get == nil || embedRow == nil {
		return nil, fmt.Errorf("architecture %s: nil weight source", cfg.Arch)
	}
	if cfg.Arch == "bert" && posRow == nil {
		return nil, fmt.Errorf("architecture %s: nil position source", cfg.Arch)
	}
	idx := tensorIndex(info)
	m := &encoderModel{Cfg: cfg, get: get, getRaw: getRaw, embedRow: embedRow, posRow: posRow}
	_, m.hasTypeRow = idx["token_types.weight"]
	_, m.hasEmbNormBias = idx["token_embd_norm.bias"]
	H := uint64(cfg.Hidden)
	qRows := uint64(cfg.NHead * cfg.HeadDim)
	kvRows := uint64(cfg.NKVHead * cfg.HeadDim)
	inter := uint64(cfg.Inter)
	for i := 0; i < cfg.Layers; i++ {
		p := fmt.Sprintf("blk.%d.", i)
		l := &encoderLayer{}
		l.Inter = cfg.Inter
		// want/opt/wantMat/optMat mirror assembleArch's registrars,
		// against this layer's pending list.
		want := func(name string, dims []uint64, dst *[]float32) error {
			t, ok := idx[name]
			if !ok {
				return fmt.Errorf("architecture %s: required tensor %s missing", cfg.Arch, name)
			}
			if len(t.Dims) != len(dims) {
				return fmt.Errorf("architecture %s: %s dims %v, want %v", cfg.Arch, name, t.Dims, dims)
			}
			n := 1
			for j, d := range dims {
				if t.Dims[j] != d {
					return fmt.Errorf("architecture %s: %s dims %v, want %v", cfg.Arch, name, t.Dims, dims)
				}
				n *= int(d)
			}
			l.pending = append(l.pending, pendingTensor{name: name, dst: dst, want: n})
			return nil
		}
		opt := func(name string, dims []uint64, dst *[]float32) error {
			if _, ok := idx[name]; !ok {
				return nil
			}
			return want(name, dims, dst)
		}
		wantMat := func(name string, dims []uint64, dst *weightMatrix) error {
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
		steps := []func() error{
			func() error { return wantMat(p+"attn_output.weight", []uint64{qRows, H}, &l.Wo) },
			func() error { return opt(p+"attn_output.bias", []uint64{H}, &l.Bo) },
			func() error { return opt(p+"attn_q_norm.weight", []uint64{qRows}, &l.QNorm) },
			func() error { return opt(p+"attn_q_norm.bias", []uint64{qRows}, &l.QNormB) },
			func() error { return opt(p+"attn_k_norm.weight", []uint64{kvRows}, &l.KNorm) },
			func() error { return opt(p+"attn_k_norm.bias", []uint64{kvRows}, &l.KNormB) },
			func() error { return want(p+"attn_output_norm.weight", []uint64{H}, &l.AttnOutNorm) },
			func() error { return opt(p+"attn_output_norm.bias", []uint64{H}, &l.AttnOutNormB) },
			func() error { return wantMat(p+"ffn_up.weight", []uint64{H, inter}, &l.Up) },
			func() error { return opt(p+"ffn_up.bias", []uint64{inter}, &l.UpB) },
			func() error { return wantMat(p+"ffn_down.weight", []uint64{inter, H}, &l.Down) },
			func() error { return opt(p+"ffn_down.bias", []uint64{H}, &l.DownB) },
			func() error { return want(p+"layer_output_norm.weight", []uint64{H}, &l.LayerOutNorm) },
			func() error { return opt(p+"layer_output_norm.bias", []uint64{H}, &l.LayerOutNormB) },
		}
		if cfg.SwiGLU {
			steps = append(steps,
				func() error { return wantMat(p+"ffn_gate.weight", []uint64{H, inter}, &l.Gate) },
				func() error { return opt(p+"ffn_gate.bias", []uint64{inter}, &l.GateB) },
			)
		}
		_, hasQ := idx[p+"attn_q.weight"]
		_, hasQKV := idx[p+"attn_qkv.weight"]
		switch {
		case hasQ && hasQKV:
			return nil, fmt.Errorf("architecture %s: layer %d has both attn_q and fused attn_qkv", cfg.Arch, i)
		case hasQKV:
			steps = append(steps,
				func() error { return wantMat(p+"attn_qkv.weight", []uint64{H, qRows + 2*kvRows}, &l.QKV) },
				func() error { return opt(p+"attn_qkv.bias", []uint64{qRows + 2*kvRows}, &l.Bqkv) },
			)
		case hasQ:
			steps = append(steps,
				func() error { return wantMat(p+"attn_q.weight", []uint64{H, qRows}, &l.Wq) },
				func() error { return wantMat(p+"attn_k.weight", []uint64{H, kvRows}, &l.Wk) },
				func() error { return wantMat(p+"attn_v.weight", []uint64{H, kvRows}, &l.Wv) },
				func() error { return opt(p+"attn_q.bias", []uint64{qRows}, &l.Bq) },
				func() error { return opt(p+"attn_k.bias", []uint64{kvRows}, &l.Bk) },
				func() error { return opt(p+"attn_v.bias", []uint64{kvRows}, &l.Bv) },
			)
		default:
			return nil, fmt.Errorf("architecture %s: layer %d has neither attn_q/k/v nor fused attn_qkv", cfg.Arch, i)
		}
		for _, step := range steps {
			if err := step(); err != nil {
				return nil, err
			}
		}
		m.Layers = append(m.Layers, l)
	}
	if _, ok := idx["token_embd_norm.weight"]; !ok {
		return nil, fmt.Errorf("architecture %s: token_embd_norm.weight missing", cfg.Arch)
	}
	return m, nil
}

// encoderFromTensors assembles from dequantized in-memory tensors
// (tests, local files already loaded).
func encoderFromTensors(info *GGUFInfo, tensors map[string][]float32) (*encoderModel, error) {
	cfg, err := parseEncoderConfig(info)
	if err != nil {
		return nil, err
	}
	embd, ok := tensors["token_embd.weight"]
	if !ok || len(embd) != cfg.Vocab*cfg.Hidden {
		return nil, fmt.Errorf("architecture %s: token_embd.weight %d values, want %d", cfg.Arch, len(embd), cfg.Vocab*cfg.Hidden)
	}
	get := func(name string) ([]float32, error) {
		vals, ok := tensors[name]
		if !ok {
			return nil, fmt.Errorf("tensor %s not in provided weight map", name)
		}
		return vals, nil
	}
	embedRow := func(token int) ([]float32, error) {
		if token < 0 || token >= cfg.Vocab {
			return nil, fmt.Errorf("token %d out of vocab %d", token, cfg.Vocab)
		}
		return append([]float32(nil), embd[token*cfg.Hidden:(token+1)*cfg.Hidden]...), nil
	}
	var posRow func(int) ([]float32, error)
	if cfg.Arch == "bert" {
		pos, ok := tensors["position_embd.weight"]
		if !ok || len(pos) != cfg.PosRows*cfg.Hidden {
			return nil, fmt.Errorf("architecture %s: position_embd.weight %d values, want %d", cfg.Arch, len(pos), cfg.PosRows*cfg.Hidden)
		}
		posRow = func(p int) ([]float32, error) {
			if p < 0 || p >= cfg.PosRows {
				return nil, fmt.Errorf("position %d beyond position_embd rows %d", p, cfg.PosRows)
			}
			return append([]float32(nil), pos[p*cfg.Hidden:(p+1)*cfg.Hidden]...), nil
		}
	}
	return assembleEncoder(info, cfg, get, nil, embedRow, posRow)
}

// loadEncoderModelShards maps a (possibly split) model into an
// encoderModel with every weight source routed per shard, mirroring
// loadArchModelShards. Assembly performs no weight I/O beyond the
// up-front embedding/position dequantizability check.
func loadEncoderModelShards(set *shardSet) (*encoderModel, error) {
	if set == nil || set.Merged == nil {
		return nil, fmt.Errorf("encoder: nil shard set")
	}
	info := set.Merged
	cfg, err := parseEncoderConfig(info)
	if err != nil {
		return nil, err
	}
	for _, name := range []string{"token_embd.weight", "position_embd.weight"} {
		st, ok := set.tensor(name)
		if !ok {
			if name == "token_embd.weight" {
				return nil, fmt.Errorf("architecture %s: token_embd.weight not in any of %d shard(s) of %s", cfg.Arch, len(set.Files), set.Model.File)
			}
			continue
		}
		if err := validateDequant(st.Tensor); err != nil {
			return nil, fmt.Errorf("architecture %s: %s (shard %d/%d %s): %w", cfg.Arch, name, st.Shard+1, len(set.Files), st.File, err)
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
	embedRow := func(token int) ([]float32, error) { return embedRows(token, 1) }
	var posRow func(int) ([]float32, error)
	if cfg.Arch == "bert" {
		posRows, err := set.tensorRowFetcher("position_embd.weight", cfg.Hidden)
		if err != nil {
			return nil, err
		}
		posRow = func(p int) ([]float32, error) { return posRows(p, 1) }
	}
	return assembleEncoder(info, cfg, get, getRaw, embedRow, posRow)
}

// ensureGlobals loads the embedding norm and token-type row once.
func (m *encoderModel) ensureGlobals() error {
	m.loadOnce.Do(func() {
		load := func(name string, want int, required bool) ([]float32, error) {
			vals, err := m.get(name)
			if err != nil {
				if !required {
					return nil, nil
				}
				return nil, err
			}
			if len(vals) != want {
				return nil, fmt.Errorf("%s: %d values, want %d", name, len(vals), want)
			}
			return vals, nil
		}
		var err error
		if m.embNorm, err = load("token_embd_norm.weight", m.Cfg.Hidden, true); err != nil {
			m.loadErr = err
			return
		}
		if m.hasEmbNormBias {
			if m.embNormB, err = load("token_embd_norm.bias", m.Cfg.Hidden, true); err != nil {
				m.loadErr = err
				return
			}
		}
		if m.hasTypeRow {
			vals, err := m.get("token_types.weight")
			if err != nil {
				m.loadErr = err
				return
			}
			if len(vals) < m.Cfg.Hidden || len(vals)%m.Cfg.Hidden != 0 {
				m.loadErr = fmt.Errorf("token_types.weight: %d values, want a multiple of hidden %d", len(vals), m.Cfg.Hidden)
				return
			}
			m.typeRow = append([]float32(nil), vals[:m.Cfg.Hidden]...)
		}
	})
	return m.loadErr
}

// layerNorm is BERT LayerNorm: biased variance, weight+bias (either
// may be nil). Accumulation in float64, as in the reference.
func layerNorm(x, weight, bias []float32, eps float32) []float32 {
	n := len(x)
	var mean float64
	for _, v := range x {
		mean += float64(v)
	}
	mean /= float64(n)
	var variance float64
	for _, v := range x {
		d := float64(v) - mean
		variance += d * d
	}
	variance /= float64(n)
	inv := 1 / math.Sqrt(variance+float64(eps))
	out := make([]float32, n)
	for i, v := range x {
		w := float64(1)
		if i < len(weight) {
			w = float64(weight[i])
		}
		b := float64(0)
		if i < len(bias) {
			b = float64(bias[i])
		}
		out[i] = float32((float64(v)-mean)*inv*w + b)
	}
	return out
}

func geluErf(x float32) float32 {
	return float32(0.5 * float64(x) * (1 + math.Erf(float64(x)/math.Sqrt2)))
}

func addBiasRows(rows [][]float32, bias []float32) {
	if bias == nil {
		return
	}
	for _, r := range rows {
		for i := range r {
			if i < len(bias) {
				r[i] += bias[i]
			}
		}
	}
}

// forward runs the bidirectional encoder over ids and returns every
// position's final state (after the last layer_output_norm; there is
// no extra output norm in this graph). Layers stay resident once
// loaded: encoder models are small and embedding is their only job.
func (m *encoderModel) forward(ctx context.Context, ids []int) ([][]float32, error) {
	cfg := m.Cfg
	if len(ids) == 0 {
		return nil, fmt.Errorf("encoder: zero tokens")
	}
	if cfg.Arch == "bert" && len(ids) > cfg.PosRows {
		return nil, fmt.Errorf("encoder: %d tokens exceeds position_embd rows %d", len(ids), cfg.PosRows)
	}
	if err := m.ensureGlobals(); err != nil {
		return nil, err
	}
	states := make([][]float32, len(ids))
	for pos, token := range ids {
		if token < 0 || token >= cfg.Vocab {
			return nil, fmt.Errorf("encoder: token %d out of vocab %d", token, cfg.Vocab)
		}
		x, err := m.embedRow(token)
		if err != nil {
			return nil, fmt.Errorf("encoder embed pos %d: %w", pos, err)
		}
		if len(x) != cfg.Hidden {
			return nil, fmt.Errorf("encoder embed pos %d: %d values, want %d", pos, len(x), cfg.Hidden)
		}
		if m.typeRow != nil {
			for i := range x {
				x[i] += m.typeRow[i]
			}
		}
		if cfg.Arch == "bert" {
			p, err := m.posRow(pos)
			if err != nil {
				return nil, fmt.Errorf("encoder position %d: %w", pos, err)
			}
			if len(p) != cfg.Hidden {
				return nil, fmt.Errorf("encoder position %d: %d values, want %d", pos, len(p), cfg.Hidden)
			}
			for i := range x {
				x[i] += p[i]
			}
		}
		states[pos] = layerNorm(x, m.embNorm, m.embNormB, cfg.Eps)
	}
	qRows := cfg.NHead * cfg.HeadDim
	kvRows := cfg.NKVHead * cfg.HeadDim
	for li, l := range m.Layers {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if err := l.ensureLoaded(m.get, m.getRaw); err != nil {
			return nil, fmt.Errorf("encoder layer %d: %w", li, err)
		}
		var qs, ks, vs [][]float32
		var err error
		if l.QKV.present() {
			qkv, err := l.QKV.matmat(states, qRows+2*kvRows, cfg.Hidden)
			if err != nil {
				return nil, fmt.Errorf("encoder layer %d attn_qkv: %w", li, err)
			}
			addBiasRows(qkv, l.Bqkv)
			qs = make([][]float32, len(ids))
			ks = make([][]float32, len(ids))
			vs = make([][]float32, len(ids))
			for i, row := range qkv {
				qs[i] = row[:qRows]
				ks[i] = row[qRows : qRows+kvRows]
				vs[i] = row[qRows+kvRows:]
			}
		} else {
			if qs, err = l.Wq.matmat(states, qRows, cfg.Hidden); err != nil {
				return nil, fmt.Errorf("encoder layer %d attn_q: %w", li, err)
			}
			if ks, err = l.Wk.matmat(states, kvRows, cfg.Hidden); err != nil {
				return nil, fmt.Errorf("encoder layer %d attn_k: %w", li, err)
			}
			if vs, err = l.Wv.matmat(states, kvRows, cfg.Hidden); err != nil {
				return nil, fmt.Errorf("encoder layer %d attn_v: %w", li, err)
			}
			addBiasRows(qs, l.Bq)
			addBiasRows(ks, l.Bk)
			addBiasRows(vs, l.Bv)
		}
		if l.QNorm != nil {
			for i := range qs {
				qs[i] = layerNorm(qs[i], l.QNorm, l.QNormB, cfg.Eps)
			}
		}
		if l.KNorm != nil {
			for i := range ks {
				ks[i] = layerNorm(ks[i], l.KNorm, l.KNormB, cfg.Eps)
			}
		}
		if cfg.Rope {
			for pos := range ids {
				for h := 0; h < cfg.NHead; h++ {
					seg := qs[pos][h*cfg.HeadDim : (h+1)*cfg.HeadDim]
					copy(seg, ropeHalf(seg, pos, cfg.RopeBase))
				}
				for h := 0; h < cfg.NKVHead; h++ {
					seg := ks[pos][h*cfg.HeadDim : (h+1)*cfg.HeadDim]
					copy(seg, ropeHalf(seg, pos, cfg.RopeBase))
				}
			}
		}
		attn := bidirectionalAttention(qs, ks, vs, cfg.NHead, cfg.NKVHead, cfg.HeadDim)
		out, err := l.Wo.matmat(attn, cfg.Hidden, qRows)
		if err != nil {
			return nil, fmt.Errorf("encoder layer %d attn_output: %w", li, err)
		}
		addBiasRows(out, l.Bo)
		for i := range states {
			for j := range states[i] {
				out[i][j] += states[i][j]
			}
			states[i] = layerNorm(out[i], l.AttnOutNorm, l.AttnOutNormB, cfg.Eps)
		}
		// FFN.
		up, err := l.Up.matmat(states, cfg.Inter, cfg.Hidden)
		if err != nil {
			return nil, fmt.Errorf("encoder layer %d ffn_up: %w", li, err)
		}
		addBiasRows(up, l.UpB)
		var mid [][]float32
		if cfg.SwiGLU {
			gate, err := l.Gate.matmat(states, cfg.Inter, cfg.Hidden)
			if err != nil {
				return nil, fmt.Errorf("encoder layer %d ffn_gate: %w", li, err)
			}
			addBiasRows(gate, l.GateB)
			mid = up
			for i := range mid {
				for j := range mid[i] {
					mid[i][j] = silu(gate[i][j]) * up[i][j]
				}
			}
		} else {
			mid = up
			for i := range mid {
				for j := range mid[i] {
					mid[i][j] = geluErf(mid[i][j])
				}
			}
		}
		down, err := l.Down.matmat(mid, cfg.Hidden, cfg.Inter)
		if err != nil {
			return nil, fmt.Errorf("encoder layer %d ffn_down: %w", li, err)
		}
		addBiasRows(down, l.DownB)
		for i := range states {
			for j := range states[i] {
				down[i][j] += states[i][j]
			}
			states[i] = layerNorm(down[i], l.LayerOutNorm, l.LayerOutNormB, cfg.Eps)
		}
	}
	return states, nil
}

// bidirectionalAttention is full (non-causal) multi-head attention:
// every position attends to every position, scale 1/sqrt(head_dim),
// softmax over the whole sequence. GQA maps query head h to KV head
// h/(nHead/nKVHead). Parallel over heads when the work warrants it;
// each head writes disjoint columns, so results are deterministic.
func bidirectionalAttention(qs, ks, vs [][]float32, nHead, nKVHead, headDim int) [][]float32 {
	n := len(qs)
	out := make([][]float32, n)
	for i := range out {
		out[i] = make([]float32, nHead*headDim)
	}
	scale := float32(1 / math.Sqrt(float64(headDim)))
	group := nHead / nKVHead
	runHead := func(h int) {
		kv := h / group
		qOff, kvOff := h*headDim, kv*headDim
		scores := make([]float32, n)
		for i := 0; i < n; i++ {
			q := qs[i][qOff : qOff+headDim]
			for j := 0; j < n; j++ {
				scores[j] = dotF32(q, ks[j][kvOff:kvOff+headDim]) * scale
			}
			w := softmax(scores)
			dst := out[i][qOff : qOff+headDim]
			for j := 0; j < n; j++ {
				if w[j] == 0 {
					continue
				}
				v := vs[j][kvOff : kvOff+headDim]
				for d := 0; d < headDim; d++ {
					dst[d] += w[j] * v[d]
				}
			}
		}
	}
	workers := parallelWorkers(nHead, nHead*n*n*headDim)
	if workers <= 1 {
		for h := 0; h < nHead; h++ {
			runHead(h)
		}
		return out
	}
	sem := make(chan struct{}, workers)
	var wg sync.WaitGroup
	for h := 0; h < nHead; h++ {
		wg.Add(1)
		sem <- struct{}{}
		go func(h int) {
			defer wg.Done()
			defer func() { <-sem }()
			runHead(h)
		}(h)
	}
	wg.Wait()
	return out
}
