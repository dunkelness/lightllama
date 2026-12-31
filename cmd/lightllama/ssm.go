package main

// Gated DeltaNet (the "SSM" / linear-attention layers) for qwen4exp
// (Qwen4-35B-A3B) and the same fused GGUF layout in qwen35/qwen35moe.
//
// This is deliberately a self-contained layer: a qwen4exp trunk is NOT
// embedding -> attn/FFN blocks -> output_norm. Its residual stream is 4
// hyper-connection streams (hc_*_norm/down_inject/up, 8192 wide), the
// non-recurrent layers are gated QSA attention with an indexer, blk.1
// carries PLE n-gram embeddings and blk.40 is an MTP draft block, so
// parseArchConfig refuses the model as a whole and qwen4exp.go assembles
// the trunk around this mixer. The recurrent mixer itself is exact
// against the llama.cpp qwen4exp graph (build_layer_attn_linear):
//
//	qkvz   = attn_qkv_gate.weight @ x      rows [q | k | v | z]
//	beta   = sigmoid(beta_alpha[0:Hv] @ x)
//	gate   = ssm_a * softplus(beta_alpha[Hv:2Hv] @ x + ssm_dt.bias)
//	c      = silu(causal depthwise conv1d(qkv, ssm_conv1d.weight))
//	q, k   = per-key-head L2 norm: x / sqrt(sum(x^2) + eps)
//	per value head h, key head h % Hk, state S[value][key]:
//	    S *= exp(gate[h])
//	    S += k (x) beta[h] * (v[h] - S @ k)
//	    o[h] = (S @ q) / sqrt(state_size)
//	out    = ssm_out.weight @ (per-head rms_norm(o, ssm_norm) * sigmoid(z))
//
// Layouts that are easy to get silently wrong, pinned here:
//   - GGUF weight dims are [in, out]; dequantized rows are out-major, as
//     everywhere else in this package (matvecParallel(w, x, out, in)).
//   - attn_qkv_gate rows are [q(Hk*S) | k(Hk*S) | v(Hv*S) | z(Hv*S)] and
//     ssm_beta_alpha rows are [beta(Hv) | alpha(Hv)] (merged-tensor
//     order; the converter already tiled the V/Z/beta/alpha heads, so
//     no head permutation is applied at runtime).
//   - ssm_conv1d.weight dims are [conv_kernel, conv_channels] with the
//     kernel tap as the fast axis: flat index channel*K + tap, tap 0
//     reading the oldest carried input, tap K-1 the current token.
//   - The output gate is sigmoid(z) for qwen4exp (Qwen3.5 uses silu(z);
//     selectable via ssmConfig.OutputGate, default sigmoid).
//   - ssm_a already holds -exp(A_log) <= 0, so gate <= 0 and exp(gate)
//     is a decay in (0, 1]. A positive ssm_a is corrupt, not a variant.

import (
	"fmt"
	"math"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// ssmOutputGate selects the activation applied to z in the gated norm.
type ssmOutputGate int

const (
	ssmGateSigmoid ssmOutputGate = iota // qwen4exp
	ssmGateSiLU                         // qwen35 / qwen35moe
)

// ssmConfig is the geometry of one Gated DeltaNet layer. For
// Qwen4-35B-A3B: Hidden=2048, StateSize=128, KeyHeads=16,
// ValueHeads=32, ConvKernel=4, Eps=1e-6.
type ssmConfig struct {
	Hidden     int // model width (projection input / output)
	StateSize  int // S: key, value and state head dimension
	KeyHeads   int // Hk: q/k heads (ssm.group_count)
	ValueHeads int // Hv: v/z/state heads (ssm.time_step_rank)
	ConvKernel int // causal conv width (ssm.conv_kernel)
	Eps        float32
	OutputGate ssmOutputGate
}

func (c ssmConfig) keyDim() int   { return c.KeyHeads * c.StateSize }
func (c ssmConfig) valueDim() int { return c.ValueHeads * c.StateSize }

// convChannels is the qkv width fed through the depthwise conv.
func (c ssmConfig) convChannels() int { return 2*c.keyDim() + c.valueDim() }

// qkvzDim is the attn_qkv_gate row count: qkv plus the z gate.
func (c ssmConfig) qkvzDim() int { return c.convChannels() + c.valueDim() }

func (c ssmConfig) validate() error {
	switch {
	case c.Hidden <= 0:
		return fmt.Errorf("ssm: hidden=%d", c.Hidden)
	case c.StateSize <= 0:
		return fmt.Errorf("ssm: state_size=%d", c.StateSize)
	case c.KeyHeads <= 0:
		return fmt.Errorf("ssm: group_count (key heads)=%d", c.KeyHeads)
	case c.ValueHeads <= 0:
		return fmt.Errorf("ssm: time_step_rank (value heads)=%d", c.ValueHeads)
	case c.ValueHeads%c.KeyHeads != 0:
		return fmt.Errorf("ssm: value heads %d not a multiple of key heads %d", c.ValueHeads, c.KeyHeads)
	case c.ConvKernel <= 0:
		return fmt.Errorf("ssm: conv_kernel=%d", c.ConvKernel)
	case c.Eps < 0 || math.IsNaN(float64(c.Eps)):
		return fmt.Errorf("ssm: eps=%g", c.Eps)
	case c.OutputGate != ssmGateSigmoid && c.OutputGate != ssmGateSiLU:
		return fmt.Errorf("ssm: output gate %d unknown", c.OutputGate)
	}
	return nil
}

// parseSSMConfig reads the ssm.* metadata. Every field is required: the
// shapes alone cannot distinguish e.g. Hk=16/Hv=32 from Hk=32/Hv=16, and
// guessing would silently pair the wrong heads.
func parseSSMConfig(info *GGUFInfo) (ssmConfig, error) {
	if info == nil {
		return ssmConfig{}, fmt.Errorf("ssm: nil GGUF info")
	}
	arch := info.Metadata["general.architecture"]
	cfg := ssmConfig{
		Hidden:     archMetaInt(info, arch, ".embedding_length", 0),
		StateSize:  archMetaInt(info, arch, ".ssm.state_size", 0),
		KeyHeads:   archMetaInt(info, arch, ".ssm.group_count", 0),
		ValueHeads: archMetaInt(info, arch, ".ssm.time_step_rank", 0),
		ConvKernel: archMetaInt(info, arch, ".ssm.conv_kernel", 0),
		Eps:        float32(archMetaFloat(info, arch, ".attention.layer_norm_rms_epsilon", 0)),
	}
	if cfg.Hidden == 0 {
		if embd, ok := tensorIndex(info)["token_embd.weight"]; ok && len(embd.Dims) == 2 {
			cfg.Hidden = int(embd.Dims[0])
		}
	}
	if inner := archMetaInt(info, arch, ".ssm.inner_size", 0); inner != 0 && inner != cfg.valueDim() {
		return cfg, fmt.Errorf("ssm: inner_size=%d but time_step_rank*state_size=%d*%d=%d",
			inner, cfg.ValueHeads, cfg.StateSize, cfg.valueDim())
	}
	if cfg.Eps <= 0 {
		return cfg, fmt.Errorf("architecture %s: attention.layer_norm_rms_epsilon=%g, want > 0", arch, cfg.Eps)
	}
	if strings.Contains(strings.ToLower(arch), "qwen35") {
		cfg.OutputGate = ssmGateSiLU // qwen4exp keeps the sigmoid default
	}
	if err := cfg.validate(); err != nil {
		return cfg, fmt.Errorf("architecture %s: %w (ssm.* metadata missing or inconsistent)", arch, err)
	}
	return cfg, nil
}

// ssmLayerTensors names the fused-layout tensors of one recurrent layer,
// in load order. The split layout (attn_qkv + attn_gate, ssm_beta +
// ssm_alpha) is a different file shape and is not accepted here.
func ssmLayerTensors(layer int) []string {
	p := fmt.Sprintf("blk.%d.", layer)
	return []string{
		p + "attn_qkv_gate.weight",
		p + "ssm_beta_alpha.weight",
		p + "ssm_conv1d.weight",
		p + "ssm_dt.bias",
		p + "ssm_a",
		p + "ssm_norm.weight",
		p + "ssm_out.weight",
	}
}

// isSSMLayer reports whether blk.<layer> is a recurrent (Gated DeltaNet)
// layer, by tensor presence. In Qwen4-35B-A3B that is layers
// 0,1,2,4,5,6,...,36,37,38 of the 40-layer trunk; 3,7,...,39 are QSA
// attention and blk.40 is the MTP block (also attention-shaped).
func isSSMLayer(info *GGUFInfo, layer int) bool {
	if info == nil || layer < 0 {
		return false
	}
	_, ok := tensorIndex(info)[fmt.Sprintf("blk.%d.ssm_a", layer)]
	return ok
}

// validateSSMLayer checks every tensor of one recurrent layer against the
// config geometry, so a wiring mistake fails at assembly with the tensor
// named instead of producing plausible garbage.
func validateSSMLayer(info *GGUFInfo, cfg ssmConfig, layer int) error {
	if err := cfg.validate(); err != nil {
		return err
	}
	if !isSSMLayer(info, layer) {
		return fmt.Errorf("ssm: blk.%d has no ssm_a (not a recurrent layer)", layer)
	}
	idx := tensorIndex(info)
	want := map[string][]uint64{
		"attn_qkv_gate.weight":  {uint64(cfg.Hidden), uint64(cfg.qkvzDim())},
		"ssm_beta_alpha.weight": {uint64(cfg.Hidden), uint64(2 * cfg.ValueHeads)},
		"ssm_conv1d.weight":     {uint64(cfg.ConvKernel), uint64(cfg.convChannels())},
		"ssm_dt.bias":           {uint64(cfg.ValueHeads)},
		"ssm_a":                 {uint64(cfg.ValueHeads)},
		"ssm_norm.weight":       {uint64(cfg.StateSize)},
		"ssm_out.weight":        {uint64(cfg.valueDim()), uint64(cfg.Hidden)},
	}
	for _, name := range ssmLayerTensors(layer) {
		suffix := name[len(fmt.Sprintf("blk.%d.", layer)):]
		t, ok := idx[name]
		if !ok {
			return fmt.Errorf("ssm: required tensor %s missing", name)
		}
		dims := want[suffix]
		if len(t.Dims) != len(dims) {
			return fmt.Errorf("ssm: %s dims %v, want %v", name, t.Dims, dims)
		}
		for i := range dims {
			if t.Dims[i] != dims[i] {
				return fmt.Errorf("ssm: %s dims %v, want %v", name, t.Dims, dims)
			}
		}
	}
	return nil
}

// ssmWeights holds one layer's dequantized weights in GGUF flat order.
type ssmWeights struct {
	QKVZ      []float32 // attn_qkv_gate.weight [hidden, qkvzDim]
	BetaAlpha []float32 // ssm_beta_alpha.weight [hidden, 2*Hv]
	Conv1D    []float32 // ssm_conv1d.weight [conv_kernel, conv_channels], tap-fast
	DtBias    []float32 // ssm_dt.bias [Hv]
	A         []float32 // ssm_a [Hv], each -exp(A_log) <= 0
	Norm      []float32 // ssm_norm.weight [state_size]
	Out       []float32 // ssm_out.weight [valueDim, hidden]

	// Quantized-resident alternatives to QKVZ/BetaAlpha/Out (raw GGML
	// bytes via qmatvec.go). When set, the matching []float32 field is
	// nil and Step dots the quantized matrix directly; results are
	// bit-identical to the dequantized path.
	QQKVZ, QBetaAlpha, QOut *weightMatrix
}

func (w ssmWeights) validate(cfg ssmConfig) error {
	for _, q := range []struct {
		name string
		m    *weightMatrix
		rows int
		cols int
	}{
		{"attn_qkv_gate.weight", w.QQKVZ, cfg.qkvzDim(), cfg.Hidden},
		{"ssm_beta_alpha.weight", w.QBetaAlpha, 2 * cfg.ValueHeads, cfg.Hidden},
		{"ssm_out.weight", w.QOut, cfg.Hidden, cfg.valueDim()},
	} {
		if q.m != nil && (q.m.rows != q.rows || q.m.cols != q.cols || !q.m.present()) {
			return fmt.Errorf("ssm: %s quantized shape %dx%d, want %dx%d", q.name, q.m.rows, q.m.cols, q.rows, q.cols)
		}
	}
	for _, f := range []struct {
		name string
		vals []float32
		want int
		skip bool // quantized-resident form supplied instead
	}{
		{"attn_qkv_gate.weight", w.QKVZ, cfg.Hidden * cfg.qkvzDim(), w.QQKVZ != nil},
		{"ssm_beta_alpha.weight", w.BetaAlpha, cfg.Hidden * 2 * cfg.ValueHeads, w.QBetaAlpha != nil},
		{"ssm_conv1d.weight", w.Conv1D, cfg.ConvKernel * cfg.convChannels(), false},
		{"ssm_dt.bias", w.DtBias, cfg.ValueHeads, false},
		{"ssm_a", w.A, cfg.ValueHeads, false},
		{"ssm_norm.weight", w.Norm, cfg.StateSize, false},
		{"ssm_out.weight", w.Out, cfg.valueDim() * cfg.Hidden, w.QOut != nil},
	} {
		if f.skip {
			continue
		}
		if len(f.vals) != f.want {
			return fmt.Errorf("ssm: %s has %d values, want %d", f.name, len(f.vals), f.want)
		}
		for _, v := range f.vals {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return fmt.Errorf("ssm: %s contains non-finite value %g", f.name, v)
			}
		}
	}
	for h, a := range w.A {
		if a > 0 {
			return fmt.Errorf("ssm: ssm_a[%d]=%g > 0; want -exp(A_log) <= 0 (decay would exceed 1)", h, a)
		}
	}
	return nil
}

// loadSSMWeights pulls one recurrent layer through a tensorGetter (the
// same source architecture.go uses for resident tensors), validating
// shapes against the tensor table first when info is given.
func loadSSMWeights(info *GGUFInfo, cfg ssmConfig, layer int, get tensorGetter) (ssmWeights, error) {
	var w ssmWeights
	if get == nil {
		return w, fmt.Errorf("ssm: nil weight source")
	}
	if info != nil {
		if err := validateSSMLayer(info, cfg, layer); err != nil {
			return w, err
		}
	}
	dst := []*[]float32{&w.QKVZ, &w.BetaAlpha, &w.Conv1D, &w.DtBias, &w.A, &w.Norm, &w.Out}
	for i, name := range ssmLayerTensors(layer) {
		vals, err := get(name)
		if err != nil {
			return w, fmt.Errorf("%s: %w", name, err)
		}
		*dst[i] = vals
	}
	if err := w.validate(cfg); err != nil {
		return w, err
	}
	return w, nil
}

// loadSSMWeightsRaw is loadSSMWeights with the three projection
// matrices loaded quantized-resident when getRaw is non-nil (raw GGML
// bytes, qmatvec.go); vectors still dequantize through get. A nil
// getRaw is exactly loadSSMWeights.
func loadSSMWeightsRaw(info *GGUFInfo, cfg ssmConfig, layer int, get tensorGetter, getRaw rawTensorGetter, gpuNamespace ...uint64) (ssmWeights, error) {
	if getRaw == nil {
		return loadSSMWeights(info, cfg, layer, get)
	}
	var w ssmWeights
	if get == nil {
		return w, fmt.Errorf("ssm: nil weight source")
	}
	if info != nil {
		if err := validateSSMLayer(info, cfg, layer); err != nil {
			return w, err
		}
	}
	names := ssmLayerTensors(layer)
	hostMat := func(name string, rows, cols, part int) (*weightMatrix, error) {
		t, data, err := getRaw(name)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		if q, qerr := newQuantMatrix(t.Type, data, rows, cols); qerr == nil {
			// Same immutable projection across decode and prefill, even
			// when the host cache reloads it at a different address.
			if len(gpuNamespace) > 0 && gpuNamespace[0] != 0 {
				q.gpuIdentity = gpuWeightIdentity{gpuNamespace[0], layer, -1, part}
			}
			return &weightMatrix{q: q, rows: rows, cols: cols}, nil
		}
		vals, err := dequantTensor(t, data)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		if len(vals) != rows*cols {
			return nil, fmt.Errorf("%s: %d values, want %dx%d", name, len(vals), rows, cols)
		}
		return &weightMatrix{f32: vals, rows: rows, cols: cols}, nil
	}
	mat := func(name string, rows, cols, part int) (*weightMatrix, error) {
		if len(gpuNamespace) > 0 && gpuNamespace[0] != 0 {
			id := gpuWeightIdentity{gpuNamespace[0], layer, -1, part}
			if matrix, ok := residentTrunkMatrix(id, rows, cols, func() (weightMatrix, error) {
				host, err := hostMat(name, rows, cols, part)
				if err != nil {
					return weightMatrix{}, err
				}
				return *host, nil
			}); ok {
				return &matrix, nil
			}
		}
		return hostMat(name, rows, cols, part)
	}
	var err error
	if w.QQKVZ, err = mat(names[0], cfg.qkvzDim(), cfg.Hidden, 0); err != nil {
		return w, err
	}
	if w.QBetaAlpha, err = mat(names[1], 2*cfg.ValueHeads, cfg.Hidden, 1); err != nil {
		return w, err
	}
	dst := []*[]float32{&w.Conv1D, &w.DtBias, &w.A, &w.Norm}
	for i, name := range names[2:6] {
		vals, err := get(name)
		if err != nil {
			return w, fmt.Errorf("%s: %w", name, err)
		}
		*dst[i] = vals
	}
	if w.QOut, err = mat(names[6], cfg.Hidden, cfg.valueDim(), 6); err != nil {
		return w, err
	}
	if err := w.validate(cfg); err != nil {
		return w, err
	}
	return w, nil
}

// ssmState is the per-sequence recurrent state of one layer. It does not
// grow with context: Qwen4-35B-A3B needs 32*128*128 delta floats
// (2 MiB) plus 3*8192 conv floats per layer, ~62 MiB for 30 layers.
type ssmState struct {
	// Conv holds the previous ConvKernel-1 raw qkv inputs, oldest row
	// first, each row convChannels wide. Zero = start of sequence.
	Conv []float32
	// Delta holds one [StateSize value][StateSize key] matrix per value
	// head, key index fastest: Delta[(h*S+j)*S+i] = S_h[j][i].
	Delta []float32
	Steps int
}

func newSSMState(cfg ssmConfig) *ssmState {
	return &ssmState{
		Conv:  make([]float32, (cfg.ConvKernel-1)*cfg.convChannels()),
		Delta: make([]float32, cfg.ValueHeads*cfg.StateSize*cfg.StateSize),
	}
}

func (s *ssmState) Reset() {
	for i := range s.Conv {
		s.Conv[i] = 0
	}
	for i := range s.Delta {
		s.Delta[i] = 0
	}
	s.Steps = 0
}

func (s *ssmState) Clone() *ssmState {
	return &ssmState{
		Conv:  append([]float32(nil), s.Conv...),
		Delta: append([]float32(nil), s.Delta...),
		Steps: s.Steps,
	}
}

func (s *ssmState) validate(cfg ssmConfig) error {
	if s == nil {
		return fmt.Errorf("ssm: nil state (use newSSMState)")
	}
	if want := (cfg.ConvKernel - 1) * cfg.convChannels(); len(s.Conv) != want {
		return fmt.Errorf("ssm: conv state has %d values, want %d", len(s.Conv), want)
	}
	if want := cfg.ValueHeads * cfg.StateSize * cfg.StateSize; len(s.Delta) != want {
		return fmt.Errorf("ssm: delta state has %d values, want %d", len(s.Delta), want)
	}
	return nil
}

func sigmoid32(x float32) float32 {
	if x >= 0 {
		return float32(1 / (1 + math.Exp(float64(-x))))
	}
	e := math.Exp(float64(x))
	return float32(e / (1 + e))
}

// softplus32 is log(1+exp(x)) without overflow for large x.
func softplus32(x float32) float32 {
	if x > 20 {
		return x
	}
	if x < -30 {
		return float32(math.Exp(float64(x)))
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}

// ssmConvStep applies the causal depthwise conv + SiLU to one token's
// qkv and rolls the carried history. convW is tap-fast per channel.
func ssmConvStep(cfg ssmConfig, convW, history, qkv []float32) []float32 {
	channels, k := cfg.convChannels(), cfg.ConvKernel
	out := make([]float32, channels)
	for c := 0; c < channels; c++ {
		var sum float32
		for tap := 0; tap < k-1; tap++ {
			sum += history[tap*channels+c] * convW[c*k+tap]
		}
		sum += qkv[c] * convW[c*k+k-1]
		out[c] = silu(sum)
	}
	if k > 1 {
		copy(history, history[channels:])
		copy(history[(k-2)*channels:], qkv)
	}
	return out
}

// ssmL2NormHeads normalizes each head in place: x / sqrt(sum(x^2)+eps).
// This is build_gdn_l2_norm (rms_norm(x, eps/n) scaled by 1/sqrt(n)),
// not a plain RMSNorm: the result is unit L2 norm, not unit RMS.
func ssmL2NormHeads(x []float32, heads, dim int, eps float32) {
	for h := 0; h < heads; h++ {
		head := x[h*dim : (h+1)*dim]
		var sum float64
		for _, v := range head {
			sum += float64(v * v)
		}
		scale := float32(1 / math.Sqrt(sum+float64(eps)))
		for i := range head {
			head[i] *= scale
		}
	}
}

// ssmDeltaStep runs one token of the gated delta rule in place on
// state.Delta and returns o[Hv*S] before the gated norm. q/k are
// [Hk*S] already L2-normalized, v is [Hv*S], beta/gate are [Hv] with
// beta already sigmoided and gate the pre-exp log-decay (<= 0).
func ssmDeltaStep(cfg ssmConfig, state *ssmState, q, k, v, beta, gate []float32) []float32 {
	S, Hk, Hv := cfg.StateSize, cfg.KeyHeads, cfg.ValueHeads
	out := make([]float32, Hv*S)
	scale := float32(1 / math.Sqrt(float64(S)))

	head := func(h int) {
		kh := h % Hk // modulo pairing, not h/(Hv/Hk): converter tiled heads this way
		qq := q[kh*S : (kh+1)*S]
		kk := k[kh*S : (kh+1)*S]
		vv := v[h*S : (h+1)*S]
		st := state.Delta[h*S*S : (h+1)*S*S]
		decay := float32(math.Exp(float64(gate[h])))
		oo := out[h*S : (h+1)*S]
		// Each row only depends on its own previous state. Keep the
		// original float32 accumulation order, but fuse decay+dot and
		// update+readout while the row is hot in L1.
		if S >= 32 && os.Getenv("LIGHTLLAMA_SSM_INTERLEAVE") == "1" {
			ssmDeltaRows(st, qq, kk, vv, oo, decay, beta[h], scale)
		} else {
			ssmDeltaRowsReference(st, qq, kk, vv, oo, decay, beta[h], scale)
		}
	}

	workers := computeWorkers() // LIGHTLLAMA_WORKERS budget, not raw NumCPU
	if workers > Hv {
		workers = Hv
	}
	if workers <= 1 || Hv*S*S < 1<<15 {
		for h := 0; h < Hv; h++ {
			head(h)
		}
		return out
	}
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for h := worker; h < Hv; h += workers {
				head(h)
			}
		}(i)
	}
	wg.Wait()
	return out
}

// The four row accumulators are independent: interleave instructions
// to hide the float32 add latency on CPU, retaining ascending key order,
// separate f32 multiplication/addition and the exact per-row update.
func ssmDeltaRows(st, q, k, v, out []float32, decay, beta, scale float32) {
	n := len(k)
	j := 0
	for ; j+4 <= n; j += 4 {
		a, b, c, d := st[j*n:(j+1)*n], st[(j+1)*n:(j+2)*n], st[(j+2)*n:(j+3)*n], st[(j+3)*n:(j+4)*n]
		var sa, sb, sc, sd float32
		if decay != 1 {
			for i, kv := range k {
				a[i] *= decay
				b[i] *= decay
				c[i] *= decay
				d[i] *= decay
				sa += a[i] * kv
				sb += b[i] * kv
				sc += c[i] * kv
				sd += d[i] * kv
			}
		} else {
			for i, kv := range k {
				sa += a[i] * kv
				sb += b[i] * kv
				sc += c[i] * kv
				sd += d[i] * kv
			}
		}
		da, db, dc, dd := beta*(v[j]-sa), beta*(v[j+1]-sb), beta*(v[j+2]-sc), beta*(v[j+3]-sd)
		sa, sb, sc, sd = 0, 0, 0, 0
		for i, qv := range q {
			kv := k[i]
			a[i] += da * kv
			b[i] += db * kv
			c[i] += dc * kv
			d[i] += dd * kv
			sa += a[i] * qv
			sb += b[i] * qv
			sc += c[i] * qv
			sd += d[i] * qv
		}
		out[j], out[j+1], out[j+2], out[j+3] = sa*scale, sb*scale, sc*scale, sd*scale
	}
	ssmDeltaRowsReference(st[j*n:], q, k, v[j:], out[j:], decay, beta, scale)
}
func ssmDeltaRowsReference(st, q, k, v, out []float32, decay, beta, scale float32) {
	n := len(k)
	for j, vj := range v {
		row := st[j*n : (j+1)*n]
		var sk float32
		if decay != 1 {
			for i, kv := range k {
				row[i] *= decay
				sk += row[i] * kv
			}
		} else {
			for i, kv := range k {
				sk += row[i] * kv
			}
		}
		d := beta * (vj - sk)
		var sum float32
		for i, qv := range q {
			row[i] += d * k[i]
			sum += row[i] * qv
		}
		out[j] = sum * scale
	}
}

// ssmLayer is a validated config+weights pair ready to step.
type ssmLayer struct {
	Cfg     ssmConfig
	Weights ssmWeights
}

func newSSMLayer(cfg ssmConfig, w ssmWeights) (*ssmLayer, error) {
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	if err := w.validate(cfg); err != nil {
		return nil, err
	}
	return &ssmLayer{Cfg: cfg, Weights: w}, nil
}

// Step runs one token through the layer, updating state in place, and
// returns the [Hidden] mixer output (before the hyper-connection
// scatter / residual combine, which belongs to the qwen4exp block).
// x is the already HC-mixed, normed stream for this layer.
func (l *ssmLayer) Step(x []float32, state *ssmState) ([]float32, error) {
	cfg, w := l.Cfg, l.Weights
	if len(x) != cfg.Hidden {
		return nil, fmt.Errorf("ssm: input has %d values, want hidden=%d", len(x), cfg.Hidden)
	}
	for _, v := range x {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("ssm: non-finite input %g", v)
		}
	}
	if err := state.validate(cfg); err != nil {
		return nil, err
	}

	var qkvz, ba []float32
	if w.QQKVZ != nil && w.QBetaAlpha != nil && speedEnvEnabled("LIGHTLLAMA_METAL_SSM_PAIR") {
		if d := gpuDispatcherFor(); d != nil {
			qkvz, ba, _ = d.trySSMPair(w.QQKVZ, w.QBetaAlpha, x)
		}
	}
	if qkvz == nil {
		var err error
		qkvz, err = ssmMatvec(w.QQKVZ, w.QKVZ, x, cfg.qkvzDim(), cfg.Hidden)
		if err != nil {
			return nil, err
		}
		ba, err = ssmMatvec(w.QBetaAlpha, w.BetaAlpha, x, 2*cfg.ValueHeads, cfg.Hidden)
		if err != nil {
			return nil, err
		}
	}
	o := l.stepCore(qkvz, ba, state)
	return ssmMatvec(w.QOut, w.Out, o, cfg.Hidden, cfg.valueDim())
}

// StepBatch runs a whole prefill chunk through the layer: the three
// projections (qkvz, beta_alpha, out) are matmats over all positions —
// each weight block decoded once for the chunk — while the recurrent
// core (conv history, delta state) still steps position by position
// in order, since position p's state is position p-1's output. That
// split is exact: projections are position-independent, the core is
// not. Results and final state are bit-identical to Step per position.
func (l *ssmLayer) StepBatch(xs [][]float32, state *ssmState, after ...func(int, *ssmState)) ([][]float32, error) {
	cfg, w := l.Cfg, l.Weights
	if err := state.validate(cfg); err != nil {
		return nil, err
	}
	for p, x := range xs {
		if len(x) != cfg.Hidden {
			return nil, fmt.Errorf("ssm: input %d has %d values, want hidden=%d", p, len(x), cfg.Hidden)
		}
		for _, v := range x {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, fmt.Errorf("ssm: non-finite input %g at position %d", v, p)
			}
		}
	}
	var qkvzAll, baAll [][]float32
	if len(xs) > 1 && w.QQKVZ != nil && w.QBetaAlpha != nil && speedEnvEnabled("LIGHTLLAMA_METAL_SSM_PAIR") {
		if out, ok := runTrunkProjectionBatch([]weightMatrix{*w.QQKVZ, *w.QBetaAlpha}, xs); ok {
			qkvzAll, baAll = out[0], out[1]
			gpuSSMPairGroups.Add(int64(len(xs)))
		}
	}
	if qkvzAll == nil {
		var err error
		qkvzAll, err = ssmMatmat(w.QQKVZ, w.QKVZ, xs, cfg.qkvzDim(), cfg.Hidden)
		if err != nil {
			return nil, err
		}
		baAll, err = ssmMatmat(w.QBetaAlpha, w.BetaAlpha, xs, 2*cfg.ValueHeads, cfg.Hidden)
		if err != nil {
			return nil, err
		}
	}
	os := make([][]float32, len(xs))
	for p := range xs {
		os[p] = l.stepCore(qkvzAll[p], baAll[p], state)
		if len(after) > 0 && after[0] != nil {
			after[0](p, state)
		}
	}
	return ssmMatmat(w.QOut, w.Out, os, cfg.Hidden, cfg.valueDim())
}

// stepCore is one token of recurrent state evolution between the input
// projections and the output projection: beta/gate, causal conv, L2
// norms, gated delta rule, gated RMSNorm. qkvz/ba are this token's
// projection outputs; returns the gated o [valueDim] pre-out-projection.
var ssmCoreNS atomic.Int64

func (l *ssmLayer) stepCore(qkvz, ba []float32, state *ssmState) []float32 {
	started := time.Now()
	defer func() { ssmCoreNS.Add(int64(time.Since(started))) }()
	cfg, w := l.Cfg, l.Weights
	beta := make([]float32, cfg.ValueHeads)
	gate := make([]float32, cfg.ValueHeads)
	for h := 0; h < cfg.ValueHeads; h++ {
		beta[h] = sigmoid32(ba[h])
		gate[h] = w.A[h] * softplus32(ba[cfg.ValueHeads+h]+w.DtBias[h])
	}

	conv := ssmConvStep(cfg, w.Conv1D, state.Conv, qkvz[:cfg.convChannels()])
	keyDim := cfg.keyDim()
	q := append([]float32(nil), conv[:keyDim]...)
	k := append([]float32(nil), conv[keyDim:2*keyDim]...)
	v := conv[2*keyDim:]
	ssmL2NormHeads(q, cfg.KeyHeads, cfg.StateSize, cfg.Eps)
	ssmL2NormHeads(k, cfg.KeyHeads, cfg.StateSize, cfg.Eps)

	o := ssmDeltaStep(cfg, state, q, k, v, beta, gate)

	// Gated RMSNorm per value head, then the output projection.
	z := qkvz[cfg.convChannels():]
	for h := 0; h < cfg.ValueHeads; h++ {
		head := o[h*cfg.StateSize : (h+1)*cfg.StateSize]
		normed := rmsNorm(head, w.Norm, cfg.Eps)
		zh := z[h*cfg.StateSize : (h+1)*cfg.StateSize]
		for i := range head {
			g := sigmoid32(zh[i])
			if cfg.OutputGate == ssmGateSiLU {
				g = silu(zh[i])
			}
			head[i] = normed[i] * g
		}
	}
	state.Steps++
	return o
}

// ssmMatvec dots a projection in whichever form it was loaded.
func ssmMatvec(q *weightMatrix, f32 []float32, x []float32, rows, cols int) ([]float32, error) {
	if q != nil {
		return q.matvec(x, rows, cols)
	}
	return matvecParallel(f32, x, rows, cols), nil
}

// ssmMatmat is ssmMatvec for a prefill chunk (weightMatrix.matmat).
func ssmMatmat(q *weightMatrix, f32 []float32, xs [][]float32, rows, cols int) ([][]float32, error) {
	if q != nil {
		return q.matmat(xs, rows, cols)
	}
	return weightMatrix{f32: f32, rows: rows, cols: cols}.matmat(xs, rows, cols)
}
