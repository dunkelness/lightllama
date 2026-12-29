package main

import (
	"math"
	"strings"
	"testing"
)

func approxSSM(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values %v, want %d %v", name, len(got), got, len(want), want)
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > tol {
			t.Fatalf("%s[%d]=%g, want %g (got %v want %v)", name, i, got[i], want[i], got, want)
		}
	}
}

// The real Qwen4-35B-A3B header geometry (shard 1, inspected 2026-12-25):
// arch qwen4exp, hidden 2048, ssm state 128, groups 16, dt rank 32,
// inner 4096, conv kernel 4; blk.0 recurrent, blk.3 QSA attention.
func qwen4expSSMFixture() *GGUFInfo {
	info := &GGUFInfo{Metadata: map[string]string{
		"general.architecture":                      "qwen4exp",
		"qwen4exp.embedding_length":                 "2048",
		"qwen4exp.attention.layer_norm_rms_epsilon": "1e-06",
		"qwen4exp.ssm.conv_kernel":                  "4",
		"qwen4exp.ssm.group_count":                  "16",
		"qwen4exp.ssm.inner_size":                   "4096",
		"qwen4exp.ssm.state_size":                   "128",
		"qwen4exp.ssm.time_step_rank":               "32",
	}}
	add := func(name string, dims ...uint64) {
		info.Tensors = append(info.Tensors, TensorInfo{Name: name, Dims: dims})
	}
	add("token_embd.weight", 2048, 248320)
	add("blk.0.attn_qkv_gate.weight", 2048, 12288)
	add("blk.0.ssm_beta_alpha.weight", 2048, 64)
	add("blk.0.ssm_conv1d.weight", 4, 8192)
	add("blk.0.ssm_dt.bias", 32)
	add("blk.0.ssm_a", 32)
	add("blk.0.ssm_norm.weight", 128)
	add("blk.0.ssm_out.weight", 4096, 2048)
	add("blk.3.attn_q.weight", 2048, 8192)
	add("blk.3.attn_k.weight", 2048, 512)
	add("blk.3.attn_v.weight", 2048, 512)
	return info
}

func TestSSMParseQwen4ExpGeometry(t *testing.T) {
	info := qwen4expSSMFixture()
	cfg, err := parseSSMConfig(info)
	if err != nil {
		t.Fatal(err)
	}
	want := ssmConfig{Hidden: 2048, StateSize: 128, KeyHeads: 16, ValueHeads: 32, ConvKernel: 4, Eps: 1e-6}
	if cfg != want {
		t.Fatalf("cfg=%+v want %+v", cfg, want)
	}
	if cfg.keyDim() != 2048 || cfg.valueDim() != 4096 || cfg.convChannels() != 8192 || cfg.qkvzDim() != 12288 {
		t.Fatalf("dims key=%d value=%d conv=%d qkvz=%d", cfg.keyDim(), cfg.valueDim(), cfg.convChannels(), cfg.qkvzDim())
	}
	if !isSSMLayer(info, 0) || isSSMLayer(info, 3) {
		t.Fatal("layer classification wrong: blk.0 recurrent, blk.3 attention")
	}
	if err := validateSSMLayer(info, cfg, 0); err != nil {
		t.Fatal(err)
	}
	if err := validateSSMLayer(info, cfg, 3); err == nil || !strings.Contains(err.Error(), "not a recurrent") {
		t.Fatalf("blk.3 err=%v", err)
	}
	st := newSSMState(cfg)
	if len(st.Delta) != 32*128*128 || len(st.Conv) != 3*8192 {
		t.Fatalf("state delta=%d conv=%d", len(st.Delta), len(st.Conv))
	}
	// Corrupt geometry must fail loudly, never guess head pairing.
	info.Metadata["qwen4exp.ssm.inner_size"] = "2048"
	if _, err := parseSSMConfig(info); err == nil || !strings.Contains(err.Error(), "inner_size") {
		t.Fatalf("inner_size err=%v", err)
	}
	delete(info.Metadata, "qwen4exp.ssm.group_count")
	info.Metadata["qwen4exp.ssm.inner_size"] = "4096"
	if _, err := parseSSMConfig(info); err == nil {
		t.Fatal("missing group_count accepted")
	}
}

func TestSSMDeltaStepHandComputed(t *testing.T) {
	cfg := ssmConfig{Hidden: 2, StateSize: 2, KeyHeads: 1, ValueHeads: 2, ConvKernel: 1}
	st := newSSMState(cfg)
	// q=k=e0 (unit), v heads [2,4] and [6,8], beta 1/2 and 1, no decay.
	// S0=[[1,0],[2,0]], S1=[[6,0],[8,0]]; o=(S@q)/sqrt(2).
	out := ssmDeltaStep(cfg, st,
		[]float32{1, 0}, []float32{1, 0},
		[]float32{2, 4, 6, 8},
		[]float32{0.5, 1}, []float32{0, 0})
	r := float32(1 / math.Sqrt2)
	approxSSM(t, "out", out, []float32{1 * r, 2 * r, 6 * r, 8 * r}, 1e-6)
	approxSSM(t, "state", st.Delta, []float32{1, 0, 2, 0, 6, 0, 8, 0}, 1e-6)
}

func TestSSMDeltaDecayBeforeDelta(t *testing.T) {
	cfg := ssmConfig{Hidden: 2, StateSize: 2, KeyHeads: 1, ValueHeads: 1, ConvKernel: 1}
	st := newSSMState(cfg)
	copy(st.Delta, []float32{2, 0, 0, 2})
	// gate=log(1/2): S decays to I first, then delta=1*(0 - I@e0)=[-1,0]
	// erases the e0 association exactly: S=[[0,0],[0,1]], o=0.
	out := ssmDeltaStep(cfg, st,
		[]float32{1, 0}, []float32{1, 0}, []float32{0, 0},
		[]float32{1}, []float32{float32(math.Log(0.5))})
	approxSSM(t, "out", out, []float32{0, 0}, 1e-6)
	approxSSM(t, "state", st.Delta, []float32{0, 0, 0, 1}, 1e-6)
}

func TestSSMHeadPairingModulo(t *testing.T) {
	// Hk=2, Hv=4, S=1: value head h must read key head h%2.
	// k=[1,0], q=[1,2], v=[10,20,30,40], beta=1: o=[10,0,30,0].
	// Interleaved pairing h/2 would give o[1]=20 instead of 0.
	cfg := ssmConfig{Hidden: 1, StateSize: 1, KeyHeads: 2, ValueHeads: 4, ConvKernel: 1}
	st := newSSMState(cfg)
	out := ssmDeltaStep(cfg, st,
		[]float32{1, 2}, []float32{1, 0},
		[]float32{10, 20, 30, 40},
		[]float32{1, 1, 1, 1}, []float32{0, 0, 0, 0})
	approxSSM(t, "out", out, []float32{10, 0, 30, 0}, 1e-6)
}

func TestSSMConvTapOrderAndHistory(t *testing.T) {
	cfg := ssmConfig{Hidden: 1, StateSize: 1, KeyHeads: 1, ValueHeads: 1, ConvKernel: 3}
	history := []float32{10, 20, 30, 1, 2, 3} // oldest row, then previous row
	// Per channel taps [oldest, previous, current], tap-fast flat layout.
	convW := []float32{1, 2, 3, 0, 1, 0, 0, 0, 1}
	out := ssmConvStep(cfg, convW, history, []float32{100, 200, 300})
	approxSSM(t, "conv", out, []float32{silu(312), silu(2), silu(300)}, 1e-4)
	approxSSM(t, "history", history, []float32{1, 2, 3, 100, 200, 300}, 0)
}

// Tiny end-to-end layer, hand-computed. Hidden=2, S=2, Hk=Hv=1, K=1.
// x=[1,0]; q=k=[1,0] raw -> conv silu -> L2 [1,0]; v=[1,0] raw ->
// [silu(1),0]=[0.73106,0]; beta=sigmoid(0)=1/2, A=0 so no decay.
// S00 = 1/2*0.73106 = 0.36553; o=[S00/sqrt2, 0]; per-head RMSNorm of
// [a,0] is [sqrt2,0]; z=[2,0]: sigmoid gate gives sqrt2*sigmoid(2),
// silu gate (Qwen3.5) gives sqrt2*silu(2). Out = identity.
func tinySSMLayer(t *testing.T, gate ssmOutputGate) *ssmLayer {
	t.Helper()
	cfg := ssmConfig{Hidden: 2, StateSize: 2, KeyHeads: 1, ValueHeads: 1, ConvKernel: 1, OutputGate: gate}
	rows := func(vals ...float32) []float32 { // each output row is [val, 0]
		out := make([]float32, 0, 2*len(vals))
		for _, v := range vals {
			out = append(out, v, 0)
		}
		return out
	}
	w := ssmWeights{
		QKVZ:      rows(1, 0, 1, 0, 1, 0, 2, 0), // q, k, v, z
		BetaAlpha: rows(0, 0),                   // beta, alpha
		Conv1D:    []float32{1, 1, 1, 1, 1, 1},  // 6 channels, 1 tap
		DtBias:    []float32{0},
		A:         []float32{0},
		Norm:      []float32{1, 1},
		Out:       []float32{1, 0, 0, 1},
	}
	l, err := newSSMLayer(cfg, w)
	if err != nil {
		t.Fatal(err)
	}
	return l
}

func TestSSMLayerStepHandComputed(t *testing.T) {
	l := tinySSMLayer(t, ssmGateSigmoid)
	st := newSSMState(l.Cfg)
	out, err := l.Step([]float32{1, 0}, st)
	if err != nil {
		t.Fatal(err)
	}
	approxSSM(t, "out", out, []float32{float32(math.Sqrt2 * 0.880797078), 0}, 1e-6) // sqrt2*sigmoid(2)
	approxSSM(t, "state", st.Delta, []float32{0.3655293, 0, 0, 0}, 1e-6)            // silu(1)/2
	// Second identical token: delta = 1/2*(silu(1)-S00), S00 -> 0.54829.
	if _, err := l.Step([]float32{1, 0}, st); err != nil {
		t.Fatal(err)
	}
	approxSSM(t, "state2", st.Delta, []float32{0.5482939, 0, 0, 0}, 1e-6)
	if st.Steps != 2 {
		t.Fatalf("steps=%d", st.Steps)
	}
	// Clone is independent; Reset restores the fresh-sequence result.
	clone := st.Clone()
	st.Reset()
	out2, err := l.Step([]float32{1, 0}, st)
	if err != nil {
		t.Fatal(err)
	}
	approxSSM(t, "out after reset", out2, out, 0)
	approxSSM(t, "clone state", clone.Delta, []float32{0.5482939, 0, 0, 0}, 1e-6)

	l2 := tinySSMLayer(t, ssmGateSiLU)
	out3, err := l2.Step([]float32{1, 0}, newSSMState(l2.Cfg))
	if err != nil {
		t.Fatal(err)
	}
	approxSSM(t, "silu gate out", out3, []float32{float32(math.Sqrt2 * 1.76159416), 0}, 1e-6) // sqrt2*silu(2)
}

func TestSSMValidation(t *testing.T) {
	l := tinySSMLayer(t, ssmGateSigmoid)
	if _, err := l.Step([]float32{1}, newSSMState(l.Cfg)); err == nil {
		t.Fatal("short input accepted")
	}
	if _, err := l.Step([]float32{float32(math.NaN()), 0}, newSSMState(l.Cfg)); err == nil {
		t.Fatal("NaN input accepted")
	}
	if _, err := l.Step([]float32{1, 0}, nil); err == nil {
		t.Fatal("nil state accepted")
	}
	w := l.Weights
	w.A = []float32{0.5} // positive: decay exp(gate) would exceed 1
	if _, err := newSSMLayer(l.Cfg, w); err == nil || !strings.Contains(err.Error(), "ssm_a") {
		t.Fatalf("positive ssm_a err=%v", err)
	}
	w = l.Weights
	w.QKVZ = w.QKVZ[:len(w.QKVZ)-1]
	if _, err := newSSMLayer(l.Cfg, w); err == nil {
		t.Fatal("short qkvz accepted")
	}
	if err := (ssmConfig{Hidden: 2, StateSize: 2, KeyHeads: 3, ValueHeads: 4, ConvKernel: 1}).validate(); err == nil {
		t.Fatal("Hv not multiple of Hk accepted")
	}
}

func TestSSMLoadWeightsViaGetter(t *testing.T) {
	info := qwen4expSSMFixture()
	cfg, err := parseSSMConfig(info)
	if err != nil {
		t.Fatal(err)
	}
	// Getter returns correctly sized zero weights (ssm_a zeros are valid:
	// -exp(A_log) may approach 0).
	want := map[string]int{
		"blk.0.attn_qkv_gate.weight":  2048 * 12288,
		"blk.0.ssm_beta_alpha.weight": 2048 * 64,
		"blk.0.ssm_conv1d.weight":     4 * 8192,
		"blk.0.ssm_dt.bias":           32,
		"blk.0.ssm_a":                 32,
		"blk.0.ssm_norm.weight":       128,
		"blk.0.ssm_out.weight":        4096 * 2048,
	}
	get := func(name string) ([]float32, error) { return make([]float32, want[name]), nil }
	w, err := loadSSMWeights(info, cfg, 0, get)
	if err != nil {
		t.Fatal(err)
	}
	if len(w.QKVZ) != want["blk.0.attn_qkv_gate.weight"] || len(w.Out) != want["blk.0.ssm_out.weight"] {
		t.Fatal("loaded shapes wrong")
	}
	if _, err := loadSSMWeights(info, cfg, 3, get); err == nil {
		t.Fatal("attention layer loaded as SSM")
	}
}

func TestSSMGateNumerics(t *testing.T) {
	if sigmoid32(0) != 0.5 || sigmoid32(100) != 1 || sigmoid32(-100) > 1e-40 {
		t.Fatalf("sigmoid extremes %g %g %g", sigmoid32(0), sigmoid32(100), sigmoid32(-100))
	}
	if softplus32(100) != 100 || math.Abs(float64(softplus32(0)-float32(math.Ln2))) > 1e-7 {
		t.Fatalf("softplus %g %g", softplus32(100), softplus32(0))
	}
	// L2 norm: [3,4] -> [0.6,0.8] (unit L2, not unit RMS [0.849,1.131]).
	x := []float32{3, 4}
	ssmL2NormHeads(x, 1, 2, 0)
	approxSSM(t, "l2", x, []float32{0.6, 0.8}, 1e-7)
}

func TestQwen4SSMStableGPUWeights(t *testing.T) {
 cfg:=tinySSMLayer(t,ssmGateSigmoid).Cfg
 names:=ssmLayerTensors(3)
 sizes:=map[string]int{
  names[0]:cfg.Hidden*cfg.qkvzDim(),
  names[1]:cfg.Hidden*2*cfg.ValueHeads,
  names[2]:cfg.ConvKernel*cfg.convChannels(),
  names[3]:cfg.ValueHeads,names[4]:cfg.ValueHeads,names[5]:cfg.StateSize,
  names[6]:cfg.Hidden*cfg.valueDim(),
 }
 get:=func(name string)([]float32,error){return make([]float32,sizes[name]),nil}
 raw:=func(name string)(TensorInfo,[]byte,error){return TensorInfo{Name:name,Type:0},make([]byte,sizes[name]*4),nil}
 a,err:=loadSSMWeightsRaw(nil,cfg,3,get,raw,123)
 if err!=nil {t.Fatal(err)}
 b,err:=loadSSMWeightsRaw(nil,cfg,3,get,raw,123)
 if err!=nil {t.Fatal(err)}
 for i,pair:=range [][2]*weightMatrix{{a.QQKVZ,b.QQKVZ},{a.QBetaAlpha,b.QBetaAlpha},{a.QOut,b.QOut}} {
  part:=[]int{0,1,6}[i]
  want:=gpuWeightIdentity{123,3,-1,part}
  if pair[0].q==nil || pair[1].q==nil || pair[0].q.gpuIdentity!=want || pair[1].q.gpuIdentity!=want {t.Fatalf("projection %d identity not stable",i)}
 }
}
