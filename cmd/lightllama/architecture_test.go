package main

import (
	"fmt"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// --- fixture builder --------------------------------------------------------

type archFixture struct {
	info    *GGUFInfo
	tensors map[string][]float32
}

func newArchFixture(arch string, meta map[string]string) *archFixture {
	m := map[string]string{"general.architecture": arch}
	for k, v := range meta {
		m[k] = v
	}
	return &archFixture{
		info:    &GGUFInfo{Metadata: m},
		tensors: map[string][]float32{},
	}
}

// add registers a tensor in the GGUF table; vals nil = table-only entry
// (expert tensors, whose values arrive via expertSource).
func (f *archFixture) add(name string, dims []uint64, vals []float32) {
	f.info.Tensors = append(f.info.Tensors, TensorInfo{Name: name, Dims: dims, Type: 0})
	if vals != nil {
		f.tensors[name] = vals
	}
}

func seqVals(n int, seed float64) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(0.6*math.Sin(seed+float64(i)*0.37) + 0.25*math.Cos(seed*2+float64(i)*0.11))
	}
	return out
}

func (f *archFixture) addSeq(name string, dims []uint64, seed float64) {
	n := 1
	for _, d := range dims {
		n *= int(d)
	}
	f.add(name, dims, seqVals(n, seed))
}

func ones(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = 1
	}
	return out
}

// denseQwenFixture: hidden=4 vocab=6 layers=2 heads=2 kv=1 headDim=2
// inter=8, QK-norms + QKV biases (Qwen3/Qwen2 mix), tied embeddings.
func denseQwenFixture() *archFixture {
	f := newArchFixture("qwen3", map[string]string{
		"qwen3.block_count":                      "2",
		"qwen3.embedding_length":                 "4",
		"qwen3.attention.head_count":             "2",
		"qwen3.attention.head_count_kv":          "1",
		"qwen3.attention.key_length":             "2",
		"qwen3.rope.freq_base":                   "10000",
		"qwen3.attention.layer_norm_rms_epsilon": "1e-06",
		"qwen3.feed_forward_length":              "8",
		"qwen3.context_length":                   "4096",
	})
	f.addSeq("token_embd.weight", []uint64{4, 6}, 1)
	for l := 0; l < 2; l++ {
		p := "blk." + string(rune('0'+l)) + "."
		s := float64(l*10 + 2)
		f.add(p+"attn_norm.weight", []uint64{4}, ones(4))
		f.addSeq(p+"attn_q.weight", []uint64{4, 4}, s+1)
		f.addSeq(p+"attn_k.weight", []uint64{4, 2}, s+2)
		f.addSeq(p+"attn_v.weight", []uint64{4, 2}, s+3)
		f.addSeq(p+"attn_output.weight", []uint64{4, 4}, s+4)
		f.addSeq(p+"attn_q.bias", []uint64{4}, s+5)
		f.addSeq(p+"attn_k.bias", []uint64{2}, s+6)
		f.addSeq(p+"attn_v.bias", []uint64{2}, s+7)
		f.add(p+"attn_q_norm.weight", []uint64{2}, []float32{1.1, 0.9})
		f.add(p+"attn_k_norm.weight", []uint64{2}, []float32{0.8, 1.2})
		f.add(p+"ffn_norm.weight", []uint64{4}, ones(4))
		f.addSeq(p+"ffn_gate.weight", []uint64{4, 8}, s+8)
		f.addSeq(p+"ffn_up.weight", []uint64{4, 8}, s+9)
		f.addSeq(p+"ffn_down.weight", []uint64{8, 4}, s+10)
	}
	f.add("output_norm.weight", []uint64{4}, ones(4))
	return f
}

// Independent reference forward for denseQwenFixture, written from the
// architecture spec (pre-norm, GQA 2/1, per-head QK-norm then half-split
// RoPE, SwiGLU, final norm, tied head) with plain loops.
func refDenseForward(f *archFixture, tokens []int) []float32 {
	T := f.tensors
	rms := func(x, w []float32) []float32 {
		var ss float64
		for _, v := range x {
			ss += float64(v * v)
		}
		scale := 1 / math.Sqrt(ss/float64(len(x))+1e-6)
		out := make([]float32, len(x))
		for i := range x {
			out[i] = float32(float64(x[i]) * scale * float64(w[i]))
		}
		return out
	}
	mv := func(w, x []float32, rows, cols int) []float32 {
		out := make([]float32, rows)
		for r := 0; r < rows; r++ {
			var s float64
			for c := 0; c < cols; c++ {
				s += float64(w[r*cols+c] * x[c])
			}
			out[r] = float32(s)
		}
		return out
	}
	rope2 := func(x []float32, pos int) []float32 {
		// headDim=2, half-split: pair (0,1), freq = base^0 = 1.
		c, s := float32(math.Cos(float64(pos))), float32(math.Sin(float64(pos)))
		return []float32{x[0]*c - x[1]*s, x[0]*s + x[1]*c}
	}
	type kvEntry struct{ k, v []float32 }
	kvs := make([][]kvEntry, 2)
	var logits []float32
	for pos, token := range tokens {
		x := append([]float32(nil), T["token_embd.weight"][token*4:(token+1)*4]...)
		for l := 0; l < 2; l++ {
			p := "blk." + string(rune('0'+l)) + "."
			h := rms(x, T[p+"attn_norm.weight"])
			q := mv(T[p+"attn_q.weight"], h, 4, 4)
			k := mv(T[p+"attn_k.weight"], h, 2, 4)
			v := mv(T[p+"attn_v.weight"], h, 2, 4)
			for i := range q {
				q[i] += T[p+"attn_q.bias"][i]
			}
			for i := range k {
				k[i] += T[p+"attn_k.bias"][i]
				v[i] += T[p+"attn_v.bias"][i]
			}
			for head := 0; head < 2; head++ {
				copy(q[head*2:(head+1)*2], rope2(rms(q[head*2:(head+1)*2], T[p+"attn_q_norm.weight"]), pos))
			}
			k = rope2(rms(k, T[p+"attn_k_norm.weight"]), pos)
			kvs[l] = append(kvs[l], kvEntry{k, v})
			attn := make([]float32, 4)
			for head := 0; head < 2; head++ {
				scores := make([]float64, len(kvs[l]))
				maxv := math.Inf(-1)
				for i, e := range kvs[l] {
					scores[i] = (float64(q[head*2]*e.k[0]) + float64(q[head*2+1]*e.k[1])) / math.Sqrt2
					maxv = math.Max(maxv, scores[i])
				}
				var sum float64
				for i := range scores {
					scores[i] = math.Exp(scores[i] - maxv)
					sum += scores[i]
				}
				for i, e := range kvs[l] {
					w := float32(scores[i] / sum)
					attn[head*2] += w * e.v[0]
					attn[head*2+1] += w * e.v[1]
				}
			}
			out := mv(T[p+"attn_output.weight"], attn, 4, 4)
			for i := range x {
				x[i] += out[i]
			}
			h = rms(x, T[p+"ffn_norm.weight"])
			g := mv(T[p+"ffn_gate.weight"], h, 8, 4)
			u := mv(T[p+"ffn_up.weight"], h, 8, 4)
			mid := make([]float32, 8)
			for i := range mid {
				mid[i] = float32(float64(g[i])/(1+math.Exp(-float64(g[i])))) * u[i]
			}
			down := mv(T[p+"ffn_down.weight"], mid, 4, 8)
			for i := range x {
				x[i] += down[i]
			}
		}
		logits = mv(T["token_embd.weight"], rms(x, T["output_norm.weight"]), 6, 4)
	}
	return logits
}

func TestArchDenseQwenForwardMatchesReference(t *testing.T) {
	f := denseQwenFixture()
	m, err := archModelFromTensors(f.info, f.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	if m.Cfg.Family != "qwen" || !m.Cfg.Tied || m.Cfg.NHead != 2 || m.Cfg.NKVHead != 1 || m.Cfg.HeadDim != 2 {
		t.Fatalf("cfg=%s", m.Cfg)
	}
	kv := m.NewKV()
	var step archStep
	for pos, token := range []int{3, 1} {
		step, err = m.Forward(token, pos, kv)
		if err != nil {
			t.Fatal(err)
		}
		want := refDenseForward(f, []int{3, 1}[:pos+1])
		if len(step.Logits) != 6 {
			t.Fatalf("logits=%v", step.Logits)
		}
		for i := range want {
			if !approx(float64(step.Logits[i]), float64(want[i]), 1e-5) {
				t.Fatalf("pos %d logits=%v want %v", pos, step.Logits, want)
			}
		}
		if step.Choices[0] != nil || step.Stats.Slices != 0 {
			t.Fatalf("dense layer choices/stats=%v %+v", step.Choices, step.Stats)
		}
	}
	if kv[0].Len() != 2 || kv[1].Len() != 2 {
		t.Fatalf("kv lens %d %d", kv[0].Len(), kv[1].Len())
	}
}

// moeFixture builds a 1-layer MoE model with Wo=0 so the residual after
// attention is exactly the embedding row: FFN wiring is then checkable by
// hand. hidden=4 vocab=6 heads=2 kv=1 headDim=2 experts=4.
func moeFixture(arch string, meta map[string]string, router, bias []float32, sharedGate []float32, sharedGateDims []uint64) *archFixture {
	f := newArchFixture(arch, meta)
	embd := make([]float32, 24)
	embd[0], embd[1] = 1, 1 // token 0 = [1 1 0 0]
	f.add("token_embd.weight", []uint64{4, 6}, embd)
	p := "blk.0."
	f.add(p+"attn_norm.weight", []uint64{4}, ones(4))
	f.addSeq(p+"attn_q.weight", []uint64{4, 4}, 3)
	f.addSeq(p+"attn_k.weight", []uint64{4, 2}, 4)
	f.addSeq(p+"attn_v.weight", []uint64{4, 2}, 5)
	f.add(p+"attn_output.weight", []uint64{4, 4}, make([]float32, 16))
	f.add(p+"ffn_norm.weight", []uint64{4}, ones(4))
	f.add(p+"ffn_gate_inp.weight", []uint64{4, 4}, router)
	if bias != nil {
		f.add(p+"exp_probs_b.bias", []uint64{4}, bias)
	}
	for _, suffix := range []string{"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"} {
		f.add(p+suffix, []uint64{4, 4, 4}, nil) // table-only: values via source
	}
	ident := []float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}
	f.add(p+"ffn_gate_shexp.weight", []uint64{4, 4}, ident)
	f.add(p+"ffn_up_shexp.weight", []uint64{4, 4}, ident)
	f.add(p+"ffn_down_shexp.weight", []uint64{4, 4}, ident)
	if sharedGate != nil {
		f.add(p+"ffn_gate_inp_shexp.weight", sharedGateDims, sharedGate)
	}
	f.add("output_norm.weight", []uint64{4}, ones(4))
	return f
}

func moeMeta(arch string, extra map[string]string) map[string]string {
	m := map[string]string{
		arch + ".block_count":                      "1",
		arch + ".attention.head_count":             "2",
		arch + ".attention.head_count_kv":          "1",
		arch + ".attention.key_length":             "2",
		arch + ".attention.layer_norm_rms_epsilon": "1e-06",
		arch + ".expert_count":                     "4",
		arch + ".expert_used_count":                "2",
	}
	for k, v := range extra {
		m[k] = v
	}
	return m
}

// Expert e: gate=(e+1)I, up=I, down=I, inter=hidden=4.
func moeExpertSource(fetched *[]int) expertSource {
	var mu sync.Mutex // moeForwardLogits fetches experts concurrently
	return func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		mu.Lock()
		*fetched = append(*fetched, expert)
		mu.Unlock()
		gate := make([]float32, 16)
		ident := make([]float32, 16)
		for i := 0; i < 4; i++ {
			gate[i*4+i] = float32(expert + 1)
			ident[i*4+i] = 1
		}
		return expertFFNWeights{Gate: gate, Up: ident, Down: ident, Hidden: 4, Inter: 4},
			fetchStats{Bytes: 30, Slices: 3, CacheMisses: 3}, nil
	}
}

func silu64(v float64) float64 { return v / (1 + math.Exp(-v)) }

// Qwen MoE: softmax router, renorm, gated shared expert ([hidden] gate).
func TestArchQwenMoEForward(t *testing.T) {
	router := []float32{
		2, 0, 0, 0, // expert 0
		0, 2, 0, 0, // expert 1
		0, 0, 0.1, 0,
		0, 0, 0, 0,
	}
	f := moeFixture("qwen3moe", moeMeta("qwen3moe", nil), router, nil,
		[]float32{0.5, 0, 0, 0}, []uint64{4})
	var fetched []int
	m, err := archModelFromTensors(f.info, f.tensors, moeExpertSource(&fetched))
	if err != nil {
		t.Fatal(err)
	}
	if m.Cfg.RouterMode != "softmax" || !m.Cfg.RouterRenorm {
		t.Fatalf("cfg=%s", m.Cfg)
	}
	step, err := m.Forward(0, 0, m.NewKV())
	if err != nil {
		t.Fatal(err)
	}
	// h = rmsNorm([1 1 0 0]) = [sqrt2 sqrt2 0 0]; router logits tie
	// experts 0/1 -> renorm weights 0.5/0.5.
	ch := step.Choices[0]
	if len(ch) != 2 || ch[0].Expert != 0 || ch[1].Expert != 1 ||
		!approx(float64(ch[0].Weight), 0.5, 1e-6) || !approx(float64(ch[1].Weight), 0.5, 1e-6) {
		t.Fatalf("choices=%v", ch)
	}
	if len(fetched) != 2 || step.Stats.Bytes != 60 || step.Stats.Slices != 6 {
		t.Fatalf("fetched=%v stats=%+v", fetched, step.Stats)
	}
	h := math.Sqrt2
	sharedW := 1 / (1 + math.Exp(-0.5*h)) // sigmoid(sharedGate . h)
	// Per coordinate i in {0,1}: x=1, experts silu(1*h)*h and silu(2h)*h,
	// shared silu(h)*h gated. Coordinates 2,3 stay 0.
	want := 1 + 0.5*silu64(h)*h + 0.5*silu64(2*h)*h + sharedW*silu64(h)*h
	for i, w := range []float64{want, want, 0, 0} {
		if !approx(float64(step.Hidden[i]), w, 1e-5) {
			t.Fatalf("hidden=%v want[%d]=%f", step.Hidden, i, w)
		}
	}
}

// Shared gate stored as [hidden 1] assembles and runs identically.
func TestArchSharedGateDimsVariant(t *testing.T) {
	router := []float32{2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0.1, 0, 0, 0, 0, 0}
	f := moeFixture("qwen3moe", moeMeta("qwen3moe", nil), router, nil,
		[]float32{0.5, 0, 0, 0}, []uint64{4, 1})
	var fetched []int
	m, err := archModelFromTensors(f.info, f.tensors, moeExpertSource(&fetched))
	if err != nil {
		t.Fatal(err)
	}
	step, err := m.Forward(0, 0, m.NewKV())
	if err != nil {
		t.Fatal(err)
	}
	h := math.Sqrt2
	sharedW := 1 / (1 + math.Exp(-0.5*h))
	want := 1 + 0.5*silu64(h)*h + 0.5*silu64(2*h)*h + sharedW*silu64(h)*h
	if !approx(float64(step.Hidden[0]), want, 1e-5) {
		t.Fatalf("hidden=%v want[0]=%f", step.Hidden, want)
	}
}

// DeepSeek MoE: sigmoid router, exp_probs_b bias drives selection,
// expert_weights_scale, ungated shared expert with [hidden 1] gate absent.
func TestArchDeepSeekMoEForward(t *testing.T) {
	router := make([]float32, 16) // all logits 0 -> sigmoid 0.5 each
	f := moeFixture("deepseek2", moeMeta("deepseek2", map[string]string{
		"deepseek2.expert_weights_scale":      "2.5",
		"deepseek2.expert_shared_count":       "1",
		"deepseek2.leading_dense_block_count": "1",
		"deepseek2.expert_gating_func":        "2",
	}), router, []float32{0, 0, 0, 1}, nil, nil)
	var fetched []int
	m, err := archModelFromTensors(f.info, f.tensors, moeExpertSource(&fetched))
	if err != nil {
		t.Fatal(err)
	}
	if m.Cfg.Family != "deepseek" || m.Cfg.RouterMode != "sigmoid" ||
		m.Cfg.RouterScale != 2.5 || m.Cfg.LeadingDense != 1 || m.Cfg.SharedExperts != 1 {
		t.Fatalf("cfg=%s", m.Cfg)
	}
	step, err := m.Forward(0, 0, m.NewKV())
	if err != nil {
		t.Fatal(err)
	}
	// Selection: bias puts expert 3 first, tie among rest -> expert 0.
	// Weights: sigmoid(0)=0.5, renorm 0.5, scale 2.5 -> 1.25 each.
	ch := step.Choices[0]
	if len(ch) != 2 || ch[0].Expert != 3 || ch[1].Expert != 0 ||
		!approx(float64(ch[0].Weight), 1.25, 1e-6) || !approx(float64(ch[1].Weight), 1.25, 1e-6) {
		t.Fatalf("choices=%v", ch)
	}
	h := math.Sqrt2
	// Experts 3 (gate 4I) and 0 (gate 1I), shared ungated (gate 1I).
	want := 1 + 1.25*silu64(4*h)*h + 1.25*silu64(h)*h + silu64(h)*h
	for i, w := range []float64{want, want, 0, 0} {
		if !approx(float64(step.Hidden[i]), w, 1e-4) { // eps in rmsNorm, |want|~14.6
			t.Fatalf("hidden=%v want[%d]=%f", step.Hidden, i, w)
		}
	}
}

// Glimmer-style generic: post-attention/post-FFN norms, untied head,
// sliding window, embedding scale — all presence/metadata driven.
func TestArchGlimmerGenericForward(t *testing.T) {
	f := newArchFixture("glimmer", map[string]string{
		"glimmer.block_count":                      "1",
		"glimmer.attention.head_count":             "2",
		"glimmer.attention.head_count_kv":          "1",
		"glimmer.attention.key_length":             "2",
		"glimmer.attention.layer_norm_rms_epsilon": "1e-05",
		"glimmer.attention.sliding_window":         "2",
		"glimmer.embedding_scale":                  "2",
	})
	f.addSeq("token_embd.weight", []uint64{4, 6}, 1)
	p := "blk.0."
	f.add(p+"attn_norm.weight", []uint64{4}, ones(4))
	f.add(p+"post_attention_norm.weight", []uint64{4}, ones(4))
	f.addSeq(p+"attn_q.weight", []uint64{4, 4}, 2)
	f.addSeq(p+"attn_k.weight", []uint64{4, 2}, 3)
	f.addSeq(p+"attn_v.weight", []uint64{4, 2}, 4)
	f.addSeq(p+"attn_output.weight", []uint64{4, 4}, 5)
	f.add(p+"ffn_norm.weight", []uint64{4}, ones(4))
	f.add(p+"post_ffn_norm.weight", []uint64{4}, ones(4))
	f.addSeq(p+"ffn_gate.weight", []uint64{4, 8}, 6)
	f.addSeq(p+"ffn_up.weight", []uint64{4, 8}, 7)
	f.addSeq(p+"ffn_down.weight", []uint64{8, 4}, 8)
	f.add("output_norm.weight", []uint64{4}, ones(4))
	f.addSeq("output.weight", []uint64{4, 6}, 9)

	m, err := archModelFromTensors(f.info, f.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	if m.Cfg.Family != "glimmer" || m.Cfg.Tied || m.Cfg.SlidingWindow != 2 || m.Cfg.EmbedScale != 2 {
		t.Fatalf("cfg=%s", m.Cfg)
	}
	kv := m.NewKV()
	for pos := 0; pos < 3; pos++ {
		step, err := m.Forward(pos, pos, kv)
		if err != nil {
			t.Fatal(err)
		}
		if len(step.Logits) != 6 {
			t.Fatalf("logits=%v", step.Logits)
		}
		for _, v := range step.Logits {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("non-finite logits %v", step.Logits)
			}
		}
	}
	if kv[0].Len() != 2 {
		t.Fatalf("sliding window KV len=%d want 2", kv[0].Len())
	}
}

func TestArchConfigDefaultsAndOverrides(t *testing.T) {
	// Qwen2-MoE default: softmax without renorm; metadata overrides.
	f := moeFixture("qwen2moe", moeMeta("qwen2moe", nil), make([]float32, 16), nil, nil, nil)
	cfg, err := parseArchConfig(f.info)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.RouterMode != "softmax" || cfg.RouterRenorm {
		t.Fatalf("qwen2moe cfg=%s", cfg)
	}
	f.info.Metadata["qwen2moe.expert_weights_norm"] = "1"
	cfg, err = parseArchConfig(f.info)
	if err != nil || !cfg.RouterRenorm {
		t.Fatalf("override cfg=%s err=%v", cfg, err)
	}
	// exp_probs_b without gating-func metadata forces sigmoid.
	f2 := moeFixture("qwen3moe", moeMeta("qwen3moe", nil), make([]float32, 16),
		[]float32{0, 0, 0, 0}, nil, nil)
	var fetched []int
	m, err := archModelFromTensors(f2.info, f2.tensors, moeExpertSource(&fetched))
	if err != nil {
		t.Fatal(err)
	}
	if m.Layers[0].RouterCfg.Mode != "sigmoid" {
		t.Fatalf("router mode=%q want sigmoid (exp_probs_b present)", m.Layers[0].RouterCfg.Mode)
	}
}

func TestArchAssemblyErrors(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(f *archFixture)
		want   string
	}{
		{"MLA", func(f *archFixture) {
			f.add("blk.0.attn_kv_a_mqa.weight", []uint64{4, 8}, nil)
		}, "MLA"},
		{"split GGUF", func(f *archFixture) {
			f.info.Metadata["qwen3.block_count"] = "4"
		}, "split GGUF"},
		{"yarn", func(f *archFixture) {
			f.info.Metadata["qwen3.rope.scaling.type"] = "yarn"
			f.info.Metadata["qwen3.rope.scaling.factor"] = "4"
		}, "not implemented"},
		{"missing attn_v", func(f *archFixture) {
			for i, tn := range f.info.Tensors {
				if tn.Name == "blk.1.attn_v.weight" {
					f.info.Tensors = append(f.info.Tensors[:i], f.info.Tensors[i+1:]...)
				}
			}
		}, "blk.1.attn_v.weight"},
		{"shape mismatch", func(f *archFixture) {
			for i, tn := range f.info.Tensors {
				if tn.Name == "blk.1.attn_q.weight" { // blk.0 feeds head derivation
					f.info.Tensors[i].Dims = []uint64{4, 6}
				}
			}
		}, "blk.1.attn_q.weight dims"},
	}
	for _, tc := range cases {
		f := denseQwenFixture()
		tc.mutate(f)
		if _, err := archModelFromTensors(f.info, f.tensors, nil); err == nil ||
			!strings.Contains(err.Error(), tc.want) {
			t.Fatalf("%s: err=%v want containing %q", tc.name, err, tc.want)
		}
	}
	// MoE without expert source, and MoE without top-k metadata.
	f := moeFixture("qwen3moe", moeMeta("qwen3moe", nil), make([]float32, 16), nil, nil, nil)
	if _, err := archModelFromTensors(f.info, f.tensors, nil); err == nil ||
		!strings.Contains(err.Error(), "no expert source") {
		t.Fatalf("moe no source err=%v", err)
	}
	delete(f.info.Metadata, "qwen3moe.expert_used_count")
	if _, err := parseArchConfig(f.info); err == nil ||
		!strings.Contains(err.Error(), "expert_used_count") {
		t.Fatalf("moe no topk err=%v", err)
	}
	// Lazy resident load: tensor in table but absent from weight map
	// surfaces at Forward, naming the tensor.
	f2 := denseQwenFixture()
	delete(f2.tensors, "blk.0.attn_q.weight")
	m, err := archModelFromTensors(f2.info, f2.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Forward(0, 0, m.NewKV()); err == nil ||
		!strings.Contains(err.Error(), "blk.0.attn_q.weight") {
		t.Fatalf("lazy load err=%v", err)
	}
	if _, err := m.Forward(99, 0, m.NewKV()); err == nil {
		t.Fatal("token out of vocab accepted")
	}
	if _, err := m.Forward(0, 0, nil); err == nil {
		t.Fatal("nil KV accepted")
	}
}

// Linear RoPE scaling factor 2 at pos 2 == unscaled at pos 1.
func TestArchLinearRopeScaling(t *testing.T) {
	plain := denseQwenFixture()
	scaled := denseQwenFixture()
	scaled.info.Metadata["qwen3.rope.scaling.type"] = "linear"
	scaled.info.Metadata["qwen3.rope.scaling.factor"] = "2"
	mp, err := archModelFromTensors(plain.info, plain.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	ms, err := archModelFromTensors(scaled.info, scaled.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	sp, err := mp.Forward(3, 1, mp.NewKV())
	if err != nil {
		t.Fatal(err)
	}
	ss, err := ms.Forward(3, 2, ms.NewKV())
	if err != nil {
		t.Fatal(err)
	}
	for i := range sp.Logits {
		if !approx(float64(ss.Logits[i]), float64(sp.Logits[i]), 1e-5) {
			t.Fatalf("scaled logits=%v plain=%v", ss.Logits, sp.Logits)
		}
	}
}

func TestArchGenerateGreedyEOS(t *testing.T) {
	f := newArchFixture("qwen3", map[string]string{
		"qwen3.block_count":                      "1",
		"qwen3.attention.head_count":             "2",
		"qwen3.attention.head_count_kv":          "1",
		"qwen3.attention.key_length":             "2",
		"qwen3.attention.layer_norm_rms_epsilon": "1e-06",
	})
	embd := []float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}
	f.add("token_embd.weight", []uint64{4, 4}, embd)
	p := "blk.0."
	f.add(p+"attn_norm.weight", []uint64{4}, ones(4))
	f.add(p+"attn_q.weight", []uint64{4, 4}, make([]float32, 16))
	f.add(p+"attn_k.weight", []uint64{4, 2}, make([]float32, 8))
	f.add(p+"attn_v.weight", []uint64{4, 2}, make([]float32, 8))
	f.add(p+"attn_output.weight", []uint64{4, 4}, make([]float32, 16))
	f.add(p+"ffn_norm.weight", []uint64{4}, ones(4))
	f.add(p+"ffn_gate.weight", []uint64{4, 4}, make([]float32, 16))
	f.add(p+"ffn_up.weight", []uint64{4, 4}, make([]float32, 16))
	f.add(p+"ffn_down.weight", []uint64{4, 4}, make([]float32, 16))
	f.add("output_norm.weight", []uint64{4}, ones(4))
	// Untied head: token 0 -> argmax 3, token 3 -> argmax 2 (EOS).
	head := make([]float32, 16)
	head[3*4+0] = 1
	head[2*4+3] = 1
	f.add("output.weight", []uint64{4, 4}, head)

	m, err := archModelFromTensors(f.info, f.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	got, stats, err := m.Generate([]int{0}, 8, SamplerConfig{Temperature: 0, RepeatPenalty: 1}, []int{2}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0] != 3 || stats.Slices != 0 {
		t.Fatalf("generated=%v stats=%+v", got, stats)
	}
	if _, _, err := m.Generate(nil, 4, SamplerConfig{}, nil, nil); err == nil {
		t.Fatal("empty prompt accepted")
	}
}

func TestChunkedLMHeadAndRowBytes(t *testing.T) {
	hidden, vocab := 4, 10
	w := seqVals(vocab*hidden, 7)
	h := seqVals(hidden, 3)
	fetch := func(start, count int) ([]float32, error) {
		return w[start*hidden : (start+count)*hidden], nil
	}
	got, err := chunkedLMHead(h, vocab, hidden, 3, fetch)
	if err != nil {
		t.Fatal(err)
	}
	want := matvec(w, h, vocab, hidden)
	for i := range want {
		if !approx(float64(got[i]), float64(want[i]), 1e-6) {
			t.Fatalf("chunked=%v want=%v", got, want)
		}
	}
	cases := []struct {
		typ    uint32
		hidden int
		bytes  int64
		ok     bool
	}{
		{12, 2048, 1152, true}, // Q4_K row: 8 blocks x 144
		{12, 100, 0, false},    // not block-aligned
		{0, 7, 28, true},       // F32 always aligned
		{19, 2048, 400, true},  // IQ1_S geometry known (dequant is not)
		{99, 2048, 0, false},   // unknown type
	}
	for _, tc := range cases {
		b, ok := tensorRowBytes(TensorInfo{Type: tc.typ}, tc.hidden)
		if b != tc.bytes || ok != tc.ok {
			t.Fatalf("type %d hidden %d: (%d,%v) want (%d,%v)", tc.typ, tc.hidden, b, ok, tc.bytes, tc.ok)
		}
	}
}

// loadArchModel maps without I/O; IQ embedding geometry is validated.
func TestLoadArchModelMappingOnly(t *testing.T) {
	f := denseQwenFixture()
	m, err := loadArchModel(Model{Name: "x", Repo: "r", File: "f.gguf"}, f.info)
	if err != nil {
		t.Fatal(err)
	}
	if m.Cfg.Layers != 2 || m.Experts != nil {
		t.Fatalf("cfg=%s experts=%v", m.Cfg, m.Experts)
	}
	for i, tn := range f.info.Tensors {
		if tn.Name == "token_embd.weight" {
			f.info.Tensors[i].Type = 19 // IQ1_S, dims must stay block-multiple
			f.info.Tensors[i].Dims = []uint64{256, 6}
		}
	}
	if _, err := loadArchModel(Model{Name: "x", Repo: "r", File: "f.gguf"}, f.info); err == nil ||
		!strings.Contains(err.Error(), "dims") {
		t.Fatalf("IQ embedding err=%v", err)
	}
}

// Parallel chunked LM head: chunks fetch concurrently, logits are
// exact vs the serial matvec, worker count is memory-bounded, and
// the first error by chunk order wins.
func TestChunkedLMHeadParallelExact(t *testing.T) {
	hidden, vocab, chunk := 8, 400, 10
	w := seqVals(vocab*hidden, 11)
	h := seqVals(hidden, 3)
	var inFlight, maxInFlight atomic.Int32
	fetch := func(start, count int) ([]float32, error) {
		n := inFlight.Add(1)
		for {
			m := maxInFlight.Load()
			if n <= m || maxInFlight.CompareAndSwap(m, n) {
				break
			}
		}
		time.Sleep(2 * time.Millisecond)
		inFlight.Add(-1)
		return w[start*hidden : (start+count)*hidden], nil
	}
	got, err := chunkedLMHead(h, vocab, hidden, chunk, fetch)
	if err != nil {
		t.Fatal(err)
	}
	want := matvec(w, h, vocab, hidden)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("logit %d = %v, want exact %v", i, got[i], want[i])
		}
	}
	if maxInFlight.Load() < 2 {
		t.Fatalf("head chunks never overlapped: max in flight %d", maxInFlight.Load())
	}
	if got := lmHeadChunkWorkers(64<<20, 100); got != 1 {
		t.Fatalf("64MiB chunk workers=%d, want 1", got)
	}
	if got := lmHeadChunkWorkers(8<<20, 100); got > 8 {
		t.Fatalf("8MiB chunk workers=%d, want <=8 (64MiB bound)", got)
	}
	bad := func(start, count int) ([]float32, error) {
		if start == 20 || start == 30 {
			return nil, fmt.Errorf("chunk %d boom", start)
		}
		return w[start*hidden : (start+count)*hidden], nil
	}
	if _, err := chunkedLMHead(h, vocab, hidden, chunk, bad); err == nil ||
		!strings.Contains(err.Error(), "chunk 20") {
		t.Fatalf("error=%v, want first chunk error (20)", err)
	}
}

// Route-time hook: recordChoices/prefetchNext scheduling fires
// before the first expert fetch, not after the MoE block.
func TestArchRouteHookBeforeExpertFetch(t *testing.T) {
	router := []float32{2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0.1, 0, 0, 0, 0, 0}
	f := moeFixture("qwen3moe", moeMeta("qwen3moe", nil), router, nil, nil, nil)
	var fetched []int
	m, err := archModelFromTensors(f.info, f.tensors, moeExpertSource(&fetched))
	if err != nil {
		t.Fatal(err)
	}
	var mu sync.Mutex
	var order []string
	inner := m.Experts
	m.Experts = func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		mu.Lock()
		order = append(order, "fetch")
		mu.Unlock()
		return inner(layer, expert)
	}
	// 1-layer fixture: last-layer path records choices.
	m.recordChoices = func(layer int, choices []ExpertChoice) {
		mu.Lock()
		order = append(order, "route")
		mu.Unlock()
	}
	if _, err := m.Forward(0, 0, m.NewKV()); err != nil {
		t.Fatal(err)
	}
	if len(order) == 0 || order[0] != "route" {
		t.Fatalf("order=%v, want route hook before any expert fetch", order)
	}
}

// Prefill embeddings dedupe repeated tokens to one row fetch and
// match sequential Forward logits exactly.
func TestArchPrefillEmbeddingDedupe(t *testing.T) {
	f := denseQwenFixture()
	m, err := archModelFromTensors(f.info, f.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	var mu sync.Mutex
	calls := map[int]int{}
	inner := m.embedRow
	m.embedRow = func(token int) ([]float32, error) {
		mu.Lock()
		calls[token]++
		mu.Unlock()
		return inner(token)
	}
	prompt := []int{3, 1, 3, 3, 1, 2}
	step, err := m.prefillBatch(prompt, m.NewKV(), false, time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if len(calls) != 3 {
		t.Fatalf("embedRow calls=%v, want 3 distinct tokens", calls)
	}
	for token, n := range calls {
		if n != 1 {
			t.Fatalf("token %d fetched %d times, want 1", token, n)
		}
	}
	m2, err := archModelFromTensors(f.info, f.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	kv := m2.NewKV()
	var want archStep
	for pos, token := range prompt {
		want, err = m2.forward(token, pos, kv, pos == len(prompt)-1)
		if err != nil {
			t.Fatal(err)
		}
	}
	for i := range want.Logits {
		if step.Logits[i] != want.Logits[i] {
			t.Fatalf("logit %d prefill=%v sequential=%v, want exact", i, step.Logits[i], want.Logits[i])
		}
	}
}

// BenchmarkChunkedLMHeadFetchLatency simulates cold-head chunk
// fetch latency (1ms/chunk, 64 chunks): compare
// LIGHTLLAMA_FETCH_PARALLEL=1 (old one-ahead pipeline) vs default.
func BenchmarkChunkedLMHeadFetchLatency(b *testing.B) {
	hidden, vocab := 512, 65536
	w := seqVals(vocab*hidden, 5)
	h := seqVals(hidden, 3)
	fetch := func(start, count int) ([]float32, error) {
		time.Sleep(time.Millisecond)
		return w[start*hidden : (start+count)*hidden], nil
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := chunkedLMHead(h, vocab, hidden, lmHeadChunkRows, fetch); err != nil {
			b.Fatal(err)
		}
	}
}
