package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"runtime/debug"
	"strings"
	"testing"
)

// glimmerFixture: hidden=4 vocab=6 heads=2 kv=1 headDim=2 inter=8,
// 4 layers with the real [SWA,SWA,SWA,global-NoPE] pattern scaled down
// (window=2), gated attention, Q/K norms, four block norms using the
// real post_ffw_norm spelling, untied head, logit_scale + softcap.
func glimmerFixture() *archFixture {
	f := newArchFixture("muse-glimmer", map[string]string{
		"muse-glimmer.block_count":                      "4",
		"muse-glimmer.attention.head_count":             "2",
		"muse-glimmer.attention.head_count_kv":          "1",
		"muse-glimmer.attention.key_length":             "2",
		"muse-glimmer.attention.layer_norm_rms_epsilon": "1e-05",
		"muse-glimmer.attention.sliding_window":         "2",
		"muse-glimmer.attention.sliding_window_pattern": "array[4] first=1",
		"muse-glimmer.rope.freq_base":                   "500000",
		"muse-glimmer.final_logit_softcapping":          "20",
		"muse-glimmer.logit_scale":                      "0.19611613",
	})
	f.info.MetadataArrays = map[string]ggufArray{
		"muse-glimmer.attention.sliding_window_pattern": {ElemType: 7, Uints: []uint64{1, 1, 1, 0}},
	}
	f.addSeq("token_embd.weight", []uint64{4, 6}, 1)
	for l := 0; l < 4; l++ {
		p := "blk." + string(rune('0'+l)) + "."
		s := float64(l*20 + 2)
		// Centered gains stored already +1-shifted: use 2 (=1+g, g=1)
		// so a double-shift bug (gain 3) changes the numbers.
		twos := []float32{2, 2, 2, 2}
		f.add(p+"attn_norm.weight", []uint64{4}, twos)
		f.add(p+"post_attention_norm.weight", []uint64{4}, twos)
		f.addSeq(p+"attn_q.weight", []uint64{4, 4}, s+1)
		f.addSeq(p+"attn_k.weight", []uint64{4, 2}, s+2)
		f.addSeq(p+"attn_v.weight", []uint64{4, 2}, s+3)
		f.addSeq(p+"attn_output.weight", []uint64{4, 4}, s+4)
		f.addSeq(p+"attn_gate.weight", []uint64{4, 4}, s+5)
		// q_norm carries qk_scale_factor absorbed (3.87), k_norm ones,
		// exactly as the real GGUF stores them.
		f.add(p+"attn_q_norm.weight", []uint64{2}, []float32{3.87, 3.87})
		f.add(p+"attn_k_norm.weight", []uint64{2}, []float32{1, 1})
		f.add(p+"ffn_norm.weight", []uint64{4}, twos)
		f.add(p+"post_ffw_norm.weight", []uint64{4}, twos)
		f.addSeq(p+"ffn_gate.weight", []uint64{4, 8}, s+6)
		f.addSeq(p+"ffn_up.weight", []uint64{4, 8}, s+7)
		f.addSeq(p+"ffn_down.weight", []uint64{8, 4}, s+8)
	}
	f.add("output_norm.weight", []uint64{4}, ones(4))
	f.addSeq("output.weight", []uint64{4, 6}, 9)
	return f
}

func TestGlimmerConfigSemantics(t *testing.T) {
	f := glimmerFixture()
	cfg, err := parseArchConfig(f.info)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Family != "glimmer" || !cfg.CenteredNorms || !cfg.EmbedNorm || !cfg.RopeInterleaved {
		t.Fatalf("cfg=%s", cfg)
	}
	if cfg.PostNormEps != 1e-8 || cfg.Eps != 1e-5 {
		t.Fatalf("eps=%g post_eps=%g", cfg.Eps, cfg.PostNormEps)
	}
	// No qk_scale_factor metadata in the real GGUF: absorbed in q_norm.
	if cfg.QKScale != 1 {
		t.Fatalf("qk_scale=%g want 1 (absorbed in attn_q_norm.weight)", cfg.QKScale)
	}
	if !approx(float64(cfg.LogitScale), 0.19611613, 1e-8) || cfg.FinalSoftcap != 20 {
		t.Fatalf("logit_scale=%g softcap=%g", cfg.LogitScale, cfg.FinalSoftcap)
	}
	wantSlide := []bool{true, true, true, false}
	for l := 0; l < 4; l++ {
		if cfg.layerSliding(l) != wantSlide[l] {
			t.Fatalf("layer %d sliding=%v want %v", l, cfg.layerSliding(l), wantSlide[l])
		}
		// RoPE on sliding layers, NoPE on the global layer.
		if cfg.layerRoPE(l) != wantSlide[l] {
			t.Fatalf("layer %d rope=%v want %v (NoPE global)", l, cfg.layerRoPE(l), wantSlide[l])
		}
		wantKV := 2
		if l == 3 {
			wantKV = 0 // global layer KV unbounded
		}
		if cfg.kvMaxForLayer(l) != wantKV {
			t.Fatalf("layer %d kvMax=%d want %d", l, cfg.kvMaxForLayer(l), wantKV)
		}
	}
}

func TestGlimmerPatternFormsAndErrors(t *testing.T) {
	// Scalar period form: P=4 -> [1,1,1,0] repeating.
	f := glimmerFixture()
	delete(f.info.MetadataArrays, "muse-glimmer.attention.sliding_window_pattern")
	f.info.Metadata["muse-glimmer.attention.sliding_window_pattern"] = "4"
	cfg, err := parseArchConfig(f.info)
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.SlidingPattern) != 4 || cfg.SlidingPattern[3] || !cfg.SlidingPattern[0] {
		t.Fatalf("period pattern=%v", cfg.SlidingPattern)
	}
	// Summary-only array (typed values lost): refuse, never guess.
	f2 := glimmerFixture()
	f2.info.MetadataArrays = nil
	if _, err := parseArchConfig(f2.info); err == nil || !strings.Contains(err.Error(), "sliding_window_pattern") {
		t.Fatalf("summary-only pattern err=%v", err)
	}
	// Length mismatch.
	f3 := glimmerFixture()
	f3.info.MetadataArrays["muse-glimmer.attention.sliding_window_pattern"] =
		ggufArray{ElemType: 7, Uints: []uint64{1, 1, 0}}
	if _, err := parseArchConfig(f3.info); err == nil || !strings.Contains(err.Error(), "3 entries") {
		t.Fatalf("len mismatch err=%v", err)
	}
	// Pattern without a window.
	f4 := glimmerFixture()
	f4.info.Metadata["muse-glimmer.attention.sliding_window"] = "0"
	if _, err := parseArchConfig(f4.info); err == nil || !strings.Contains(err.Error(), "sliding_window") {
		t.Fatalf("pattern without window err=%v", err)
	}
	// Explicit qk_scale_factor metadata is honoured (not absorbed form).
	f5 := glimmerFixture()
	f5.info.Metadata["muse-glimmer.attention.qk_scale_factor"] = "3.87"
	cfg5, err := parseArchConfig(f5.info)
	if err != nil || !approx(float64(cfg5.QKScale), 3.87, 1e-6) {
		t.Fatalf("explicit qk cfg=%s err=%v", cfg5, err)
	}
}

func TestGlimmerCenteredNormAndEps(t *testing.T) {
	x := []float32{3, 4}
	// Stored-shifted gain 2: rms=sqrt(12.5), out = x/rms*2.
	got := rmsNormCentered(x, []float32{2, 2}, 0, true)
	rms := math.Sqrt(12.5)
	for i, v := range x {
		if want := float64(v) / rms * 2; !approx(float64(got[i]), want, 1e-6) {
			t.Fatalf("shifted centered[%d]=%g want %g", i, got[i], want)
		}
	}
	// Raw g=1 must give the identical result via (1+g).
	raw := rmsNormCentered(x, []float32{1, 1}, 0, false)
	for i := range got {
		if got[i] != raw[i] {
			t.Fatalf("raw vs shifted differ: %v vs %v", raw, got)
		}
	}
	// Post-norm eps 1e-8 vs pre-norm 1e-5 matters for tiny activations.
	cfg := archConfig{Family: "glimmer", Eps: 1e-5, PostNormEps: 1e-8, CenteredNorms: true}
	tiny := []float32{1e-4, 0}
	pre := cfg.blockNorm(tiny, []float32{1, 1}, false)
	post := cfg.blockNorm(tiny, []float32{1, 1}, true)
	wantPre := 1e-4 / math.Sqrt(0.5e-8+1e-5)
	wantPost := 1e-4 / math.Sqrt(0.5e-8+1e-8)
	if !approx(float64(pre[0]), wantPre, 1e-6) || !approx(float64(post[0]), wantPost, 1e-5) {
		t.Fatalf("pre=%g want %g; post=%g want %g", pre[0], wantPre, post[0], wantPost)
	}
	if !(post[0] > pre[0]*10) {
		t.Fatalf("post eps not applied: pre=%v post=%v", pre, post)
	}
}

func TestGlimmerLogitScaleSoftcapAndRope(t *testing.T) {
	logits := []float32{100, -100, 0}
	applyLogitScaleSoftcap(logits, 0.19611613, 20)
	for i, v := range []float64{100, -100, 0} {
		want := 20 * math.Tanh(v*0.19611613/20)
		if !approx(float64(logits[i]), want, 1e-5) {
			t.Fatalf("logits[%d]=%g want %g", i, logits[i], want)
		}
	}
	// Interleaved (NORM) RoPE: pairs (0,1) angle=pos, (2,3) angle=pos/100
	// at base 10000, dim 4. Half-split would pair (0,2)/(1,3) instead.
	x := []float32{1, 0, 1, 0}
	ropeInterleavedInPlace(x, 1, 10000, 1)
	want := []float64{math.Cos(1), math.Sin(1), math.Cos(0.01), math.Sin(0.01)}
	for i := range x {
		if !approx(float64(x[i]), want[i], 1e-6) {
			t.Fatalf("rope interleaved=%v want %v", x, want)
		}
	}
	y := []float32{1, 2, 3, 4}
	ropeInterleavedInPlace(y, 0, 500000, 1)
	if y[0] != 1 || y[1] != 2 || y[2] != 3 || y[3] != 4 {
		t.Fatalf("rope pos0 not identity: %v", y)
	}
}

func TestGlimmerForwardKVPatternAndEmbedNorm(t *testing.T) {
	f := glimmerFixture()
	m, err := archModelFromTensors(f.info, f.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	kv := m.NewKV()
	var step archStep
	for pos := 0; pos < 3; pos++ {
		step, err = m.Forward(pos, pos, kv)
		if err != nil {
			t.Fatal(err)
		}
		for _, v := range step.Logits {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Abs(float64(v)) > 20 {
				t.Fatalf("logits out of softcap bounds: %v", step.Logits)
			}
		}
	}
	// post_ffw_norm must actually be wired, not silently dropped
	// (checked after Forward: resident tensors load lazily).
	if m.Layers[0].PostFFNNorm == nil || m.Layers[0].PostAttnNorm == nil {
		t.Fatal("post norms not assembled (post_ffw_norm alias broken)")
	}
	// Sliding layers capped at window=2, global NoPE layer keeps all 3.
	for l := 0; l < 3; l++ {
		if kv[l].Len() != 2 {
			t.Fatalf("sliding layer %d KV len=%d want 2", l, kv[l].Len())
		}
	}
	if kv[3].Len() != 3 {
		t.Fatalf("global layer KV len=%d want 3 (unbounded)", kv[3].Len())
	}
	// Embedding RMSNorm is scale-invariant: x10 embedding row, same logits.
	f2 := glimmerFixture()
	for i := 0; i < 4; i++ {
		f2.tensors["token_embd.weight"][i] *= 10
	}
	m2, err := archModelFromTensors(f2.info, f2.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	s1, err := m.Forward(0, 0, m.NewKV())
	if err != nil {
		t.Fatal(err)
	}
	s2, err := m2.Forward(0, 0, m2.NewKV())
	if err != nil {
		t.Fatal(err)
	}
	for i := range s1.Logits {
		if !approx(float64(s1.Logits[i]), float64(s2.Logits[i]), 1e-4) {
			t.Fatalf("embed norm not scale-invariant: %v vs %v", s1.Logits, s2.Logits)
		}
	}
}

// The real GGUF stores the pattern as a bool array; parseGGUF must keep
// it typed (MetadataArrays) plus the legacy summary string.
func TestGlimmerPatternGGUFParse(t *testing.T) {
	var buf bytes.Buffer
	w := func(v any) { _ = binary.Write(&buf, binary.LittleEndian, v) }
	str := func(s string) { w(uint64(len(s))); buf.WriteString(s) }
	buf.WriteString("GGUF")
	w(uint32(3)) // version
	w(uint64(0)) // tensors
	w(uint64(2)) // metadata
	str("general.architecture")
	w(uint32(8)) // string
	str("muse-glimmer")
	str("muse-glimmer.attention.sliding_window_pattern")
	w(uint32(9)) // array
	w(uint32(7)) // bool elements
	w(uint64(4))
	buf.Write([]byte{1, 1, 1, 0})
	info, err := parseGGUF(buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	arr, ok := info.MetadataArrays["muse-glimmer.attention.sliding_window_pattern"]
	if !ok || len(arr.Uints) != 4 || arr.Uints[3] != 0 || arr.Uints[0] != 1 {
		t.Fatalf("typed pattern=%+v ok=%v", arr, ok)
	}
	if info.Metadata["muse-glimmer.attention.sliding_window_pattern"] != "array[4] first=1" {
		t.Fatalf("summary=%q", info.Metadata["muse-glimmer.attention.sliding_window_pattern"])
	}
}

func TestNativeMemoryLimitEnv(t *testing.T) {
	defer debug.SetMemoryLimit(-1)
	t.Setenv("GOMEMLIMIT", "")
	t.Setenv("LIGHTLLAMA_MEM_LIMIT_MB", "512")
	if got := applyNativeMemoryLimit(); got != 512<<20 {
		t.Fatalf("limit=%d want %d", got, 512<<20)
	}
	t.Setenv("LIGHTLLAMA_MEM_LIMIT_MB", "bogus")
	if got := applyNativeMemoryLimit(); got != 0 {
		t.Fatalf("bogus limit=%d want 0", got)
	}
	t.Setenv("LIGHTLLAMA_MEM_LIMIT_MB", "")
	if got := applyNativeMemoryLimit(); got != 0 {
		t.Fatalf("unset limit=%d want 0", got)
	}
}

// Parallel layer fetch (remote/quantized path) loads every pending
// tensor exactly once into its own destination.
func TestLayerParallelFetch(t *testing.T) {
	l := &archLayer{}
	mats := make([]weightMatrix, 8)
	for i := range mats {
		l.pending = append(l.pending, pendingTensor{
			name: "t" + string(rune('0'+i)), mdst: &mats[i], want: 8, rows: 2, cols: 4,
		})
	}
	getRaw := func(name string) (TensorInfo, []byte, error) {
		data := make([]byte, 32)
		for i := 0; i < 8; i++ {
			binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(float32(name[1]-'0')))
		}
		return TensorInfo{Name: name, Type: 0}, data, nil
	}
	get := func(name string) ([]float32, error) { return nil, errors.New("get must not be used on raw path") }
	if err := l.ensureLoaded(get, getRaw); err != nil {
		t.Fatal(err)
	}
	for i, m := range mats {
		if !m.present() || m.rows != 2 || m.cols != 4 {
			t.Fatalf("mat %d not loaded: %+v", i, m)
		}
		out, err := m.matvec([]float32{1, 0, 0, 0}, 2, 4)
		if err != nil || out[0] != float32(i) {
			t.Fatalf("mat %d out=%v err=%v", i, out, err)
		}
	}
	l.unload()
	for i, m := range mats {
		if m.present() {
			t.Fatalf("mat %d still resident after unload", i)
		}
	}
}
