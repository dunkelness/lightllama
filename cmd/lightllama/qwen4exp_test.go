package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// --- typed metadata arrays --------------------------------------------------

func ggufArrayTestBytes(t *testing.T, truncate bool) []byte {
	t.Helper()
	var buf bytes.Buffer
	w := func(v any) {
		if err := binary.Write(&buf, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	str := func(s string) { w(uint64(len(s))); buf.WriteString(s) }
	buf.WriteString("GGUF")
	w(uint32(3))
	w(uint64(0)) // tensors
	w(uint64(6)) // metadata
	str("general.architecture")
	w(uint32(8))
	str("qwen4exp")
	// uint64 array: PLE multipliers, incl. a value past int64/float64 exactness.
	str("qwen4exp.ple.layer_multipliers")
	w(uint32(9))
	w(uint32(10)) // uint64 elements
	w(uint64(3))
	w(uint64(23703573157769))
	w(uint64(math.MaxUint64 - 1))
	w(uint64(42))
	// int32 per-layer array.
	str("qwen4exp.attention.recurrent_layers")
	w(uint32(9))
	w(uint32(5))
	w(uint64(4))
	for _, v := range []int32{1, 1, 0, -1} {
		w(v)
	}
	// bool array.
	str("qwen4exp.flags")
	w(uint32(9))
	w(uint32(7))
	w(uint64(3))
	buf.Write([]byte{1, 0, 1})
	// float32 array.
	str("qwen4exp.scales")
	w(uint32(9))
	w(uint32(6))
	w(uint64(2))
	w(math.Float32bits(0.5))
	w(math.Float32bits(-2.25))
	// string array.
	str("general.tags")
	w(uint32(9))
	w(uint32(8))
	w(uint64(2))
	str("unsloth")
	str("qwen4")
	data := buf.Bytes()
	if truncate {
		data = data[:len(data)-3] // cut inside the last string
	}
	return data
}

func TestGGUFTypedMetadataArrays(t *testing.T) {
	info, err := parseGGUF(ggufArrayTestBytes(t, false))
	if err != nil {
		t.Fatal(err)
	}
	mults, ok, err := metadataArrayUints(info, "qwen4exp", ".ple.layer_multipliers")
	if err != nil || !ok {
		t.Fatalf("multipliers ok=%v err=%v", ok, err)
	}
	want := []uint64{23703573157769, math.MaxUint64 - 1, 42}
	if !slices.Equal(mults, want) {
		t.Fatalf("multipliers=%v want %v (uint64 must survive exactly)", mults, want)
	}
	if info.Metadata["qwen4exp.ple.layer_multipliers"] != "array[3] first=23703573157769" {
		t.Fatalf("summary=%q", info.Metadata["qwen4exp.ple.layer_multipliers"])
	}
	rec, ok, err := metadataArrayInts(info, "qwen4exp", ".attention.recurrent_layers")
	if err != nil || !ok || !slices.Equal(rec, []int64{1, 1, 0, -1}) {
		t.Fatalf("recurrent=%v ok=%v err=%v", rec, ok, err)
	}
	if _, _, err := metadataArrayUints(info, "qwen4exp", ".attention.recurrent_layers"); err == nil {
		t.Fatal("negative int32 array accepted as uints")
	}
	if _, _, err := metadataArrayInts(info, "qwen4exp", ".ple.layer_multipliers"); err == nil {
		t.Fatal("overflowing uint64 array accepted as ints")
	}
	flags := info.MetadataArrays["qwen4exp.flags"]
	if !slices.Equal(flags.Uints, []uint64{1, 0, 1}) {
		t.Fatalf("bool array=%v", flags)
	}
	scales := info.MetadataArrays["qwen4exp.scales"]
	if !slices.Equal(scales.Floats, []float64{0.5, -2.25}) {
		t.Fatalf("float array=%v", scales)
	}
	tags := info.MetadataArrays["general.tags"]
	if !slices.Equal(tags.Strings, []string{"unsloth", "qwen4"}) {
		t.Fatalf("string array=%v", tags)
	}
	// A header cut inside an array is truncation (fetch more), not corruption.
	if _, err := parseGGUF(ggufArrayTestBytes(t, true)); !errors.Is(err, errTruncatedGGUF) {
		t.Fatalf("truncated array err=%v, want errTruncatedGGUF", err)
	}
}

func TestShardMergeTypedArrays(t *testing.T) {
	mk := func(mult uint64) *GGUFInfo {
		return &GGUFInfo{
			Version: 3, TensorCount: 1,
			Metadata: map[string]string{"general.architecture": "qwen4exp"},
			MetadataArrays: map[string]ggufArray{
				"qwen4exp.ple.layer_multipliers": {ElemType: 10, Uints: []uint64{mult, 7}},
			},
			Tensors: []TensorInfo{{Name: "token_embd.weight", Dims: []uint64{8, 16}}},
		}
	}
	m := Model{Name: "qwen4:35b-a3b", Repo: "unsloth/Qwen4-35B-A3B-GGUF", File: shardTestQwenFile}
	a, b := mk(23703573157769), mk(23703573157769)
	b.Tensors = []TensorInfo{{Name: "per_layer_token_embd.weight", Dims: []uint64{128, 512}}}
	set, err := mergeShardInfos(m, []*GGUFInfo{a, b})
	if err != nil {
		t.Fatal(err)
	}
	got := set.Merged.MetadataArrays["qwen4exp.ple.layer_multipliers"]
	if !slices.Equal(got.Uints, []uint64{23703573157769, 7}) {
		t.Fatalf("merged multipliers=%v", got.Uints)
	}
	// Same length, same summary shape, different exact value: conflict.
	b.MetadataArrays["qwen4exp.ple.layer_multipliers"] = ggufArray{ElemType: 10, Uints: []uint64{23703573157770, 7}}
	if _, err := mergeShardInfos(m, []*GGUFInfo{a, b}); err == nil || !strings.Contains(err.Error(), "conflicts") {
		t.Fatalf("conflicting array err=%v", err)
	}
}

// --- hyper-connections ------------------------------------------------------

func TestHCMixCombineHandComputed(t *testing.T) {
	cfg := qwen4Config{Hidden: 2, HC: 2, LowRank: 1, Eps: 0}
	m := &qwen4Model{Cfg: cfg}
	// residual streams [1,0] and [0,1]; grouped RMSNorm (eps=0) -> xn
	// [sqrt2,0, 0,sqrt2]. down=[1,1,1,1]: lo_pre = 2sqrt2/2 = sqrt2.
	// inject rows [2,0,0,0] -> sqrt2, [0,0,0,-2] -> -sqrt2.
	// up rows [1,0,0,-1]^T: gate = [silu(sqrt2),0,0,-silu(sqrt2)].
	w := hcWeights{
		Norm:       []float32{1, 1, 1, 1},
		DownInject: weightMatrix{f32: []float32{1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, -2}, rows: 3, cols: 4},
		Up:         weightMatrix{f32: []float32{1, 0, 0, -1}, rows: 4, cols: 1},
		HasInject:  true,
	}
	mixed, inject, err := m.hcMix([]float32{1, 0, 0, 1}, w)
	if err != nil {
		t.Fatal(err)
	}
	s2 := math.Sqrt2
	lo := s2 / (1 + math.Exp(-s2)) // silu(sqrt2)
	sig := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	wantMixed := []float32{
		float32(0.5 * sig(lo) * s2),
		float32(0.5 * sig(-lo) * s2),
	}
	approxSSM(t, "mixed", mixed, wantMixed, 1e-6)
	approxSSM(t, "inject", inject, []float32{float32(s2), float32(-s2)}, 1e-6)

	residual := []float32{1, 0, 0, 1}
	if err := m.hcCombine(residual, []float32{10, 20}, []float32{0, 100}); err != nil {
		t.Fatal(err)
	}
	// 2*sigmoid(0)=1, 2*sigmoid(100)=2.
	approxSSM(t, "combined", residual, []float32{11, 20, 20, 41}, 1e-5)
}

// --- PLE hash ---------------------------------------------------------------

func TestPLEHashRows(t *testing.T) {
	ple := &pleConfig{
		NGram: 3, HeadsPer: 2, Heads: 4, EOS: 99,
		Multipliers: []uint64{10, 100, 1000},
		Offsets:     []uint64{0, 100, 200, 300},
		VocabSizes:  []uint64{7, 11, 13, 17},
	}
	cases := []struct {
		token int
		prev  []int
		want  []uint64
	}{
		{5, []int{2, 3}, []uint64{6, 100, 200, 308}},  // ctx [5,3,2]
		{5, []int{3, 99}, []uint64{2, 108, 209, 316}}, // EOS predecessor cuts: ctx [5,99,99]
		{5, nil, []uint64{2, 108, 209, 316}},          // missing predecessors read as EOS
		{99, []int{2, 3}, []uint64{5, 106, 201, 305}}, // own EOS does not cut: ctx [99,3,2]
		{5, []int{99, 3}, []uint64{6, 100, 200, 308}}, // EOS two back: only trigram predecessor cut? ctx[2]=99
	}
	// Last case recomputed: ctx=[5,3,99], m2=286, m3=286^(99*1000)=991... check below.
	cases[4].want = []uint64{6, 100, 0, 0}
	m3 := uint64(286) ^ uint64(99*1000)
	cases[4].want[2] = 200 + m3%13
	cases[4].want[3] = 300 + m3%17
	for i, c := range cases {
		if got := ple.hashRows(c.token, c.prev); !slices.Equal(got, c.want) {
			t.Errorf("case %d token=%d prev=%v rows=%v want %v", i, c.token, c.prev, got, c.want)
		}
	}
}

// --- QSA selection ----------------------------------------------------------

func TestQSASelectTopBlocksPlusTail(t *testing.T) {
	cfg := qwen4Config{
		Hidden: 8, HC: 2, Eps: 1e-6, RopeDim: 2, RopeBase: 10000,
		Compress: []int{2}, IndexerHeads: 1, IndexerDim: 2, IndexerTopK: 4,
	}
	m := &qwen4Model{Cfg: cfg}
	// 9 tokens, ratio 2: blocks b0..b3 complete, token 8 is the tail.
	// Pooled means: b0=[10,0] b1=[0,10] b2=[5,0] b3=[-10,0].
	// After RMSNorm they are [sqrt2,0],[0,sqrt2],[sqrt2,0],[-sqrt2,0];
	// q=[1,0] scores (relu, /sqrt2): 1, 0, 1, 0. Keep 2 blocks: the tie
	// at the top goes to the earlier block, so b0 and b2, plus tail 8.
	raw := [][]float32{
		{10, 0}, {10, 0}, {0, 10}, {0, 10}, {5, 0}, {5, 0}, {-10, 0}, {-10, 0}, {1, 1},
	}
	st := &qsaState{IdxRaw: raw, Pos: make([]int, len(raw))} // pos 0: rope identity
	got := m.qsaSelect(0, st, []float32{1, 0}, []float32{1, 1})
	if want := []int{0, 1, 4, 5, 8}; !slices.Equal(got, want) {
		t.Fatalf("selected=%v want %v", got, want)
	}
	// Below budget (complete blocks <= top_k/ratio) selection is dense.
	st.IdxRaw = raw[:5]
	st.Pos = st.Pos[:5]
	if got := m.qsaSelect(0, st, []float32{1, 0}, []float32{1, 1}); !slices.Equal(got, []int{0, 1, 2, 3, 4}) {
		t.Fatalf("dense selected=%v", got)
	}
}

// --- synthetic trunk --------------------------------------------------------

func qwen4SyntheticInfo() *GGUFInfo {
	info := &GGUFInfo{
		Metadata: map[string]string{
			"general.architecture":                       "qwen4exp",
			"qwen4exp.block_count":                       "3",
			"qwen4exp.nextn_predict_layers":              "1",
			"qwen4exp.embedding_length":                  "8",
			"qwen4exp.embedding_length_per_layer_input":  "2",
			"qwen4exp.attention.head_count":              "2",
			"qwen4exp.attention.head_count_kv":           "1",
			"qwen4exp.attention.key_length":              "4",
			"qwen4exp.attention.value_length":            "4",
			"qwen4exp.attention.layer_norm_rms_epsilon":  "1e-06",
			"qwen4exp.attention.indexer.head_count":      "2",
			"qwen4exp.attention.indexer.key_length":      "4",
			"qwen4exp.attention.indexer.top_k":           "4",
			"qwen4exp.rope.dimension_count":              "2",
			"qwen4exp.rope.freq_base":                    "10000",
			"qwen4exp.hyper_connection.count":            "2",
			"qwen4exp.hyper_connection.low_rank":         "4",
			"qwen4exp.ssm.conv_kernel":                   "2",
			"qwen4exp.ssm.group_count":                   "1",
			"qwen4exp.ssm.inner_size":                    "8",
			"qwen4exp.ssm.state_size":                    "4",
			"qwen4exp.ssm.time_step_rank":                "2",
			"qwen4exp.expert_count":                      "2",
			"qwen4exp.expert_used_count":                 "1",
			"qwen4exp.expert_feed_forward_length":        "4",
			"qwen4exp.expert_shared_feed_forward_length": "4",
			"qwen4exp.ple.ngram_size":                    "3",
			"qwen4exp.ple.heads_per_ngram":               "2",
			"qwen4exp.ple.conv_kernel":                   "4",
			"qwen4exp.ple.eos_token_id":                  "15",
			"qwen4exp.ple.image_token_id":                "14",
		},
		MetadataArrays: map[string]ggufArray{
			"qwen4exp.attention.recurrent_layers": {ElemType: 5, Ints: []int64{1, 0, 0}},
			"qwen4exp.attention.compress_ratios":  {ElemType: 5, Ints: []int64{0, 2, 2}},
			"qwen4exp.rope.dimension_sections":    {ElemType: 5, Ints: []int64{1, 0, 0, 0}},
			"qwen4exp.ple.layers":                 {ElemType: 5, Ints: []int64{0}},
			"qwen4exp.ple.layer_multipliers":      {ElemType: 10, Uints: []uint64{12345678901234, 9876543210987, 5555555555555}},
			"qwen4exp.ple.head_offsets":           {ElemType: 10, Uints: []uint64{0, 100, 200, 300}},
			"qwen4exp.ple.head_vocab_sizes":       {ElemType: 10, Uints: []uint64{97, 89, 83, 79}},
		},
	}
	add := func(name string, dims ...uint64) {
		info.Tensors = append(info.Tensors, TensorInfo{Name: name, Dims: dims})
	}
	add("token_embd.weight", 8, 16)
	add("output.weight", 8, 16)
	add("output_hc_norm.weight", 16)
	add("output_hc_down.weight", 16, 4)
	add("output_hc_up.weight", 4, 16)
	add("per_layer_token_embd.weight", 2, 512)
	for layer := 0; layer < 2; layer++ {
		p := fmt.Sprintf("blk.%d.", layer)
		for _, sub := range []string{"attn", "ffn"} {
			add(p+"hc_"+sub+"_norm.weight", 16)
			add(p+"hc_"+sub+"_down_inject.weight", 16, 6)
			add(p+"hc_"+sub+"_up.weight", 4, 16)
		}
		add(p+"ffn_gate_inp.weight", 8, 2)
		add(p+"ffn_gate_exps.weight", 8, 4, 2)
		add(p+"ffn_up_exps.weight", 8, 4, 2)
		add(p+"ffn_down_exps.weight", 4, 8, 2)
		add(p+"ffn_gate_shexp.weight", 8, 4)
		add(p+"ffn_up_shexp.weight", 8, 4)
		add(p+"ffn_down_shexp.weight", 4, 8)
		add(p+"ffn_gate_inp_shexp.weight", 8)
	}
	// Layer 0: recurrent + PLE.
	add("blk.0.attn_qkv_gate.weight", 8, 24)
	add("blk.0.ssm_beta_alpha.weight", 8, 4)
	add("blk.0.ssm_conv1d.weight", 2, 16)
	add("blk.0.ssm_dt.bias", 2)
	add("blk.0.ssm_a", 2)
	add("blk.0.ssm_norm.weight", 4)
	add("blk.0.ssm_out.weight", 8, 8)
	add("blk.0.ple_key.weight", 8, 16)
	add("blk.0.ple_value.weight", 8, 8)
	add("blk.0.ple_norm_key.weight", 16)
	add("blk.0.ple_norm_query.weight", 16)
	add("blk.0.ple_norm_conv.weight", 16)
	add("blk.0.ple_conv1d.weight", 4, 16)
	// Layer 1: QSA.
	add("blk.1.attn_q.weight", 8, 16)
	add("blk.1.attn_k.weight", 8, 4)
	add("blk.1.attn_v.weight", 8, 4)
	add("blk.1.attn_output.weight", 8, 8)
	add("blk.1.attn_q_norm.weight", 4)
	add("blk.1.attn_k_norm.weight", 4)
	add("blk.1.indexer.q_proj.weight", 8, 8)
	add("blk.1.indexer.k_proj.weight", 8, 4)
	add("blk.1.indexer.q_norm.weight", 4)
	add("blk.1.indexer.k_norm.weight", 4)
	return info
}

func qwen4SyntheticModel(t *testing.T, info *GGUFInfo) *qwen4Model {
	return qwen4SyntheticModelRaw(t, info, nil)
}

// qwen4SyntheticModelRaw with rawCalls != nil additionally serves every
// tensor as raw F32 GGML bytes through getRaw (the quantized-resident
// path; F32 blocks are 1 element, so every synthetic shape is aligned)
// and counts raw fetches.
func qwen4SyntheticModelRaw(t *testing.T, info *GGUFInfo, rawCalls *atomic.Int64) *qwen4Model {
	t.Helper()
	weights := map[string][]float32{}
	for _, tn := range info.Tensors {
		n := 1
		for _, d := range tn.Dims {
			n *= int(d)
		}
		vals := make([]float32, n)
		seed := float64(len(weights)+1) * 0.731
		for i := range vals {
			vals[i] = float32(0.15 * math.Sin(seed+float64(i)*0.37))
			if strings.Contains(tn.Name, "norm") {
				vals[i] = 1 + 0.05*vals[i]
			}
		}
		if strings.HasSuffix(tn.Name, "ssm_a") {
			for i := range vals {
				vals[i] = -0.5 - 0.25*float32(i)
			}
		}
		weights[tn.Name] = vals
	}
	embd := weights["token_embd.weight"]
	head := weights["output.weight"]
	src := qwen4Sources{
		get: func(name string) ([]float32, error) {
			vals, ok := weights[name]
			if !ok {
				return nil, fmt.Errorf("tensor %s not in fixture", name)
			}
			return vals, nil
		},
		experts: func(layer, expert int) (expertFFNWeights, fetchStats, error) {
			mk := func(seed float64) []float32 {
				vals := make([]float32, 32)
				for i := range vals {
					vals[i] = float32(0.12 * math.Sin(seed+float64(i)*0.41))
				}
				return vals
			}
			base := float64(layer*10 + expert)
			return expertFFNWeights{Gate: mk(base + 1), Up: mk(base + 2), Down: mk(base + 3), Hidden: 8, Inter: 4},
				fetchStats{Bytes: 96, Slices: 3, CacheHits: 3}, nil
		},
		embedRow: func(token int) ([]float32, error) {
			return append([]float32(nil), embd[token*8:(token+1)*8]...), nil
		},
		lmHead: func(h []float32) ([]float32, error) {
			return matvecParallel(head, h, 16, 8), nil
		},
		pleRow: func(row uint64) ([]float32, error) {
			return []float32{float32(0.1 * math.Sin(float64(row))), float32(0.1 * math.Cos(float64(row)*1.3))}, nil
		},
	}
	if rawCalls != nil {
		src.getRaw = func(name string) (TensorInfo, []byte, error) {
			vals, ok := weights[name]
			if !ok {
				return TensorInfo{}, nil, fmt.Errorf("tensor %s not in fixture", name)
			}
			rawCalls.Add(1) // prefetchLayer calls getRaw concurrently
			data := make([]byte, 4*len(vals))
			for i, v := range vals {
				binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(v))
			}
			return TensorInfo{Name: name, Type: 0}, data, nil // F32
		}
	}
	m, err := assembleQwen4(info, src)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestQwen4SyntheticTrunkForwardGenerate(t *testing.T) {
	m := qwen4SyntheticModel(t, qwen4SyntheticInfo())
	if m.Cfg.Layers != 2 || m.Cfg.Blocks != 3 || m.Cfg.PLE == nil || m.Cfg.PLE.Layer != 0 {
		t.Fatalf("cfg=%s", m.Cfg)
	}
	run := func() qwen4Step {
		st := m.NewState()
		var step qwen4Step
		var err error
		for _, tok := range []int{1, 2, 3} {
			step, err = m.Forward(tok, st)
			if err != nil {
				t.Fatal(err)
			}
		}
		if st.Pos != 3 || len(st.Prev) != 2 || st.Prev[0] != 2 || st.Prev[1] != 3 {
			t.Fatalf("state pos=%d prev=%v", st.Pos, st.Prev)
		}
		return step
	}
	a, b := run(), run()
	if len(a.Logits) != 16 || len(a.Residual) != 16 || len(a.Choices) != 2 {
		t.Fatalf("logits=%d residual=%d choices=%d", len(a.Logits), len(a.Residual), len(a.Choices))
	}
	for i, v := range a.Logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("logit %d non-finite %g", i, v)
		}
		if v != b.Logits[i] {
			t.Fatalf("nondeterministic logit %d: %g vs %g", i, v, b.Logits[i])
		}
	}
	out, stats, err := m.Generate([]int{1, 2}, 4, SamplerConfig{Temperature: 0, RepeatPenalty: 1}, []int{15}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(out) == 0 || len(out) > 4 || stats.Slices == 0 {
		t.Fatalf("generated=%v stats=%+v", out, stats)
	}
	for _, tok := range out {
		if tok < 0 || tok >= 16 || tok == 15 {
			t.Fatalf("generated token %d", tok)
		}
	}
}

// The quantized-resident trunk (getRaw) must produce bit-identical
// logits to the float32 trunk: qmatvec mirrors matvecParallel's
// accumulation order, and every dense projection (HC, SSM, QSA, PLE,
// router, shared expert) goes through getMatrix.
func TestQwen4QuantizedResidentMatchesF32(t *testing.T) {
	info := qwen4SyntheticInfo()
	f32Model := qwen4SyntheticModel(t, info)
	var rawCalls atomic.Int64
	rawModel := qwen4SyntheticModelRaw(t, info, &rawCalls)
	run := func(m *qwen4Model) []float32 {
		st := m.NewState()
		var step qwen4Step
		var err error
		for _, tok := range []int{1, 2, 3} {
			step, err = m.Forward(tok, st)
			if err != nil {
				t.Fatal(err)
			}
		}
		return step.Logits
	}
	want, got := run(f32Model), run(rawModel)
	if rawCalls.Load() == 0 {
		t.Fatal("getRaw never called; quantized-resident path not exercised")
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("logit %d raw=%g f32=%g (want bit-identical)", i, got[i], want[i])
		}
	}
}

func TestQwen4ConfigRefusals(t *testing.T) {
	// Missing PLE multipliers: hash constants cannot be guessed.
	info := qwen4SyntheticInfo()
	delete(info.MetadataArrays, "qwen4exp.ple.layer_multipliers")
	if _, err := parseQwen4Config(info); err == nil || !strings.Contains(err.Error(), "layer_multipliers") {
		t.Fatalf("missing multipliers err=%v", err)
	}
	// Recurrent array disagreeing with ssm_a presence.
	info = qwen4SyntheticInfo()
	info.MetadataArrays["qwen4exp.attention.recurrent_layers"] = ggufArray{ElemType: 5, Ints: []int64{0, 1, 0}}
	if _, err := parseQwen4Config(info); err == nil || !strings.Contains(err.Error(), "recurrent") {
		t.Fatalf("recurrent mismatch err=%v", err)
	}
	// Compress ratio not dividing the indexer budget.
	info = qwen4SyntheticInfo()
	info.MetadataArrays["qwen4exp.attention.compress_ratios"] = ggufArray{ElemType: 5, Ints: []int64{0, 3, 2}}
	if _, err := parseQwen4Config(info); err == nil || !strings.Contains(err.Error(), "compress_ratio") {
		t.Fatalf("compress ratio err=%v", err)
	}
	// Generic assembly refuses qwen4exp with a pointer to the trunk path.
	if _, err := parseArchConfig(qwen4SyntheticInfo()); err == nil || !strings.Contains(err.Error(), "qwen4exp trunk") {
		t.Fatalf("parseArchConfig err=%v", err)
	}
}

// Real Qwen4-35B-A3B header geometry (inspected 2026-12-25, 912 tensors):
// the config parser must accept exactly those shapes.
func TestQwen4RealGeometryConfig(t *testing.T) {
	info := &GGUFInfo{
		Metadata: map[string]string{
			"general.architecture":                       "qwen4exp",
			"qwen4exp.block_count":                       "41",
			"qwen4exp.nextn_predict_layers":              "1",
			"qwen4exp.embedding_length":                  "2048",
			"qwen4exp.embedding_length_per_layer_input":  "128",
			"qwen4exp.attention.head_count":              "16",
			"qwen4exp.attention.head_count_kv":           "2",
			"qwen4exp.attention.key_length":              "256",
			"qwen4exp.attention.value_length":            "256",
			"qwen4exp.attention.layer_norm_rms_epsilon":  "1e-06",
			"qwen4exp.attention.indexer.head_count":      "4",
			"qwen4exp.attention.indexer.key_length":      "128",
			"qwen4exp.attention.indexer.top_k":           "2048",
			"qwen4exp.rope.dimension_count":              "64",
			"qwen4exp.rope.freq_base":                    "1e+07",
			"qwen4exp.hyper_connection.count":            "4",
			"qwen4exp.hyper_connection.low_rank":         "256",
			"qwen4exp.ssm.conv_kernel":                   "4",
			"qwen4exp.ssm.group_count":                   "16",
			"qwen4exp.ssm.inner_size":                    "4096",
			"qwen4exp.ssm.state_size":                    "128",
			"qwen4exp.ssm.time_step_rank":                "32",
			"qwen4exp.expert_count":                      "256",
			"qwen4exp.expert_used_count":                 "8",
			"qwen4exp.expert_feed_forward_length":        "512",
			"qwen4exp.expert_shared_feed_forward_length": "512",
			"qwen4exp.ple.ngram_size":                    "3",
			"qwen4exp.ple.heads_per_ngram":               "8",
			"qwen4exp.ple.conv_kernel":                   "4",
			"qwen4exp.ple.eos_token_id":                  "248044",
			"qwen4exp.ple.image_token_id":                "248056",
		},
		MetadataArrays: map[string]ggufArray{},
	}
	rec := make([]int64, 41)
	comp := make([]int64, 41)
	for i := 0; i < 40; i++ {
		if (i+1)%4 != 0 {
			rec[i] = 1
		} else {
			comp[i] = 4
		}
	}
	comp[40] = 4
	offsets := make([]uint64, 16)
	sizes := make([]uint64, 16)
	for h := range offsets {
		offsets[h] = uint64(h) * 10000019
		sizes[h] = 10000019
	}
	info.MetadataArrays["qwen4exp.attention.recurrent_layers"] = ggufArray{ElemType: 5, Ints: rec}
	info.MetadataArrays["qwen4exp.attention.compress_ratios"] = ggufArray{ElemType: 5, Ints: comp}
	info.MetadataArrays["qwen4exp.rope.dimension_sections"] = ggufArray{ElemType: 5, Ints: []int64{11, 11, 10, 0}}
	info.MetadataArrays["qwen4exp.ple.layers"] = ggufArray{ElemType: 5, Ints: []int64{1}}
	info.MetadataArrays["qwen4exp.ple.layer_multipliers"] = ggufArray{ElemType: 10, Uints: []uint64{23703573157769, 2, 3}}
	info.MetadataArrays["qwen4exp.ple.head_offsets"] = ggufArray{ElemType: 10, Uints: offsets}
	info.MetadataArrays["qwen4exp.ple.head_vocab_sizes"] = ggufArray{ElemType: 10, Uints: sizes}
	add := func(name string, dims ...uint64) {
		info.Tensors = append(info.Tensors, TensorInfo{Name: name, Dims: dims})
	}
	add("token_embd.weight", 2048, 248320)
	add("output.weight", 2048, 248320)
	add("output_hc_norm.weight", 8192)
	add("output_hc_down.weight", 8192, 256)
	add("output_hc_up.weight", 256, 8192)
	add("per_layer_token_embd.weight", 128, 160003584)
	for layer := 0; layer < 40; layer++ {
		p := fmt.Sprintf("blk.%d.", layer)
		for _, sub := range []string{"attn", "ffn"} {
			add(p+"hc_"+sub+"_norm.weight", 8192)
			add(p+"hc_"+sub+"_down_inject.weight", 8192, 260)
			add(p+"hc_"+sub+"_up.weight", 256, 8192)
		}
		add(p+"ffn_gate_inp.weight", 2048, 256)
		add(p+"ffn_gate_exps.weight", 2048, 512, 256)
		add(p+"ffn_up_exps.weight", 2048, 512, 256)
		add(p+"ffn_down_exps.weight", 512, 2048, 256)
		add(p+"ffn_gate_shexp.weight", 2048, 512)
		add(p+"ffn_up_shexp.weight", 2048, 512)
		add(p+"ffn_down_shexp.weight", 512, 2048)
		add(p+"ffn_gate_inp_shexp.weight", 2048)
		if rec[layer] == 1 {
			add(p+"attn_qkv_gate.weight", 2048, 12288)
			add(p+"ssm_beta_alpha.weight", 2048, 64)
			add(p+"ssm_conv1d.weight", 4, 8192)
			add(p+"ssm_dt.bias", 32)
			add(p+"ssm_a", 32)
			add(p+"ssm_norm.weight", 128)
			add(p+"ssm_out.weight", 4096, 2048)
		} else {
			add(p+"attn_q.weight", 2048, 8192)
			add(p+"attn_k.weight", 2048, 512)
			add(p+"attn_v.weight", 2048, 512)
			add(p+"attn_output.weight", 4096, 2048)
			add(p+"attn_q_norm.weight", 256)
			add(p+"attn_k_norm.weight", 256)
			add(p+"indexer.q_proj.weight", 2048, 512)
			add(p+"indexer.k_proj.weight", 2048, 128)
			add(p+"indexer.q_norm.weight", 128)
			add(p+"indexer.k_norm.weight", 128)
		}
		if layer == 1 {
			add(p+"ple_key.weight", 2048, 8192)
			add(p+"ple_value.weight", 2048, 2048)
			add(p+"ple_norm_key.weight", 8192)
			add(p+"ple_norm_query.weight", 8192)
			add(p+"ple_norm_conv.weight", 8192)
			add(p+"ple_conv1d.weight", 4, 8192)
		}
	}
	cfg, err := parseQwen4Config(info)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Layers != 40 || cfg.Blocks != 41 || cfg.HC != 4 || cfg.LowRank != 256 ||
		cfg.PLE == nil || cfg.PLE.Layer != 1 || cfg.PLE.Heads != 16 || cfg.PLE.TableRows != 160003584 {
		t.Fatalf("cfg=%s ple=%+v", cfg, cfg.PLE)
	}
	nRec, nQSA := 0, 0
	for i := 0; i < cfg.Layers; i++ {
		if cfg.Recurrent[i] {
			nRec++
		} else if cfg.Compress[i] == 4 {
			nQSA++
		}
	}
	if nRec != 30 || nQSA != 10 {
		t.Fatalf("recurrent=%d qsa=%d, want 30/10", nRec, nQSA)
	}
}

func TestQwen4PrefetchCompletesNextWave(t *testing.T) {
	t.Setenv("LIGHTLLAMA_PREFETCH", "1")
	released := make(chan struct{})
	started := make(chan string, 3)
	c := newQwen4RawCache(func(name string)(TensorInfo,[]byte,error) {
		started <- name
		if name == "a" { <-released }
		return TensorInfo{Name:name}, []byte{1}, nil
	}, 1024)
	c.sem = make(chan struct{},1)
	c.prefetch(0,[]string{"a","b","c"})
	select {
	case name:= <-started: if name!="a" { t.Fatal(name) }
	case <-time.After(time.Second): t.Fatal("no prefetch")
	}
	close(released)
	for _, want := range []string{"b","c"} {
		select {
		case got := <-started: if got!=want { t.Fatalf("got %s want %s",got,want) }
		case <-time.After(time.Second): t.Fatalf("prefetch dropped %s",want)
		}
	}
	for _, name := range []string{"a","b","c"} {
		if _,_,err := c.get(name); err != nil { t.Fatal(err) }
	}
}

func TestQwen4StablePromptCheckpoint(t *testing.T) {
	t.Setenv("LIGHTLLAMA_PROMPT_CACHE","1")
	t.Setenv("LIGHTLLAMA_PROMPT_CHECKPOINT","1")
	t.Setenv("LIGHTLLAMA_PROMPT_CHECKPOINT_MB","128")
	old := qwen4PrefillChunkSize
	qwen4PrefillChunkSize = 2
	defer func(){qwen4PrefillChunkSize=old}()
	m:=qwen4SyntheticModel(t,qwen4SyntheticInfo())
	cfg:=SamplerConfig{Temperature:0,RepeatPenalty:1}
	for _, prompt:=range [][]int{{1,2,3,4,5,6},{1,2,3,4,5,6,7,8}} {
		if _,_,err:=m.Generate(prompt,0,cfg,nil,nil);err!=nil {t.Fatal(err)}
	}
	if len(m.cachedStableIDs)!=4 {t.Fatalf("stable IDs=%v",m.cachedStableIDs)}
	prompt:=[]int{1,2,3,4,9,10}
	before:=phaseStatsSnapshot()
	got,_,err:=m.Generate(prompt,3,cfg,nil,nil)
	if err!=nil {t.Fatal(err)}
	delta:=diffPhase(before,phaseStatsSnapshot())
	if delta.PromptCacheReusedToks!=4 {t.Fatalf("reused=%d want 4",delta.PromptCacheReusedToks)}
	fresh:=qwen4SyntheticModel(t,qwen4SyntheticInfo())
	want,_,err:=fresh.Generate(prompt,3,cfg,nil,nil)
	if err!=nil || !slices.Equal(got,want) {t.Fatalf("got=%v want=%v err=%v",got,want,err)}
}

func TestQwen4PLEParallelAndOverlapExact(t *testing.T) {
 m:=qwen4SyntheticModel(t,qwen4SyntheticInfo())
 t.Setenv("LIGHTLLAMA_FETCH_PARALLEL","4")
 t.Setenv("LIGHTLLAMA_PLE_OVERLAP","0")
 t.Setenv("LIGHTLLAMA_PLE_PARALLEL","0")
 a,err:=m.Forward(5,m.NewState());if err!=nil {t.Fatal(err)}
 t.Setenv("LIGHTLLAMA_PLE_PARALLEL","1")
 t.Setenv("LIGHTLLAMA_PLE_OVERLAP","1")
 b,err:=m.Forward(5,m.NewState());if err!=nil {t.Fatal(err)}
 if !slices.Equal(a.Logits,b.Logits)||!slices.Equal(a.Residual,b.Residual) {t.Fatal("parallel PLE changed output")}
 original:=m.src.pleRow
 var active,peak atomic.Int32
 m.src.pleRow=func(row uint64)([]float32,error){
  n:=active.Add(1);defer active.Add(-1)
  for old:=peak.Load();n>old;old=peak.Load(){if peak.CompareAndSwap(old,n){break}}
  time.Sleep(2*time.Millisecond)
  return original(row)
 }
 if _,err:=m.pleEmb(5,nil);err!=nil {t.Fatal(err)}
 if peak.Load()<2 {t.Fatal("PLE row requests did not overlap")}
}


func TestQwen4ExactLongPromptEndCheckpoint(t *testing.T){
 t.Setenv("LIGHTLLAMA_BACKEND","cpu")
 t.Setenv("LIGHTLLAMA_PROMPT_CACHE","1")
 t.Setenv("LIGHTLLAMA_PROMPT_CHECKPOINT","1")
 t.Setenv("LIGHTLLAMA_PROMPT_END_CHECKPOINT","1")
 t.Setenv("LIGHTLLAMA_PROMPT_CHECKPOINT_MB","128")
 t.Setenv("LIGHTLLAMA_SPECULATIVE","off")
 t.Setenv("LIGHTLLAMA_PREFILL_BATCH","1")
 old:=qwen4PrefillChunkSize;qwen4PrefillChunkSize=64;defer func(){qwen4PrefillChunkSize=old}()
 m:=qwen4SyntheticModel(t,qwen4SyntheticInfo())
 prompt:=make([]int,256)
 for i:=range prompt{prompt[i]=(i+1)%m.Cfg.Vocab}
 cfg:=SamplerConfig{Temperature:0,RepeatPenalty:1}
 want,_,err:=m.Generate(prompt,3,cfg,nil,nil);if err!=nil{t.Fatal(err)}
 if len(m.cachedPromptIDs)!=len(prompt)||len(m.cachedPromptStep.Logits)!=m.Cfg.Vocab{t.Fatalf("missing full end checkpoint: %d / %d",len(m.cachedPromptIDs),len(prompt))}
 before:=phaseStatsSnapshot()
 got,_,err:=m.Generate(prompt,3,cfg,nil,nil);if err!=nil||!slices.Equal(got,want){t.Fatalf("retry changed output %v want %v err=%v",got,want,err)}
 if d:=diffPhase(before,phaseStatsSnapshot());d.PromptCacheReusedToks!=int64(len(prompt)){t.Fatalf("retry reused %d / %d",d.PromptCacheReusedToks,len(prompt))}
}
