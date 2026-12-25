package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

func approxEq(a, b, tol float64) bool { return math.Abs(a-b) <= tol }

func TestYarnFreqs(t *testing.T) {
	plain := yarnFreqs(64, 160000, 1, 0, 0, 0)
	if !approxEq(plain[0], 1, 1e-12) {
		t.Fatalf("plain[0]=%v want 1", plain[0])
	}
	wantLast := math.Pow(160000, -62.0/64)
	if !approxEq(plain[31], wantLast, 1e-12) {
		t.Fatalf("plain[31]=%v want %v", plain[31], wantLast)
	}
	yarn := yarnFreqs(64, 160000, 16, 65536, 32, 1)
	// Highest frequency pair is untouched; lowest is divided by ~16.
	if !approxEq(yarn[0], plain[0], 1e-12) {
		t.Fatalf("yarn[0]=%v want unchanged %v", yarn[0], plain[0])
	}
	if ratio := plain[31] / yarn[31]; ratio < 15 || ratio > 16.01 {
		t.Fatalf("yarn last pair ratio=%v, want ~16", ratio)
	}
	// Monotone: yarn never exceeds plain, never below plain/factor.
	for j := range yarn {
		if yarn[j] > plain[j]*1.000001 || yarn[j] < plain[j]/16*0.999999 {
			t.Fatalf("yarn[%d]=%v outside [%v,%v]", j, yarn[j], plain[j]/16, plain[j])
		}
	}
	// RoPE tail: position 0 identity, inverse undoes forward.
	x := []float32{9, 9, 1, 0, 0, 1}
	orig := append([]float32(nil), x...)
	ropeTail(x, 0, yarn, false)
	for i := range x {
		if x[i] != orig[i] {
			t.Fatalf("rope pos0 changed %v", x)
		}
	}
	ropeTail(x, 7, yarn, false)
	if x[0] != 9 || x[1] != 9 {
		t.Fatalf("rope touched non-tail dims: %v", x)
	}
	ropeTail(x, 7, yarn, true)
	for i := range x {
		if !approxEq(float64(x[i]), float64(orig[i]), 1e-6) {
			t.Fatalf("inverse rope %v want %v", x, orig)
		}
	}
}

func TestHCSplitSinkhornAndPost(t *testing.T) {
	mixes := []float32{0.5, -1, 2, 0, 1, -0.5, 0.25, 3, -2, 1, 0, -1, 0.75, -0.25, 1.5, -3, 0.1, 0.2, 0.3, 0.4, -0.4, -0.3, -0.2, -0.1}
	scale := []float32{1.1, 0.9, 1.3}
	base := make([]float32, 24)
	for i := range base {
		base[i] = float32(i-12) * 0.05
	}
	m := hcSplitSinkhorn(mixes, scale, base, 4, 20, 1e-6)
	for j := 0; j < 4; j++ {
		if m.pre[j] <= 1e-6 || m.pre[j] > 1+1e-6 {
			t.Fatalf("pre[%d]=%v", j, m.pre[j])
		}
		if m.post[j] < 0 || m.post[j] > 2 {
			t.Fatalf("post[%d]=%v", j, m.post[j])
		}
		var rowSum, colSum float32
		for k := 0; k < 4; k++ {
			rowSum += m.comb[j*4+k]
			colSum += m.comb[k*4+j]
		}
		if !approxEq(float64(rowSum), 1, 1e-4) || !approxEq(float64(colSum), 1, 1e-4) {
			t.Fatalf("comb row %d sum=%v col sum=%v, want ~1", j, rowSum, colSum)
		}
	}
	// Zero mixes/base, scale 1: pre=0.5+eps, post=1, comb uniform 0.25.
	z := hcSplitSinkhorn(make([]float32, 24), []float32{1, 1, 1}, make([]float32, 24), 4, 20, 1e-6)
	if !approxEq(float64(z.pre[0]), 0.500001, 1e-6) || !approxEq(float64(z.post[0]), 1, 1e-6) {
		t.Fatalf("zero mix pre=%v post=%v", z.pre[0], z.post[0])
	}
	for _, v := range z.comb {
		if !approxEq(float64(v), 0.25, 1e-5) {
			t.Fatalf("zero mix comb=%v want uniform", z.comb)
		}
	}
	// hcPost orientation: comb[i][j] weights OLD stream i into new j.
	// comb = [[0,1],[0,0]] (hc=2, hidden=1): new0 = post0*x,
	// new1 = post1*x + 1*residual0.
	out := hcPost([]float32{10}, []float32{3, 5}, []float32{1, 2},
		[]float32{0, 1, 0, 0}, 2, 1)
	if out[0] != 10 || out[1] != 23 {
		t.Fatalf("hcPost=%v want [10 23]", out)
	}
	// hcPre weighted collapse.
	pre := hcPre([]float32{1, 2, 10, 20}, []float32{0.25, 0.5}, 2, 2)
	if pre[0] != 5.25 || pre[1] != 10.5 {
		t.Fatalf("hcPre=%v want [5.25 10.5]", pre)
	}
}

func TestCompressorPoolAndIndexer(t *testing.T) {
	// Channelwise gate: ch0 prefers token0, ch1 prefers token1.
	values := []float32{2, 10, 4, 20} // [2 tokens][2 ch]
	gates := []float32{10, -10, -10, 10}
	out := compressorPool(values, gates, 2, 2)
	if !approxEq(float64(out[0]), 2, 1e-4) || !approxEq(float64(out[1]), 20, 1e-3) {
		t.Fatalf("pool=%v want [2 20]", out)
	}
	// Equal gates = mean.
	out = compressorPool(values, []float32{0, 0, 0, 0}, 2, 2)
	if out[0] != 3 || out[1] != 15 {
		t.Fatalf("mean pool=%v want [3 15]", out)
	}
	if got := compressorPool(values, nil, 1, 2); got[0] != 2 || got[1] != 10 {
		t.Fatalf("ratio1 pool=%v", got)
	}
	// Indexer: relu per head, weighted sum.
	q := []float32{1, 0, -1, 0} // 2 heads x dim2
	keys := [][]float32{{2, 9}, {-3, 9}}
	scores := indexerScores(q, []float32{0.5, 2}, keys, 2, 2)
	// key0: 0.5*relu(2)+2*relu(-2)=1; key1: 0.5*relu(-3)+2*relu(3)=6.
	if scores[0] != 1 || scores[1] != 6 {
		t.Fatalf("indexer scores=%v want [1 6]", scores)
	}
	// Top-k ascending, -Inf excluded.
	sel := topKIndices([]float32{1, 5, float32(math.Inf(-1)), 3}, 2)
	if len(sel) != 2 || sel[0] != 1 || sel[1] != 3 {
		t.Fatalf("topk=%v want [1 3]", sel)
	}
	// Candidate blocks: max-pool, newest pinned even when weak.
	sc := []float32{9, 0, 0, 0, 1, 0, 0, 0, -5, -5}
	keep := candidateBlocks(sc, 4, 1) // blocks [9..][1..][-5,-5]
	if !keep[0] || keep[1] || !keep[2] {
		t.Fatalf("candidate keep=%v want [true false true]", keep)
	}
}

func TestSqrtSoftplusGatingAndClamp(t *testing.T) {
	if got := sqrtSoftplus(0); !approxEq(float64(got), math.Sqrt(math.Log(2)), 1e-6) {
		t.Fatalf("sqrtSoftplus(0)=%v", got)
	}
	if got := sqrtSoftplus(100); !approxEq(float64(got), 10, 1e-4) {
		t.Fatalf("sqrtSoftplus(100)=%v want 10", got)
	}
	// Bias steers selection, not weight: expert1 wins on bias alone.
	choices := moeRoute([]float32{2, -2}, routerConfig{
		Mode: "sqrtsoftplus", Renorm: true, Scale: 1.5,
		Bias: []float32{0, 10}, RenormEps: 1e-20,
	}, 1)
	if len(choices) != 1 || choices[0].Expert != 1 {
		t.Fatalf("choices=%v want expert1", choices)
	}
	// Single renormed weight = scale (bias excluded).
	if !approxEq(float64(choices[0].Weight), 1.5, 1e-6) {
		t.Fatalf("weight=%v want 1.5", choices[0].Weight)
	}
	// Clamp: gate capped above only, up both sides.
	if got := swigluClampMid(100, -100, 10); !approxEq(float64(got), float64(silu(10)*-10), 1e-3) {
		t.Fatalf("clamp mid=%v", got)
	}
	if got := swigluClampMid(-100, 5, 10); !approxEq(float64(got), float64(silu(-100)*5), 1e-6) {
		t.Fatalf("clamp gate low=%v (gate must not be lower-clamped)", got)
	}
}

func TestDS41AttentionSink(t *testing.T) {
	// q=0, one row, sink=0: weight = 1/(1+exp(0)) = 0.5.
	out := ds41Attention([]float32{0, 0}, [][]float32{{4, 8}}, []float32{0}, 1, 2)
	if out[0] != 2 || out[1] != 4 {
		t.Fatalf("sink attention=%v want [2 4]", out)
	}
	// Huge sink: output -> 0. No rows: zero, not NaN.
	out = ds41Attention([]float32{1, 0}, [][]float32{{4, 8}}, []float32{100}, 1, 2)
	if math.Abs(float64(out[0])) > 1e-6 {
		t.Fatalf("huge sink out=%v", out)
	}
	out = ds41Attention([]float32{1, 0}, nil, []float32{0}, 1, 2)
	if out[0] != 0 || out[1] != 0 {
		t.Fatalf("empty attention=%v", out)
	}
}

func TestEngramHashAndGate(t *testing.T) {
	cfg := &ds41Config{
		NGram: 4, PLEHeads: 2, EngramLayers: []int{1},
		PLEOffsets: []int64{0, 100, 200, 300, 400, 500},
		PLEVocab:   []int64{97, 89, 83, 79, 73, 71},
		PLEMult:    []int64{3, 5, 7, 11},
		TokenMap:   []int64{10, 20, 30, 40, 50},
		PadToken:   0,
	}
	// History [1,2,3] compressed [20,30,40]: toks = [40,30,20,pad=10]
	// rolling2 = 40*3 ^ 30*5 = 120^150=238; rolling3 = 238 ^ 20*7=98;
	// rolling4 = 98 ^ 10*11=12.
	ids, err := cfg.engramRowIDs(0, []int{1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}
	want := []int64{238 % 97, 100 + 238%89, 200 + 98%83, 300 + 98%79, 400 + 12%73, 500 + 12%71}
	for i := range want {
		if ids[i] != want[i] {
			t.Fatalf("ids=%v want %v", ids, want)
		}
	}
	// First token: all lookbacks pad.
	ids, err = cfg.engramRowIDs(0, []int{4})
	if err != nil {
		t.Fatal(err)
	}
	// toks=[50,10,10,10]: r2=150^50=164, r3=164^70=226, r4=226^110=140.
	want = []int64{164 % 97, 100 + 164%89, 200 + 226%83, 300 + 226%79, 400 + 140%73, 500 + 140%71}
	for i := range want {
		if ids[i] != want[i] {
			t.Fatalf("first-token ids=%v want %v", ids, want)
		}
	}
	// Gate: stream == key, weight 1, hidden 4: a = 4/(1*1*2)=2,
	// gate = sigmoid(sqrt2) ~ 0.804; value added scaled by gate.
	streams := []float32{1, 1, 1, 1}
	engramGateApply(streams, []float32{1, 1, 1, 1}, []float32{10, 0, 0, 0},
		[]float32{1, 1, 1, 1}, 1, 4, 1e-20)
	gate := 1 / (1 + math.Exp(-math.Sqrt2))
	if !approxEq(float64(streams[0]), 1+gate*10, 1e-5) {
		t.Fatalf("engram gate stream=%v want %v", streams[0], 1+gate*10)
	}
}

// tinyDS41 builds a 2-layer synthetic model: layer0 window-only,
// layer1 ratio-2 kv/indexer source with engram.
func tinyDS41(t *testing.T) (*ds41Model, *ds41Config) {
	t.Helper()
	cfg := &ds41Config{
		Hidden: 8, Layers: 2, Vocab: 16, NHead: 2, HeadDim: 4, RopeDim: 2,
		QLora: 4, OutGroups: 2, OutRank: 2, Window: 3, Eps: 1e-6,
		RopeBase: 10000, CompressBase: 160000, YarnFactor: 16,
		YarnOrigLen: 64, YarnBetaFast: 32, YarnBetaSlow: 1,
		HC: 2, HCEps: 1e-6, HCIters: 20,
		Experts: 2, TopK: 1, ExpertInter: 4, RouterScale: 1.5,
		ClampExp: []float32{10, 10}, ClampShexp: []float32{10, 10},
		Ratio: []int{0, 2}, KvSrc: []int{-1, 1}, IdxSrc: []int{-1, 1},
		IsKv: []bool{false, true}, IsIdx: []bool{false, true},
		IdxHeads: 2, IdxDim: 4, IdxTopK: 2, CandSrc: -1,
		EngramLayers: []int{1}, EngramIndex: []int{-1, 0},
		NGram: 2, PLEHeads: 2, PLEDim: 2,
		PLEOffsets: []int64{0, 50}, PLEVocab: []int64{47, 43},
		PLEMult: []int64{3, 5}, PadToken: 0, PLETotalRows: 100,
	}
	cfg.TokenMap = make([]int64, cfg.Vocab)
	for i := range cfg.TokenMap {
		cfg.TokenMap[i] = int64(i * 7 % 13)
	}
	rng := rand.New(rand.NewSource(7))
	tensors := map[string][]float32{}
	put := func(name string, n int, scale float32) {
		vals := make([]float32, n)
		for i := range vals {
			vals[i] = (rng.Float32()*2 - 1) * scale
		}
		tensors[name] = vals
	}
	ones := func(name string, n int) {
		vals := make([]float32, n)
		for i := range vals {
			vals[i] = 1
		}
		tensors[name] = vals
	}
	ones("output_norm.weight", cfg.Hidden)
	put("token_embd.weight", cfg.Vocab*cfg.Hidden, 0.5)
	put("output.weight", cfg.Vocab*cfg.Hidden, 0.1)
	put("per_layer_token_embd.weight", int(cfg.PLETotalRows)*cfg.PLEDim, 0.5)
	for layer := 0; layer < cfg.Layers; layer++ {
		p := "blk." + itoa(layer) + "."
		ones(p+"attn_norm.weight", cfg.Hidden)
		put(p+"attn_q_a.weight", cfg.QLora*cfg.Hidden, 0.2)
		ones(p+"attn_q_a_norm.weight", cfg.QLora)
		put(p+"attn_q_b.weight", cfg.NHead*cfg.HeadDim*cfg.QLora, 0.2)
		put(p+"attn_kv.weight", cfg.HeadDim*cfg.Hidden, 0.2)
		ones(p+"attn_kv_a_norm.weight", cfg.HeadDim)
		put(p+"attn_output_a.weight", cfg.OutGroups*cfg.OutRank*(cfg.NHead/cfg.OutGroups*cfg.HeadDim), 0.2)
		put(p+"attn_output_b.weight", cfg.Hidden*cfg.OutGroups*cfg.OutRank, 0.2)
		put(p+"attn_sinks.weight", cfg.NHead, 0.1)
		for _, kind := range []string{"attn", "ffn"} {
			put(p+"hc_"+kind+"_fn.weight", cfg.mixDim()*cfg.HC*cfg.Hidden, 0.05)
			put(p+"hc_"+kind+"_base.weight", cfg.mixDim(), 0.05)
			ones(p+"hc_"+kind+"_scale.weight", 3)
		}
		ones(p+"ffn_norm.weight", cfg.Hidden)
		put(p+"ffn_gate_inp.weight", cfg.Experts*cfg.Hidden, 0.2)
		put(p+"exp_probs_b.bias", cfg.Experts, 0.05)
		put(p+"ffn_gate_shexp.weight", cfg.ExpertInter*cfg.Hidden, 0.2)
		put(p+"ffn_up_shexp.weight", cfg.ExpertInter*cfg.Hidden, 0.2)
		put(p+"ffn_down_shexp.weight", cfg.Hidden*cfg.ExpertInter, 0.2)
		if cfg.IsKv[layer] {
			put(p+"attn_compressor_kv.weight", cfg.HeadDim*cfg.Hidden, 0.2)
			put(p+"attn_compressor_gate.weight", cfg.HeadDim*cfg.Hidden, 0.2)
			ones(p+"attn_compressor_norm.weight", cfg.HeadDim)
			put(p+"indexer.attn_k.weight", cfg.IdxDim*cfg.HeadDim, 0.2)
			ones(p+"indexer.k_norm.weight", cfg.IdxDim)
		}
		if cfg.IsIdx[layer] {
			put(p+"indexer.attn_q_b.weight", cfg.IdxHeads*cfg.IdxDim*cfg.QLora, 0.2)
			put(p+"indexer.proj.weight", cfg.IdxHeads*cfg.Hidden, 0.2)
		}
		if cfg.EngramIndex[layer] >= 0 {
			put(p+"engram_kv.weight", cfg.Hidden*(cfg.HC+1)*cfg.hashCols()*cfg.PLEDim, 0.2)
			ones(p+"engram_gate.weight", cfg.HC*cfg.Hidden)
		}
	}
	experts := func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		mk := func(rows, cols int) []float32 {
			vals := make([]float32, rows*cols)
			r := rand.New(rand.NewSource(int64(layer*10 + expert)))
			for i := range vals {
				vals[i] = (r.Float32()*2 - 1) * 0.2
			}
			return vals
		}
		return expertFFNWeights{
			Gate: mk(cfg.ExpertInter, cfg.Hidden), Up: mk(cfg.ExpertInter, cfg.Hidden),
			Down: mk(cfg.Hidden, cfg.ExpertInter), Hidden: cfg.Hidden, Inter: cfg.ExpertInter,
		}, fetchStats{Bytes: 3, Slices: 3}, nil
	}
	model, err := newDS41Model(cfg, memDS41Source{tensors}, experts)
	if err != nil {
		t.Fatal(err)
	}
	return model, cfg
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	s := ""
	for n > 0 {
		s = string(rune('0'+n%10)) + s
		n /= 10
	}
	return s
}

func TestDS41TinyForwardGenerate(t *testing.T) {
	model, cfg := tinyDS41(t)
	st := model.newState()
	var logits []float32
	for pos, tok := range []int{1, 2, 3, 4} {
		st.history = append(st.history, tok)
		var err error
		logits, _, err = model.forwardToken(tok, pos, st)
		if err != nil {
			t.Fatalf("pos %d: %v", pos, err)
		}
		if len(logits) != cfg.Vocab {
			t.Fatalf("logits %d want %d", len(logits), cfg.Vocab)
		}
		for _, v := range logits {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("non-finite logit at pos %d: %v", pos, logits)
			}
		}
	}
	// Window capped at 3; ratio-2 compressor produced 2 rows (groups
	// 0-1 and 2-3) with matching indexer keys; selection exists.
	if len(st.window[0]) != 3 || len(st.window[1]) != 3 {
		t.Fatalf("window lens %d/%d want 3/3", len(st.window[0]), len(st.window[1]))
	}
	comp := st.comp[1]
	if comp == nil || len(comp.rows) != 2 || len(comp.indexKeys) != 2 {
		t.Fatalf("comp rows=%v", comp)
	}
	if len(st.selection) == 0 || len(st.selection) > cfg.IdxTopK {
		t.Fatalf("selection=%v", st.selection)
	}
	// Greedy generate is deterministic.
	gen := func() []int {
		out, stats, err := model.Generate([]int{1, 2}, 3,
			SamplerConfig{Temperature: 0, RepeatPenalty: 1}, []int{15}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if stats.Slices == 0 {
			t.Fatal("no expert fetch stats")
		}
		return out
	}
	a, b := gen(), gen()
	if len(a) != len(b) {
		t.Fatalf("generate %v vs %v", a, b)
	}
	for i := range a {
		if a[i] != b[i] || a[i] < 0 || a[i] >= cfg.Vocab {
			t.Fatalf("generate %v vs %v", a, b)
		}
	}
}

func TestParseDS41ConfigArrays(t *testing.T) {
	// Minimal metadata: arrays missing must error naming the key.
	info := &GGUFInfo{
		Metadata: map[string]string{
			"general.architecture":                            "deepseek41",
			"deepseek41.block_count":                          "40",
			"deepseek41.attention.head_count":                 "64",
			"deepseek41.attention.head_count_kv":              "1",
			"deepseek41.attention.key_length":                 "512",
			"deepseek41.attention.value_length":               "512",
			"deepseek41.rope.dimension_count":                 "64",
			"deepseek41.attention.q_lora_rank":                "1280",
			"deepseek41.attention.output_group_count":         "8",
			"deepseek41.attention.output_lora_rank":           "1024",
			"deepseek41.attention.sliding_window":             "128",
			"deepseek41.attention.layer_norm_rms_epsilon":     "1e-20",
			"deepseek41.rope.freq_base":                       "10000",
			"deepseek41.attention.compress_rope_freq_base":    "160000",
			"deepseek41.rope.scaling.type":                    "yarn",
			"deepseek41.rope.scaling.factor":                  "16",
			"deepseek41.rope.scaling.original_context_length": "65536",
			"deepseek41.rope.scaling.yarn_beta_fast":          "32",
			"deepseek41.rope.scaling.yarn_beta_slow":          "1",
			"deepseek41.hyper_connection.count":               "4",
			"deepseek41.hyper_connection.epsilon":             "1e-06",
			"deepseek41.hyper_connection.sinkhorn_iterations": "20",
			"deepseek41.expert_count":                         "384",
			"deepseek41.expert_used_count":                    "6",
			"deepseek41.expert_feed_forward_length":           "2304",
			"deepseek41.expert_gating_func":                   "4",
			"deepseek41.attention.indexer.head_count":         "32",
			"deepseek41.attention.indexer.key_length":         "128",
			"deepseek41.attention.indexer.top_k":              "512",
		},
		Tensors: []TensorInfo{{Name: "token_embd.weight", Dims: []uint64{5120, 129280}}},
	}
	_, err := parseDS41Config(info)
	if err == nil || !strings.Contains(err.Error(), "compress_ratios") {
		t.Fatalf("err=%v want compress_ratios named", err)
	}
	// Wrong gating func refuses.
	info.Metadata["deepseek41.expert_gating_func"] = "2"
	if _, err := parseDS41Config(info); err == nil ||
		!strings.Contains(err.Error(), "sqrtsoftplus") {
		t.Fatalf("err=%v want gating refusal", err)
	}
}

// recordingDS41Source wraps a source and records matrix() requests.
type recordingDS41Source struct {
	inner ds41Source
	mu    sync.Mutex
	seen  map[string][2]int
}

func (r *recordingDS41Source) matrix(name string, rows, cols int) (weightMatrix, error) {
	r.mu.Lock()
	if r.seen == nil {
		r.seen = map[string][2]int{}
	}
	r.seen[name] = [2]int{rows, cols}
	r.mu.Unlock()
	return r.inner.matrix(name, rows, cols)
}
func (r *recordingDS41Source) vector(name string, n int) ([]float32, error) {
	return r.inner.vector(name, n)
}
func (r *recordingDS41Source) rows(name string, start, count, cols int) ([]float32, error) {
	return r.inner.rows(name, start, count, cols)
}

// The prefetch set must cover every deterministic matrix the forward
// actually requests (else prefetch misses the bottleneck tensor),
// with identical shapes.
func TestDS41LayerMatricesCoverForward(t *testing.T) {
	model, cfg := tinyDS41(t)
	rec := &recordingDS41Source{inner: model.src}
	model.src = rec
	st := model.newState()
	for pos, tok := range []int{1, 2} { // pos1 completes ratio-2 group
		st.history = append(st.history, tok)
		if _, _, err := model.forwardToken(tok, pos, st); err != nil {
			t.Fatal(err)
		}
	}
	specs := map[string][2]int{}
	for layer := 0; layer < cfg.Layers; layer++ {
		for _, s := range cfg.layerMatrices(layer) {
			specs[s.name] = [2]int{s.rows, s.cols}
		}
	}
	for name, shape := range rec.seen {
		want, ok := specs[name]
		if !ok {
			t.Fatalf("forward requested %s not in prefetch set", name)
		}
		if want != shape {
			t.Fatalf("%s prefetch shape %v, forward %v", name, want, shape)
		}
	}
	// Compressor gate + indexer key only fire on group completion;
	// both must be prefetched anyway.
	for _, name := range []string{"blk.1.attn_compressor_gate.weight", "blk.1.indexer.attn_k.weight", "blk.1.engram_kv.weight"} {
		if _, ok := specs[name]; !ok {
			t.Fatalf("prefetch set missing %s", name)
		}
	}
}

func TestDS41ExpertCacheAndPrediction(t *testing.T) {
	var mu sync.Mutex
	fetches := map[[2]int]int{}
	inner := func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		mu.Lock()
		fetches[[2]int{layer, expert}]++
		mu.Unlock()
		mk := func(n int) []float32 { return make([]float32, n) }
		return expertFFNWeights{Gate: mk(32), Up: mk(32), Down: mk(32),
			Hidden: 8, Inter: 4}, fetchStats{Bytes: 99, Slices: 3}, nil
	}
	// One expert = 96 float32 = 384B; budget holds exactly two.
	cache := newDS41ExpertCache(inner, 768)
	src := cache.source()
	if _, st, err := src(0, 5); err != nil || st.Bytes != 99 {
		t.Fatalf("first fetch stats=%v err=%v", st, err)
	}
	if _, st, err := src(0, 5); err != nil || st.Bytes != 0 || st.Slices != 0 {
		t.Fatalf("ram hit must report no fetch: stats=%v err=%v", st, err)
	}
	if fetches[[2]int{0, 5}] != 1 || cache.ramHits != 1 {
		t.Fatalf("fetches=%v ramHits=%d", fetches, cache.ramHits)
	}
	// Prediction: record layer 1 choices, prefetch, then demand is a hit.
	cache.record(1, []ExpertChoice{{Expert: 7}, {Expert: 9}})
	cache.prefetchPredicted(1)
	if _, _, err := src(1, 7); err != nil {
		t.Fatal(err)
	}
	if _, _, err := src(1, 9); err != nil {
		t.Fatal(err)
	}
	if fetches[[2]int{1, 7}] != 1 || fetches[[2]int{1, 9}] != 1 {
		t.Fatalf("prefetch fetches=%v", fetches)
	}
	// Budget 768B = 2 experts: layer0 expert5 (LRU) must be evicted.
	cache.mu.Lock()
	_, kept5 := cache.entries[[2]int{0, 5}]
	bytes := cache.bytes
	cache.mu.Unlock()
	if kept5 || bytes > 768 {
		t.Fatalf("eviction failed: kept5=%v bytes=%d", kept5, bytes)
	}
}

// Matrix RAM cache: prefetched entries serve matrix() with no fetch,
// eviction never drops the keepLayer (prefetched next layer).
func TestDS41MatrixCacheEvictionKeepsPrefetch(t *testing.T) {
	s := &shardDS41Source{budget: 100, keepLayer: 3, cache: map[string]*ds41CacheEntry{}}
	put := func(name string, layer int, bytes int) {
		e := &ds41CacheEntry{ready: make(chan struct{}), layer: layer}
		s.mu.Lock()
		s.clock++
		e.lastUse = s.clock
		s.cache[name] = e
		s.mu.Unlock()
		s.finish(name, e, weightMatrix{f32: make([]float32, bytes/4), rows: 1, cols: bytes / 4}, nil)
	}
	put("blk.3.attn_q_b.weight", 3, 80) // prefetched next layer, oldest
	put("blk.2.attn_q_b.weight", 2, 80) // over budget, but just-inserted is protected
	put("blk.2.attn_kv.weight", 2, 80)  // now LRU non-keep entry (blk.2 q_b) must go
	s.mu.Lock()
	_, keep := s.cache["blk.3.attn_q_b.weight"]
	_, gone := s.cache["blk.2.attn_q_b.weight"]
	s.mu.Unlock()
	if !keep || gone {
		t.Fatalf("keep=%v gone=%v, want prefetched kept, older-layer evicted", keep, gone)
	}
	w, err := s.matrix("blk.3.attn_q_b.weight", 1, 20)
	if err != nil || len(w.f32) != 20 {
		t.Fatalf("ram hit w=%v err=%v", w, err)
	}
	if got := s.fetchStats(); got.RamHits != 1 || got.Bytes != 0 {
		t.Fatalf("stats=%+v want 1 ram hit, 0 fetched bytes", got)
	}
	if _, err := s.matrix("blk.3.attn_q_b.weight", 2, 20); err == nil {
		t.Fatal("shape mismatch on cached matrix must error")
	}
	// Failed prefetch does not poison the entry.
	e := &ds41CacheEntry{ready: make(chan struct{}), layer: 4}
	s.mu.Lock()
	s.cache["blk.4.attn_kv.weight"] = e
	s.mu.Unlock()
	s.finish("blk.4.attn_kv.weight", e, weightMatrix{}, fmt.Errorf("boom"))
	s.mu.Lock()
	_, poisoned := s.cache["blk.4.attn_kv.weight"]
	s.mu.Unlock()
	if poisoned {
		t.Fatal("failed entry must be removed for retry")
	}
}

// TestDS41BenchLayers is a manual probe against the real shards,
// gated by LIGHTLLAMA_DS41_BENCH=1 so CI never touches the network.
// It reports exact per-layer deterministic/expert bytes and SSD-cache
// presence, then (only if the bench layers are fully cached, or
// LIGHTLLAMA_DS41_BENCH_ALLOW_FETCH=1) times layerForward passes:
// pass 1 = SSD-warm/RAM-cold, later passes = RAM-cache warm.
// LIGHTLLAMA_DS41_BENCH_LAYERS / _PASSES size the run.
func TestDS41BenchLayers(t *testing.T) {
	if os.Getenv("LIGHTLLAMA_DS41_BENCH") == "" {
		t.Skip("set LIGHTLLAMA_DS41_BENCH=1")
	}
	envInt := func(name string, def int) int {
		if v, err := strconv.Atoi(os.Getenv(name)); err == nil && v > 0 {
			return v
		}
		return def
	}
	logf := func(format string, args ...any) {
		fmt.Fprintf(os.Stderr, "ds41bench "+format+"\n", args...)
	}
	nLayers := envInt("LIGHTLLAMA_DS41_BENCH_LAYERS", 2)
	passes := envInt("LIGHTLLAMA_DS41_BENCH_PASSES", 2)

	set, err := inspectShardModel(aliases["deepseek-v4.1:flash"])
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := parseDS41Config(set.Merged)
	if err != nil {
		t.Fatal(err)
	}
	logf("cfg hidden=%d layers=%d vocab=%d heads=%d headdim=%d qlora=%d experts=%d topk=%d inter=%d hc=%d",
		cfg.Hidden, cfg.Layers, cfg.Vocab, cfg.NHead, cfg.HeadDim, cfg.QLora,
		cfg.Experts, cfg.TopK, cfg.ExpertInter, cfg.HC)

	chunkCached := func(key string, want int64) bool {
		sum := sha256.Sum256([]byte(key))
		path := filepath.Join(home(), "cache", "chunks", hex.EncodeToString(sum[:])+".bin")
		fi, err := os.Stat(path)
		return err == nil && fi.Size() == want
	}
	detBytes := func(layer int) (total, cached int64, missing []string) {
		for _, spec := range cfg.layerMatrices(layer) {
			st, ok := set.tensor(spec.name)
			if !ok {
				t.Fatalf("tensor %s missing", spec.name)
			}
			length := int64(tensorBytes(st.Tensor))
			total += length
			sm := set.shardModel(st.Shard)
			key := fmt.Sprintf("%s/%s:%s:%d:%d", sm.Repo, sm.File, spec.name, st.absOffset(), length)
			if chunkCached(key, length) {
				cached += length
			} else {
				missing = append(missing, fmt.Sprintf("%s(%s,%dB)", spec.name, ggmlTypes[st.Tensor.Type].name, length))
			}
		}
		return total, cached, missing
	}
	expertBytes := func(layer int) int64 {
		var total int64
		for _, kind := range []string{"gate", "up", "down"} {
			st, ok := set.tensor(fmt.Sprintf("blk.%d.ffn_%s_exps.weight", layer, kind))
			if !ok {
				t.Fatalf("expert tensor layer %d %s missing", layer, kind)
			}
			total += int64(tensorBytes(st.Tensor)) / int64(cfg.Experts)
		}
		return total
	}
	var allDet int64
	for layer := 0; layer < cfg.Layers; layer++ {
		total, _, _ := detBytes(layer)
		allDet += total
	}
	head, _ := set.tensor("output.weight")
	embd, _ := set.tensor("token_embd.weight")
	logf("deterministic all-layers=%.1fMB avg/layer=%.1fMB expert=%.2fMB topk/layer=%.1fMB output.weight=%s %.1fMB token_embd=%s %.1fMB",
		float64(allDet)/(1<<20), float64(allDet)/float64(cfg.Layers)/(1<<20),
		float64(expertBytes(0))/(1<<20), float64(expertBytes(0)*int64(cfg.TopK))/(1<<20),
		ggmlTypes[head.Tensor.Type].name, float64(tensorBytes(head.Tensor))/(1<<20),
		ggmlTypes[embd.Tensor.Type].name, float64(tensorBytes(embd.Tensor))/(1<<20))
	// Type breakdown of one typical layer.
	types := map[string]int64{}
	for _, spec := range cfg.layerMatrices(2) {
		st, _ := set.tensor(spec.name)
		types[ggmlTypes[st.Tensor.Type].name] += int64(tensorBytes(st.Tensor))
		logf("  L2 %-42s %-8s %9dB %dx%d", spec.name, ggmlTypes[st.Tensor.Type].name,
			tensorBytes(st.Tensor), spec.rows, spec.cols)
	}
	logf("L2 deterministic by type: %v", types)

	missingAny := false
	for layer := 0; layer < nLayers; layer++ {
		total, cached, missing := detBytes(layer)
		logf("layer %d deterministic=%.1fMB cached=%.1fMB missing=%v expert=%.2fMB",
			layer, float64(total)/(1<<20), float64(cached)/(1<<20), missing,
			float64(expertBytes(layer))/(1<<20))
		if len(missing) > 0 {
			missingAny = true
		}
	}
	assemblyStart := time.Now()
	model, err := loadDS41ModelShards(set)
	if err != nil {
		t.Fatal(err)
	}
	logf("assembly %.2fs (resident vectors)", time.Since(assemblyStart).Seconds())
	if missingAny && os.Getenv("LIGHTLLAMA_DS41_BENCH_ALLOW_FETCH") == "" {
		logf("bench layers not fully SSD-cached; skipping forward (set LIGHTLLAMA_DS41_BENCH_ALLOW_FETCH=1 to download)")
		return
	}
	const token = 1000
	emb, err := model.src.rows("token_embd.weight", token, 1, cfg.Hidden)
	if err != nil {
		t.Fatal(err)
	}
	for pass := 0; pass < passes; pass++ {
		streams := make([]float32, cfg.HC*cfg.Hidden)
		for j := 0; j < cfg.HC; j++ {
			copy(streams[j*cfg.Hidden:], emb)
		}
		preMix := make([]float32, cfg.HC)
		preMix[0] = 1
		st := model.newState()
		st.history = []int{token}
		model.prefetchLayer(0)
		passStart := time.Now()
		for layer := 0; layer < nLayers; layer++ {
			if layer+1 < nLayers { // don't download beyond the bench
				model.prefetchLayer(layer + 1)
			}
			start := time.Now()
			var stats fetchStats
			streams, preMix, stats, err = model.layerForward(layer, streams, preMix, 0, st)
			if err != nil {
				t.Fatalf("pass %d layer %d: %v", pass, layer, err)
			}
			src := model.src.(*shardDS41Source).fetchStats()
			expLine := "expert cache off"
			if model.expCache != nil {
				expLine = model.expCache.statsLine()
			}
			logf("pass %d layer %d %.2fs expert_bytes=%d hits=%d misses=%d | mat_bytes=%d mat_hits=%d mat_misses=%d mat_ram_hits=%d mat_fetch_s=%.2f | %s",
				pass, layer, time.Since(start).Seconds(), stats.Bytes, stats.CacheHits, stats.CacheMisses,
				src.Bytes, src.Hits, src.Misses, src.RamHits, float64(src.FetchNs)/1e9,
				expLine)
		}
		logf("pass %d total %.2fs for %d layers (%.2fs/layer)", pass,
			time.Since(passStart).Seconds(), nLayers, time.Since(passStart).Seconds()/float64(nLayers))
	}
}

func TestDS41LMHeadParallelMatchesNaive(t *testing.T) {
	const vocab, hidden = 5000, 32
	rng := rand.New(rand.NewSource(3))
	w := make([]float32, vocab*hidden)
	for i := range w {
		w[i] = rng.Float32()*2 - 1
	}
	h := make([]float32, hidden)
	for i := range h {
		h[i] = rng.Float32()*2 - 1
	}
	fetch := func(start, count int) ([]float32, error) {
		return w[start*hidden : (start+count)*hidden], nil
	}
	got, err := ds41LMHead(h, vocab, hidden, 1024, fetch)
	if err != nil {
		t.Fatal(err)
	}
	for r := 0; r < vocab; r++ {
		var sum float64
		for c := 0; c < hidden; c++ {
			sum += float64(w[r*hidden+c] * h[c])
		}
		if !approxEq(float64(got[r]), sum, 1e-4) {
			t.Fatalf("logit %d=%v want %v", r, got[r], sum)
		}
	}
	if _, err := ds41LMHead(h, vocab, hidden, 1024,
		func(start, count int) ([]float32, error) { return nil, fmt.Errorf("nope") }); err == nil {
		t.Fatal("fetch error must propagate")
	}
}
