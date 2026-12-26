package main

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

func approx(a, b, tol float64) bool { return math.Abs(a-b) <= tol }

// Router -> fetch -> FFN with known weights, expected value computed by hand:
// x=[1,-1], router logits=[2,-0.5], softmax renorm over top-2.
// expert0 FFN = silu(x)*x; expert1 gate=2I so FFN = silu(2x)*x.
func TestMoeForwardKnownWeights(t *testing.T) {
	x := []float32{1, -1}
	router := []float32{2, 0, 0, 0.5}
	ident := []float32{1, 0, 0, 1}
	var fetches atomic.Int32
	src := func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		fetches.Add(1)
		gate := ident
		if expert == 1 {
			gate = []float32{2, 0, 0, 2}
		}
		return expertFFNWeights{Gate: gate, Up: ident, Down: ident, Hidden: 2, Inter: 2},
			fetchStats{Bytes: 48, Slices: 3, CacheMisses: 3}, nil
	}
	out, choices, stats, err := moeForward(x, router, 2, 2, 0, routerConfig{}, src)
	if err != nil {
		t.Fatal(err)
	}
	if len(choices) != 2 || choices[0].Expert != 0 || choices[1].Expert != 1 {
		t.Fatalf("choices=%v", choices)
	}
	p0 := math.Exp(2) / (math.Exp(2) + math.Exp(-0.5))
	p1 := 1 - p0
	silu := func(v float64) float64 { return v / (1 + math.Exp(-v)) }
	want0 := p0*silu(1)*1 + p1*silu(2)*1
	want1 := p0*silu(-1)*-1 + p1*silu(-2)*-1
	if !approx(float64(out[0]), want0, 1e-5) || !approx(float64(out[1]), want1, 1e-5) {
		t.Fatalf("out=%v want=[%f %f]", out, want0, want1)
	}
	if stats.Bytes != 96 || stats.Slices != 6 || fetches.Load() != 2 {
		t.Fatalf("stats=%+v fetches=%d", stats, fetches.Load())
	}
}

// Only routed experts are fetched; a fetch error aborts with stats intact.
func TestMoeForwardTop1AndError(t *testing.T) {
	x := []float32{1, 0}
	router := []float32{5, 0, 0, 5, 0, 0} // 3 experts, expert0 wins
	ident := []float32{1, 0, 0, 1}
	var fetched []int
	src := func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		fetched = append(fetched, expert)
		return expertFFNWeights{Gate: ident, Up: ident, Down: ident, Hidden: 2, Inter: 2}, fetchStats{Bytes: 10, Slices: 3}, nil
	}
	if _, choices, _, err := moeForward(x, router, 3, 1, 7, routerConfig{}, src); err != nil || len(choices) != 1 || choices[0].Expert != 0 {
		t.Fatalf("choices=%v err=%v", choices, err)
	}
	if len(fetched) != 1 || fetched[0] != 0 {
		t.Fatalf("fetched=%v, want only expert 0", fetched)
	}
	bad := func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		return expertFFNWeights{}, fetchStats{Bytes: 123, Slices: 1}, errTest
	}
	_, _, stats, err := moeForward(x, router, 3, 1, 0, routerConfig{}, bad)
	if err == nil || stats.Bytes != 123 {
		t.Fatalf("err=%v stats=%+v", err, stats)
	}
}

var errTest = &testError{"boom"}

type testError struct{ s string }

func (e *testError) Error() string { return e.s }

// Sigmoid routing: bias changes selection, weight excludes bias (DeepSeek).
func TestMoeRouteSigmoidBias(t *testing.T) {
	logits := []float32{2, 0} // sigmoid: .881, .5
	choices := moeRoute(logits, routerConfig{Mode: "sigmoid", Bias: []float32{0, 1}, Scale: 2}, 1)
	if len(choices) != 1 || choices[0].Expert != 1 {
		t.Fatalf("choices=%v, want expert1 selected via bias", choices)
	}
	if !approx(float64(choices[0].Weight), 1.0, 1e-6) { // sigmoid(0)*2, no renorm
		t.Fatalf("weight=%f want 1", choices[0].Weight)
	}
	// Softmax without renorm keeps raw probabilities.
	choices = moeRoute([]float32{0, 0, 0}, routerConfig{Mode: "softmax"}, 2)
	if !approx(float64(choices[0].Weight), 1.0/3, 1e-6) {
		t.Fatalf("weight=%f want 1/3", choices[0].Weight)
	}
}

// GQA: 2 query heads share 1 KV head; expected from manual softmax.
func TestAttentionGQA(t *testing.T) {
	cache := &KVCache{}
	cache.Append([]float32{1, 0}, []float32{10, 20})
	cache.Append([]float32{0, 1}, []float32{30, 40})
	out := attentionGQA([]float32{1, 0, 0, 1}, cache, 2, 1, 2)
	// head0 q=[1,0]: scores [1/sqrt2, 0]; head1 q=[0,1]: scores [0, 1/sqrt2]
	w := math.Exp(1/math.Sqrt2) / (math.Exp(1/math.Sqrt2) + 1)
	want := []float64{w*10 + (1-w)*30, w*20 + (1-w)*40, (1-w)*10 + w*30, (1-w)*20 + w*40}
	for i := range want {
		if !approx(float64(out[i]), want[i], 1e-4) {
			t.Fatalf("out=%v want=%v", out, want)
		}
	}
	if got := attentionGQA([]float32{1, 0}, &KVCache{}, 1, 1, 2); got[0] != 0 || got[1] != 0 {
		t.Fatalf("empty cache out=%v", got)
	}
}

func TestRopeHalfPos0Identity(t *testing.T) {
	x := []float32{1, 2, 3, 4}
	out := ropeHalf(x, 0, 10000)
	for i := range x {
		if out[i] != x[i] {
			t.Fatalf("pos0 ropeHalf=%v want %v", out, x)
		}
	}
	// Norm preserved at any position.
	out = ropeHalf(x, 7, 10000)
	if !approx(vecNorm(out), vecNorm(x), 1e-5) {
		t.Fatalf("norm changed: %v", out)
	}
}

// IQ expert slice sizing: the whole point of correct ggml geometry.
func TestExpertSliceBytesIQ(t *testing.T) {
	gate := TensorInfo{Name: "blk.0.ffn_gate_exps.weight", Dims: []uint64{2048, 768, 128}, Type: 19} // IQ1_S
	total := tensorBytes(gate)
	wantSlice := uint64(2048 * 768 / 256 * 50)
	if total != wantSlice*128 {
		t.Fatalf("total=%d want %d", total, wantSlice*128)
	}
	// Out-of-range expert fails before any network fetch.
	m := Model{Name: "t", Repo: "r", File: "f.gguf"}
	info := &GGUFInfo{DataStart: 0}
	if _, _, err := fetchExpertSlice(m, info, gate, 128); err == nil {
		t.Fatal("expert 128 of 128 must error")
	}
	if _, _, err := fetchExpertSlice(m, info, gate, -1); err == nil {
		t.Fatal("expert -1 must error")
	}
}

func TestDequantSupportedIQ(t *testing.T) {
	tn := TensorInfo{Name: "blk.0.ffn_gate_exps.weight", Dims: []uint64{256}, Type: 19}
	vals, err := dequantTensor(tn, make([]byte, 50))
	if err != nil || len(vals) != 256 {
		t.Fatalf("vals=%d err=%v", len(vals), err)
	}
}

// Cache: wrong-length cached chunk is refetched; wrong-length fetch is
// rejected and not stored.
func TestCacheChunkSizedValidation(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	// SSD self-heal is under test; a RAM-tier copy would (correctly)
	// serve the slice without noticing the corrupted chunk file.
	t.Setenv("LIGHTLLAMA_EXPERT_RAM_CACHE_MB", "0")
	calls := 0
	fetch := func() ([]byte, error) { calls++; return []byte{1, 2, 3, 4}, nil }
	data, hit, err := cacheChunkSized("k", 4, fetch)
	if err != nil || hit || len(data) != 4 || calls != 1 {
		t.Fatalf("data=%v hit=%v err=%v calls=%d", data, hit, err, calls)
	}
	if _, hit, _ = cacheChunkSized("k", 4, fetch); !hit || calls != 1 {
		t.Fatalf("second call hit=%v calls=%d", hit, calls)
	}
	// Corrupt the cached file, then a sized read must refetch.
	entries, _ := os.ReadDir(filepath.Join(home(), "cache", "chunks"))
	for _, e := range entries {
		_ = os.WriteFile(filepath.Join(home(), "cache", "chunks", e.Name()), []byte{9}, 0o644)
	}
	if data, hit, err = cacheChunkSized("k", 4, fetch); err != nil || hit || len(data) != 4 || calls != 2 {
		t.Fatalf("after corrupt: data=%v hit=%v err=%v calls=%d", data, hit, err, calls)
	}
	short := func() ([]byte, error) { return []byte{1}, nil }
	if _, _, err := cacheChunkSized("k2", 4, short); err == nil {
		t.Fatal("short fetch must error")
	}
}

// End to end offline: seed the SSD cache with F32 expert slices, then
// router -> cdnExpertSource (cache hits) -> MoE FFN must compute.
func TestCDNExpertSourceFromSeededCache(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	m := Model{Name: "test-moe", Repo: "test/repo", File: "model.gguf"}
	// hidden=2 inter=2 experts=2, F32. gate/up/down identity per expert.
	ident := make([]byte, 16)
	for i, v := range []float32{1, 0, 0, 1} {
		binary.LittleEndian.PutUint32(ident[i*4:], math.Float32bits(v))
	}
	mk := func(name string, offset uint64) TensorInfo {
		return TensorInfo{Name: name, Dims: []uint64{2, 2, 2}, Type: 0, Offset: offset}
	}
	info := &GGUFInfo{DataStart: 0, Tensors: []TensorInfo{
		mk("blk.0.ffn_gate_exps.weight", 0),
		mk("blk.0.ffn_up_exps.weight", 32),
		mk("blk.0.ffn_down_exps.weight", 64),
	}}
	for _, tn := range info.Tensors {
		for expert := 0; expert < 2; expert++ {
			start := int64(tn.Offset) + int64(expert*16)
			key := expertCacheKey(m, tn, expert, start, 16)
			if _, _, err := cacheChunkSized(key, 16, func() ([]byte, error) { return ident, nil }); err != nil {
				t.Fatal(err)
			}
		}
	}
	x := []float32{1, -1}
	router := []float32{2, 0, 0, 0.5}
	out, choices, stats, err := moeForward(x, router, 2, 2, 0, routerConfig{}, cdnExpertSource(m, info))
	if err != nil {
		t.Fatal(err)
	}
	if len(choices) != 2 || stats.CacheHits != 6 || stats.CacheMisses != 0 || stats.Bytes != 96 {
		t.Fatalf("choices=%v stats=%+v", choices, stats)
	}
	// Both experts identity FFN: out = silu(x)*x regardless of weights.
	silu := func(v float64) float64 { return v / (1 + math.Exp(-v)) }
	if !approx(float64(out[0]), silu(1), 1e-5) || !approx(float64(out[1]), -silu(-1), 1e-5) {
		t.Fatalf("out=%v", out)
	}
	// Missing layer tensors error clearly (split-shard case).
	if _, _, _, err := moeForward(x, router, 2, 1, 3, routerConfig{}, cdnExpertSource(m, info)); err == nil ||
		!strings.Contains(err.Error(), "blk.3.ffn_gate_exps.weight") {
		t.Fatalf("err=%v", err)
	}
}

// forwardBlockMoE: attention residual + routed FFN + shared expert.
func TestForwardBlockMoE(t *testing.T) {
	dim := 2
	ident := []float32{1, 0, 0, 1}
	w := moeBlockWeights{
		transformerWeights: transformerWeights{
			AttnNorm: []float32{1, 1}, Wq: ident, Wk: ident, Wv: ident, Wo: ident,
			FFNNorm: []float32{1, 1}, Dim: dim, Hidden: dim,
		},
		Router: []float32{3, 0, 0, 0}, NExpert: 2, TopK: 1, Layer: 0,
	}
	src := func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		return expertFFNWeights{Gate: ident, Up: ident, Down: ident, Hidden: 2, Inter: 2}, fetchStats{Slices: 3}, nil
	}
	kv := &KVCache{}
	out, choices, _, err := forwardBlockMoE([]float32{1, 0}, w, kv, 0, src)
	if err != nil {
		t.Fatal(err)
	}
	if kv.Len() != 1 || len(choices) != 1 || choices[0].Expert != 0 {
		t.Fatalf("kv=%d choices=%v", kv.Len(), choices)
	}
	for _, v := range out {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("out=%v not finite", out)
		}
	}
}

// onRoute fires after routing, before any expert fetch (single and
// batch forms), so next-layer prefetch overlaps this layer's fetch.
func TestMoeOnRouteBeforeFetch(t *testing.T) {
	ident := []float32{1, 0, 0, 1}
	var mu sync.Mutex
	var order []string
	appendOrder := func(v string) { mu.Lock(); order = append(order, v); mu.Unlock() }
	src := func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		appendOrder("fetch")
		return expertFFNWeights{Gate: ident, Up: ident, Down: ident, Hidden: 2, Inter: 2}, fetchStats{}, nil
	}
	onRoute := func(choices []ExpertChoice) {
		if len(choices) != 1 {
			t.Errorf("choices=%v", choices)
		}
		appendOrder("route")
	}
	if _, _, _, err := moeForwardLogitsOnRoute([]float32{1, -1}, []float32{2, 0}, 1, 0, routerConfig{}, src, onRoute); err != nil {
		t.Fatal(err)
	}
	if len(order) != 2 || order[0] != "route" || order[1] != "fetch" {
		t.Fatalf("order=%v, want [route fetch]", order)
	}
	order = nil
	onRouteBatch := func(choicesAll [][]ExpertChoice) { appendOrder("route") }
	xs := [][]float32{{1, -1}, {0, 1}}
	logits := [][]float32{{2, 0}, {0, 2}}
	if _, _, _, err := moeForwardLogitsBatchOnRoute(xs, logits, 1, 0, routerConfig{}, src, onRouteBatch); err != nil {
		t.Fatal(err)
	}
	if len(order) == 0 || order[0] != "route" {
		t.Fatalf("batch order=%v, want route first", order)
	}
}
