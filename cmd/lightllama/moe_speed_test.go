package main

// MoE speed tests (agente MoE gigante): qwen4 trunk RAM cache +
// next-layer prefetch + expert prediction hook, deepseek41 prefill
// LM-head skip, parallel expert slice fetch, bounded/deduped
// prefetchExperts, and trace-driven probable-expert prewarm.

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestSpeedEnvMB(t *testing.T) {
	t.Setenv("LIGHTLLAMA_TEST_MB", "")
	if got := speedEnvMB("LIGHTLLAMA_TEST_MB", 384); got != 384<<20 {
		t.Fatalf("unset=%d", got)
	}
	t.Setenv("LIGHTLLAMA_TEST_MB", "0")
	if got := speedEnvMB("LIGHTLLAMA_TEST_MB", 384); got != 0 {
		t.Fatalf("zero=%d, want disabled", got)
	}
	t.Setenv("LIGHTLLAMA_TEST_MB", "12")
	if got := speedEnvMB("LIGHTLLAMA_TEST_MB", 384); got != 12<<20 {
		t.Fatalf("12=%d", got)
	}
	t.Setenv("LIGHTLLAMA_TEST_MB", "bogus")
	if got := speedEnvMB("LIGHTLLAMA_TEST_MB", 384); got != 384<<20 {
		t.Fatalf("bogus=%d, want default", got)
	}
}

// The trunk RAM cache singleflights concurrent demand, serves
// prefetched tensors with no refetch, and evicts LRU while protecting
// the layer being prefetched.
func TestQwen4RawCacheSingleflightPrefetchEvict(t *testing.T) {
	var calls atomic.Int64
	inner := func(name string) (TensorInfo, []byte, error) {
		calls.Add(1)
		time.Sleep(10 * time.Millisecond) // force overlap
		return TensorInfo{Name: name, Type: 0}, make([]byte, 100), nil
	}
	c := newQwen4RawCache(inner, 250) // room for 2.5 tensors
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, data, err := c.get("blk.0.a"); err != nil || len(data) != 100 {
				t.Errorf("get: len=%d err=%v", len(data), err)
			}
		}()
	}
	wg.Wait()
	if calls.Load() != 1 {
		t.Fatalf("inner calls=%d, want 1 (singleflight)", calls.Load())
	}
	// Prefetch layer 1, then demand must hit RAM (no new inner call
	// for that name) even though inserting it evicts the LRU entry.
	c.prefetch(1, []string{"blk.1.b"})
	deadline := time.Now().Add(2 * time.Second)
	for {
		c.mu.Lock()
		e, ok := c.entries["blk.1.b"]
		ready := ok && e.data != nil
		c.mu.Unlock()
		if ready || time.Now().After(deadline) {
			break
		}
		time.Sleep(2 * time.Millisecond)
	}
	before := calls.Load()
	if _, _, err := c.get("blk.1.b"); err != nil {
		t.Fatal(err)
	}
	if calls.Load() != before {
		t.Fatalf("prefetched tensor refetched: calls %d -> %d", before, calls.Load())
	}
	// keepLayer=1 protects blk.1.b: filling past budget evicts others.
	c.prefetch(1, []string{"blk.1.c", "blk.1.d"})
	deadline = time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		c.mu.Lock()
		_, hasB := c.entries["blk.1.b"]
		bytes := c.bytes
		c.mu.Unlock()
		if hasB && bytes <= 300 {
			break
		}
		time.Sleep(2 * time.Millisecond)
	}
	c.mu.Lock()
	_, hasB := c.entries["blk.1.b"]
	c.mu.Unlock()
	if !hasB {
		t.Fatal("keepLayer entry evicted")
	}
	// Errors are not cached: a failing name retries on next demand.
	var failCalls atomic.Int64
	bad := newQwen4RawCache(func(name string) (TensorInfo, []byte, error) {
		failCalls.Add(1)
		return TensorInfo{}, nil, fmt.Errorf("boom")
	}, 1<<20)
	for i := 0; i < 2; i++ {
		if _, _, err := bad.get("x"); err == nil {
			t.Fatal("want error")
		}
	}
	if failCalls.Load() != 2 {
		t.Fatalf("error cached: calls=%d want 2", failCalls.Load())
	}
}

// A second token over the same synthetic qwen4 model must not
// re-fetch trunk tensors from the raw source (RAM cache), and routing
// must invoke the next-layer expert prefetch hook.
func TestQwen4TrunkRAMCacheAndExpertPrefetchHook(t *testing.T) {
	var rawCalls atomic.Int64
	m := qwen4SyntheticModelRaw(t, qwen4SyntheticInfo(), &rawCalls)
	if m.rawCache == nil {
		t.Fatal("raw cache not wired in assembleQwen4")
	}
	var mu sync.Mutex
	var hooked []int
	m.src.prefetchExperts = func(layer int, choices []ExpertChoice) {
		mu.Lock()
		hooked = append(hooked, layer)
		mu.Unlock()
	}
	run := func() {
		st := m.NewState()
		if _, err := m.Forward(1, st); err != nil {
			t.Fatal(err)
		}
	}
	run()
	// Let async prefetches settle, then measure a repeat token.
	time.Sleep(100 * time.Millisecond)
	before := rawCalls.Load()
	run()
	time.Sleep(100 * time.Millisecond)
	if delta := rawCalls.Load() - before; delta != 0 {
		t.Fatalf("repeat token refetched %d trunk tensors, want 0 (RAM cache)", delta)
	}
	mu.Lock()
	defer mu.Unlock()
	// 2 trunk layers: hook fires after layer 0 only (layer 1 is last).
	if fmt.Sprint(hooked) != "[0 0]" {
		t.Fatalf("prefetch hook layers=%v, want [0 0]", hooked)
	}
	if m.rawCache.statsLine() == "" {
		t.Fatal("empty stats line")
	}
}

type countingDS41Source struct {
	inner    ds41Source
	headRows atomic.Int64
}

func (c *countingDS41Source) matrix(name string, rows, cols int) (weightMatrix, error) {
	return c.inner.matrix(name, rows, cols)
}
func (c *countingDS41Source) vector(name string, n int) ([]float32, error) {
	return c.inner.vector(name, n)
}
func (c *countingDS41Source) rows(name string, start, count, cols int) ([]float32, error) {
	if name == "output.weight" {
		c.headRows.Add(1)
	}
	return c.inner.rows(name, start, count, cols)
}

// Prefill must run the LM head only on the last prompt token.
func TestDS41PrefillSkipsLMHead(t *testing.T) {
	model, _ := tinyDS41(t)
	counting := &countingDS41Source{inner: model.src}
	model.src = counting
	out, _, err := model.Generate([]int{1, 2, 3, 4}, 1,
		SamplerConfig{Temperature: 0, RepeatPenalty: 1}, []int{-1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 {
		t.Fatalf("generated=%v", out)
	}
	// Tiny vocab fits one 1024-row chunk: exactly one head read for
	// the whole 4-token prefill (was one per prompt position).
	if got := counting.headRows.Load(); got != 1 {
		t.Fatalf("lm-head row fetches=%d, want 1", got)
	}
	// needLogits=false returns nil logits but advances state.
	st := model.newState()
	st.history = append(st.history, 1)
	logits, _, err := model.forwardTokenLogits(1, 0, st, false)
	if err != nil || logits != nil {
		t.Fatalf("logits=%v err=%v, want nil/nil", logits, err)
	}
}

// prefetchExperts dedupes and bounds concurrency.
func TestPrefetchExpertsDedupBounded(t *testing.T) {
	var calls, inflight, maxInflight atomic.Int64
	src := func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		calls.Add(1)
		n := inflight.Add(1)
		for {
			old := maxInflight.Load()
			if n <= old || maxInflight.CompareAndSwap(old, n) {
				break
			}
		}
		time.Sleep(5 * time.Millisecond)
		inflight.Add(-1)
		return expertFFNWeights{}, fetchStats{Bytes: 10, Slices: 3}, nil
	}
	var choices []ExpertChoice
	for i := 0; i < 40; i++ {
		choices = append(choices, ExpertChoice{Expert: i % 10}) // 10 distinct
	}
	stats, err := prefetchExperts(0, choices, src)
	if err != nil {
		t.Fatal(err)
	}
	if calls.Load() != 10 || stats.Bytes != 100 || stats.Slices != 30 {
		t.Fatalf("calls=%d stats=%+v, want 10 calls / 100B / 30 slices", calls.Load(), stats)
	}
	if maxInflight.Load() > int64(fetchParallelWorkers()) {
		t.Fatalf("max concurrent=%d > workers=%d", maxInflight.Load(), fetchParallelWorkers())
	}
}

// cdnExpertSource fetches gate/up/down slices in parallel.
func TestCDNExpertSourceParallelSlices(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	var inflight, maxInflight, requests atomic.Int64
	// Local Range server: fetchExpertSlice pulls via fetchRange
	// directly (not the cache's injectable FetchRange).
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		n := inflight.Add(1)
		for {
			old := maxInflight.Load()
			if n <= old || maxInflight.CompareAndSwap(old, n) {
				break
			}
		}
		time.Sleep(30 * time.Millisecond)
		inflight.Add(-1)
		var start, end int64
		if _, err := fmt.Sscanf(r.Header.Get("Range"), "bytes=%d-%d", &start, &end); err != nil {
			http.Error(w, "bad range", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/100000", start, end))
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write(make([]byte, end-start+1))
	}))
	defer srv.Close()
	mk := func(name string, off uint64) TensorInfo {
		return TensorInfo{Name: name, Dims: []uint64{2, 2, 4}, Type: 0, Offset: off}
	}
	info := &GGUFInfo{DataStart: 100, Tensors: []TensorInfo{
		mk("blk.0.ffn_gate_exps.weight", 0),
		mk("blk.0.ffn_up_exps.weight", 64),
		mk("blk.0.ffn_down_exps.weight", 128),
	}}
	model := Model{Name: "test-moe", Repo: "test/repo", File: "model.gguf",
		URL: srv.URL + "/model.gguf"}
	src := cdnExpertSource(model, info)
	w, stats, err := src(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !w.shapesOK() || stats.Slices != 3 || stats.Bytes != 48 || stats.CacheMisses != 3 {
		t.Fatalf("w=%+v stats=%+v", w, stats)
	}
	if maxInflight.Load() < 2 {
		t.Fatalf("slices fetched sequentially: max concurrent=%d", maxInflight.Load())
	}
	// Second call: all SSD hits, no CDN.
	if _, stats, err = src(0, 1); err != nil || stats.CacheHits != 3 {
		t.Fatalf("second call stats=%+v err=%v", stats, err)
	}
	if requests.Load() != 3 {
		t.Fatalf("requests=%d, want 3", requests.Load())
	}
}

// Router trace round-trip + probable-expert prewarm plan/run.
func TestExpertTracePrewarmPlanAndRun(t *testing.T) {
	trace := filepath.Join(t.TempDir(), "trace.jsonl")
	t.Setenv("LIGHTLLAMA_EXPERT_TRACE", trace)
	// Layer 0 routes expert 2 three times, 1 twice, 3 once;
	// layer 1 routes expert 0 twice.
	for _, ch := range [][]ExpertChoice{
		{{Expert: 2}, {Expert: 1}},
		{{Expert: 2}, {Expert: 3}},
		{{Expert: 2}, {Expert: 1}},
	} {
		recordExpertTrace(0, ch)
	}
	recordExpertTrace(1, []ExpertChoice{{Expert: 0}})
	recordExpertTrace(1, []ExpertChoice{{Expert: 0}})

	ids, scope, err := loadExpertTrace(trace, 2)
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(ids[0]) != "[2 1]" || fmt.Sprint(ids[1]) != "[0]" || scope == "" {
		t.Fatalf("ids=%v scope=%q", ids, scope)
	}
	if _, _, err := loadExpertTrace(trace+".missing", 2); err == nil {
		t.Fatal("missing trace must error")
	}
	bad := filepath.Join(t.TempDir(), "bad.jsonl")
	if err := os.WriteFile(bad, []byte("not json\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadExpertTrace(bad, 2); err == nil {
		t.Fatal("malformed trace must error")
	}

	set := prewarmTestSet(t, false)
	opts := prewarmOptions{Only: "experts", LayerLo: -1, LayerHi: -1,
		ExpertIDs: ids, ExpertScope: scope}
	plan, err := buildPrewarmPlan(set, opts)
	if err != nil {
		t.Fatal(err)
	}
	// Layer 0: 2 experts x 3 matrices; layer 1: 1 x 3. No trunk/head.
	if plan.ExpertItems != 9 || len(plan.Items) != 9 || plan.DetItems != 0 || plan.HeadItems != 0 {
		t.Fatalf("plan expert=%d total=%d det=%d head=%d",
			plan.ExpertItems, len(plan.Items), plan.DetItems, plan.HeadItems)
	}
	if !strings.Contains(plan.Scope, "experts="+scope) {
		t.Fatalf("scope=%q missing trace identity", plan.Scope)
	}
	// Keys are exactly the demand expert-slice keys.
	for _, it := range plan.Items {
		st, _ := set.tensor(it.Name)
		sm := set.shardModel(st.Shard)
		start, slice, err := expertSliceGeometry(set.Shards[st.Shard], st.Tensor, it.Expert)
		if err != nil {
			t.Fatal(err)
		}
		if want := expertCacheKey(sm, st.Tensor, it.Expert, start, slice); it.Key != want {
			t.Fatalf("key=%q want %q", it.Key, want)
		}
		if it.Start != start || it.Bytes != slice {
			t.Fatalf("item=%+v want start=%d slice=%d", it, start, slice)
		}
	}
	// Run it: fetched slices land in the cache under demand keys.
	cache := testPrewarmCache(t, 64<<20)
	fake := &fakeFetch{}
	sum, err := runPrewarm(plan, cache, opts, "", false, fake.fetch, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !sum.Complete || sum.ExpertItems != 9 || fake.calls != 9 {
		t.Fatalf("sum=%+v calls=%d", sum, fake.calls)
	}
	for _, it := range plan.Items {
		if !cache.Has(it.Key, it.Bytes, false) {
			t.Fatalf("warmed expert slice %s expert %d not in cache", it.Name, it.Expert)
		}
	}
	// Trace expert outside the model is a hard error, not a guess.
	opts.ExpertIDs = map[int][]int{0: {99}}
	if _, err := buildPrewarmPlan(set, opts); err == nil {
		t.Fatal("out-of-range traced expert must error")
	}
	// CLI refuses probable-expert warming without a trace, before
	// resolving the model.
	var out, errOut strings.Builder
	if err := runPrewarmCommand([]string{"whatever", "--only", "experts"}, &out, &errOut); err == nil ||
		!strings.Contains(err.Error(), "expert-trace") {
		t.Fatalf("cli err=%v, want expert-trace refusal", err)
	}
}
