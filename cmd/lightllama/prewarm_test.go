package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// prewarmTestSet builds a synthetic 2-shard DeepSeek-like set: hidden
// 256, vocab 3000, 2 layers with routed+shared experts, PLE table and
// a Q6_K LM head in shard 1 (different DataStart per shard).
func prewarmTestSet(t *testing.T, tied bool) *shardSet {
	t.Helper()
	m := Model{Name: "deepseek-v4.1:flash", Repo: "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
		File: "UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00002.gguf"}
	layer := func(n int, off uint64) []TensorInfo {
		p := fmt.Sprintf("blk.%d.", n)
		return []TensorInfo{
			{Name: p + "attn_norm.weight", Dims: []uint64{256}, Type: 0, Offset: off},
			{Name: p + "attn_q_a.weight", Dims: []uint64{256, 512}, Type: 8, Offset: off + 1024},
			{Name: p + "ffn_gate_inp.weight", Dims: []uint64{256, 4}, Type: 0, Offset: off + 200000},
			{Name: p + "exp_probs_b.bias", Dims: []uint64{4}, Type: 0, Offset: off + 210000},
			{Name: p + "ffn_gate_shexp.weight", Dims: []uint64{256, 512}, Type: 8, Offset: off + 220000},
			{Name: p + "ffn_gate_exps.weight", Dims: []uint64{256, 512, 4}, Type: 19, Offset: off + 400000},
			{Name: p + "ffn_up_exps.weight", Dims: []uint64{256, 512, 4}, Type: 19, Offset: off + 500000},
			{Name: p + "ffn_down_exps.weight", Dims: []uint64{512, 256, 4}, Type: 19, Offset: off + 600000},
		}
	}
	shard0Tensors := []TensorInfo{
		{Name: "token_embd.weight", Dims: []uint64{256, 3000}, Type: 8, Offset: 0},
		{Name: "per_layer_token_embd.weight", Dims: []uint64{256, 100000}, Type: 20, Offset: 1000000},
	}
	shard0Tensors = append(shard0Tensors, layer(0, 2000000)...)
	shard1Tensors := layer(1, 0)
	shard1Tensors = append(shard1Tensors,
		TensorInfo{Name: "output_norm.weight", Dims: []uint64{256}, Type: 0, Offset: 900000})
	if !tied {
		shard1Tensors = append(shard1Tensors,
			TensorInfo{Name: "output.weight", Dims: []uint64{256, 3000}, Type: 14, Offset: 1000000})
	}
	infos := []*GGUFInfo{
		{Version: 3, DataStart: 4096, Metadata: map[string]string{"general.architecture": "deepseek41"},
			TensorCount: uint64(len(shard0Tensors)), Tensors: shard0Tensors},
		{Version: 3, DataStart: 1024, Metadata: map[string]string{},
			TensorCount: uint64(len(shard1Tensors)), Tensors: shard1Tensors},
	}
	set, err := mergeShardInfos(m, infos)
	if err != nil {
		t.Fatal(err)
	}
	return set
}

func TestPrewarmPlanDeterministicPlusLMHead(t *testing.T) {
	set := prewarmTestSet(t, false)
	plan, err := buildPrewarmPlan(set, prewarmOptions{LayerLo: -1, LayerHi: -1})
	if err != nil {
		t.Fatal(err)
	}
	// 5 deterministic per layer x2 + output_norm; head 3000 rows in
	// 1024-row chunks = 3. Experts (6) and row-addressed (2) skipped.
	if plan.DetItems != 11 || plan.HeadItems != 3 || len(plan.Items) != 14 {
		t.Fatalf("det=%d head=%d total=%d", plan.DetItems, plan.HeadItems, len(plan.Items))
	}
	if plan.SkippedExpN != 6 || plan.SkippedRowN != 2 || plan.SkippedExpB == 0 || plan.SkippedRowB == 0 {
		t.Fatalf("skipped exp=%d/%d row=%d/%d", plan.SkippedExpN, plan.SkippedExpB, plan.SkippedRowN, plan.SkippedRowB)
	}
	for _, it := range plan.Items {
		if strings.Contains(it.Name, "_exps.") || it.Name == "token_embd.weight" ||
			it.Name == "per_layer_token_embd.weight" {
			t.Fatalf("plan must not warm %s", it.Name)
		}
	}
	// Cold order: layer 0 substages first (attn before router before
	// shared FFN), final norm just before the LM head, head chunks
	// ascending last. output_norm is needed last, not first.
	if plan.Items[0].Name != "blk.0.attn_q_a.weight" && plan.Items[0].Name != "blk.0.attn_norm.weight" {
		t.Fatalf("first=%s want a blk.0 attn tensor", plan.Items[0].Name)
	}
	idxOf := func(name string) int {
		for i, it := range plan.Items {
			if it.Name == name {
				return i
			}
		}
		return -1
	}
	if !(idxOf("blk.0.attn_q_a.weight") < idxOf("blk.0.ffn_gate_inp.weight") &&
		idxOf("blk.0.ffn_gate_inp.weight") < idxOf("blk.0.ffn_gate_shexp.weight") &&
		idxOf("blk.1.ffn_gate_shexp.weight") < idxOf("output_norm.weight")) {
		t.Fatalf("cold substage order wrong: %v", plan.Items)
	}
	last := plan.Items[len(plan.Items)-1]
	if last.Kind != prewarmKindLMHead || last.RowStart != 2048 || last.RowCount != 952 {
		t.Fatalf("last=%+v", last)
	}
	// Legacy forward order remains available.
	fwd, err := buildPrewarmPlan(set, prewarmOptions{LayerLo: -1, LayerHi: -1, Order: "forward"})
	if err != nil || fwd.Items[0].Name != "output_norm.weight" {
		t.Fatalf("forward order first=%v err=%v", fwd.Items[0].Name, err)
	}
	if _, err := buildPrewarmPlan(set, prewarmOptions{LayerLo: -1, Order: "bogus"}); err == nil {
		t.Fatal("--order bogus must error")
	}
	// LM-head chunks: exact decode keys (rows:start:count:byteStart:len)
	// and bytes sum to the whole tensor. Q6_K row = 210 bytes.
	var headBytes int64
	for _, it := range plan.Items {
		if it.Kind != prewarmKindLMHead {
			continue
		}
		headBytes += it.Bytes
		wantKey := fmt.Sprintf("%s/%s:output.weight:rows:%d:%d:%d:%d",
			set.Model.Repo, it.File, it.RowStart, it.RowCount, it.Start, it.Bytes)
		if it.Key != wantKey {
			t.Fatalf("head key=%q want %q", it.Key, wantKey)
		}
		if it.Shard != 1 || !strings.HasSuffix(it.File, "00002-of-00002.gguf") {
			t.Fatalf("head item shard/file=%d/%s", it.Shard, it.File)
		}
	}
	if headBytes != 3000*210 || plan.HeadBytes != headBytes {
		t.Fatalf("headBytes=%d plan=%d", headBytes, plan.HeadBytes)
	}
	// Deterministic key = fetchTensorRaw key for the owning shard.
	st, _ := set.tensor("blk.1.attn_q_a.weight")
	sm := set.shardModel(st.Shard)
	wantKey := fmt.Sprintf("%s/%s:%s:%d:%d", sm.Repo, sm.File, st.Tensor.Name,
		st.absOffset(), int64(tensorBytes(st.Tensor)))
	found := false
	for _, it := range plan.Items {
		if it.Name == st.Tensor.Name {
			found = it.Key == wantKey && it.Start == st.absOffset()
		}
	}
	if !found {
		t.Fatalf("deterministic key mismatch, want %q", wantKey)
	}
	if plan.TotalBytes != plan.DetBytes+plan.HeadBytes || plan.Fingerprint == "" {
		t.Fatalf("plan=%+v", plan)
	}
	// Deterministic: same set, same plan.
	again, _ := buildPrewarmPlan(set, prewarmOptions{LayerLo: -1, LayerHi: -1})
	if again.Fingerprint != plan.Fingerprint {
		t.Fatal("plan fingerprint not deterministic")
	}
}

func TestPrewarmPlanTiedHeadAndFilters(t *testing.T) {
	set := prewarmTestSet(t, true)
	plan, err := buildPrewarmPlan(set, prewarmOptions{LayerLo: -1, LayerHi: -1})
	if err != nil {
		t.Fatal(err)
	}
	// Tied: token_embd rows are the LM head (Q8_0 row = 272 bytes).
	if plan.HeadItems != 3 || plan.SkippedRowN != 1 {
		t.Fatalf("head=%d skippedRow=%d", plan.HeadItems, plan.SkippedRowN)
	}
	for _, it := range plan.Items {
		if it.Kind == prewarmKindLMHead && it.Name != "token_embd.weight" {
			t.Fatalf("tied head item %s", it.Name)
		}
	}
	only, err := buildPrewarmPlan(set, prewarmOptions{Only: "lm-head", LayerLo: -1, LayerHi: -1})
	if err != nil || only.DetItems != 0 || only.HeadItems != 3 {
		t.Fatalf("only lm-head: %+v err=%v", only, err)
	}
	layers, err := buildPrewarmPlan(set, prewarmOptions{LayerLo: 1, LayerHi: 1})
	if err != nil {
		t.Fatal(err)
	}
	for _, it := range layers.Items {
		if strings.HasPrefix(it.Name, "blk.0.") {
			t.Fatalf("--layers 1 warmed %s", it.Name)
		}
	}
	if layers.DetItems != 6 { // layer 1 (5) + output_norm global
		t.Fatalf("layers det=%d", layers.DetItems)
	}
	if _, err := buildPrewarmPlan(set, prewarmOptions{Only: "bogus", LayerLo: -1}); err == nil {
		t.Fatal("--only bogus must error")
	}
	// --only experts without a trace warms nothing and errors (empty plan).
	if _, err := buildPrewarmPlan(set, prewarmOptions{Only: "experts", LayerLo: -1, LayerHi: -1}); err == nil {
		t.Fatal("--only experts without trace must error")
	}
}

type fakeFetch struct {
	mu    sync.Mutex
	calls int
	bytes int64
	fail  map[string]bool
}

func (f *fakeFetch) fetch(it prewarmItem) ([]byte, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls++
	if f.fail[it.Name] {
		return nil, fmt.Errorf("cdn boom")
	}
	f.bytes += it.Bytes
	return bytes.Repeat([]byte{7}, int(it.Bytes)), nil
}

func testPrewarmCache(t *testing.T, budget int64) *expertFetchCache {
	t.Helper()
	return newExpertFetchCache(fetchCacheConfig{Dir: t.TempDir(), BudgetBytes: budget, TouchInterval: -1})
}

func TestPrewarmCappedThenResumeCompletes(t *testing.T) {
	set := prewarmTestSet(t, false)
	plan, err := buildPrewarmPlan(set, prewarmOptions{LayerLo: -1, LayerHi: -1})
	if err != nil {
		t.Fatal(err)
	}
	cache := testPrewarmCache(t, 1<<30)
	manifest := filepath.Join(t.TempDir(), "prewarm.json")
	fake := &fakeFetch{}
	var events []prewarmProgress
	prog := func(p prewarmProgress) { events = append(events, p) }

	// Run 1: byte cap below plan size, single worker for determinism.
	capBytes := plan.TotalBytes / 3
	sum, err := runPrewarm(plan, cache, prewarmOptions{MaxBytes: capBytes, Concurrency: 1},
		manifest, false, fake.fetch, nil, prog)
	if err != nil {
		t.Fatal(err)
	}
	if sum.Complete || sum.FetchedBytes > capBytes || sum.FetchedItems == 0 || sum.DeferredItems == 0 {
		t.Fatalf("capped run: %+v cap=%d", sum, capBytes)
	}
	if sum.DoneItems+sum.DeferredItems != sum.PlanItems || sum.RemainingBytes != sum.DeferredBytes {
		t.Fatalf("accounting: %+v", sum)
	}
	if len(events) != sum.FetchedItems {
		t.Fatalf("progress events=%d fetched=%d", len(events), sum.FetchedItems)
	}
	// Manifest carries the plan: resume needs no header fetch.
	man, err := loadPrewarmManifest(manifest)
	if err != nil {
		t.Fatal(err)
	}
	if man.Complete || len(man.Done) != sum.DoneItems {
		t.Fatalf("manifest done=%d complete=%v", len(man.Done), man.Complete)
	}
	resumed := planFromManifest(man)
	if resumed.Fingerprint != plan.Fingerprint || len(resumed.Items) != len(plan.Items) {
		t.Fatal("manifest plan differs from built plan")
	}

	// Run 2: uncapped resume fetches only the remainder.
	callsBefore := fake.calls
	sum, err = runPrewarm(resumed, cache, prewarmOptions{Concurrency: 4},
		manifest, true, fake.fetch, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !sum.Complete || sum.CachedItems == 0 || sum.FetchedItems == 0 {
		t.Fatalf("resume: %+v", sum)
	}
	if fake.calls-callsBefore != sum.FetchedItems {
		t.Fatalf("resume fetched %d calls for %d items (cached must be free)",
			fake.calls-callsBefore, sum.FetchedItems)
	}
	man, _ = loadPrewarmManifest(manifest)
	if !man.Complete {
		t.Fatal("manifest must be complete after resume")
	}

	// Run 3: fully warm — zero fetches, all cached.
	callsBefore = fake.calls
	sum, err = runPrewarm(plan, cache, prewarmOptions{}, manifest, false, fake.fetch, nil, nil)
	if err != nil || !sum.Complete || sum.FetchedItems != 0 || sum.CachedItems != sum.PlanItems {
		t.Fatalf("warm run: %+v err=%v", sum, err)
	}
	if fake.calls != callsBefore {
		t.Fatal("warm run must not fetch")
	}
	if sum.Cache.StoredBytes < plan.TotalBytes {
		t.Fatalf("cache stored=%d plan=%d", sum.Cache.StoredBytes, plan.TotalBytes)
	}
}

func TestPrewarmOfflineDryRunAndBudgetGate(t *testing.T) {
	set := prewarmTestSet(t, false)
	plan, _ := buildPrewarmPlan(set, prewarmOptions{LayerLo: -1, LayerHi: -1})
	cache := testPrewarmCache(t, 1<<30)
	manifest := filepath.Join(t.TempDir(), "m.json")
	fake := &fakeFetch{}
	for _, opts := range []prewarmOptions{{DryRun: true}, {Offline: true}} {
		sum, err := runPrewarm(plan, cache, opts, manifest, false, fake.fetch, nil, nil)
		if err != nil || sum.Complete || sum.DeferredItems != sum.PlanItems || sum.FetchedItems != 0 {
			t.Fatalf("read-only %+v err=%v", sum, err)
		}
	}
	if fake.calls != 0 {
		t.Fatal("dry-run/offline must not fetch")
	}
	if _, err := os.Stat(manifest); !os.IsNotExist(err) {
		t.Fatal("dry-run/offline must not write a manifest")
	}
	// Budget smaller than plan: refused before any fetch.
	small := testPrewarmCache(t, plan.TotalBytes/2)
	sum, err := runPrewarm(plan, small, prewarmOptions{}, manifest, false, fake.fetch, nil, nil)
	if err == nil || sum.BudgetOK || fake.calls != 0 {
		t.Fatalf("budget gate: %+v err=%v calls=%d", sum, err, fake.calls)
	}
	// --force attempts anyway but cannot complete (eviction/bypass).
	sum, _ = runPrewarm(plan, small, prewarmOptions{Force: true, Concurrency: 1},
		manifest, false, fake.fetch, nil, nil)
	if sum.Complete || sum.EvictedItems == 0 || sum.DoneItems >= sum.PlanItems {
		t.Fatalf("forced over-budget run must not report complete: %+v", sum)
	}
}

func TestPrewarmFailureAndInterruptResume(t *testing.T) {
	set := prewarmTestSet(t, false)
	plan, _ := buildPrewarmPlan(set, prewarmOptions{LayerLo: -1, LayerHi: -1})
	cache := testPrewarmCache(t, 1<<30)
	manifest := filepath.Join(t.TempDir(), "m.json")
	fake := &fakeFetch{fail: map[string]bool{"blk.1.attn_q_a.weight": true}}
	sum, err := runPrewarm(plan, cache, prewarmOptions{Concurrency: 2},
		manifest, false, fake.fetch, nil, nil)
	if err == nil || sum.FailedItems != 1 || sum.Complete {
		t.Fatalf("failure run: %+v err=%v", sum, err)
	}
	// Rerun with CDN fixed: only the failed item is fetched.
	fake.fail = nil
	callsBefore := fake.calls
	sum, err = runPrewarm(plan, cache, prewarmOptions{}, manifest, false, fake.fetch, nil, nil)
	if err != nil || !sum.Complete || fake.calls-callsBefore != 1 {
		t.Fatalf("failure resume: %+v err=%v calls=%d", sum, err, fake.calls-callsBefore)
	}

	// Interrupt preset: nothing scheduled, summary says interrupted.
	cache2 := testPrewarmCache(t, 1<<30)
	var stop atomic.Bool
	stop.Store(true)
	fake2 := &fakeFetch{}
	sum, err = runPrewarm(plan, cache2, prewarmOptions{}, manifest, false, fake2.fetch, &stop, nil)
	if err != nil || !sum.Interrupted || sum.FetchedItems != 0 || sum.DeferredItems != sum.PlanItems {
		t.Fatalf("interrupt: %+v err=%v", sum, err)
	}
	if fake2.calls != 0 {
		t.Fatal("interrupted run must not fetch")
	}
}

func TestPrewarmConcurrentCapNeverOvershoots(t *testing.T) {
	set := prewarmTestSet(t, false)
	plan, _ := buildPrewarmPlan(set, prewarmOptions{LayerLo: -1, LayerHi: -1})
	cache := testPrewarmCache(t, 1<<30)
	fake := &fakeFetch{}
	capBytes := plan.TotalBytes / 2
	sum, err := runPrewarm(plan, cache,
		prewarmOptions{MaxBytes: capBytes, Concurrency: 8},
		filepath.Join(t.TempDir(), "m.json"), false, fake.fetch, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if sum.FetchedBytes > capBytes || fake.bytes > capBytes {
		t.Fatalf("cap overshot: fetched=%d fake=%d cap=%d", sum.FetchedBytes, fake.bytes, capBytes)
	}
	if sum.DoneItems+sum.DeferredItems+sum.FailedItems+sum.BypassedItems+sum.EvictedItems != sum.PlanItems {
		t.Fatalf("accounting: %+v", sum)
	}
}

// Concurrency alone does not bound prewarm RAM (DeepSeek items reach
// 129 MB): the in-flight byte cap must hold however many workers run,
// while still completing the plan (oversize items fetch alone).
func TestPrewarmInflightByteCap(t *testing.T) {
	set := prewarmTestSet(t, false)
	plan, err := buildPrewarmPlan(set, prewarmOptions{LayerLo: -1, LayerHi: -1})
	if err != nil {
		t.Fatal(err)
	}
	var largest int64
	for _, it := range plan.Items {
		if it.Bytes > largest {
			largest = it.Bytes
		}
	}
	const capBytes int64 = 300_000
	var mu sync.Mutex
	var cur, maxCur int64
	fetch := func(it prewarmItem) ([]byte, error) {
		mu.Lock()
		cur += it.Bytes
		if cur > maxCur {
			maxCur = cur
		}
		mu.Unlock()
		time.Sleep(5 * time.Millisecond) // force overlap
		mu.Lock()
		cur -= it.Bytes
		mu.Unlock()
		return bytes.Repeat([]byte{7}, int(it.Bytes)), nil
	}
	sum, err := runPrewarm(plan, testPrewarmCache(t, 1<<30),
		prewarmOptions{Concurrency: 8, InflightBytes: capBytes},
		filepath.Join(t.TempDir(), "m.json"), false, fetch, nil, nil)
	if err != nil || !sum.Complete {
		t.Fatalf("inflight-capped run: %+v err=%v", sum, err)
	}
	if sum.InflightBytes != capBytes {
		t.Fatalf("summary inflight=%d want %d", sum.InflightBytes, capBytes)
	}
	limit := capBytes
	if largest > limit {
		limit = largest // one oversize item alone may exceed the cap
	}
	if maxCur > limit {
		t.Fatalf("in-flight bytes peaked %d, limit %d (cap %d largest %d)",
			maxCur, limit, capBytes, largest)
	}
}

func TestFetchCacheHasExactSizeAndDeletedFile(t *testing.T) {
	c := testFetchCache(t, 1<<20, 0)
	var calls atomic.Int64
	mustGet(t, c, "k", 100, &calls)
	if !c.Has("k", 100, false) || c.Has("k", 99, false) || c.Has("nope", 100, false) {
		t.Fatal("Has exact-size semantics broken")
	}
	// Externally deleted chunk is a miss, not a false hit.
	if err := os.Remove(fetchCachePath(c.cfg.Dir, "k")); err != nil {
		t.Fatal(err)
	}
	if c.Has("k", 100, false) {
		t.Fatal("Has must miss after external delete")
	}
}

func TestPrewarmCLIParsing(t *testing.T) {
	for s, want := range map[string]int64{
		"1024": 1024, "500MB": 500_000_000, "2GiB": 2 << 30,
		"1.5M": 1572864, "10KB": 10000, "3G": 3 << 30,
	} {
		got, err := parseByteSize(s)
		if err != nil || got != want {
			t.Fatalf("parseByteSize(%q)=%d err=%v want %d", s, got, err, want)
		}
	}
	if _, err := parseByteSize("lots"); err == nil {
		t.Fatal("parseByteSize must reject junk")
	}
	if lo, hi, err := parseLayerRange("2-5"); err != nil || lo != 2 || hi != 5 {
		t.Fatalf("layers 2-5: %d %d %v", lo, hi, err)
	}
	if _, _, err := parseLayerRange("5-2"); err == nil {
		t.Fatal("reversed layers must error")
	}
	var out, errBuf bytes.Buffer
	if err := runPrewarmCommand([]string{"--help"}, &out, &errBuf); err != nil ||
		!strings.Contains(out.String(), "--max-bytes") {
		t.Fatalf("help: err=%v out=%q", err, out.String())
	}
	if err := runPrewarmCommand([]string{"--bogus"}, &out, &errBuf); err == nil {
		t.Fatal("unknown flag must error")
	}
	if err := runPrewarmCommand(nil, &out, &errBuf); err == nil {
		t.Fatal("missing model must error")
	}
	// Corrupt manifest is an error naming --refresh, never a silent plan.
	p := filepath.Join(t.TempDir(), "bad.json")
	os.WriteFile(p, []byte("{nope"), 0o644)
	if _, err := loadPrewarmManifest(p); err == nil || !strings.Contains(err.Error(), "--refresh") {
		t.Fatalf("corrupt manifest err=%v", err)
	}
}

// Resume verification over a large cached plan: stat-only, parallel.
func BenchmarkPrewarmResumeVerify(b *testing.B) {
	cache := newExpertFetchCache(fetchCacheConfig{
		Dir: b.TempDir(), BudgetBytes: 1 << 30, TouchInterval: -1,
	})
	plan := &prewarmPlan{Model: Model{Name: "bench"}, Scope: "bench", Fingerprint: "bench"}
	for i := 0; i < 1024; i++ {
		it := prewarmItem{
			Name:  fmt.Sprintf("blk.%d.weight", i),
			Key:   fmt.Sprintf("bench/blk.%d.weight:0:4096", i),
			Bytes: 4096,
		}
		plan.Items = append(plan.Items, it)
		plan.TotalBytes += it.Bytes
		if _, _, err := cache.Get(it.Key, it.Bytes, func() ([]byte, error) {
			return bytes.Repeat([]byte{'x'}, 4096), nil
		}); err != nil {
			b.Fatal(err)
		}
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		sum, err := runPrewarm(plan, cache, prewarmOptions{Offline: true}, "", false, nil, nil, nil)
		if err != nil || !sum.Complete {
			b.Fatalf("sum=%+v err=%v", sum, err)
		}
	}
}
