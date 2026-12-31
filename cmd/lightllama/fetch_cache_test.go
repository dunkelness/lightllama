package main

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// countingFetch returns a fetch func serving size bytes of fill, counting calls.
func countingFetch(calls *atomic.Int64, size int, fill byte) func() ([]byte, error) {
	return func() ([]byte, error) {
		calls.Add(1)
		return bytes.Repeat([]byte{fill}, size), nil
	}
}

func testFetchCache(t *testing.T, budget, memBudget int64) *expertFetchCache {
	t.Helper()
	return newExpertFetchCache(fetchCacheConfig{
		Dir: t.TempDir(), BudgetBytes: budget, MemBudgetBytes: memBudget,
		TouchInterval: -1,
	})
}

func mustGet(t *testing.T, c *expertFetchCache, key string, size int, calls *atomic.Int64) bool {
	t.Helper()
	data, hit, err := c.Get(key, int64(size), countingFetch(calls, size, key[0]))
	if err != nil || len(data) != size {
		t.Fatalf("Get(%s) len=%d hit=%v err=%v", key, len(data), hit, err)
	}
	return hit
}

// LRU order + hard budget: touching a makes b the victim when d arrives.
func TestFetchCacheLRUBudgetEviction(t *testing.T) {
	c := testFetchCache(t, 300, 0)
	var calls atomic.Int64
	for _, k := range []string{"a", "b", "c"} {
		if mustGet(t, c, k, 100, &calls) {
			t.Fatalf("%s first Get must miss", k)
		}
	}
	if !mustGet(t, c, "a", 100, &calls) { // promote a; order b,c,a
		t.Fatal("a second Get must hit")
	}
	mustGet(t, c, "d", 100, &calls) // evicts b
	m := c.Metrics()
	if m.StoredBytes != 300 || m.Entries != 3 || m.Evictions != 1 || m.EvictedBytes != 100 {
		t.Fatalf("metrics=%+v", m)
	}
	if m.Hits != 1 || m.Misses != 4 || m.CDNBytes != 400 || m.HitBytes != 100 {
		t.Fatalf("metrics=%+v", m)
	}
	// b is gone (refetch), a/c/d survive. Refetching b evicts c (now coldest).
	if mustGet(t, c, "b", 100, &calls) {
		t.Fatal("b must have been evicted")
	}
	for _, k := range []string{"a", "d"} {
		if !mustGet(t, c, k, 100, &calls) {
			t.Fatalf("%s must survive", k)
		}
	}
	if got := calls.Load(); got != 5 {
		t.Fatalf("fetch calls=%d want 5", got)
	}
}

// Oversize slices are served, never stored, and re-fetched every time.
func TestFetchCacheOversizeBypass(t *testing.T) {
	c := testFetchCache(t, 50, 0)
	var calls atomic.Int64
	mustGet(t, c, "big", 100, &calls)
	mustGet(t, c, "big", 100, &calls)
	m := c.Metrics()
	if calls.Load() != 2 || m.StoredBytes != 0 || m.Entries != 0 ||
		m.Bypassed != 2 || m.BypassedBytes != 200 || m.CDNBytes != 200 {
		t.Fatalf("calls=%d metrics=%+v", calls.Load(), m)
	}
}

// Prefetch admission: full of demanded data -> refused before any CDN
// traffic; demanded data is never evicted by a prediction.
func TestFetchCachePrefetchAdmissionProtectsDemand(t *testing.T) {
	c := testFetchCache(t, 300, 0)
	var calls atomic.Int64
	for _, k := range []string{"a", "b", "c"} {
		mustGet(t, c, k, 100, &calls)
	}
	var prefetchCalls atomic.Int64
	admitted, err := c.Prefetch("p", 100, countingFetch(&prefetchCalls, 100, 'p'))
	if err != nil || admitted {
		t.Fatalf("admitted=%v err=%v, want refused", admitted, err)
	}
	if prefetchCalls.Load() != 0 {
		t.Fatal("refused prefetch must cost zero CDN fetches")
	}
	m := c.Metrics()
	if m.PrefetchSkipped != 1 || m.PrefetchSkippedBytes != 100 || m.CDNBytes != 300 {
		t.Fatalf("metrics=%+v", m)
	}
	for _, k := range []string{"a", "b", "c"} {
		if !mustGet(t, c, k, 100, &calls) {
			t.Fatalf("%s must still be cached", k)
		}
	}
}

// Prefetch evicts only unused prefetches; used/wasted bytes are accounted.
func TestFetchCachePrefetchEvictsOnlyUnusedPrefetch(t *testing.T) {
	c := testFetchCache(t, 300, 0)
	var calls atomic.Int64
	mustGet(t, c, "a", 100, &calls) // demanded, protected
	for _, k := range []string{"p1", "p2"} {
		if ok, err := c.Prefetch(k, 100, countingFetch(&calls, 100, 'p')); err != nil || !ok {
			t.Fatalf("Prefetch(%s) ok=%v err=%v", k, ok, err)
		}
	}
	// Full (a+p1+p2). p3 may evict p1 (unused prefetch), never a.
	if ok, err := c.Prefetch("p3", 100, countingFetch(&calls, 100, 'p')); err != nil || !ok {
		t.Fatalf("Prefetch(p3) ok=%v err=%v", ok, err)
	}
	m := c.Metrics()
	if m.PrefetchWasted != 1 || m.PrefetchWastedBytes != 100 || m.StoredBytes != 300 {
		t.Fatalf("metrics=%+v", m)
	}
	if !mustGet(t, c, "a", 100, &calls) {
		t.Fatal("demanded a must survive prefetch pressure")
	}
	if !mustGet(t, c, "p2", 100, &calls) { // prefetch pays off
		t.Fatal("p2 must hit")
	}
	m = c.Metrics()
	if m.PrefetchUsed != 1 || m.PrefetchUsedBytes != 100 {
		t.Fatalf("metrics=%+v", m)
	}
	// p1 was wasted: demand refetches it, evicting p3 (last unused prefetch).
	if mustGet(t, c, "p1", 100, &calls) {
		t.Fatal("p1 must have been evicted")
	}
	m = c.Metrics()
	if m.PrefetchWasted != 2 || m.PrefetchWastedBytes != 200 || m.StoredBytes != 300 {
		t.Fatalf("metrics=%+v", m)
	}
	// CDN paid: a,p1,p2,p3,p1 = 500 for 600 served demand bytes.
	if m.CDNBytes != 500 || m.PrefetchBytes != 300 {
		t.Fatalf("metrics=%+v", m)
	}
}

// A prefetch hit is a presence check: zero IO and no LRU promotion, so the
// slice stays coldest and is the next demand eviction victim.
func TestFetchCachePrefetchHitDoesNotPromote(t *testing.T) {
	c := testFetchCache(t, 300, 0)
	var calls atomic.Int64
	for _, k := range []string{"a", "b", "c"} {
		mustGet(t, c, k, 100, &calls)
	}
	var prefetchCalls atomic.Int64
	if ok, err := c.Prefetch("a", 100, countingFetch(&prefetchCalls, 100, 'a')); err != nil || !ok {
		t.Fatalf("Prefetch(a) ok=%v err=%v", ok, err)
	}
	if prefetchCalls.Load() != 0 || c.Metrics().PrefetchHits != 1 {
		t.Fatalf("prefetchCalls=%d metrics=%+v", prefetchCalls.Load(), c.Metrics())
	}
	mustGet(t, c, "d", 100, &calls) // evicts a, still coldest
	if mustGet(t, c, "a", 100, &calls) {
		t.Fatal("a must have been evicted (prefetch must not promote)")
	}
}

// Singleflight: 8 concurrent demands, one CDN fetch, 7 deduped waiters.
func TestFetchCacheSingleflightDedup(t *testing.T) {
	c := testFetchCache(t, 10000, 0)
	var calls atomic.Int64
	release := make(chan struct{})
	fetch := func() ([]byte, error) {
		calls.Add(1)
		<-release
		return bytes.Repeat([]byte{'x'}, 100), nil
	}
	const n = 8
	var wg sync.WaitGroup
	errs := make([]error, n)
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			data, _, err := c.Get("hot", 100, fetch)
			if err == nil && len(data) != 100 {
				err = fmt.Errorf("len=%d", len(data))
			}
			errs[i] = err
		}(i)
	}
	// Wait until the leader is inside fetch, give waiters a moment to join.
	for calls.Load() == 0 {
		time.Sleep(time.Millisecond)
	}
	time.Sleep(50 * time.Millisecond)
	close(release)
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}
	m := c.Metrics()
	if calls.Load() != 1 || m.Misses != 1 || m.Deduped != n-1 || m.CDNBytes != 100 || m.ServedBytes != n*100 {
		t.Fatalf("calls=%d metrics=%+v", calls.Load(), m)
	}
	if m.HitRate() != float64(n-1)/float64(n) {
		t.Fatalf("hit_rate=%f", m.HitRate())
	}
}

// Demand joining an in-flight prefetch: one fetch, credited as prefetch used.
func TestFetchCacheDemandJoinsPrefetch(t *testing.T) {
	c := testFetchCache(t, 10000, 0)
	var calls atomic.Int64
	release := make(chan struct{})
	fetch := func() ([]byte, error) {
		calls.Add(1)
		<-release
		return bytes.Repeat([]byte{'y'}, 100), nil
	}
	key := "blk.0.ffn_gate_exps.weight:expert0"
	before, waitBefore := expertPrefetchLateJoins.Load(), expertPrefetchLateNS.Load()
	c.PrefetchAsync(key, 100, fetch)
	for calls.Load() == 0 {
		time.Sleep(time.Millisecond)
	}
	done := make(chan bool, 1)
	go func() {
		data, hit, err := c.Get(key, 100, fetch)
		done <- err == nil && !hit && len(data) == 100
	}()
	time.Sleep(50 * time.Millisecond)
	close(release)
	if !<-done {
		t.Fatal("demand joining prefetch failed")
	}
	if expertPrefetchLateJoins.Load()-before != 1 || expertPrefetchLateNS.Load() <= waitBefore {
		t.Fatal("late prefetch demand was not measured")
	}
	m := c.FlushPrefetch()
	if calls.Load() != 1 || m.Deduped != 1 || m.PrefetchUsed != 1 || m.PrefetchUsedBytes != 100 || m.CDNBytes != 100 {
		t.Fatalf("calls=%d metrics=%+v", calls.Load(), m)
	}
}

// RAM tier: demanded slices only, LRU-bounded, SSD remains the fallback.
func TestFetchCacheRAMTier(t *testing.T) {
	c := testFetchCache(t, 10000, 200)
	var calls atomic.Int64
	mustGet(t, c, "a", 100, &calls)
	mustGet(t, c, "b", 100, &calls)
	mustGet(t, c, "a", 100, &calls) // RAM hit, promotes a
	mustGet(t, c, "c", 100, &calls) // RAM evicts b, SSD keeps it
	m := c.Metrics()
	if m.MemHits != 1 || m.MemEvictions != 1 || m.MemStoredBytes != 200 || m.MemEntries != 2 {
		t.Fatalf("metrics=%+v", m)
	}
	before := calls.Load()
	if !mustGet(t, c, "b", 100, &calls) { // SSD hit, re-admitted to RAM
		t.Fatal("b must hit on SSD after RAM eviction")
	}
	if calls.Load() != before {
		t.Fatal("b must not refetch from CDN")
	}
	m = c.Metrics()
	if m.Hits != 2 || m.MemHits != 1 || m.CDNBytes != 300 {
		t.Fatalf("metrics=%+v", m)
	}
	// Prefetch never enters RAM.
	if ok, err := c.Prefetch("p", 100, countingFetch(&calls, 100, 'p')); err != nil || !ok {
		t.Fatalf("Prefetch(p) ok=%v err=%v", ok, err)
	}
	if got := c.Metrics().MemStoredBytes; got != 200 {
		t.Fatalf("mem_stored=%d after prefetch, want 200", got)
	}
}

// Legacy chunks (written by cacheChunkSized) are reused; wrong-size files
// self-heal; the initial scan enforces the budget by mtime LRU order.
func TestFetchCacheLegacyReuseCorruptAndScanBudget(t *testing.T) {
	dir := t.TempDir()
	seed := func(key string, size int, age time.Duration) {
		path := fetchCachePath(dir, key)
		if err := os.WriteFile(path, bytes.Repeat([]byte{'s'}, size), 0o644); err != nil {
			t.Fatal(err)
		}
		old := time.Now().Add(-age)
		if err := os.Chtimes(path, old, old); err != nil {
			t.Fatal(err)
		}
	}
	seed("old1", 100, 4*time.Hour)
	seed("old2", 100, 3*time.Hour)
	seed("keep", 100, 2*time.Hour)
	seed("corrupt", 3, time.Hour) // want will be 100

	c := newExpertFetchCache(fetchCacheConfig{Dir: dir, BudgetBytes: 250, TouchInterval: -1})
	m := c.Metrics() // triggers scan: 303 stored > 250, evict oldest (100) -> 203
	if m.StoredBytes != 203 || m.Entries != 3 || m.Evictions != 1 {
		t.Fatalf("after scan metrics=%+v", m)
	}
	var calls atomic.Int64
	if !mustGet(t, c, "keep", 100, &calls) || calls.Load() != 0 {
		t.Fatal("legacy chunk must be reused with zero fetches")
	}
	if mustGet(t, c, "corrupt", 100, &calls) {
		t.Fatal("wrong-size chunk must not be served")
	}
	if !mustGet(t, c, "corrupt", 100, &calls) || calls.Load() != 1 {
		t.Fatal("healed chunk must hit after one refetch")
	}
	if _, err := os.Stat(filepath.Join(dir, "nope.bin")); !os.IsNotExist(err) {
		t.Fatal("unexpected file")
	}
}

// Fetch errors are not cached; wrong-size fetches are rejected.
func TestFetchCacheErrorsNotCached(t *testing.T) {
	c := testFetchCache(t, 10000, 0)
	boom := errors.New("cdn down")
	if _, _, err := c.Get("k", 4, func() ([]byte, error) { return nil, boom }); !errors.Is(err, boom) {
		t.Fatalf("err=%v", err)
	}
	if _, _, err := c.Get("k", 4, func() ([]byte, error) { return []byte{1}, nil }); err == nil {
		t.Fatal("short fetch must error")
	}
	var calls atomic.Int64
	if mustGet(t, c, "k", 4, &calls) || !mustGet(t, c, "k", 4, &calls) {
		t.Fatal("k must miss once then hit")
	}
	m := c.Metrics()
	if m.Errors != 2 || m.CDNBytes != 4 || m.Misses != 1 || m.Hits != 1 {
		t.Fatalf("metrics=%+v", m)
	}
	if !strings.Contains(m.String(), "cdn_bytes=4") {
		t.Fatalf("String()=%s", m.String())
	}
}

// Demand hits refresh mtime (throttled) so LRU order survives restarts.
func TestFetchCacheTouchMtime(t *testing.T) {
	dir := t.TempDir()
	path := fetchCachePath(dir, "k")
	if err := os.WriteFile(path, bytes.Repeat([]byte{'s'}, 10), 0o644); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-2 * time.Hour)
	if err := os.Chtimes(path, old, old); err != nil {
		t.Fatal(err)
	}
	c := newExpertFetchCache(fetchCacheConfig{Dir: dir, BudgetBytes: 10000, TouchInterval: time.Minute})
	var calls atomic.Int64
	if !mustGet(t, c, "k", 10, &calls) {
		t.Fatal("seeded chunk must hit")
	}
	fi, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if time.Since(fi.ModTime()) > time.Minute {
		t.Fatalf("mtime not refreshed: %v", fi.ModTime())
	}
}

// Resize shrinking evicts coldest first; env parsing for the default cache.
func TestFetchCacheResizeAndEnv(t *testing.T) {
	c := testFetchCache(t, 300, 0)
	var calls atomic.Int64
	for _, k := range []string{"a", "b", "c"} {
		mustGet(t, c, k, 100, &calls)
	}
	m := c.Resize(100)
	if m.StoredBytes != 100 || m.Entries != 1 || m.Evictions != 2 {
		t.Fatalf("metrics=%+v", m)
	}
	if !mustGet(t, c, "c", 100, &calls) {
		t.Fatal("hottest entry must survive shrink")
	}
	t.Setenv("LIGHTLLAMA_CACHE_BUDGET_MB", "512")
	if got := fetchCacheEnvMB("LIGHTLLAMA_CACHE_BUDGET_MB", 0); got != 512<<20 {
		t.Fatalf("env budget=%d", got)
	}
	t.Setenv("LIGHTLLAMA_CACHE_BUDGET_MB", "junk")
	if got := fetchCacheEnvMB("LIGHTLLAMA_CACHE_BUDGET_MB", 123); got != 123 {
		t.Fatalf("env fallback=%d", got)
	}
}

// Next-layer prefetch: last token's layer+1 routing wins over the current
// layer's experts; warmed slices then serve demand with zero CDN bytes.
// Fallback (no history) predicts the current experts; past the last layer
// schedules nothing. Fake CDN counts every Range pull.
func TestFetchCachePrefetchNextLayer(t *testing.T) {
	mkInfo := func() *GGUFInfo {
		var tensors []TensorInfo
		off := uint64(0)
		for layer := 0; layer < 2; layer++ {
			for _, part := range []string{"gate", "up", "down"} {
				tensors = append(tensors, TensorInfo{
					Name: fmt.Sprintf("blk.%d.ffn_%s_exps.weight", layer, part),
					Dims: []uint64{2, 2, 4}, Type: 0, Offset: off, // F32, slice=16B
				})
				off += 64
			}
		}
		return &GGUFInfo{DataStart: 0, Tensors: tensors}
	}
	model := Model{Name: "test-moe", Repo: "test/repo", File: "model.gguf"}
	info := mkInfo()

	var rangeCalls atomic.Int64
	var rangeBytes atomic.Int64
	fakeCDN := func(_ string, _, length int64) ([]byte, error) {
		rangeCalls.Add(1)
		rangeBytes.Add(length)
		return make([]byte, length), nil
	}
	c := newExpertFetchCache(fetchCacheConfig{
		Dir: t.TempDir(), BudgetBytes: 1 << 20, TouchInterval: -1, FetchRange: fakeCDN,
	})

	// Previous token routed experts 2,3 at layer 1.
	c.RecordChoices(1, []ExpertChoice{{Expert: 2}, {Expert: 3}})
	predicted, scheduled := c.PrefetchNextLayer(model, info, 0,
		[]ExpertChoice{{Expert: 0}, {Expert: 1}})
	if fmt.Sprint(predicted) != "[2 3]" || scheduled != 6 {
		t.Fatalf("predicted=%v scheduled=%d", predicted, scheduled)
	}
	m := c.FlushPrefetch()
	if rangeCalls.Load() != 6 || rangeBytes.Load() != 96 || m.PrefetchBytes != 96 {
		t.Fatalf("rangeCalls=%d rangeBytes=%d metrics=%+v", rangeCalls.Load(), rangeBytes.Load(), m)
	}
	// Demand at layer 1 for the predicted experts: all hits, zero new CDN.
	stats, err := c.FetchLayerExperts(model, info, 1,
		[]ExpertChoice{{Expert: 2}, {Expert: 3}})
	if err != nil || stats.CacheHits != 6 || stats.CacheMisses != 0 || stats.Bytes != 96 {
		t.Fatalf("stats=%+v err=%v", stats, err)
	}
	if rangeCalls.Load() != 6 {
		t.Fatalf("demand after prefetch pulled CDN: calls=%d", rangeCalls.Load())
	}
	m = c.Metrics()
	if m.PrefetchUsed != 6 || m.PrefetchUsedBytes != 96 || m.CDNBytes != 96 || m.HitBytes != 96 {
		t.Fatalf("metrics=%+v", m)
	}
	// Past the last layer: nothing scheduled, no error.
	if _, scheduled := c.PrefetchNextLayer(model, info, 1,
		[]ExpertChoice{{Expert: 2}}); scheduled != 0 {
		t.Fatalf("scheduled=%d past last layer", scheduled)
	}
	// Validation: expert out of range / non-expert tensor never fetch.
	bad := info.Tensors[0]
	if _, _, err := c.FetchExpertSlice(model, info, bad, 4); err == nil {
		t.Fatal("expert 4 of 4 must error")
	}
	dense := TensorInfo{Name: "blk.0.attn_q.weight", Dims: []uint64{2, 2}, Type: 0}
	if _, _, err := c.FetchExpertSlice(model, info, dense, 0); err == nil {
		t.Fatal("dense tensor must error")
	}
	if rangeCalls.Load() != 6 {
		t.Fatalf("validation pulled CDN: calls=%d", rangeCalls.Load())
	}

	// No history: no evidence, so no speculative CDN burn by default
	// (same-ID fallback was near-random on the cold first token).
	c2 := newExpertFetchCache(fetchCacheConfig{
		Dir: t.TempDir(), BudgetBytes: 1 << 20, TouchInterval: -1, FetchRange: fakeCDN,
	})
	predicted, scheduled = c2.PrefetchNextLayer(model, info, 0,
		[]ExpertChoice{{Expert: 1}, {Expert: 1}, {Expert: 0}})
	if len(predicted) != 0 || scheduled != 0 {
		t.Fatalf("cold fallback predicted=%v scheduled=%d, want none", predicted, scheduled)
	}
	c2.FlushPrefetch()
	if rangeCalls.Load() != 6 {
		t.Fatalf("cold speculation pulled CDN: calls=%d", rangeCalls.Load())
	}
}

// Mixed concurrent demand+prefetch stays within budget (run with -race).
func TestFetchCacheConcurrentBudgetBound(t *testing.T) {
	c := testFetchCache(t, 2000, 500)
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				key := fmt.Sprintf("k%d", (g*7+i)%40)
				var calls atomic.Int64
				if i%3 == 0 {
					_, _ = c.Prefetch(key, 100, countingFetch(&calls, 100, 'p'))
				} else {
					_, _, _ = c.Get(key, 100, countingFetch(&calls, 100, 'd'))
				}
			}
		}(g)
	}
	wg.Wait()
	m := c.FlushPrefetch()
	if m.StoredBytes > 2000 || m.MemStoredBytes > 500 {
		t.Fatalf("budget exceeded: %+v", m)
	}
	if m.CDNBytes == 0 || m.Hits+m.Misses+m.Deduped == 0 {
		t.Fatalf("no traffic recorded: %+v", m)
	}
	t.Log(m.String())
}

func BenchmarkExpertFetchCacheSSDHit(b *testing.B) {
	c := newExpertFetchCache(fetchCacheConfig{Dir: b.TempDir(), BudgetBytes: 1 << 30, TouchInterval: -1})
	var calls atomic.Int64
	if _, _, err := c.Get("slice", 64<<10, countingFetch(&calls, 64<<10, 'x')); err != nil {
		b.Fatal(err)
	}
	b.SetBytes(64 << 10)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, hit, err := c.Get("slice", 64<<10, countingFetch(&calls, 64<<10, 'x')); err != nil || !hit {
			b.Fatalf("hit=%v err=%v", hit, err)
		}
	}
}

func BenchmarkExpertFetchCacheRAMHit(b *testing.B) {
	c := newExpertFetchCache(fetchCacheConfig{
		Dir: b.TempDir(), BudgetBytes: 1 << 30, MemBudgetBytes: 1 << 20, TouchInterval: -1,
	})
	var calls atomic.Int64
	if _, _, err := c.Get("slice", 64<<10, countingFetch(&calls, 64<<10, 'x')); err != nil {
		b.Fatal(err)
	}
	b.SetBytes(64 << 10)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, hit, err := c.Get("slice", 64<<10, countingFetch(&calls, 64<<10, 'x')); err != nil || !hit {
			b.Fatalf("hit=%v err=%v", hit, err)
		}
	}
}

// Refused prefetch (full of demanded data) must be ~free: no fetch, no IO.
func BenchmarkExpertFetchCachePrefetchRefused(b *testing.B) {
	c := newExpertFetchCache(fetchCacheConfig{Dir: b.TempDir(), BudgetBytes: 100, TouchInterval: -1})
	var calls atomic.Int64
	if _, _, err := c.Get("a", 100, countingFetch(&calls, 100, 'a')); err != nil {
		b.Fatal(err)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if ok, err := c.Prefetch("p", 100, countingFetch(&calls, 100, 'p')); err != nil || ok {
			b.Fatalf("ok=%v err=%v", ok, err)
		}
	}
	if calls.Load() != 1 {
		b.Fatalf("refused prefetch fetched: calls=%d", calls.Load())
	}
}

// The O(1) admission counter must always equal the scan it replaced,
// across prefetch admission, demand promotion, eviction and Has.
func TestFetchCacheUnusedPrefetchCounterInvariant(t *testing.T) {
	c := testFetchCache(t, 1200, 0)
	var calls atomic.Int64
	check := func(step string) {
		c.mu.Lock()
		defer c.mu.Unlock()
		var want int64
		for el := c.lru.Front(); el != nil; el = el.Next() {
			want += prefetchContrib(el.Value.(*fetchCacheEntry))
		}
		if c.unusedPrefetchBytes != want {
			t.Fatalf("%s: counter=%d scan=%d", step, c.unusedPrefetchBytes, want)
		}
	}
	mustGet(t, c, "a", 300, &calls)
	check("demand a")
	for _, k := range []string{"p1", "p2"} {
		if ok, err := c.Prefetch(k, 300, countingFetch(&calls, 300, k[0])); err != nil || !ok {
			t.Fatalf("Prefetch(%s) ok=%v err=%v", k, ok, err)
		}
		check("prefetch " + k)
	}
	mustGet(t, c, "p1", 300, &calls) // promote: leaves the counter
	check("demand p1")
	if !c.Has("p2", 300, true) { // promote via Has
		t.Fatal("Has(p2) must hit")
	}
	check("has p2")
	if ok, err := c.Prefetch("p3", 300, countingFetch(&calls, 300, 'p')); err != nil || !ok {
		t.Fatalf("Prefetch(p3) ok=%v err=%v", ok, err)
	}
	check("prefetch p3")
	mustGet(t, c, "z", 300, &calls) // evicts unused p3 first
	check("demand z")
}

// Duplicate PrefetchAsync for one key queues once: one fetch total,
// however many next-layer predictions repeat the slice.
func TestFetchCachePrefetchAsyncDedupQueued(t *testing.T) {
	c := testFetchCache(t, 1<<20, 0)
	var calls atomic.Int64
	release := make(chan struct{})
	fetch := func() ([]byte, error) {
		calls.Add(1)
		<-release
		return bytes.Repeat([]byte{'p'}, 100), nil
	}
	for i := 0; i < 8; i++ {
		c.PrefetchAsync("p", 100, fetch)
	}
	close(release)
	m := c.FlushPrefetch()
	if calls.Load() != 1 {
		t.Fatalf("fetch calls=%d, want 1", calls.Load())
	}
	if !c.Has("p", 100, false) {
		t.Fatal("prefetched slice not cached")
	}
	// Already-cached and admission-refused prefetches queue nothing.
	c.PrefetchAsync("p", 100, fetch)
	m2 := c.FlushPrefetch()
	if calls.Load() != 1 || m2.PrefetchHits <= m.PrefetchHits {
		t.Fatalf("cached prefetch refetched: calls=%d hits %d->%d", calls.Load(), m.PrefetchHits, m2.PrefetchHits)
	}
}

// Prefetch admission against a cache with thousands of entries must
// stay O(1): the counter replaced a full LRU scan per admission.
func BenchmarkExpertFetchCachePrefetchAdmissionManyEntries(b *testing.B) {
	c := newExpertFetchCache(fetchCacheConfig{Dir: b.TempDir(), BudgetBytes: 100000, TouchInterval: -1})
	var calls atomic.Int64
	for i := 0; i < 2000; i++ {
		key := fmt.Sprintf("k%d", i)
		if _, _, err := c.Get(key, 50, countingFetch(&calls, 50, 'x')); err != nil {
			b.Fatal(err)
		}
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		// Budget full of demanded data: admission refuses, zero IO.
		if ok, err := c.Prefetch("p", 50, countingFetch(&calls, 50, 'p')); err != nil || ok {
			b.Fatalf("ok=%v err=%v", ok, err)
		}
	}
}

// A correct prefetch must be a RAM hit on demand, not an SSD re-read
// of bytes that were just fetched; and prefetch RAM admission must
// never evict demanded RAM data (flagged entries evict first).
func TestFetchCachePrefetchRAMTier(t *testing.T) {
	c := testFetchCache(t, 1<<20, 300) // RAM holds 3x100B slices
	defer c.FlushStores()
	var calls atomic.Int64
	mustGet(t, c, "a", 100, &calls) // demanded, RAM-resident
	if ok, err := c.Prefetch("p", 100, countingFetch(&calls, 100, 'p')); err != nil || !ok {
		t.Fatalf("Prefetch p ok=%v err=%v", ok, err)
	}
	m := c.Metrics()
	if m.PrefetchRAMAdmitted != 1 || m.PrefetchRAMBytes != 100 || m.MemStoredBytes != 200 {
		t.Fatalf("prefetch RAM metrics=%+v", m)
	}
	if !mustGet(t, c, "p", 100, &calls) {
		t.Fatal("demand after prefetch must hit")
	}
	m = c.Metrics()
	if m.MemHits != 1 || m.SSDHits != 0 {
		t.Fatalf("demand after prefetch must be RAM hit, metrics=%+v", m)
	}
	// Fill RAM with demanded data (a,p,b = 300), then prefetch q:
	// q must not displace any demanded entry, so it stays SSD-only.
	mustGet(t, c, "b", 100, &calls)
	if ok, err := c.Prefetch("q", 100, countingFetch(&calls, 100, 'q')); err != nil || !ok {
		t.Fatalf("Prefetch q ok=%v err=%v", ok, err)
	}
	m = c.Metrics()
	if m.PrefetchRAMAdmitted != 1 || m.MemStoredBytes != 300 {
		t.Fatalf("prefetch displaced demanded RAM: %+v", m)
	}
	if !mustGet(t, c, "a", 100, &calls) {
		t.Fatal("a must still hit")
	}
	if m2 := c.Metrics(); m2.MemHits != 2 {
		t.Fatalf("a must still be RAM-resident: %+v", m2)
	}
	// Demand admission evicts flagged prefetches before demanded:
	// fresh cache, RAM=200: prefetch p, demand a, demand b -> p out.
	c2 := testFetchCache(t, 1<<20, 200)
	defer c2.FlushStores()
	var calls2 atomic.Int64
	if ok, err := c2.Prefetch("p", 100, countingFetch(&calls2, 100, 'p')); err != nil || !ok {
		t.Fatalf("Prefetch p2 ok=%v err=%v", ok, err)
	}
	mustGet(t, c2, "a", 100, &calls2)
	mustGet(t, c2, "b", 100, &calls2) // evicts flagged p, keeps a
	mustGet(t, c2, "a", 100, &calls2)
	if m := c2.Metrics(); m.MemHits != 1 || m.SSDHits != 0 {
		t.Fatalf("demanded a must survive flagged eviction: %+v", m)
	}
	mustGet(t, c2, "p", 100, &calls2) // p was evicted from RAM: SSD hit
	if m := c2.Metrics(); m.SSDHits != 1 {
		t.Fatalf("evicted prefetch must fall back to SSD hit: %+v", m)
	}
}

// Demand right after a correct prefetch: RAM hit (bytes kept flagged
// in the RAM tier), vs BenchmarkExpertFetchCacheSSDHit's re-read.
func BenchmarkExpertFetchCachePrefetchThenDemand(b *testing.B) {
	c := newExpertFetchCache(fetchCacheConfig{
		Dir: b.TempDir(), BudgetBytes: 1 << 30, MemBudgetBytes: 1 << 20, TouchInterval: -1,
	})
	var calls atomic.Int64
	if ok, err := c.Prefetch("slice", 64<<10, countingFetch(&calls, 64<<10, 'x')); err != nil || !ok {
		b.Fatalf("prefetch ok=%v err=%v", ok, err)
	}
	b.SetBytes(64 << 10)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, hit, err := c.Get("slice", 64<<10, countingFetch(&calls, 64<<10, 'x')); err != nil || !hit {
			b.Fatalf("hit=%v err=%v", hit, err)
		}
	}
	if m := c.Metrics(); m.SSDHits != 0 || m.MemHits != int64(b.N) {
		b.Fatalf("want all RAM hits: %+v", m)
	}
}

// Async SSD store: a cold demand retained in RAM returns before the
// chunk write lands; demand meanwhile hits RAM; FlushStores lands
// the write (prewarm's SSD-completeness gate).
func TestFetchCacheAsyncStore(t *testing.T) {
	c := testFetchCache(t, 1<<20, 1<<20)
	release := make(chan struct{})
	started := make(chan struct{}, 1)
	c.storeChunk = func(dir, path string, data []byte) error {
		started <- struct{}{}
		<-release
		return writeChunkAtomic(dir, path, data)
	}
	var calls atomic.Int64
	done := make(chan bool, 1)
	go func() { done <- mustGet(t, c, "a", 300<<10, &calls) }()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("demand blocked on async SSD store")
	}
	<-started // write in flight, blocked
	if !c.storePendingKey("a") {
		t.Fatal("store not pending while write blocked")
	}
	if m := c.Metrics(); m.AsyncStores != 1 || m.StorePending != 1 {
		t.Fatalf("async store metrics=%+v", m)
	}
	// Demand meanwhile is a RAM hit, no second fetch.
	if !mustGet(t, c, "a", 300<<10, &calls) || calls.Load() != 1 {
		t.Fatalf("RAM demand during pending store: calls=%d", calls.Load())
	}
	close(release)
	c.FlushStores()
	if c.storePendingKey("a") || !c.Has("a", 300<<10, false) {
		t.Fatal("store still pending / Has false after FlushStores")
	}
	if m := c.Metrics(); m.StorePending != 0 || m.MemHits != 1 {
		t.Fatalf("after flush metrics=%+v", m)
	}
	// Kill switch / no RAM retention: store is inline, Has true at once.
	c2 := testFetchCache(t, 1<<20, 0) // no RAM tier
	var calls2 atomic.Int64
	mustGet(t, c2, "a", 100, &calls2)
	if !c2.Has("a", 100, false) {
		t.Fatal("inline store: Has false after Get")
	}
	if m := c2.Metrics(); m.AsyncStores != 0 {
		t.Fatalf("async store without RAM retention: %+v", m)
	}
}

// Cold-miss demand latency with instant fetch: the only cost left
// is the SSD chunk write — inline (async off) vs queued (async on,
// RAM-retained). FlushStores after the loop is not timed.
func BenchmarkExpertFetchCacheColdStoreSyncVsAsync(b *testing.B) {
	for _, async := range []bool{false, true} {
		name := "sync-store"
		if async {
			name = "async-store"
		}
		b.Run(name, func(b *testing.B) {
			// Bounded budgets + cycling keys: disk/RAM stay ~32MiB
			// however large b.N grows (tmpfs TempDir is small).
			c := newExpertFetchCache(fetchCacheConfig{
				Dir: b.TempDir(), BudgetBytes: 32 << 20, MemBudgetBytes: 32 << 20, TouchInterval: -1,
			})
			c.asyncStore = async
			var calls atomic.Int64
			b.SetBytes(1 << 20)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				key := fmt.Sprintf("cold-%d", i%128)
				if _, _, err := c.Get(key, 1<<20, countingFetch(&calls, 1<<20, 'x')); err != nil {
					b.Fatal(err)
				}
			}
			b.StopTimer()
			c.FlushStores()
		})
	}
}

func TestExpertPrefetchDeadlineReadySSD(t *testing.T) {
	c := testFetchCache(t, 10000, 0)
	var calls atomic.Int64
	key := "blk.0.ffn_gate_exps.weight:expert0"
	before := expertPrefetchReadySSD.Load()
	if ok, err := c.Prefetch(key, 100, countingFetch(&calls, 100, 'a')); err != nil || !ok {
		t.Fatalf("prefetch ok=%v err=%v", ok, err)
	}
	if !mustGet(t, c, key, 100, &calls) { t.Fatal("expected SSD hit") }
	if !mustGet(t, c, key, 100, &calls) { t.Fatal("expected repeat SSD hit") }
	if got := expertPrefetchReadySSD.Load() - before; got != 1 {
		t.Fatalf("ready hits=%d, want first demand only", got)
	}
	if calls.Load() != 1 { t.Fatalf("fetch calls=%d, want 1", calls.Load()) }
}

func TestExpertPrefetchDeadlineRAMOnly(t *testing.T) {
	t.Setenv("LIGHTLLAMA_CDN_RAM_ONLY_PREFETCH", "1")
	c := newExpertFetchCache(fetchCacheConfig{Dir:t.TempDir(),BudgetBytes:0,budgetExplicit:true,MemBudgetBytes:300,TouchInterval:-1})
	var calls atomic.Int64
	key := "blk.0.ffn_gate_exps.weight:expert0"
	before := cdnRAMOnlyAdmittedBytes.Load()
	used := cdnRAMOnlyUsedBytes.Load()
	if ok, err := c.Prefetch(key, 100, countingFetch(&calls, 100, 'a')); err != nil || !ok {
		t.Fatalf("RAM-only prefetch ok=%v err=%v", ok, err)
	}
	if m := c.Metrics(); m.StoredBytes != 0 || m.MemStoredBytes != 100 {
		t.Fatalf("unexpected SSD/RAM accounting %+v", m)
	}
	if !c.Has(key,100,false) || c.HasPersisted(key,100,false) {
		t.Fatal("RAM residence must not masquerade as offline persistence")
	}
	if !mustGet(t, c, key, 100, &calls) || calls.Load() != 1 {
		t.Fatal("demand failed to reuse RAM-only prefetch")
	}
	if cdnRAMOnlyAdmittedBytes.Load()-before != 100 || cdnRAMOnlyUsedBytes.Load()-used != 100 {
		t.Fatal("RAM-only byte accounting failed")
	}
	if action, _ := c.applyRetention(key, 100, .001); action != retentionDemoted {
		t.Fatalf("prediction evicted proven RAM data: %s", action)
	}
	if !mustGet(t, c, key, 100, &calls) || calls.Load()!=1 {
		t.Fatal("demoted but proven RAM data lost")
	}
	// Fill RAM with confirmed demands. Speculation cannot displace them.
	mustGet(t,c,"b",100,&calls)
	mustGet(t,c,"c",100,&calls)
	old := calls.Load()
	if ok, err := c.Prefetch("blk.0.ffn_gate_exps.weight:expert1",100,countingFetch(&calls,100,'b')); err!=nil || ok || calls.Load()!=old {
		t.Fatalf("speculation must not evict proven RAM: ok=%v err=%v",ok,err)
	}
}

func TestExpertPrefetchDeadlineRetryFailedSpeculation(t *testing.T) {
	c := testFetchCache(t, 10000, 0)
	key := "blk.0.ffn_gate_exps.weight:expert0"
	started, release := make(chan struct{}), make(chan struct{})
	c.PrefetchAsync(key,100,func()([]byte,error){close(started);<-release;return nil,errors.New("temporary prefetch failure")})
	<-started
	var calls atomic.Int64
	done := make(chan error,1)
	go func(){
		data,_,err:=c.Get(key,100,countingFetch(&calls,100,'x'))
		if err==nil && len(data)!=100 {err=fmt.Errorf("wrong length %d",len(data))}
		done<-err
	}()
	time.Sleep(50*time.Millisecond)
	close(release)
	select {
	case err:=<-done: if err!=nil {t.Fatal(err)}
	case <-time.After(2*time.Second): t.Fatal("demand stuck behind failed speculation")
	}
	c.FlushPrefetch()
	if calls.Load()!=1 { t.Fatalf("exact fetches=%d",calls.Load()) }
}

func TestExpertPrefetchDeadlineSmallAsyncStore(t *testing.T) {
	t.Setenv("LIGHTLLAMA_CDN_ASYNC_SMALL_STORE","1")
	c := testFetchCache(t, 1<<20, 1<<20)
	c.asyncStore=true
	started,release:=make(chan struct{}),make(chan struct{})
	var once sync.Once
	unblock:=func(){once.Do(func(){close(release)})}
	defer func(){unblock();c.FlushStores()}()
	c.storeChunk=func(dir,path string,data []byte)error{close(started);<-release;return writeChunkAtomic(dir,path,data)}
	var calls atomic.Int64
	key:="blk.0.ffn_gate_exps.weight:expert1"
	done:=make(chan error,1)
	go func(){_,_,err:=c.Get(key, 200<<10,countingFetch(&calls,200<<10,'z'));done<-err}()
	select {
	case err:=<-done:if err!=nil {t.Fatal(err)}
	case <-time.After(2*time.Second):t.Fatal("expert demand waited for small disk store")
	}
	<-started
	if !c.storePendingKey(key) {t.Fatal("expected pending disk write")}
	unblock()
	c.FlushStores()
	if c.storePendingKey(key) {t.Fatal("disk write not drained")}
}

func TestExpertPrefetchDeadlinePublishBeforeDisk(t *testing.T) {
	c:=testFetchCache(t,1<<20,1<<20)
	c.asyncStore=false // even inline persistence must not block joined demand
	fetchStarted, fetchRelease := make(chan struct{}),make(chan struct{})
	storeStarted, storeRelease := make(chan struct{}),make(chan struct{})
	var once sync.Once
	unblock:=func(){once.Do(func(){close(storeRelease)})}
	defer func(){unblock();c.FlushPrefetch()}()
	c.storeChunk=func(dir,path string,data []byte)error{close(storeStarted);<-storeRelease;return writeChunkAtomic(dir,path,data)}
	key:="blk.0.ffn_gate_exps.weight:expert0"
	c.PrefetchAsync(key,100,func()([]byte,error){close(fetchStarted);<-fetchRelease;return bytes.Repeat([]byte{'a'},100),nil})
	<-fetchStarted
	var calls atomic.Int64
	done:=make(chan error,1)
	go func(){data,_,err:=c.Get(key,100,countingFetch(&calls,100,'b'))
		if err==nil && !bytes.Equal(data,bytes.Repeat([]byte{'a'},100)) {err=errors.New("changed data")}
		done<-err}()
	time.Sleep(50*time.Millisecond)
	close(fetchRelease)
	<-storeStarted
	select {
	case err:=<-done:if err!=nil {t.Fatal(err)}
	case <-time.After(2*time.Second):t.Fatal("demand still waiting for SSD")
	}
	if calls.Load()!=0 {t.Fatal("duplicate network fetch")}
	unblock()
	c.FlushPrefetch()
}

// GPU hints must never evict a RAM-only slice or let optional prefetch
// displace demanded RAM; if Metal evicts immediately, SSD still serves
// the exact bytes without another network transfer.
func TestFetchCacheGPUShadowEvictionCoordinatesDurableFallback(t *testing.T) {
 t.Setenv("LIGHTLLAMA_ASYNC_STORE","0")
 c:=testFetchCache(t,1024,200)
 var calls atomic.Int64
 mustGet(t,c,"cold",100,&calls)
 mustGet(t,c,"gpu",100,&calls)
 c.markGPUBacked("gpu",100)
 c.mu.Lock()
 if v:=c.memVictimLocked(true);v!=nil {c.mu.Unlock();t.Fatal("prediction evicted demanded GPU shadow")}
 c.mu.Unlock()
 mustGet(t,c,"new",100,&calls)
 c.mu.Lock()
 if c.memIndex["gpu"]!=nil || c.memIndex["cold"]==nil {c.mu.Unlock();t.Fatal("did not evict duplicate first")}
 c.mu.Unlock()
 if !mustGet(t,c,"gpu",100,&calls) || calls.Load()!=3 {t.Fatal("GPU eviction fallback should be an exact SSD cache hit")}
}

func TestFetchCacheGPUShadowClearsOnDemandOrLostSSD(t *testing.T) {
 t.Setenv("LIGHTLLAMA_ASYNC_STORE","0")
 c:=testFetchCache(t,1024,200)
 var calls atomic.Int64
 mustGet(t,c,"a",100,&calls)
 mustGet(t,c,"b",100,&calls)
 c.markGPUBacked("b",100)
 mustGet(t,c,"b",100,&calls)
 c.mu.Lock()
 if c.memGPUShadow.Len()!=0 {c.mu.Unlock();t.Fatal("host demand did not cancel GPU hint")}
 c.mu.Unlock()
 c.markGPUBacked("b",100)
 c.mu.Lock()
 e:=c.lookupLocked("b")
 c.removeEntryLocked(e,true)
 c.mu.Unlock()
 c.markGPUBacked("b",100)
 c.mu.Lock()
 if c.memGPUShadow.Len()!=0 {c.mu.Unlock();t.Fatal("RAM-only entry marked redundant")}
 c.mu.Unlock()
 mustGet(t,c,"c",100,&calls)
 if !mustGet(t,c,"b",100,&calls) || calls.Load()!=3 {t.Fatal("RAM-only backup should be retained")}
}

func TestFetchCacheSpeculativeRAMLRUTracksRetentionAndDemand(t *testing.T) {
 c:=testFetchCache(t,1024,100)
 c.mu.Lock()
 defer c.mu.Unlock()
 if !c.memAdmitLocked("demand",make([]byte,20)) || !c.memAdmitPrefetchLocked("p1",make([]byte,20)) || !c.memAdmitPrefetchLocked("p2",make([]byte,20)){t.Fatal("admission")}
 if c.memVictimLocked(true).key!="p1" {t.Fatal("wrong speculative LRU")}
 c.memMoveLocked(c.memIndex["p1"],true)
 if c.memVictimLocked(true).key!="p2" {t.Fatal("retention did not update speculative LRU")}
 c.memClearPrefetchedLocked(c.memIndex["p2"])
 if c.memVictimLocked(true).key!="p1" {t.Fatal("demand did not clear speculative LRU")}
 c.memRemoveLocked(c.memIndex["p1"])
 if c.memVictimLocked(true)!=nil || c.memPrefetched!=0 || c.memSpecLRU.Len()!=0 {t.Fatal("speculative LRU not empty")}
}

func TestFetchCacheSSDSingleflightSharedStageDemand(t *testing.T) {
 c:=testFetchCache(t,1024,0)
 var calls,reads atomic.Int64
 mustGet(t,c,"shared",100,&calls)
 started,release:=make(chan struct{}),make(chan struct{})
 var once sync.Once
 defer once.Do(func(){close(release)})
 c.readChunk=func(path string)([]byte,error){
  if reads.Add(1)==1 {close(started)}
  <-release
  return os.ReadFile(path)
 }
 type result struct { data []byte; ok bool; err error }
 results:=make(chan result,3)
 go func(){data,ok:=c.readResidentOnly("shared",100);results<-result{data:data,ok:ok}}()
 select {case <-started:case <-time.After(5*time.Second):t.Fatal("stage did not start")}
 for i:=0;i<2;i++ {go func(){data,ok,err:=c.Get("shared",100,countingFetch(&calls,100,'s'));results<-result{data,ok,err}}()}
 deadline:=time.Now().Add(5*time.Second)
 for {
  c.mu.Lock();e:=c.lookupLocked("shared");pinned:=e!=nil && e.pins==3;c.mu.Unlock()
  if pinned {break}
  if time.Now().After(deadline){t.Fatal("demand did not join stage")}
  time.Sleep(time.Millisecond)
 }
 once.Do(func(){close(release)})
 var first []byte
 for i:=0;i<3;i++ {
  select {case r:=<-results:
   if r.err!=nil || !r.ok || len(r.data)!=100 || r.data[0]!='s' {t.Fatalf("bad shared result: %+v",r)}
   if first==nil {first=r.data}else if &first[0]!=&r.data[0]{t.Fatal("duplicated SSD buffer")}
  case <-time.After(5*time.Second):t.Fatal("waiter did not complete")}
 }
 if reads.Load()!=1 || calls.Load()!=1 || c.Metrics().SSDHits!=2 {t.Fatalf("reads=%d CDN=%d metrics=%+v",reads.Load(),calls.Load(),c.Metrics())}
}

// VM benchmark (not M1): victim selection when thousands of demanded
// chunks sit cold in front of a few unused prefetches at the hot end.
// Eviction prefers unused prefetches, so this is the per-eviction cost
// on a warm 32 GiB cache.
func BenchmarkFetchCacheVictimManyUsed(b *testing.B) {
	c := newExpertFetchCache(fetchCacheConfig{Dir: b.TempDir(), BudgetBytes: 1 << 40})
	c.scanned = true
	add := func(key string, prefetched bool) {
		e := &fetchCacheEntry{key: key, path: key, size: 1 << 20, prefetched: prefetched, used: !prefetched, ready: true}
		e.elem = c.lru.PushBack(e)
		if prefetched {
			e.specElem = c.specLRU.PushBack(e)
		}
		c.index[key] = e
		c.stored += e.size
		c.unusedPrefetchBytes += prefetchContrib(e)
	}
	for i := 0; i < 4096; i++ {
		add(fmt.Sprintf("used-%d", i), false)
	}
	for i := 0; i < 64; i++ {
		add(fmt.Sprintf("spec-%d", i), true)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if v := c.victimLocked(false); v == nil || v.key != "spec-0" {
			b.Fatalf("victim=%v", v)
		}
	}
}
