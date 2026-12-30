package main

import (
	"bytes"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// Synthetic CDN: /resolve/* 302-redirects to /cdn/file (the HF shape),
// each hop paying fixed latency. Range serving via ServeContent.
func cdnTestServer(t *testing.T, data []byte, resolveLatency, cdnLatency time.Duration) (srv *httptest.Server, resolveHits, cdnHits *atomic.Int64) {
	t.Helper()
	resolveHits = &atomic.Int64{}
	cdnHits = &atomic.Int64{}
	mux := http.NewServeMux()
	mux.HandleFunc("/resolve/", func(w http.ResponseWriter, r *http.Request) {
		resolveHits.Add(1)
		if resolveLatency > 0 {
			time.Sleep(resolveLatency)
		}
		http.Redirect(w, r, "/cdn/file", http.StatusFound)
	})
	mux.HandleFunc("/cdn/file", func(w http.ResponseWriter, r *http.Request) {
		cdnHits.Add(1)
		if cdnLatency > 0 {
			time.Sleep(cdnLatency)
		}
		http.ServeContent(w, r, "file.gguf", time.Unix(0, 0), bytes.NewReader(data))
	})
	srv = httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv, resolveHits, cdnHits
}

func cdnTestData(n int) []byte {
	data := make([]byte, n)
	for i := range data {
		data[i] = byte(i*31 + i>>8)
	}
	return data
}

// resetCDNState isolates the global scheduler/redirect/throughput
// state between synthetic runs.
func resetCDNState() {
	globalCDNGate.Store(newCDNGate(cap(rangeFetchSem)))
	globalCDNRedirects.Store(newCDNRedirectCache())
	globalCDNThroughput.reset()
}

// layerFetchShape is one MoE layer's cold demand: 24 concurrent
// 2MiB slices (gate/up/down x top-8). Returns elapsed; exactness
// is asserted inside.
func layerFetchShape(t *testing.T, url string, data []byte) time.Duration {
	t.Helper()
	const slice = 2 << 20
	start := time.Now()
	var wg sync.WaitGroup
	errs := make([]error, 24)
	for i := 0; i < 24; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			got, err := fetchRangeParallelURL(url, int64(i*slice), slice)
			if err == nil && !bytes.Equal(got, data[i*slice:(i+1)*slice]) {
				err = fmt.Errorf("slice %d bytes differ", i)
			}
			errs[i] = err
		}(i)
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			t.Fatalf("slice %d: %v", i, err)
		}
	}
	return time.Since(start)
}

// Before/after on the synthetic layer shape: all kill switches off
// is the old path (every subrange pays the redirect hop, slices
// split regardless of saturation); on is redirect memoization +
// priority gate + adaptive/load-shaped subranges.
func TestCDNSyntheticLayerFetchAB(t *testing.T) {
	data := cdnTestData(64 << 20)

	t.Setenv("LIGHTLLAMA_RANGE_PRIORITY", "0")
	t.Setenv("LIGHTLLAMA_RANGE_REDIRECT_CACHE", "0")
	t.Setenv("LIGHTLLAMA_RANGE_ADAPTIVE", "0")
	resetCDNState()
	srvOff, resolveOff, cdnOff := cdnTestServer(t, data, 25*time.Millisecond, 5*time.Millisecond)
	elapsedOff := layerFetchShape(t, srvOff.URL+"/resolve/model.gguf", data)
	t.Logf("OFF (old): elapsed=%v resolve_hits=%d cdn_hits=%d",
		elapsedOff, resolveOff.Load(), cdnOff.Load())
	if resolveOff.Load() != cdnOff.Load() || cdnOff.Load() == 0 {
		t.Fatalf("old path: resolve=%d cdn=%d, want equal (redirect per request)",
			resolveOff.Load(), cdnOff.Load())
	}

	t.Setenv("LIGHTLLAMA_RANGE_PRIORITY", "1")
	t.Setenv("LIGHTLLAMA_RANGE_REDIRECT_CACHE", "1")
	t.Setenv("LIGHTLLAMA_RANGE_ADAPTIVE", "1")
	resetCDNState()
	srvOn, resolveOn, cdnOn := cdnTestServer(t, data, 25*time.Millisecond, 5*time.Millisecond)
	elapsedOn := layerFetchShape(t, srvOn.URL+"/resolve/model.gguf", data)
	m := cdnFetchMetricsSnapshot()
	t.Logf("ON (new): elapsed=%v resolve_hits=%d cdn_hits=%d metrics=%+v",
		elapsedOn, resolveOn.Load(), cdnOn.Load(), m)
	if resolveOn.Load() != 1 {
		t.Fatalf("redirect cache: resolve_hits=%d, want 1 probe for 24 slices", resolveOn.Load())
	}
	if cdnOn.Load() > cdnOff.Load() {
		t.Fatalf("load shaping increased requests: on=%d off=%d", cdnOn.Load(), cdnOff.Load())
	}
	// Wall time on a shared VM (and under -race) is noisy; the
	// deterministic wins asserted above are 48->1 resolve hops and
	// no extra CDN requests. Fail only on a gross regression.
	if elapsedOn > 2*elapsedOff {
		t.Fatalf("new path grossly slower: on=%v off=%v", elapsedOn, elapsedOff)
	}
}

// A cached signed URL that expires (403) invalidates, re-resolves
// once, and the retry succeeds with exact bytes.
func TestCDNRedirectExpiryRefetch(t *testing.T) {
	data := cdnTestData(1 << 20)
	var resolveHits atomic.Int64
	mux := http.NewServeMux()
	mux.HandleFunc("/resolve/", func(w http.ResponseWriter, r *http.Request) {
		n := resolveHits.Add(1)
		http.Redirect(w, r, fmt.Sprintf("/cdn/file?token=v%d", n), http.StatusFound)
	})
	mux.HandleFunc("/cdn/file", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("token") == "v1" {
			http.Error(w, "expired", http.StatusForbidden)
			return
		}
		http.ServeContent(w, r, "file.gguf", time.Unix(0, 0), bytes.NewReader(data))
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	resetCDNState()
	before := cdnFetchMetricsSnapshot()
	got, err := fetchRangeParallelURL(srv.URL+"/resolve/model.gguf", 100, 4096)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, data[100:100+4096]) {
		t.Fatal("bytes differ after expiry refetch")
	}
	if resolveHits.Load() != 2 {
		t.Fatalf("resolve_hits=%d, want 2 (probe + re-resolve)", resolveHits.Load())
	}
	after := cdnFetchMetricsSnapshot()
	if after.RedirectInvalidations-before.RedirectInvalidations != 1 {
		t.Fatalf("invalidations delta=%d, want 1",
			after.RedirectInvalidations-before.RedirectInvalidations)
	}
}

// Priority gate: queued demand is admitted ahead of queued
// prefetch when a slot frees; prefetch never steals the slot.
func TestCDNGateDemandJumpsPrefetchQueue(t *testing.T) {
	g := newCDNGate(4)
	for i := 0; i < 4; i++ {
		g.acquire(true) // speculative burst fills the pipe
	}
	admitted := make(chan string, 2)
	go func() { g.acquire(false); admitted <- "demand" }()
	time.Sleep(50 * time.Millisecond) // demand queued first
	go func() { g.acquire(true); admitted <- "prefetch" }()
	time.Sleep(50 * time.Millisecond)

	g.release(true) // one slot frees
	select {
	case who := <-admitted:
		if who != "demand" {
			t.Fatalf("freed slot went to %q, want demand", who)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("nobody admitted after release")
	}
	g.release(false) // demand done: queued prefetch may proceed
	select {
	case who := <-admitted:
		if who != "prefetch" {
			t.Fatalf("second admission %q, want prefetch", who)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("prefetch never admitted")
	}
	for i := 0; i < 4; i++ {
		g.release(true)
	}
}

// While demand runs, prefetch fills only up to capacity-reserve;
// when demand drains it may use the whole pipe (warming during
// compute), subject to FIFO ticket order.
func TestCDNGatePrefetchReserve(t *testing.T) {
	g := newCDNGate(16)
	g.acquire(false) // one demand request in flight
	acquired := make(chan struct{}, 20)
	for i := 0; i < 20; i++ {
		go func() { g.acquire(true); acquired <- struct{}{} }()
	}
	time.Sleep(100 * time.Millisecond)
	inFlight, _ := g.load()
	if inFlight != 12 { // 1 demand + 11 prefetch = capacity - reserve(4)
		t.Fatalf("inFlight=%d with demand running, want 12 (reserve held)", inFlight)
	}
	g.release(false) // demand drains: prefetch fills the pipe
	deadline := time.After(2 * time.Second)
	for {
		if inFlight, _ = g.load(); inFlight == 16 {
			break
		}
		select {
		case <-deadline:
			t.Fatalf("inFlight=%d after demand drain, want 16", inFlight)
		case <-time.After(10 * time.Millisecond):
		}
	}
	// Release the 16 holders; the remaining 4 waiters then acquire
	// (20 prefetch goroutines total). Wait for gate state, not the
	// channel, so releases cannot race ahead of re-acquisition.
	for i := 0; i < 16; i++ {
		g.release(true)
	}
	deadline = time.After(2 * time.Second)
	for {
		if inFlight, _ = g.load(); inFlight == 4 {
			break
		}
		select {
		case <-deadline:
			t.Fatalf("inFlight=%d after releasing holders, want 4 waiters", inFlight)
		case <-time.After(10 * time.Millisecond):
		}
	}
	for i := 0; i < 4; i++ {
		g.release(true)
	}
	if inFlight, _ := g.load(); inFlight != 0 {
		t.Fatalf("inFlight=%d at end, want 0", inFlight)
	}
	_ = acquired
}

func TestAdaptiveRangeChunkSize(t *testing.T) {
	const mib = 1 << 20
	cases := []struct {
		name            string
		length          int64
		workers         int
		bps             int64
		inFlight, capac int
		want            int64
	}{
		{"unknown throughput = old formula", 34 * mib, 8, 0, 0, 16, rangeChunkSize(34*mib, 8)},
		{"fast pipe, lone trunk", 34 * mib, 8, 32 * mib, 0, 16, 8 * mib},
		{"slow pipe, lone trunk", 34 * mib, 8, 1 * mib, 0, 16, 512 << 10},
		{"saturated gate, expert slice", 2 * mib, 8, 1 * mib, 16, 16, 2 * mib},
		{"half gate, expert slice", 2 * mib, 8, 1 * mib, 8, 16, 1 * mib},
		{"saturated gate, trunk capped", 34 * mib, 8, 1 * mib, 16, 16, 8 * mib},
		{"small slice fast pipe", 3 * mib / 2, 8, 32 * mib, 0, 16, 768 << 10},
		{"unknown throughput 8MiB", 8 * mib, 8, 0, 0, 16, 1 * mib},
	}
	for _, tc := range cases {
		if got := adaptiveRangeChunkSize(tc.length, tc.workers, tc.bps, tc.inFlight, tc.capac); got != tc.want {
			t.Errorf("%s: chunk=%d, want %d", tc.name, got, tc.want)
		}
	}
}

func TestCDNThroughputEWMA(t *testing.T) {
	var tr cdnThroughput
	tr.record(1024, time.Second) // below sample floor: ignored
	if tr.snapshot() != 0 {
		t.Fatalf("tiny sample recorded: %d", tr.snapshot())
	}
	tr.record(1<<20, 100*time.Millisecond) // ~10MiB/s
	if got := tr.snapshot(); got < 9<<20 || got > 11<<20 {
		t.Fatalf("bps=%d, want ~10MiB/s", got)
	}
}

// Mirror striping under a per-host concurrency cap: each host
// serves only 2 requests at once (30ms each), so striping one
// 16MiB fetch across two hosts must split requests and finish
// sooner than the single-host path. Exact bytes either way.
func TestCDNMirrorStripingPerHostCap(t *testing.T) {
	data := cdnTestData(32 << 20)
	mkHost := func() (*httptest.Server, *atomic.Int64) {
		cdnHits := &atomic.Int64{}
		sem := make(chan struct{}, 2) // per-host cap
		mux := http.NewServeMux()
		mux.HandleFunc("/resolve/", func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, "/cdn/file", http.StatusFound)
		})
		mux.HandleFunc("/cdn/file", func(w http.ResponseWriter, r *http.Request) {
			cdnHits.Add(1)
			sem <- struct{}{}
			time.Sleep(30 * time.Millisecond)
			<-sem
			http.ServeContent(w, r, "file.gguf", time.Unix(0, 0), bytes.NewReader(data))
		})
		srv := httptest.NewServer(mux)
		t.Cleanup(srv.Close)
		return srv, cdnHits
	}
	hostA, hitsA := mkHost()
	hostB, hitsB := mkHost()
	url := hostA.URL + "/resolve/model.gguf"

	resetCDNState()
	start := time.Now()
	got, err := fetchRangeParallelURL(url, 0, 16<<20)
	single := time.Since(start)
	if err != nil || !bytes.Equal(got, data[:16<<20]) {
		t.Fatalf("single-host fetch err=%v exact=%v", err, bytes.Equal(got, data[:16<<20]))
	}
	t.Logf("single host: elapsed=%v hitsA=%d hitsB=%d", single, hitsA.Load(), hitsB.Load())

	t.Setenv("LIGHTLLAMA_RANGE_MIRRORS", hostB.URL)
	resetCDNState()
	hitsA.Store(0)
	hitsB.Store(0)
	start = time.Now()
	got, err = fetchRangeParallelURL(url, 0, 16<<20)
	striped := time.Since(start)
	if err != nil || !bytes.Equal(got, data[:16<<20]) {
		t.Fatalf("striped fetch err=%v exact=%v", err, bytes.Equal(got, data[:16<<20]))
	}
	t.Logf("striped: elapsed=%v hitsA=%d hitsB=%d", striped, hitsA.Load(), hitsB.Load())
	if hitsA.Load() < 4 || hitsB.Load() < 4 {
		t.Fatalf("striping did not split: A=%d B=%d", hitsA.Load(), hitsB.Load())
	}
	// Split is deterministic; wall time is logged, fail only gross.
	if striped > single+single/2 {
		t.Fatalf("striping grossly slower under per-host cap: striped=%v single=%v", striped, single)
	}
}

// Header steps are chunk-cached: repeat inspect of the same 4MiB
// steps costs zero CDN requests, including the EOF-short final
// step at its true short length.
func TestCDNHeaderRangeCache(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	data := cdnTestData(6 << 20)
	srv, resolveHits, cdnHits := cdnTestServer(t, data, 0, 0)
	m := Model{Name: "test", File: "model.gguf", URL: srv.URL + "/resolve/model.gguf"}
	resetCDNState()

	got, err := fetchModelRange(m, 0, 4<<20)
	if err != nil || !bytes.Equal(got, data[:4<<20]) {
		t.Fatalf("first header step err=%v exact=%v", err, bytes.Equal(got, data[:4<<20]))
	}
	resolve1, cdn1 := resolveHits.Load(), cdnHits.Load()
	if cdn1 == 0 {
		t.Fatal("first header step made no CDN requests")
	}
	got, err = fetchModelRange(m, 0, 4<<20)
	if err != nil || !bytes.Equal(got, data[:4<<20]) {
		t.Fatalf("cached header step err=%v exact=%v", err, bytes.Equal(got, data[:4<<20]))
	}
	if resolveHits.Load() != resolve1 || cdnHits.Load() != cdn1 {
		t.Fatalf("repeat header step hit CDN: resolve %d->%d cdn %d->%d",
			resolve1, resolveHits.Load(), cdn1, cdnHits.Load())
	}

	// EOF-short step: 2MiB remain of the 4MiB step.
	got, err = fetchModelRange(m, 4<<20, 4<<20)
	if err != nil || len(got) != 2<<20 || !bytes.Equal(got, data[4<<20:]) {
		t.Fatalf("EOF header step len=%d err=%v", len(got), err)
	}
	cdn2 := cdnHits.Load()
	got, err = fetchModelRange(m, 4<<20, 4<<20)
	if err != nil || len(got) != 2<<20 || !bytes.Equal(got, data[4<<20:]) {
		t.Fatalf("cached EOF header step len=%d err=%v", len(got), err)
	}
	if cdnHits.Load() != cdn2 {
		t.Fatalf("repeat EOF header step hit CDN: %d->%d", cdn2, cdnHits.Load())
	}
	if m := cdnFetchMetricsSnapshot(); m.HeaderCacheHits < 2 {
		t.Fatalf("header_cache_hits=%d, want >=2", m.HeaderCacheHits)
	}
	defaultExpertFetchCache().FlushStores() // async SSD writes vs TempDir cleanup
}

// Cold/warm A/B on one synthetic layer shape (12 x 1MiB slices,
// resolve 20ms + CDN 10ms latency per request): cold CDN through
// the fetch cache, then warm RAM (same instance), then warm SSD
// (fresh instance, RAM tier off). Exact bytes and zero warm CDN
// bytes are asserted; elapsed + CDN MB/token + gate wait logged
// as the split. One "token" here = one layer's routed slices.
func TestColdWarmLayerFetchAB(t *testing.T) {
	t.Setenv("LIGHTLLAMA_DISK_RESERVE_MB", "0") // tmpfs TempDir is small
	const slices, slice = 12, 1 << 20
	data := cdnTestData(slices * slice)
	srv, resolveHits, _ := cdnTestServer(t, data, 20*time.Millisecond, 10*time.Millisecond)
	url := srv.URL + "/resolve/model.gguf"
	resetCDNState()
	dir := t.TempDir()

	run := func(c *expertFetchCache) time.Duration {
		start := time.Now()
		var wg sync.WaitGroup
		errs := make([]error, slices)
		for i := 0; i < slices; i++ {
			wg.Add(1)
			go func(i int) {
				defer wg.Done()
				key := fmt.Sprintf("slice-%d", i)
				got, _, err := c.GetSourced(key, slice, func() ([]byte, bool, error) {
					data, err := fetchRangeParallelURLPriority(url, int64(i*slice), slice, false)
					return data, false, err
				})
				if err == nil && !bytes.Equal(got, data[i*slice:(i+1)*slice]) {
					err = fmt.Errorf("slice %d bytes differ", i)
				}
				errs[i] = err
			}(i)
		}
		wg.Wait()
		for i, err := range errs {
			if err != nil {
				t.Fatalf("slice %d: %v", i, err)
			}
		}
		return time.Since(start)
	}

	cold := newExpertFetchCache(fetchCacheConfig{Dir: dir, BudgetBytes: 1 << 30, MemBudgetBytes: 16 << 20, TouchInterval: -1})
	wireBefore := cdnFetchMetricsSnapshot()
	coldElapsed := run(cold)
	mCold := cold.Metrics()
	cold.FlushStores()
	if mCold.CDNBytes != slices*slice || mCold.Misses != slices {
		t.Fatalf("cold metrics=%+v", mCold)
	}

	ramElapsed := run(cold)
	mRAM := cold.Metrics()
	if d := mRAM.CDNBytes - mCold.CDNBytes; d != 0 {
		t.Fatalf("warm RAM fetched %d CDN bytes", d)
	}
	if d := mRAM.MemHits - mCold.MemHits; d != slices {
		t.Fatalf("warm RAM mem_hits delta=%d want %d", d, slices)
	}

	ssd := newExpertFetchCache(fetchCacheConfig{Dir: dir, BudgetBytes: 1 << 30, MemBudgetBytes: 0, TouchInterval: -1})
	ssdElapsed := run(ssd)
	mSSD := ssd.Metrics()
	if mSSD.CDNBytes != 0 || mSSD.SSDHits != slices {
		t.Fatalf("warm SSD metrics=%+v", mSSD)
	}

	cdnMBPerToken := float64(mCold.CDNBytes) / 1e6
	t.Logf("cold CDN: %v cdn=%.1f MB/token-layer requests=%d resolve_hits=%d gate_wait_demand=%dms async_stores=%d",
		coldElapsed, cdnMBPerToken, mCold.CDNRequests-wireBefore.Requests, resolveHits.Load(),
		mCold.CDNGateWaitDemandMs-wireBefore.GateWaitDemandMs, mCold.AsyncStores)
	t.Logf("warm SSD: %v cdn=0 MB/token-layer ssd_hits=%d", ssdElapsed, mSSD.SSDHits)
	t.Logf("warm RAM: %v cdn=0 MB/token-layer mem_hits=%d", ramElapsed, slices)
	// Timing on a shared VM (and under -race) is noisy; the
	// deterministic wins asserted above are zero warm CDN bytes
	// and exact hit tiers. Fail only on a gross regression.
	if ramElapsed > coldElapsed {
		t.Fatalf("warm RAM grossly slower than cold CDN: cold=%v ssd=%v ram=%v", coldElapsed, ssdElapsed, ramElapsed)
	}
}

func TestCDNGateStrictIdleReserve(t *testing.T) {
	g:=newCDNGate(4)
	g.reserveIdle=true
	for i:=0;i<3;i++ {g.acquire(true)}
	done:=make(chan struct{})
	go func(){g.acquire(false);close(done)}()
	select {
	case <-done:
	case <-time.After(2*time.Second):t.Fatal("exact demand blocked behind speculative traffic")
	}
	g.release(false)
	for i:=0;i<3;i++ {g.release(true)}
}
