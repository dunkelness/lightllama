package main

import (
	"strings"
	"testing"
	"time"
)

func TestParseLlamaTimingFooterAndPerf(t *testing.T) {
	st, ok := parseLlamaTiming("reply text\n[ Prompt: 123.4 t/s | Generation: 45.6 t/s ]\n")
	if !ok || st.PromptTokPerS != 123.4 || st.DecodeTokPerS != 45.6 {
		t.Fatalf("footer: %+v ok=%v", st, ok)
	}
	perf := "llama_perf_context_print:        prompt eval time =     123.45 ms /    42 tokens (    2.94 ms per token,   340.12 tokens per second)\n" +
		"llama_perf_context_print:              eval time =     500.00 ms /    25 runs   (   20.00 ms per token,    50.00 tokens per second)\n"
	st, ok = parseLlamaTiming(perf)
	if !ok || st.PromptTokens != 42 || st.GeneratedTokens != 25 || st.DecodeTokPerS != 50 {
		t.Fatalf("perf: %+v ok=%v", st, ok)
	}
	if _, ok := parseLlamaTiming("just a reply, no timing"); ok {
		t.Fatal("absent footer parsed as present")
	}
}

func TestParseMLXTimingAndStripFooter(t *testing.T) {
	raw := "==========\nHola, soy un modelo.\n==========\nPrompt: 12 tokens, 123.456 tokens-per-sec\nGeneration: 34 tokens, 56.789 tokens-per-sec\nPeak memory: 1.234 GB\n"
	st, ok := parseMLXTiming(raw)
	if !ok || st.PromptTokens != 12 || st.GeneratedTokens != 34 || st.DecodeTokPerS != 56.789 || st.PeakMemoryBytes != 1234000000 {
		t.Fatalf("mlx: %+v ok=%v", st, ok)
	}
	if got := stripMLXFooter(raw); got != "Hola, soy un modelo." {
		t.Fatalf("strip=%q", got)
	}
	if _, ok := parseMLXTiming("no footer"); ok {
		t.Fatal("absent MLX footer parsed as present")
	}
	if got := stripMLXFooter("plain reply"); got != "plain reply" {
		t.Fatalf("strip plain=%q", got)
	}
}

func TestFormatTurnStatsNativeFullAndBackendND(t *testing.T) {
	native := &turnStats{
		Engine: "LightLlama native", Model: "qwen4:35b-a3b", ContextTokens: 32768, KVType: "q8_0",
		PromptTokens: 100, GeneratedTokens: 50,
		TTFT: 2 * time.Second, TTFTKnown: true, Total: 10 * time.Second,
		DecodeTokPerS: 6.125, DecodeKnown: true,
		RSSBytes: 500 << 20, PeakRSSBytes: 700 << 20,
		IOKnown: true, IOWall: 4 * time.Second,
		NetworkWait: 6 * time.Second, SSDWait: time.Second, GateWait: 100 * time.Millisecond,
		CacheKnown: true,
		Cache: cacheDelta{
			Hits: 90, MemHits: 50, SSDHits: 30, LocalHits: 10, Misses: 10, Deduped: 5,
			CDNBytes: 200 << 20, CDNFetches: 12, CDNRequests: 30,
			PrefetchFetches: 4, PrefetchUsed: 3, PrefetchWasted: 1,
			PredictHits: 7, PredictTotal: 10, ServedBytes: 1 << 30,
		},
		ExpertsKnown: true, ExpertsUnique: 123, ExpertsRouted: 400,
	}
	out := formatTurnStats(native)
	for _, want := range []string{
		"engine=LightLlama native", "context=32768", "kv=q8_0",
		"ttft=2.00 s", "decode=6.12 tok/s", "overall=5.00 tok/s",
		"prompt=100 generated=50", "peak_rss=700.0 MiB",
		"time split: io_wall=4.00 s (40%) compute+other=6.00 s (60%)",
		"network=6.00 s (cdn gate 100 ms) ssd=1.00 s local=0 ms",
		"hit=90 (ram=50 ssd=30 local=10) miss=10 deduped=5 hit_rate=90.5%",
		"cdn: bytes=200.0 MiB fetches=12 requests=30",
		"prefetch: fetches=4", "used=3", "wasted=1",
		"predictor: 7/10 predicted routed",
		"experts: unique=123 routed_recorded=400",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("native stats missing %q:\n%s", want, out)
		}
	}
	if strings.Contains(out, "est.") || strings.Contains(out, "n/d") {
		t.Fatalf("native stats should have no est/n/d:\n%s", out)
	}

	backend := &turnStats{
		Engine: "llama.cpp (auto)", Model: "qwen2.5:0.5b", ContextTokens: 8192, KVType: "q8_0",
		PromptTokens: 20, PromptEstimated: true, GeneratedTokens: 10, GeneratedEstimated: true,
		Total: 2 * time.Second,
	}
	out = formatTurnStats(backend)
	for _, want := range []string{
		"engine=llama.cpp (auto)", "ttft=n/d", "decode=n/d", "overall=5.00 tok/s (est.)",
		"prompt=20 (est.) generated=10 (est.)",
		"time split: n/d", "cache/cdn: n/d", "experts: n/d",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("backend stats missing %q:\n%s", want, out)
		}
	}
}

func TestSessionStatsAggregate(t *testing.T) {
	var s sessionStats
	if got := formatSessionStats(&s); !strings.Contains(got, "no responses yet") {
		t.Fatalf("empty session=%q", got)
	}
	mk := func(engine string, gen int, total, ioWall time.Duration) *turnStats {
		return &turnStats{
			Engine: engine, Model: "m", ContextTokens: 8192, KVType: "q8_0",
			PromptTokens: 10, GeneratedTokens: gen, Total: total,
			TTFT: time.Second, TTFTKnown: true, PeakRSSBytes: 100 << 20,
			IOKnown: true, IOWall: ioWall, NetworkWait: ioWall,
			CacheKnown: true, Cache: cacheDelta{Hits: 1, CDNBytes: 10},
			ExpertsKnown: true, ExpertsRouted: 2,
			expertSet: map[[2]int]bool{{0, 1}: true, {0, 2}: true},
		}
	}
	s.add(mk("LightLlama native", 10, 2*time.Second, time.Second))
	s.add(mk("llama.cpp (fallback)", 30, 3*time.Second, 0))
	out := formatSessionStats(&s)
	for _, want := range []string{
		"last response:", "session: turns=2",
		"engines=[LightLlama native×1, llama.cpp (fallback)×1]",
		"ttft=1.00 s avg", "overall=8.00 tok/s", "peak_rss=100.0 MiB",
		"tokens: prompt=20 generated=40",
		"time split: io_wall=1.00 s (20%) compute+other=4.00 s (80%)",
		"experts: unique=2 routed_recorded=4",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("session stats missing %q:\n%s", want, out)
		}
	}
}

func TestIOWaitTrackerUnionVsParallelSum(t *testing.T) {
	tr := startIOWaitTracking()
	end1 := ioWaitBegin()
	end2 := ioWaitBegin()
	time.Sleep(40 * time.Millisecond)
	end1(ioNetwork)
	end2(ioSSD)
	tr.stop()
	tr.mu.Lock()
	defer tr.mu.Unlock()
	// Two overlapping waits: union counts the overlap once, the
	// parallel sum counts both (bounds scale with scheduler delay).
	sum := tr.waits[ioNetwork] + tr.waits[ioSSD]
	if tr.waits[ioNetwork] < 35*time.Millisecond || tr.waits[ioSSD] < 35*time.Millisecond {
		t.Fatalf("waits=%v/%v, want each >=35ms", tr.waits[ioNetwork], tr.waits[ioSSD])
	}
	if tr.ioWall >= sum*4/5 {
		t.Fatalf("ioWall=%v sum=%v, want union well below parallel sum", tr.ioWall, sum)
	}
}

func TestFetchCacheIOHooksAndSSDHits(t *testing.T) {
	c := newExpertFetchCache(fetchCacheConfig{Dir: t.TempDir(), BudgetBytes: 1 << 30, TouchInterval: -1})
	tr := startIOWaitTracking()
	data := []byte("0123456789")
	_, hit, err := c.Get("k1", int64(len(data)), func() ([]byte, error) {
		time.Sleep(20 * time.Millisecond)
		return data, nil
	})
	if err != nil || hit {
		t.Fatalf("miss: hit=%v err=%v", hit, err)
	}
	// Second demand: SSD hit (RAM tier off by default).
	got, hit, err := c.Get("k1", int64(len(data)), func() ([]byte, error) {
		t.Fatal("fetch called on SSD hit")
		return nil, nil
	})
	if err != nil || !hit || string(got) != string(data) {
		t.Fatalf("ssd hit: hit=%v err=%v got=%q", hit, err, got)
	}
	tr.stop()
	tr.mu.Lock()
	network, ssd, wall := tr.waits[ioNetwork], tr.waits[ioSSD], tr.ioWall
	tr.mu.Unlock()
	if network < 15*time.Millisecond {
		t.Fatalf("network wait=%v, want >=15ms (slow fetch)", network)
	}
	if ssd <= 0 {
		t.Fatalf("ssd wait=%v, want >0 (read+write)", ssd)
	}
	if wall < network {
		t.Fatalf("ioWall=%v < network=%v", wall, network)
	}
	m := c.Metrics()
	if m.SSDHits != 1 || m.Misses != 1 || m.Hits != 1 {
		t.Fatalf("metrics hits=%d ssd_hits=%d misses=%d", m.Hits, m.SSDHits, m.Misses)
	}
}

func TestExpertTrackerViaRecordChoices(t *testing.T) {
	c := newExpertFetchCache(fetchCacheConfig{Dir: t.TempDir(), BudgetBytes: 1 << 30, TouchInterval: -1})
	tr := startExpertTracking()
	c.RecordChoices(0, []ExpertChoice{{Expert: 1}, {Expert: 2}})
	c.RecordChoices(0, []ExpertChoice{{Expert: 2}, {Expert: 3}})
	c.RecordChoices(1, []ExpertChoice{{Expert: 2}})
	tr.stop()
	tr.mu.Lock()
	defer tr.mu.Unlock()
	if tr.routed != 5 || len(tr.set) != 4 {
		t.Fatalf("routed=%d unique=%d, want 5/4", tr.routed, len(tr.set))
	}
}

func TestDiffCacheHitRateAndGate(t *testing.T) {
	before := fetchCacheMetrics{Hits: 10, Misses: 5, CDNGateWaitDemandMs: 100}
	after := fetchCacheMetrics{Hits: 40, MemHits: 10, SSDHits: 15, LocalHits: 5, Misses: 15, Deduped: 10, CDNGateWaitDemandMs: 350}
	d := diffCache(before, after)
	if d.Hits != 30 || d.Misses != 10 || d.GateWaitDemandMs != 250 || d.CDNFetches != 10 {
		t.Fatalf("delta=%+v", d)
	}
	rate, ok := d.hitRate()
	if !ok || rate != 0.8 {
		t.Fatalf("hitRate=%v ok=%v, want 0.8", rate, ok)
	}
}

// Normal `run` stays clean even with LIGHTLLAMA_PROGRESS set in the
// shell: progress lines follow the tech-log gate (/debug), and the
// deep route state is visible in the stats block (/stats, /debug)
// instead of leaking native-decode lines into normal output.
func TestProgressGateAndRouteStatusInStats(t *testing.T) {
	t.Setenv("LIGHTLLAMA_PROGRESS", "1")
	defer setTechLogs(true)
	setTechLogs(false) // normal run: debug off
	if progressEnabled() {
		t.Fatal("progress enabled in normal run despite debug off")
	}
	setTechLogs(true) // /debug on (also serve/native-run default)
	if !progressEnabled() {
		t.Fatal("progress disabled with tech logs on")
	}
	t.Setenv("LIGHTLLAMA_PROGRESS", "")
	if progressEnabled() {
		t.Fatal("progress enabled without LIGHTLLAMA_PROGRESS")
	}
	out := formatTurnStats(&turnStats{
		Engine: "LightLlama native", Model: "qwen4:35b-a3b",
		RouteStatus: "ml_route=index deep=on bytes=123 ram_bytes=123 budget=456 routes=7 components=6 skipped=5",
	})
	if !strings.Contains(out, "index: ml_route=index deep=on bytes=123") {
		t.Fatalf("stats missing deep route state:\n%s", out)
	}
}
