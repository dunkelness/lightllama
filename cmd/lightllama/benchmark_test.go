package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseBenchmarkArgs(t *testing.T) {
	o, err := parseBenchmarkArgs([]string{"qwen2.5:0.5b"})
	if err != nil || o.Mode != "cold-warm" || !o.Raw || o.Repeat != 3 || o.MaxNew != 16 {
		t.Fatalf("defaults: %+v err=%v", o, err)
	}
	o, err = parseBenchmarkArgs([]string{"m", "--mode", "warm", "--repeat", "5", "--chat", "--markdown"})
	if err != nil || o.Mode != "warm" || o.Repeat != 5 || o.Raw || !o.Markdown {
		t.Fatalf("warm: %+v err=%v", o, err)
	}
	for _, bad := range [][]string{
		{}, {"a", "b"}, {"m", "--mode", "lukewarm"}, {"m", "--repeat", "0"},
		{"m", "--json", "--markdown"}, {"m", "--wat"}, {"m", "--prompt"},
	} {
		if _, err := parseBenchmarkArgs(bad); err == nil {
			t.Fatalf("args %v must fail", bad)
		}
	}
}

func TestBenchmarkPlanLabels(t *testing.T) {
	if got := benchmarkPlan(benchmarkOptions{Mode: "cold-warm", Repeat: 2}); strings.Join(got, ",") != "cold,warm-1,warm-2" {
		t.Fatalf("cold-warm plan %v", got)
	}
	if got := benchmarkPlan(benchmarkOptions{Mode: "cold", Repeat: 9}); len(got) != 1 || got[0] != "cold" {
		t.Fatalf("cold plan %v", got)
	}
	if got := benchmarkPlan(benchmarkOptions{Mode: "warm", Repeat: 2}); got[0] != "warm-as-found-1" {
		t.Fatalf("warm plan %v", got)
	}
}

// fakeBenchmarkRunner returns a cold-shaped first run (CDN bytes, slow) and
// warm-shaped later runs, writing cache bytes into the home so the
// SSD delta accounting is exercised. No model, no network.
func fakeBenchmarkRunner(calls *int) benchmarkRunner {
	return func(o benchmarkOptions, cacheHome string) (benchmarkChildResult, error) {
		*calls++
		run := metricsRun{
			Generated: 4, Tokens: []int{1, 2, 3, 4}, Text: "hola",
			TTFTSeconds: 1, TTFTInclLoadSecs: 2, TotalSeconds: 4,
			DecodeTokPerS: 1, OverallTokPerS: 1,
			CacheHits: 90, CacheMisses: 10, CacheHitRate: 0.9,
		}
		loadPhase := metricsPhase{Name: "session_load", Seconds: 1, CacheHits: 10, CacheHitRate: 1}
		if *calls == 1 {
			run.TTFTInclLoadSecs = 100 // cold: must not enter warm median
			run.CDNBytes = 400_000_000
			run.CDNMBPerToken = 100
			run.CacheHitRate = 0
			run.CDNFetches = run.CacheMisses
			// Load-phase CDN (header/tokenizer/trunk) must count
			// toward the incl-load cold total, not vanish.
			loadPhase = metricsPhase{Name: "session_load", Seconds: 50, CacheMisses: 4, CDNBytes: 40_000_000, CDNFetches: 4}
			_ = os.MkdirAll(filepath.Join(cacheHome, "cache"), 0o755)
			_ = os.WriteFile(filepath.Join(cacheHome, "cache", "chunk"), make([]byte, 1_000_000), 0o644)
		}
		run.Phases = []metricsPhase{{Name: "prefill_first_token", Seconds: 1, CacheHits: run.CacheHits, CacheMisses: run.CacheMisses, CDNBytes: run.CDNBytes, CDNFetches: run.CDNFetches}}
		return benchmarkChildResult{
			Report:            metricsReport{Model: o.Model, LoadSeconds: 1, Phases: []metricsPhase{loadPhase}, Runs: []metricsRun{run}},
			WallSeconds:       5,
			ChildPeakRSSBytes: 300 << 20,
		}, nil
	}
}

func TestRunBenchmarkColdWarmMedianExcludesCold(t *testing.T) {
	calls := 0
	var out bytes.Buffer
	o := benchmarkOptions{Model: "m", Mode: "cold-warm", Prompt: "hello", Raw: true, MaxNew: 4, Repeat: 3, JSON: true}
	if err := runBenchmark(o, fakeBenchmarkRunner(&calls), &out); err != nil {
		t.Fatal(err)
	}
	if calls != 4 {
		t.Fatalf("calls=%d want 1 cold + 3 warm", calls)
	}
	var rep benchmarkReport
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatal(err)
	}
	if rep.Runs[0].Label != "cold" || rep.Runs[1].Label != "warm-1" || !rep.Deterministic {
		t.Fatalf("labels/determinism: %+v", rep.Runs)
	}
	// Warm hit rate is incl-load: (10 load + 90 prefill hits)/110 demand.
	if rep.WarmRuns != 3 || rep.WarmMedianTTFT != 2 || rep.WarmMedianCDNMB != 0 || rep.WarmMedianHitRate != 100.0/110.0 {
		t.Fatalf("warm median polluted by cold: %+v", rep)
	}
	if rep.Runs[0].CacheDeltaBytes != 1_000_000 || rep.Runs[1].CacheDeltaBytes != 0 {
		t.Fatalf("cache deltas: %d %d", rep.Runs[0].CacheDeltaBytes, rep.Runs[1].CacheDeltaBytes)
	}
	// Incl-load cold CDN = generation 400MB + load-phase 40MB.
	if rep.Runs[0].CDNBytesInclLoad != 440_000_000 || rep.Runs[0].CDNFetchesInclLoad != 14 {
		t.Fatalf("incl-load totals: %+v", rep.Runs[0])
	}
	if rep.ColdValid == nil || !*rep.ColdValid {
		t.Fatalf("cold_valid must be true with zero local hits: %+v", rep.ColdValid)
	}
	if rep.WarmTTFTMin != 2 || rep.WarmTTFTMax != 2 {
		t.Fatalf("warm TTFT range: %v-%v", rep.WarmTTFTMin, rep.WarmTTFTMax)
	}
	if rep.CacheHomeKept {
		t.Fatal("temp home must be removed unless --keep-home")
	}
	if _, err := os.Stat(rep.CacheHome); !os.IsNotExist(err) {
		t.Fatalf("temp home still exists: %v", err)
	}
}

func TestRunBenchmarkRefusesNonEmptyColdHome(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "keepme"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	calls := 0
	var out bytes.Buffer
	o := benchmarkOptions{Model: "m", Mode: "cold", Home: dir, MaxNew: 4, Repeat: 1}
	if err := runBenchmark(o, fakeBenchmarkRunner(&calls), &out); err == nil {
		t.Fatal("non-empty cold home must be refused")
	}
	if calls != 0 {
		t.Fatal("runner must not execute for a refused cold home")
	}
	if _, err := os.Stat(filepath.Join(dir, "keepme")); err != nil {
		t.Fatal("existing cache must never be deleted")
	}
}

func TestBenchmarkMarkdownTable(t *testing.T) {
	calls := 0
	var out bytes.Buffer
	o := benchmarkOptions{Model: "m", Mode: "cold-warm", Prompt: "hello", Raw: true, MaxNew: 4, Repeat: 1, Markdown: true}
	if err := runBenchmark(o, fakeBenchmarkRunner(&calls), &out); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"| Run | TTFT incl. load (s) |", "| cold | 100.000 |", "CDN MB/token", "warm median (n=1,"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("markdown missing %q:\n%s", want, out.String())
		}
	}
}

func TestParseBenchmarkBoundedAndEnv(t *testing.T) {
	o, err := parseBenchmarkArgs([]string{"deepseek-v4.1:flash", "--mode", "cold", "--max-new", "4",
		"--timeout", "1800", "--env", "LIGHTLLAMA_MEM_LIMIT_MB=4096", "--env", "GOMEMLIMIT=4GiB"})
	if err != nil || o.TimeoutSeconds != 1800 || o.Env["LIGHTLLAMA_MEM_LIMIT_MB"] != "4096" {
		t.Fatalf("bounded parse: %+v err=%v", o, err)
	}
	for _, bad := range [][]string{
		{"m", "--env", "LIGHTLLAMA_LOCAL_MODELS=/real/models"},      // isolation breaker
		{"m", "--env", "LIGHTLLAMA_EXPERT_TRACE_PRIOR=/real/trace"}, // isolation breaker
		{"m", "--env", "LIGHTLLAMA_HOME=/real"},                     // isolation breaker
		{"m", "--env", "PATH=/x"},                                   // not pinnable
		{"m", "--env", "LIGHTLLAMA_PREFETCH"},                       // no =VAL
		{"m", "--timeout", "0"}, {"m", "--timeout", "999999"},
		{"m", "--max-new", "99999"}, {"m", "--repeat", "99"},
		{"/models/x.gguf", "--mode", "cold"}, // local file is not CDN-cold
		{"./x.gguf"},                         // default cold-warm likewise
	} {
		if _, err := parseBenchmarkArgs(bad); err == nil {
			t.Fatalf("args %v must fail", bad)
		}
	}
	// Explicit opt-ins still work.
	if _, err := parseBenchmarkArgs([]string{"/models/x.gguf", "--mode", "warm"}); err != nil {
		t.Fatalf("warm local model: %v", err)
	}
	if _, err := parseBenchmarkArgs([]string{"/models/x.gguf", "--allow-local-model"}); err != nil {
		t.Fatalf("allow-local-model: %v", err)
	}
}

func TestBenchmarkChildEnvSanitizes(t *testing.T) {
	base := []string{
		"PATH=/usr/bin", "HOME=/home/real", "LIGHTLLAMA_HOME=/home/real/.lightllama",
		"LIGHTLLAMA_LOCAL_MODELS=/real/models", "LIGHTLLAMA_PREFETCH=0",
		"OLLAMA_HOST=127.0.0.1:11434", "COLI_MODEL=/real", "HF_TOKEN=secret",
		"HTTPS_PROXY=http://proxy:8080", "XDG_CACHE_HOME=/home/real/.cache",
	}
	env := benchmarkChildEnv(base, "/tmp/iso", map[string]string{"LIGHTLLAMA_MEM_LIMIT_MB": "4096"}, true)
	joined := "\n" + strings.Join(env, "\n") + "\n"
	for _, banned := range []string{"LIGHTLLAMA_LOCAL_MODELS", "LIGHTLLAMA_PREFETCH", "OLLAMA_HOST", "COLI_MODEL", "/home/real"} {
		if strings.Contains(joined, banned) {
			t.Fatalf("child env leaks %q:\n%s", banned, joined)
		}
	}
	for _, want := range []string{"LIGHTLLAMA_HOME=/tmp/iso", "HOME=/tmp/iso/.benchmark-home",
		"LIGHTLLAMA_MEM_LIMIT_MB=4096", "HF_TOKEN=secret", "HTTPS_PROXY=http://proxy:8080", "PATH=/usr/bin"} {
		if !strings.Contains(joined, "\n"+want+"\n") {
			t.Fatalf("child env missing %q:\n%s", want, joined)
		}
	}
	// Warm-as-found keeps the real HOME but still strips knobs.
	env = benchmarkChildEnv(base, "/home/real/.lightllama", nil, false)
	joined = "\n" + strings.Join(env, "\n") + "\n"
	if !strings.Contains(joined, "\nHOME=/home/real\n") || strings.Contains(joined, "LIGHTLLAMA_LOCAL_MODELS") {
		t.Fatalf("warm env: %s", joined)
	}
}

func TestRunBenchmarkColdLocalHitsInvalid(t *testing.T) {
	runner := func(o benchmarkOptions, cacheHome string) (benchmarkChildResult, error) {
		run := metricsRun{Generated: 1, Tokens: []int{1}, TTFTInclLoadSecs: 5,
			Phases: []metricsPhase{{Name: "prefill_first_token", LocalHits: 7, CacheHits: 7}}}
		return benchmarkChildResult{Report: metricsReport{Model: o.Model, Runs: []metricsRun{run}}}, nil
	}
	var out bytes.Buffer
	o := benchmarkOptions{Model: "m", Mode: "cold", Prompt: "hello", Raw: true, MaxNew: 1, Repeat: 1, JSON: true}
	if err := runBenchmark(o, runner, &out); err != nil {
		t.Fatal(err)
	}
	var rep benchmarkReport
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatal(err)
	}
	if rep.ColdValid == nil || *rep.ColdValid {
		t.Fatalf("local hits must invalidate cold: %+v", rep.ColdValid)
	}
	if !strings.Contains(strings.Join(rep.Warnings, " "), "NOT a pure CDN-cold") {
		t.Fatalf("warnings: %v", rep.Warnings)
	}
}

func TestRunBenchmarkTimeoutPartialReport(t *testing.T) {
	runner := func(o benchmarkOptions, cacheHome string) (benchmarkChildResult, error) {
		_ = os.MkdirAll(filepath.Join(cacheHome, "cache"), 0o755)
		_ = os.WriteFile(filepath.Join(cacheHome, "cache", "partial"), make([]byte, 12345), 0o644)
		return benchmarkChildResult{WallSeconds: 1800, ChildPeakRSSBytes: 1 << 30, TimedOut: true},
			errors.New("benchmark child timed out after 1800s")
	}
	var out bytes.Buffer
	o := benchmarkOptions{Model: "deepseek-v4.1:flash", Mode: "cold-warm", Prompt: "hello", Raw: true,
		MaxNew: 4, Repeat: 3, TimeoutSeconds: 1800, JSON: true}
	err := runBenchmark(o, runner, &out)
	if err == nil {
		t.Fatal("timed-out benchmark must exit non-zero")
	}
	var rep benchmarkReport
	if jerr := json.Unmarshal(out.Bytes(), &rep); jerr != nil {
		t.Fatalf("partial report must still be valid JSON: %v\n%s", jerr, out.String())
	}
	if len(rep.Runs) != 1 || !rep.Runs[0].TimedOut || rep.Runs[0].CacheDeltaBytes != 12345 || rep.Error == "" {
		t.Fatalf("partial run record: %+v err=%q", rep.Runs, rep.Error)
	}
	if rep.WarmRuns != 0 {
		t.Fatalf("warm runs must not be fabricated after cold timeout: %d", rep.WarmRuns)
	}
}

func TestBenchmarkGPUDispatchFooter(t *testing.T) {
	stderr := "debug: noise\ngpu-dispatch: metal dispatched=23 cache_hits=12 uploads=11\n"
	want := "metal dispatched=23 cache_hits=12 uploads=11"
	if got := benchmarkGPUDispatch(stderr); got != want {
		t.Fatalf("gpu footer=%q, want %q", got, want)
	}
	if got := benchmarkGPUDispatch("unrelated log"); got != "" {
		t.Fatalf("unexpected gpu footer=%q", got)
	}
	var out bytes.Buffer
	rep := &benchmarkReport{Runs: []benchmarkRun{{Label: "warm-as-found-1", GPUDispatch: want}}}
	printBenchmarkText(&out, rep)
	if !strings.Contains(out.String(), want) {
		t.Fatalf("text report lost gpu counters: %s", out.String())
	}
	out.Reset()
	printBenchmarkMarkdown(&out, rep)
	if !strings.Contains(out.String(), want) {
		t.Fatalf("markdown report lost gpu counters: %s", out.String())
	}
}
