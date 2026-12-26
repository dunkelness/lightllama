package main

import (
	"bytes"
	"encoding/json"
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
		if *calls == 1 {
			run.TTFTInclLoadSecs = 100 // cold: must not enter warm median
			run.CDNBytes = 400_000_000
			run.CDNMBPerToken = 100
			run.CacheHitRate = 0
			_ = os.MkdirAll(filepath.Join(cacheHome, "cache"), 0o755)
			_ = os.WriteFile(filepath.Join(cacheHome, "cache", "chunk"), make([]byte, 1_000_000), 0o644)
		}
		return benchmarkChildResult{
			Report:            metricsReport{Model: o.Model, LoadSeconds: 1, Runs: []metricsRun{run}},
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
	if rep.WarmRuns != 3 || rep.WarmMedianTTFT != 2 || rep.WarmMedianCDNMB != 0 || rep.WarmMedianHitRate != 0.9 {
		t.Fatalf("warm median polluted by cold: %+v", rep)
	}
	if rep.Runs[0].CacheDeltaBytes != 1_000_000 || rep.Runs[1].CacheDeltaBytes != 0 {
		t.Fatalf("cache deltas: %d %d", rep.Runs[0].CacheDeltaBytes, rep.Runs[1].CacheDeltaBytes)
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
	for _, want := range []string{"| Run | TTFT incl. load (s) |", "| cold | 100.000 |", "CDN MB/token", "warm median (n=1)"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("markdown missing %q:\n%s", want, out.String())
		}
	}
}
