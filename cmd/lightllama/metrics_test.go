package main

// Metrics/validation harness tests: fixtures only, no model, no
// network beyond an httptest llama-server stand-in.

import (
	"bytes"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func f64(v float64) *float64 { return &v }

// fixtureTrace builds a trace whose steps carry full logits over a
// 4-token vocab; chosen token = argmax of each row.
func fixtureTrace(prompt []int, rows [][]float64) *metricsTrace {
	tr := &metricsTrace{Source: "fixture", PromptTokens: prompt}
	for _, row := range rows {
		best := 0
		for i, v := range row {
			if v > row[best] {
				best = i
			}
		}
		f32 := make([]float32, len(row))
		for i, v := range row {
			f32[i] = float32(v)
		}
		tr.Steps = append(tr.Steps, metricsStep{
			Token: best, Logprob: logprobOf(f32, best),
			TopK: topKFromLogits(f32, 2), Logits: row,
		})
	}
	return tr
}

func TestCompareTracesIdentical(t *testing.T) {
	rows := [][]float64{{0, 2, 1, -1}, {3, 0, 1, 2}, {0, 0, 5, 1}}
	a := fixtureTrace([]int{10, 11}, rows)
	b := fixtureTrace([]int{10, 11}, rows)
	c := compareTraces(a, b)
	if !c.PromptMatch || c.TokenAgreement != 1 || c.FirstDivergence != -1 {
		t.Fatalf("identical traces: %+v", c)
	}
	if c.LogitMAE != 0 || c.LogitMaxAbs != 0 || c.KLRefNativeMean != 0 {
		t.Fatalf("identical logits must have zero error: %+v", c)
	}
	if math.Abs(c.LogitCosineMean-1) > 1e-12 || c.Top1Agreement != 1 || c.TopKOverlapMean != 1 {
		t.Fatalf("identical traces cosine/topk: %+v", c)
	}
	if c.ComparableSteps != 3 || c.LogitSteps != 3 {
		t.Fatalf("comparable/logit steps: %+v", c)
	}
}

func TestCompareTracesDivergenceAndLogitError(t *testing.T) {
	ref := fixtureTrace([]int{7}, [][]float64{{0, 2, 1, -1}, {3, 0, 1, 2}, {0, 0, 5, 1}})
	// Step 0 logits off by a constant shift on one entry; step 1
	// picks a different token; step 2 must be excluded from logit
	// metrics (different history after divergence).
	native := fixtureTrace([]int{7}, [][]float64{{0.5, 2, 1, -1}, {0, 4, 1, 2}, {9, 9, 9, 9}})
	c := compareTraces(native, ref)
	if c.FirstDivergence != 1 || c.TokenMatches != 1 || c.AlignedSteps != 3 {
		t.Fatalf("divergence accounting: %+v", c)
	}
	if c.ComparableSteps != 2 || c.LogitSteps != 2 {
		t.Fatalf("logit metrics must stop at divergence: %+v", c)
	}
	// MAE over 8 logits: |0.5| + |3-0|+|0-4| = 7.5 -> 0.9375.
	if math.Abs(c.LogitMAE-0.9375) > 1e-12 {
		t.Fatalf("logit MAE=%v want 0.9375", c.LogitMAE)
	}
	if c.LogitMaxAbs != 4 {
		t.Fatalf("logit max abs=%v want 4", c.LogitMaxAbs)
	}
	if c.KLRefNativeMean <= 0 || c.LogitCosineMean >= 1 {
		t.Fatalf("KL/cosine should show the difference: %+v", c)
	}
	if c.Top1Agreement != 0.5 {
		t.Fatalf("top1 agreement=%v want 0.5", c.Top1Agreement)
	}
}

func TestCompareTracesPromptMismatchAndTopKOnly(t *testing.T) {
	native := &metricsTrace{PromptTokens: []int{1, 2}, Steps: []metricsStep{
		{Token: 5, TopK: []metricsTopK{{ID: 5, Logprob: f64(-0.1)}, {ID: 6, Logprob: f64(-2)}}},
	}}
	ref := &metricsTrace{PromptTokens: []int{1, 3}, Steps: []metricsStep{
		{Token: 5, TopK: []metricsTopK{{ID: 5, Logprob: f64(-0.3)}, {ID: 7, Logprob: f64(-1.5)}}},
	}}
	c := compareTraces(native, ref)
	if c.PromptMatch {
		t.Fatal("prompt mismatch not reported")
	}
	if c.TokenAgreement != 1 || c.TopKOverlapMean != 0.5 {
		t.Fatalf("topk overlap: %+v", c)
	}
	if c.LogprobPairs != 1 || math.Abs(c.LogprobMAE-0.2) > 1e-12 {
		t.Fatalf("logprob MAE: %+v", c)
	}
	if c.RefLogprobOfNativeMean == nil || *c.RefLogprobOfNativeMean != -0.3 {
		t.Fatalf("ref logprob of native token: %+v", c)
	}
	if c.LogitSteps != 0 {
		t.Fatalf("no full logits, LogitSteps=%d", c.LogitSteps)
	}
}

func TestTopKFromLogits(t *testing.T) {
	top := topKFromLogits([]float32{1, 3, 3, -2}, 3)
	if len(top) != 3 || top[0].ID != 1 || top[1].ID != 2 || top[2].ID != 0 {
		t.Fatalf("topk order/tie-break: %+v", top)
	}
	// Logprobs are a proper distribution over the full vocab.
	sum := 0.0
	for _, v := range []float32{1, 3, 3, -2} {
		sum += math.Exp(float64(v) - logSumExp32([]float32{1, 3, 3, -2}))
	}
	if math.Abs(sum-1) > 1e-9 {
		t.Fatalf("softmax sum=%v", sum)
	}
	if topKFromLogits(nil, 5) != nil || topKFromLogits([]float32{1}, 0) != nil {
		t.Fatal("empty topk handling")
	}
}

func TestSummarizeRun(t *testing.T) {
	run := metricsRun{
		Tokens:      []int{1, 2, 3, 4},
		CacheHits:   90,
		CacheMisses: 10,
		CDNBytes:    4 << 20,
		ServedBytes: 8 << 20,
		SSDDirDelta: 2 << 20,
	}
	times := []time.Duration{2 * time.Second, 3 * time.Second, 5 * time.Second, 6 * time.Second}
	summarizeRun(&run, times, 6*time.Second)
	if run.TTFTSeconds != 2 || run.Generated != 4 {
		t.Fatalf("ttft/generated: %+v", run)
	}
	// decode: 3 intervals over 4s = 0.75 tok/s; overall 4/6.
	if math.Abs(run.DecodeTokPerS-0.75) > 1e-12 || math.Abs(run.OverallTokPerS-4.0/6.0) > 1e-12 {
		t.Fatalf("tok/s: %+v", run)
	}
	if run.TokenLatencyP50Ms != 1000 || run.TokenLatencyP95Ms != 2000 {
		t.Fatalf("latency percentiles: %+v", run)
	}
	if run.CacheHitRate != 0.9 {
		t.Fatalf("hit rate=%v", run.CacheHitRate)
	}
	if run.CDNMiBPerToken != 1 || run.ServedMiBPerToken != 2 || run.SSDMiBPerToken != 0.5 {
		t.Fatalf("MiB/token: %+v", run)
	}
	// Single token: TTFT known, decode rate undefined (0), no NaN.
	one := metricsRun{Tokens: []int{1}}
	summarizeRun(&one, []time.Duration{time.Second}, time.Second)
	if one.DecodeTokPerS != 0 || one.OverallTokPerS != 1 || math.IsNaN(one.CacheHitRate) {
		t.Fatalf("single token run: %+v", one)
	}
}

func TestParseLlamaCompletionFixture(t *testing.T) {
	body := []byte(`{"content":" hi","completion_probabilities":[
		{"id":42,"token":" hi","probs":[{"id":42,"token":" hi","prob":0.8},{"id":7,"token":" yo","prob":0.1}]},
		{"id":9,"token":"!","probs":[{"id":9,"token":"!","prob":0.5},{"id":42,"token":" hi","prob":0.25}]}
	]}`)
	tr, err := parseLlamaCompletion(body, []int{1, 2})
	if err != nil {
		t.Fatal(err)
	}
	if tr.Source != "llama.cpp" || len(tr.Steps) != 2 || tr.Steps[0].Token != 42 {
		t.Fatalf("trace: %+v", tr)
	}
	if tr.Steps[0].Logprob == nil || math.Abs(*tr.Steps[0].Logprob-math.Log(0.8)) > 1e-12 {
		t.Fatalf("logprob conversion: %+v", tr.Steps[0])
	}
	if _, err := parseLlamaCompletion([]byte(`{"content":"x"}`), nil); err == nil {
		t.Fatal("missing completion_probabilities must error")
	}
}

func TestFetchLlamaRefTraceAgainstFixtureServer(t *testing.T) {
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/completion" {
			http.NotFound(w, r)
			return
		}
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		_, _ = w.Write([]byte(`{"completion_probabilities":[{"id":3,"probs":[{"id":3,"prob":1}]}]}`))
	}))
	defer srv.Close()
	tr, err := fetchLlamaRefTrace(srv.URL, []int{10, 11}, 4, 5, srv.Client())
	if err != nil {
		t.Fatal(err)
	}
	if len(tr.Steps) != 1 || tr.Steps[0].Token != 3 {
		t.Fatalf("trace: %+v", tr)
	}
	// The request must pin greedy + exact prompt ids + n_probs.
	if gotBody["temperature"] != float64(0) || gotBody["n_probs"] != float64(5) || gotBody["n_predict"] != float64(4) {
		t.Fatalf("request body: %v", gotBody)
	}
	prompt, _ := gotBody["prompt"].([]any)
	if len(prompt) != 2 || prompt[0] != float64(10) {
		t.Fatalf("prompt ids: %v", gotBody["prompt"])
	}
}

func TestMetricsCompareCLIWithFixtureFiles(t *testing.T) {
	dir := t.TempDir()
	rows := [][]float64{{0, 2, 1, -1}, {3, 0, 1, 2}}
	nativePath := filepath.Join(dir, "native.json")
	refPath := filepath.Join(dir, "ref.json")
	if err := writeMetricsTrace(nativePath, fixtureTrace([]int{10}, rows)); err != nil {
		t.Fatal(err)
	}
	if err := writeMetricsTrace(refPath, fixtureTrace([]int{10}, rows)); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	err := runMetricsCommand([]string{"compare", "--native", nativePath, "--ref", refPath,
		"--min-token-agreement", "1", "--max-logit-mae", "0"}, &out)
	if err != nil {
		t.Fatalf("compare identical: %v (%s)", err, out.String())
	}
	if !strings.Contains(out.String(), "token_agreement=1.0000") {
		t.Fatalf("compare output: %s", out.String())
	}
	// Threshold breach and prompt mismatch are errors (CI gate).
	out.Reset()
	if err := runMetricsCommand([]string{"compare", "--native", nativePath, "--ref", refPath,
		"--max-logit-mae", "-1"}, &out); err == nil {
		// -1 parses as a number; MAE 0 > -1 must fail.
		t.Fatal("expected threshold failure")
	}
	bad := fixtureTrace([]int{99}, rows)
	if err := writeMetricsTrace(refPath, bad); err != nil {
		t.Fatal(err)
	}
	if err := runMetricsCommand([]string{"compare", "--native", nativePath, "--ref", refPath}, &out); err == nil {
		t.Fatal("expected prompt mismatch failure")
	}
	if err := runMetricsCommand([]string{"compare", "--native", nativePath}, &out); err == nil {
		t.Fatal("expected missing --ref failure")
	}
	if err := runMetricsCommand([]string{"nope"}, &out); err == nil {
		t.Fatal("expected unknown subcommand failure")
	}
}

func TestParseMetricsBenchArgs(t *testing.T) {
	o, err := parseMetricsBenchArgs([]string{"qwen2.5:0.5b", "--raw", "--prompt", "hello world",
		"--max-new", "8", "--repeat", "3", "--logits", "full", "--json"})
	if err != nil {
		t.Fatal(err)
	}
	if o.Model != "qwen2.5:0.5b" || !o.Raw || o.MaxNew != 8 || o.Repeat != 3 || o.LogitsMode != "full" || !o.JSON {
		t.Fatalf("options: %+v", o)
	}
	for _, bad := range [][]string{
		{},
		{"a", "b"},
		{"m", "--logits", "everything"},
		{"m", "--max-new", "-3"},
		{"m", "--ref", "x.json", "--llama-url", "http://127.0.0.1:9931"},
		{"m", "--wat"},
		{"m", "--prompt"},
	} {
		if _, err := parseMetricsBenchArgs(bad); err == nil {
			t.Fatalf("args %v must fail", bad)
		}
	}
}

func TestDeterminismHelpers(t *testing.T) {
	if firstTokenDivergence([]int{1, 2, 3}, []int{1, 2, 3}) != -1 {
		t.Fatal("identical sequences")
	}
	if firstTokenDivergence([]int{1, 2}, []int{1, 9, 3}) != 1 {
		t.Fatal("divergence index")
	}
	a := fixtureTrace([]int{1}, [][]float64{{0, 1}})
	b := fixtureTrace([]int{1}, [][]float64{{0, 1.25}})
	if d := traceLogitMaxAbs(a, b); d == nil || *d != 0.25 {
		t.Fatalf("logit repeat max abs: %v", d)
	}
	noLogits := &metricsTrace{Steps: []metricsStep{{Token: 1}}}
	if traceLogitMaxAbs(a, noLogits) != nil {
		t.Fatal("no-logits side must yield nil")
	}
	if medianFloat([]float64{3, 1, 2}) != 2 || medianFloat(nil) != 0 {
		t.Fatal("median")
	}
}

func TestProcStatusParsing(t *testing.T) {
	data := []byte("Name:\tlightllama\nVmHWM:\t  204800 kB\nVmRSS:\t  102400 kB\n")
	if got := parseProcStatusKB(data, "VmRSS:"); got != 102400<<10 {
		t.Fatalf("VmRSS=%d", got)
	}
	if got := parseProcStatusKB(data, "VmSwap:"); got != 0 {
		t.Fatalf("missing key=%d", got)
	}
	// On Linux the live readers return real values; elsewhere 0 is
	// the documented unavailable signal.
	if _, err := os.Stat("/proc/self/status"); err == nil && processRSSBytes() <= 0 {
		t.Fatal("RSS reader returned 0 on Linux")
	}
}

func TestMetricsPhaseDeltaAndSum(t *testing.T) {
	before := fetchCacheMetrics{Hits: 10, Misses: 2, CDNBytes: 100, ServedBytes: 500}
	after := fetchCacheMetrics{Hits: 40, Misses: 12, Deduped: 5, MemHits: 3,
		LocalHits: 6, LocalBytes: 600, CDNBytes: 1100, PrefetchBytes: 200,
		PrefetchFetches: 4, PrefetchInflight: 999, ServedBytes: 2500, Errors: 1}
	p := metricsPhaseDelta("session_load", 12.5, before, after)
	if p.CacheHits != 30 || p.CacheMisses != 10 || p.CDNBytes != 1000 || p.LocalHits != 6 {
		t.Fatalf("phase delta: %+v", p)
	}
	// Leader fetches = demand misses + prefetch fetches (disjoint).
	if p.CDNFetches != 14 || p.PrefetchInflightBytes != 999 || p.FetchErrors != 1 {
		t.Fatalf("phase fetches/inflight/errors: %+v", p)
	}
	if math.Abs(p.CacheHitRate-35.0/45.0) > 1e-12 {
		t.Fatalf("phase hit rate=%v", p.CacheHitRate)
	}
	tot := sumMetricsPhases([]metricsPhase{p, {Name: "decode_rest", Seconds: 2, CacheHits: 5, CDNBytes: 50, CDNFetches: 1}})
	if tot.Seconds != 14.5 || tot.CDNBytes != 1050 || tot.CDNFetches != 15 || tot.LocalHits != 6 {
		t.Fatalf("phase sum: %+v", tot)
	}
	// Hit rate recomputed from sums: (35+5)/(45+5)=0.8, not averaged.
	if math.Abs(tot.CacheHitRate-0.8) > 1e-12 {
		t.Fatalf("total hit rate=%v", tot.CacheHitRate)
	}
	if lo, hi := spreadFloat([]float64{3, 1, 2}); lo != 1 || hi != 3 {
		t.Fatalf("spread %v %v", lo, hi)
	}
	if lo, hi := spreadFloat(nil); lo != 0 || hi != 0 {
		t.Fatalf("empty spread %v %v", lo, hi)
	}
	if got := parseLoadAvg1([]byte("1.25 0.50 0.25 2/345 678\n")); got != 1.25 {
		t.Fatalf("loadavg=%v", got)
	}
	if parseLoadAvg1([]byte("junk")) != 0 || parseLoadAvg1(nil) != 0 {
		t.Fatal("bad loadavg must be 0=unknown")
	}
}

func TestParseMetricsBenchArgsBounds(t *testing.T) {
	for _, bad := range [][]string{
		{"m", "--max-new", "0"}, // no TTFT exists
		{"m", "--repeat", "0"},  // was silently clamped to 1
		{"m", "--topk", "0"},    // with default --logits topk
		{"m", "--kv", "q2_0"},
	} {
		if _, err := parseMetricsBenchArgs(bad); err == nil {
			t.Fatalf("args %v must fail", bad)
		}
	}
	if _, err := parseMetricsBenchArgs([]string{"m", "--logits", "none", "--topk", "0"}); err != nil {
		t.Fatalf("topk 0 with logits none is fine: %v", err)
	}
}
