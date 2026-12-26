package main

// Independent verifier gates for the model index / predictor / fetch
// path, written from the audit of 2026-12-26. These tests encode
// invariants that MUST hold before indexes are downloaded from, or
// contributed to, any third party, and before predictor/EV numbers
// are trusted for download decisions. A red test here is a finding,
// not a test bug: fix the code, do not weaken the gate. All offline.

import (
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

func verifierValidIndex(m Model) *modelIndex {
	return &modelIndex{
		Version: modelIndexVersion, ModelName: m.Name, Repo: m.Repo,
		File: m.File, Revision: normalizeIndexRevision(m), URL: hfURL(m),
		Shards: []indexShard{{
			File: m.File, URL: hfURL(m), ETag: `"v1"`,
			ContentLength: 1000, HeaderBytes: 100, DataStart: 100, TensorCount: 1,
		}},
		Entries: []indexEntry{{
			Name: "blk.0.attn_q.weight", Shard: 0, File: m.File, URL: hfURL(m),
			Start: 100, Length: 100, Dims: []uint64{256, 256}, Type: 8,
			Layer: 0, Class: "attention", Heat: indexHeatHot, Expert: -1,
		}},
	}
}

// A downloaded/contributed index is untrusted input. Identity match
// alone must not make its ranges fetchable: every entry must be
// inside its shard, shard/entry URLs must be the canonical ones
// derived locally (never attacker-chosen), and the learned layer
// must be in range (probabilities, counts, coactivation shape).
func TestVerifierIndexValidateRejectsTamperedEntries(t *testing.T) {
	m := Model{Name: "x", Repo: "owner/repo", File: "m.gguf"}
	if err := verifierValidIndex(m).validateFor(m); err != nil {
		t.Fatalf("valid index rejected: %v", err)
	}
	mutations := map[string]func(*modelIndex){
		"negative start":     func(i *modelIndex) { i.Entries[0].Start = -1 },
		"negative length":    func(i *modelIndex) { i.Entries[0].Length = -5 },
		"past shard end":     func(i *modelIndex) { i.Entries[0].Start = 950 }, // 950+100 > 1000
		"before data start":  func(i *modelIndex) { i.Entries[0].Start = 0 },
		"evil shard url":     func(i *modelIndex) { i.Shards[0].URL = "http://169.254.169.254/latest/meta-data" },
		"evil entry url":     func(i *modelIndex) { i.Entries[0].URL = "http://127.0.0.1:11434/api/generate" },
		"prob above 1":       func(i *modelIndex) { i.Entries[0].Prob = 7 },
		"negative use count": func(i *modelIndex) { i.Entries[0].UseCount = -3 },
		"coactive mismatch":  func(i *modelIndex) { i.Entries[0].Coactive = []int{1, 2}; i.Entries[0].CoCounts = []int{1} },
		"expert out of dims": func(i *modelIndex) { i.Entries[0].Expert = 99999 },
	}
	for name, mut := range mutations {
		idx := verifierValidIndex(m)
		mut(idx)
		if err := idx.validateFor(m); err == nil {
			t.Errorf("%s: tampered index accepted", name)
		}
	}
}

// Loading an index must be size-capped before allocation, like the
// route profile already is (64 MiB). A valid-JSON file padded past
// the cap must be rejected, not read whole into RAM.
func TestVerifierIndexLoadSizeCap(t *testing.T) {
	m := Model{Name: "x", Repo: "owner/repo", File: "m.gguf"}
	data, err := json.Marshal(verifierValidIndex(m))
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "idx.json")
	padded := append(data, []byte(strings.Repeat(" ", 65<<20))...)
	if err := os.WriteFile(path, padded, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := loadModelIndexAt(path, m); err == nil {
		t.Fatal("oversized index file loaded without a size cap")
	}
}

// A cached index for a mutable revision (main) must be revalidated
// against the shard ETag/ContentLength recorded at build time; if
// the bytes behind the URL changed, the index (and the chunk cache
// keys derived from the same identity) must not be trusted stale.
func TestVerifierIndexRevalidatesETagOnLoad(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	set := modelIndexFixtureSet(t)
	m := set.Model
	oldInspect, oldProbe := modelIndexInspect, modelIndexProbe
	defer func() { modelIndexInspect, modelIndexProbe = oldInspect, oldProbe }()
	modelIndexInspect = func(Model) (*shardSet, error) { return set, nil }
	etag := `"v1"`
	modelIndexProbe = func(models []Model) map[string]shardProbe {
		out := map[string]shardProbe{}
		for _, sm := range models {
			out[sm.File] = shardProbe{ETag: etag, ContentLength: 12345}
		}
		return out
	}
	if _, built, err := loadOrBuildModelIndex(m, false); err != nil || !built {
		t.Fatalf("first loadOrBuild built=%v err=%v", built, err)
	}
	etag = `"v2"` // same URL, new bytes behind mutable main
	if _, built, err := loadOrBuildModelIndex(m, false); err != nil || !built {
		t.Fatalf("ETag changed but index not rebuilt: built=%v err=%v", built, err)
	}
}

// Exactness of the wire primitive: a 206 whose Content-Range does
// not start where we asked must never be returned as the requested
// weights, even when the body length matches.
func TestVerifierFetchRangeRejectsWrongContentRange(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Range", "bytes 100-103/1000")
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write([]byte("abcd"))
	}))
	defer srv.Close()
	if data, err := fetchRange(srv.URL+"/m.gguf", 0, 4); err == nil {
		t.Fatalf("wrong-range bytes accepted as weights: %q", data)
	}
}

// Tensor geometry must not wrap: a hostile/corrupt header claiming
// absurd dims must yield an unsizeable tensor, never a small or
// negative byte length that later offsets are computed from.
func TestVerifierTensorBytesNoOverflow(t *testing.T) {
	big := TensorInfo{Name: "blk.0.ffn_gate_exps.weight",
		Dims: []uint64{31, 1 << 58}, Type: 8}
	if n := tensorBytes(big); n > math.MaxInt64 {
		t.Fatalf("tensorBytes overflowed int64: %d", n)
	}
	odd := TensorInfo{Name: "x", Dims: []uint64{100}, Type: 8} // Q8_0 block=32
	if n := tensorBytes(odd); n != 0 {
		t.Fatalf("non-block-multiple tensor sized as %d bytes, want 0 (unsizeable)", n)
	}
}

// EV admission: MaxBytes is a hard cap, including for the first
// candidate, and invalid probabilities never admit.
func TestVerifierPrefetchEVHardCapAndInvalidProb(t *testing.T) {
	plan := selectPrefetchEV(
		[]prefetchCandidate{{Expert: 1, Prob: 0.99, Bytes: 10}},
		prefetchEVBudget{MaxBytes: 5})
	if plan.AdmittedBytes > 5 {
		t.Fatalf("hard byte cap violated: admitted %d > 5", plan.AdmittedBytes)
	}
	plan = selectPrefetchEV(
		[]prefetchCandidate{{Expert: 2, Prob: math.NaN(), Bytes: 10, Cached: true}},
		prefetchEVBudget{})
	if len(plan.Admitted) != 0 || math.IsNaN(plan.ExpectedHits) {
		t.Fatalf("NaN probability admitted: %+v", plan)
	}
}

// The index EV decider must not download on impossible
// probabilities (a poisoned/contributed Prob > 1 makes the expected
// cost negative and everything looks profitable).
func TestVerifierIndexEVRejectsImpossibleProb(t *testing.T) {
	preds := []indexExpertPrediction{{Layer: 0, Expert: 1, Prob: 2.5}}
	dec := decideIndexDownloads(preds,
		func(int, int) int64 { return 1 << 20 }, indexEVOptions{})
	if len(dec) == 1 && dec[0].Download {
		t.Fatalf("download decided on Prob=2.5: %+v", dec[0])
	}
}

// Usage statistics describe what the user asks about (topics,
// coactivation). The sidecar must be owner-only like the index
// itself, not world-readable.
func TestVerifierUsageStatsFilePrivate(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("unix permissions")
	}
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	s := newIndexUseStats()
	s.recordWithTopic(0, []int{1, 2}, "tema-privado")
	if err := s.save("model-x"); err != nil {
		t.Fatal(err)
	}
	st, err := os.Stat(indexUseStatsPath("model-x"))
	if err != nil {
		t.Fatal(err)
	}
	if perm := st.Mode().Perm(); perm&0o077 != 0 {
		t.Fatalf("usage sidecar mode %o, want owner-only (0600)", perm)
	}
}

// A route profile is persisted learned state; loading must reject
// poisoned values (negative/huge counts, negative ids) instead of
// seeding the predictor with them.
func TestVerifierRouteProfileRejectsPoisonedValues(t *testing.T) {
	path := filepath.Join(t.TempDir(), "profile.json")
	body := fmt.Sprintf(`{"version":1,"model_key":"k","saved_at_unix":%d,`+
		`"layers":[{"layer":-1,"ema":{"-5":1e308},"freq":{"-5":-10},"freq_n":-1}],"trans":[]}`,
		time.Now().Unix())
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := newExpertPredictor().loadRouteProfile(path, "k"); err == nil {
		t.Fatal("poisoned route profile accepted")
	}
}

// Calibration invariant that already holds and must keep holding:
// predicted inclusion probabilities are in [0,1] and, phantoms
// included, sum to at most the expected set size.
func TestVerifierPredictorCalibrationInvariant(t *testing.T) {
	p := newExpertPredictor()
	cur := make([]ExpertChoice, 8)
	next := make([]ExpertChoice, 8)
	for i := 0; i < 8; i++ {
		cur[i] = ExpertChoice{Expert: i, Weight: 1}
		next[i] = ExpertChoice{Expert: 8 + i, Weight: 1}
	}
	for tok := 0; tok < 30; tok++ {
		p.record(0, cur)
		p.record(1, next)
	}
	ranked := p.predictProbs(1, cur, 100)
	sum := 0.0
	for _, pe := range ranked {
		if pe.Prob < 0 || pe.Prob > 1 || math.IsNaN(pe.Prob) {
			t.Fatalf("prob out of range: %+v", pe)
		}
		sum += pe.Prob
	}
	if sum > 8.000001 {
		t.Fatalf("probabilities sum to %.4f > topK=8", sum)
	}
}

// Waste accounting invariant that already holds: a demand that
// joins an in-flight prefetch credits that prefetch as used.
func TestVerifierPrefetchJoinCreditsUsed(t *testing.T) {
	c := newExpertFetchCache(fetchCacheConfig{Dir: t.TempDir(), BudgetBytes: 1 << 20})
	started := make(chan struct{})
	release := make(chan struct{})
	go func() {
		_, _ = c.Prefetch("k", 4, func() ([]byte, error) {
			close(started)
			<-release
			return []byte("abcd"), nil
		})
	}()
	<-started
	done := make(chan struct{})
	go func() {
		defer close(done)
		_, _, _ = c.Get("k", 4, func() ([]byte, error) { return []byte("wxyz"), nil })
	}()
	time.Sleep(50 * time.Millisecond) // let the demand join the flight
	close(release)
	<-done
	c.FlushPrefetch()
	if m := c.Metrics(); m.PrefetchUsed != 1 || m.PrefetchWasted != 0 {
		t.Fatalf("joined prefetch accounting used=%d wasted=%d, want 1/0",
			m.PrefetchUsed, m.PrefetchWasted)
	}
}

// Serve must not reflect arbitrary web origins (with private-network
// allowance) into CORS: any website could then drive the local
// engine, including arbitrary model URLs (SSRF + resource burn).
func TestVerifierServeDoesNotReflectArbitraryOrigin(t *testing.T) {
	h := newServeMux(func(Model, string) (string, error) { return "ok", nil })
	req := httptest.NewRequest(http.MethodGet, "/api/tags", nil)
	req.Header.Set("Origin", "https://evil.example")
	req.Header.Set("Access-Control-Request-Private-Network", "true")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if got := rec.Header().Get("Access-Control-Allow-Origin"); got == "https://evil.example" {
		t.Fatal("arbitrary origin reflected in CORS")
	}
	if got := rec.Header().Get("Access-Control-Allow-Private-Network"); got == "true" {
		t.Fatal("private-network access granted to arbitrary origin")
	}
}

// Contribution export must never ship a signed direct URL (or any
// query-string credential) into a public indices/ directory:
// sanitizeIndexForBundle strips learned data, and export must
// refuse or redact direct-URL models outright.
func TestVerifierBundleExportStripsSignedURL(t *testing.T) {
	m := Model{Name: "x", Repo: "example.com/path", File: "m.gguf",
		URL: "https://example.com/path/m.gguf?sig=SECRET"}
	idx := verifierValidIndex(Model{Name: "x", Repo: "owner/repo", File: "m.gguf"})
	idx.Repo, idx.URL = m.Repo, m.URL
	idx.Shards[0].URL = m.URL
	idx.Entries[0].URL = m.URL
	_, gz, err := buildIndexBundleEntry(m, idx)
	if err == nil && strings.Contains(string(gz), "SECRET") {
		t.Fatal("signed URL credential present in exported bundle")
	}
	// Also the sanitized form itself must not carry it.
	clean := sanitizeIndexForBundle(idx)
	raw, _ := json.Marshal(clean)
	if strings.Contains(string(raw), "SECRET") {
		t.Fatal("sanitizeIndexForBundle kept signed URL")
	}
}

// Deep EV planner: NaN/impossible probabilities and negative waste
// must never produce a download decision.
func TestVerifierDeepEVRejectsInvalidProb(t *testing.T) {
	preds := []deepPrediction{
		{Layer: 0, Expert: 1, Prob: math.NaN(), Bytes: 1 << 20},
		{Layer: 0, Expert: 2, Prob: 2.5, Bytes: 1 << 20},
	}
	if got := planPrefetchEV(preds, deepEVOptions{BandwidthBPS: 2.3e6, RTTms: 50}); len(got) != 0 {
		t.Fatalf("invalid probabilities admitted by deep EV: %+v", got)
	}
}

// Online-ML sidecar is persisted learned state: poisoned weights
// (huge/negative ids) must start fresh, not seed the predictor.
func TestVerifierIndexMLLoadRejectsPoisonedWeights(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ml.json")
	body := `{"v":1,"model_key":"k","records":999999,` +
		`"bias":{"-1":{"-5":1e308}},"persist":{"0":1e308}}`
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	st := loadIndexML(path, "k")
	if st.Records != 0 || len(st.Bias) != 0 {
		t.Fatalf("poisoned ML state accepted: records=%d bias=%v", st.Records, st.Bias)
	}
}
