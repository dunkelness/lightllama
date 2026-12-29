package main

// Hybrid local/remote + expert prediction fixtures (hybrid.go).
// Lightweight only: fake GGUF files and fake CDN, no real models.

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func writeHybridGGUF(t *testing.T, path string, size int, fill byte) []byte {
	t.Helper()
	data := bytes.Repeat([]byte{fill}, size)
	copy(data, "GGUF")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return data
}

// A .part prefix serves covered ranges locally (zero CDN, zero chunk
// duplication); ranges beyond it fall through to the CDN and are
// stored under the disk budget. Prefetch of a locally covered slice
// is skipped outright.
func TestHybridPartLocalFirstCDNOnlyMissing(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)
	m := Model{Name: "hybrid", Repo: "test/repo", File: "model.gguf"}
	// .part covers [0,128); expert tensor at DataStart=64, 4 experts,
	// 16B slices: expert 0 = [64,80) local, expert 3 = [112,128)
	// local, a second tensor at offset 128 is beyond the .part.
	part := writeHybridGGUF(t, filepath.Join(homeDir, "models", "model.gguf.part"), 128, 7)
	info := &GGUFInfo{DataStart: 64, Tensors: []TensorInfo{
		{Name: "blk.0.ffn_gate_exps.weight", Dims: []uint64{2, 2, 4}, Type: 0, Offset: 0},
		{Name: "blk.0.ffn_up_exps.weight", Dims: []uint64{2, 2, 4}, Type: 0, Offset: 64},
	}}
	var cdnCalls atomic.Int64
	c := newExpertFetchCache(fetchCacheConfig{
		Dir: t.TempDir(), BudgetBytes: 1 << 20, TouchInterval: -1,
		FetchRange: func(_ string, _, length int64) ([]byte, error) {
			cdnCalls.Add(1)
			return bytes.Repeat([]byte{9}, int(length)), nil
		},
	})

	data, hit, err := c.FetchExpertSlice(m, info, info.Tensors[0], 0)
	if err != nil || !hit || !bytes.Equal(data, part[64:80]) {
		t.Fatalf("local slice data=%v hit=%v err=%v", data, hit, err)
	}
	if cdnCalls.Load() != 0 {
		t.Fatalf("local slice pulled CDN %d times", cdnCalls.Load())
	}
	// Beyond the .part: CDN, stored.
	data, hit, err = c.FetchExpertSlice(m, info, info.Tensors[1], 0)
	if err != nil || hit || len(data) != 16 || data[0] != 9 {
		t.Fatalf("cdn slice data=%v hit=%v err=%v", data, hit, err)
	}
	if cdnCalls.Load() != 1 {
		t.Fatalf("cdn calls=%d want 1", cdnCalls.Load())
	}
	met := c.Metrics()
	if met.LocalHits != 1 || met.LocalBytes != 16 || met.CDNBytes != 16 {
		t.Fatalf("metrics=%+v", met)
	}
	if met.StoredBytes != 16 || met.Entries != 1 {
		t.Fatalf("local bytes duplicated into chunk cache: %+v", met)
	}
	// Prefetch layer 0 experts 0..3: gate slices all local (skip),
	// up slices: expert0 cached, experts1-3 CDN.
	scheduled := c.PrefetchLayer(m, info, 0, []int{0, 1, 2, 3})
	c.FlushPrefetch()
	if scheduled != 4 {
		t.Fatalf("scheduled=%d want 4 (up x4; gate local-skipped)", scheduled)
	}
	met = c.Metrics()
	if met.PrefetchLocalSkipped != 4 || met.PrefetchLocalBytes != 64 {
		t.Fatalf("prefetch local metrics=%+v", met)
	}
	if cdnCalls.Load() != 4 { // 1 demand + 3 prefetch (up expert0 was a hit)
		t.Fatalf("cdn calls=%d want 4", cdnCalls.Load())
	}
}

// LIGHTLLAMA_LOCAL_MODELS dirs are searched by base name, and
// LIGHTLLAMA_LOCAL_FIRST=0 disables the whole local path.
func TestHybridLocalModelsEnvAndKillSwitch(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	dir := t.TempDir()
	t.Setenv("LIGHTLLAMA_LOCAL_MODELS", dir)
	m := Model{Name: "hybrid", Repo: "test/repo", File: "sub/model.gguf"}
	writeHybridGGUF(t, filepath.Join(dir, "model.gguf"), 64, 3)
	if !localRangeAvailable(m, 0, 64) || localRangeAvailable(m, 0, 65) {
		t.Fatal("env-dir local range availability wrong")
	}
	if b, present, total := localModelBytes(m); b != 64 || present != 1 || total != 1 {
		t.Fatalf("localModelBytes=%d %d/%d", b, present, total)
	}
	t.Setenv("LIGHTLLAMA_LOCAL_FIRST", "0")
	if localRangeAvailable(m, 0, 64) {
		t.Fatal("local-first kill switch ignored")
	}
}

// Network budget: queued+fetching prefetch bytes are capped; the
// excess is skipped before any CDN traffic, demand unaffected.
func TestPrefetchInflightBudget(t *testing.T) {
	c := newExpertFetchCache(fetchCacheConfig{
		Dir: t.TempDir(), BudgetBytes: 1 << 20, TouchInterval: -1,
		PrefetchInflightBytes: 150,
	})
	release := make(chan struct{})
	blocking := func() ([]byte, error) {
		<-release
		return make([]byte, 100), nil
	}
	c.PrefetchAsync("a", 100, blocking) // reserves 100/150
	c.PrefetchAsync("b", 100, blocking) // 200 > 150: skipped, zero CDN
	met := c.Metrics()
	if met.PrefetchSkipped != 1 || met.PrefetchInflight != 100 {
		t.Fatalf("metrics=%+v", met)
	}
	close(release)
	met = c.FlushPrefetch()
	if met.PrefetchInflight != 0 || met.PrefetchFetches != 1 || met.PrefetchBytes != 100 {
		t.Fatalf("after flush metrics=%+v", met)
	}
	// Budget freed: b now prefetches.
	c.PrefetchAsync("b", 100, func() ([]byte, error) { return make([]byte, 100), nil })
	if met = c.FlushPrefetch(); met.PrefetchFetches != 2 {
		t.Fatalf("metrics=%+v", met)
	}
}

// Per-call prefetch budget truncates in ranked order: whole
// speculative experts are dropped before likely ones.
func TestPrefetchCallBudgetRanked(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	t.Setenv("LIGHTLLAMA_PREFETCH_BUDGET_MB", "1")
	m := Model{Name: "hybrid", Repo: "test/repo", File: "model.gguf"}
	// 600_000B slices: budget 1MiB fits gate of expert 0 only
	// (first slice always allowed, then spent+slice > budget).
	info := &GGUFInfo{DataStart: 0, Tensors: []TensorInfo{
		{Name: "blk.0.ffn_gate_exps.weight", Dims: []uint64{150000, 1, 4}, Type: 0, Offset: 0},
		{Name: "blk.0.ffn_up_exps.weight", Dims: []uint64{150000, 1, 4}, Type: 0, Offset: 2400000},
		{Name: "blk.0.ffn_down_exps.weight", Dims: []uint64{150000, 1, 4}, Type: 0, Offset: 4800000},
	}}
	var cdnBytes atomic.Int64
	c := newExpertFetchCache(fetchCacheConfig{
		Dir: t.TempDir(), BudgetBytes: 64 << 20, TouchInterval: -1,
		FetchRange: func(_ string, _, length int64) ([]byte, error) {
			cdnBytes.Add(length)
			return make([]byte, length), nil
		},
	})
	scheduled := c.PrefetchLayer(m, info, 0, []int{2, 1, 0})
	c.FlushPrefetch()
	if scheduled != 1 || cdnBytes.Load() != 600000 {
		t.Fatalf("scheduled=%d cdnBytes=%d", scheduled, cdnBytes.Load())
	}
	if met := c.Metrics(); met.PrefetchSkipped != 8 {
		t.Fatalf("metrics=%+v", met)
	}
}

// Disk reserve: a store that would eat the free-space reserve is
// bypassed (served, not persisted), never an error.
func TestDiskReserveBypassesStore(t *testing.T) {
	t.Setenv("LIGHTLLAMA_DISK_RESERVE_MB", "100000000") // ~100 TiB: always over
	c := testFetchCache(t, 1<<20, 0)
	var calls atomic.Int64
	data, hit, err := c.Get("k", 100, countingFetch(&calls, 100, 'k'))
	if err != nil || hit || len(data) != 100 {
		t.Fatalf("data len=%d hit=%v err=%v", len(data), hit, err)
	}
	if met := c.Metrics(); met.Bypassed != 1 || met.StoredBytes != 0 || met.CDNBytes != 100 {
		t.Fatalf("metrics=%+v", met)
	}
}

// Cross-layer prediction: routing alternates A->X, B->Y per token.
// Last-token-set prediction is wrong every token (0%); the learned
// co-occurrence P(L1|L0) must recover the mapping. Accuracy is
// measured on the fixture sequence, not asserted from theory.
func TestPredictorCrossLayerBeatsLastToken(t *testing.T) {
	p := newExpertPredictor()
	// Token t: layer0 = {t%2}, layer1 = {10 + t%2}. topK=1.
	record := func(tok int) {
		p.record(0, []ExpertChoice{{Expert: tok % 2, Weight: 1}})
		p.record(1, []ExpertChoice{{Expert: 10 + tok%2, Weight: 1}})
	}
	for tok := 0; tok < 20; tok++ {
		record(tok)
	}
	hits, lastHits, n := 0, 0, 0
	for tok := 20; tok < 60; tok++ {
		cur := []ExpertChoice{{Expert: tok % 2, Weight: 1}}
		pred := p.predict(1, cur, 1)
		if len(pred) == 1 && pred[0] == 10+tok%2 {
			hits++
		}
		// Old predictor: previous token's layer-1 set verbatim.
		if 10+(tok-1)%2 == 10+tok%2 {
			lastHits++
		}
		n++
		record(tok)
	}
	t.Logf("cross-layer accuracy %d/%d, last-token %d/%d", hits, n, lastHits, n)
	if hits != n {
		t.Fatalf("cross-layer hits=%d/%d, want all (deterministic mapping)", hits, n)
	}
	if lastHits != 0 {
		t.Fatalf("fixture broken: last-token hits=%d", lastHits)
	}
}

// Ranked extras: with oscillation, topK+extra includes the previous
// set's experts after the last set's, in rank order.
func TestPredictorRankedExtrasAndScoring(t *testing.T) {
	c := testFetchCache(t, 1<<20, 0)
	c.RecordChoices(1, []ExpertChoice{{Expert: 5, Weight: 0.6}, {Expert: 6, Weight: 0.4}})
	c.RecordChoices(1, []ExpertChoice{{Expert: 7, Weight: 0.6}, {Expert: 8, Weight: 0.4}})
	pred := c.predictExpertsRanked(1, []ExpertChoice{{Expert: 0}}, 4)
	if fmt.Sprint(pred) != "[7 8 5 6]" {
		t.Fatalf("ranked=%v want [7 8 5 6]", pred)
	}
	if got := c.PredictExperts(1, nil); fmt.Sprint(got) != "[7 8]" {
		t.Fatalf("topK predict=%v want [7 8]", got)
	}
	// Scoring: note a prediction, then route; metrics must reflect it.
	c.predictor.notePrediction(1, []int{7, 9})
	c.RecordChoices(1, []ExpertChoice{{Expert: 7}, {Expert: 8}})
	met := c.Metrics()
	if met.PredictHits != 1 || met.PredictTotal != 2 || met.PredictActual != 2 {
		t.Fatalf("predict metrics=%+v", met)
	}
}

// Trace prior seeding + recency-weighted trace ranking for prewarm.
func TestTracePriorAndRecency(t *testing.T) {
	dir := t.TempDir()
	trace := filepath.Join(dir, "trace.jsonl")
	var b strings.Builder
	// Expert 1 routed 4x early, expert 2 routed 3x late: raw
	// frequency ranks 1 first, recency weighting must flip it.
	for i := 0; i < 4; i++ {
		b.WriteString("{\"layer\":0,\"experts\":[1]}\n")
	}
	for i := 0; i < 3; i++ {
		b.WriteString("{\"layer\":0,\"experts\":[2]}\n")
	}
	if err := os.WriteFile(trace, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	ids, _, err := loadExpertTrace(trace, 2)
	if err != nil || fmt.Sprint(ids[0]) != "[2 1]" {
		t.Fatalf("recency ids=%v err=%v", ids, err)
	}
	p := newExpertPredictor()
	if n := p.seedFromTrace(trace, 20000); n != 7 {
		t.Fatalf("seeded %d records", n)
	}
	if got := p.predict(0, nil, 1); fmt.Sprint(got) != "[2]" {
		t.Fatalf("prior predict=%v want [2] (last routed)", got)
	}
}

// Analyze plan hybrid accounting from opts.
func TestAnalyzePlanHybrid(t *testing.T) {
	info := &GGUFInfo{
		Metadata: map[string]string{"general.architecture": "llama"},
		Tensors: []TensorInfo{
			{Name: "token_embd.weight", Dims: []uint64{8, 8}, Type: 0},
			{Name: "blk.0.attn_q.weight", Dims: []uint64{8, 8}, Type: 0},
		},
	}
	plan := buildAnalyzePlanFromTensors(info, analyzePlanOptions{
		ModelName: "m", LocalBytes: 256, LocalShardsPresent: 1, LocalShardsTotal: 2,
		CacheBudgetBytes: 1 << 30,
	})
	if plan.Hybrid.LocalBytes != 256 || plan.Hybrid.RemoteBytesApprox != plan.TotalBytes-256 {
		t.Fatalf("hybrid=%+v total=%d", plan.Hybrid, plan.TotalBytes)
	}
	if plan.Hybrid.FullyLocal {
		t.Fatal("fully_local with 1/2 shards")
	}
	if !strings.Contains(formatAnalyzePlan(plan), "plan hybrid local=") {
		t.Fatal("format missing hybrid line")
	}
}

func TestHybridPredictionLocalSnapshot(t *testing.T) {
 t.Setenv("LIGHTLLAMA_HOME",t.TempDir())
 t.Setenv("LIGHTLLAMA_LOCAL_FIRST","1")
 dir:=t.TempDir()
 t.Setenv("LIGHTLLAMA_LOCAL_MODELS",dir)
 m:=Model{Name:"hybrid",Repo:"test/repo",File:"model.gguf"}
 file:=filepath.Join(dir,"model.gguf.part")
 writeHybridGGUF(t,file,64,3)
 snapshot:=make(localRangeSnapshot)
 if !snapshot.available(m,32,32) || snapshot.available(m,32,33) {t.Fatal("incorrect snapshot bounds")}
 writeHybridGGUF(t,file,128,3)
 if snapshot.available(m,64,64) {t.Fatal("snapshot should be stable within a pass")}
 if _,ok:=localModelRange(m,64,64);!ok {t.Fatal("demand must see the newly available bytes")}
 if !make(localRangeSnapshot).available(m,64,64) {t.Fatal("new pass must see growing file")}
 if snapshot.available(m,-1,1) || snapshot.available(m,1,1<<62) {t.Fatal("invalid range")}
 t.Setenv("LIGHTLLAMA_LOCAL_FIRST","0")
 if snapshot.available(m,0,4) {t.Fatal("local-first switch ignored")}
}

func TestHybridRemoteLocalMissExpires(t *testing.T) {
 t.Setenv("LIGHTLLAMA_HOME",t.TempDir())
 t.Setenv("LIGHTLLAMA_LOCAL_MISS_CACHE","1")
 m:=Model{Name:"remote",Repo:"test/repo",File:"missing.gguf"}
 if _,ok:=localModelPathDemand(m);ok {t.Fatal("unexpected local file")}
 key:=[3]string{home(),m.cacheID(),m.File}
 localGGUFMisses.Lock()
 _,cached:=localGGUFMisses.until[key]
 localGGUFMisses.Unlock()
 if !cached {t.Fatal("remote missing file was not cached")}
 file:=filepath.Join(home(),"models",m.File)
 writeHybridGGUF(t,file,64,3)
 if _,ok:=localModelPath(m);!ok {t.Fatal("strict lookup must see new file")}
 localGGUFMisses.Lock()
 localGGUFMisses.until[key]=time.Now().Add(-time.Second)
 localGGUFMisses.Unlock()
 if got,ok:=localModelPathDemand(m);!ok || got!=file {t.Fatalf("expired negative lookup: %q %v",got,ok)}
}
