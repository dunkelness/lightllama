package main

// Fase5 speed wiring tests: layer-major batched prefill equivalence and
// trunk-load counts, cacheChunkSized delegation (singleflight + metrics
// + per-home isolation), shard-aware next-layer prefetch key agreement
// with demand, and the env kill switches.

import (
	"fmt"
	"math/rand"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// deepDenseFixture: denseQwenFixture geometry with 10 layers, so the
// >8-layer unload rule applies and token-by-token Forward reloads every
// layer's trunk per token (the production shape batching fixes).
func deepDenseFixture() *archFixture {
	f := newArchFixture("qwen3", map[string]string{
		"qwen3.block_count":                      "10",
		"qwen3.embedding_length":                 "4",
		"qwen3.attention.head_count":             "2",
		"qwen3.attention.head_count_kv":          "1",
		"qwen3.attention.key_length":             "2",
		"qwen3.rope.freq_base":                   "10000",
		"qwen3.attention.layer_norm_rms_epsilon": "1e-06",
		"qwen3.feed_forward_length":              "8",
		"qwen3.context_length":                   "4096",
	})
	f.addSeq("token_embd.weight", []uint64{4, 6}, 1)
	for l := 0; l < 10; l++ {
		p := fmt.Sprintf("blk.%d.", l)
		s := float64(l*10 + 2)
		f.add(p+"attn_norm.weight", []uint64{4}, ones(4))
		f.addSeq(p+"attn_q.weight", []uint64{4, 4}, s+1)
		f.addSeq(p+"attn_k.weight", []uint64{4, 2}, s+2)
		f.addSeq(p+"attn_v.weight", []uint64{4, 2}, s+3)
		f.addSeq(p+"attn_output.weight", []uint64{4, 4}, s+4)
		f.add(p+"ffn_norm.weight", []uint64{4}, ones(4))
		f.addSeq(p+"ffn_gate.weight", []uint64{4, 8}, s+8)
		f.addSeq(p+"ffn_up.weight", []uint64{4, 8}, s+9)
		f.addSeq(p+"ffn_down.weight", []uint64{8, 4}, s+10)
	}
	f.add("output_norm.weight", []uint64{4}, ones(4))
	return f
}

func countingModel(t *testing.T, f *archFixture) (*archModel, *atomic.Int64, *atomic.Int64) {
	t.Helper()
	m, err := archModelFromTensors(f.info, f.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	var gets, heads atomic.Int64
	origGet, origHead := m.get, m.lmHead
	m.get = func(name string) ([]float32, error) {
		gets.Add(1)
		return origGet(name)
	}
	m.lmHead = func(h []float32) ([]float32, error) {
		heads.Add(1)
		return origHead(h)
	}
	return m, &gets, &heads
}

// Batched prefill must be numerically identical to token-by-token
// Forward, load each layer's trunk once (not once per token), and run
// the lm-head once (not once per prompt position).
func TestPrefillBatchMatchesSequentialAndLoadsTrunkOnce(t *testing.T) {
	prompt := []int{3, 1, 4, 1, 5, 2, 0, 3}

	seqModel, seqGets, seqHeads := countingModel(t, deepDenseFixture())
	seqKV := seqModel.NewKV()
	var seqStep archStep
	var err error
	for pos, token := range prompt {
		seqStep, err = seqModel.Forward(token, pos, seqKV)
		if err != nil {
			t.Fatal(err)
		}
	}

	batchModel, batchGets, batchHeads := countingModel(t, deepDenseFixture())
	batchKV := batchModel.NewKV()
	batchStep, err := batchModel.prefillBatch(prompt, batchKV, false, time.Now())
	if err != nil {
		t.Fatal(err)
	}

	if len(batchStep.Logits) != len(seqStep.Logits) {
		t.Fatalf("logits len %d vs %d", len(batchStep.Logits), len(seqStep.Logits))
	}
	for i := range seqStep.Logits {
		if batchStep.Logits[i] != seqStep.Logits[i] {
			t.Fatalf("logit %d: batch %v sequential %v (must be identical)",
				i, batchStep.Logits[i], seqStep.Logits[i])
		}
	}
	for l := range seqKV {
		if batchKV[l].Len() != len(prompt) || seqKV[l].Len() != len(prompt) {
			t.Fatalf("layer %d kv lens batch=%d seq=%d want %d",
				l, batchKV[l].Len(), seqKV[l].Len(), len(prompt))
		}
	}
	if batchHeads.Load() != 1 || seqHeads.Load() != int64(len(prompt)) {
		t.Fatalf("lm-head calls batch=%d seq=%d, want 1 vs %d",
			batchHeads.Load(), seqHeads.Load(), len(prompt))
	}
	// Trunk gets: batch loads 10 layers once (+final norm); sequential
	// reloads all 10 layers at every one of the 8 positions.
	if batchGets.Load() >= seqGets.Load()/4 {
		t.Fatalf("trunk gets batch=%d seq=%d, want batch << seq", batchGets.Load(), seqGets.Load())
	}
	t.Logf("prompt=%d trunk gets batch=%d seq=%d, lm-head batch=%d seq=%d",
		len(prompt), batchGets.Load(), seqGets.Load(), batchHeads.Load(), seqHeads.Load())
}

// Generate with batching on/off must produce the same greedy tokens.
func TestGenerateBatchVsSequentialSameTokens(t *testing.T) {
	prompt := []int{3, 1, 4, 1, 5}
	run := func(batch string) []int {
		t.Setenv("LIGHTLLAMA_PREFILL_BATCH", batch)
		m, _, _ := countingModel(t, deepDenseFixture())
		out, _, err := m.Generate(prompt, 4, SamplerConfig{}, []int{-1},
			rand.New(rand.NewSource(42)))
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	batched, sequential := run("1"), run("0")
	if fmt.Sprint(batched) != fmt.Sprint(sequential) {
		t.Fatalf("generated batch=%v sequential=%v", batched, sequential)
	}
}

// cacheChunkSized now goes through the budgeted cache: concurrent demand
// for one key is one fetch (singleflight), metrics account it, and a
// different LIGHTLLAMA_HOME gets an isolated cache (no cross-test or
// cross-directory index sharing).
func TestCacheChunkSizedWiredToBudgetedCache(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	defer func() { defaultExpertFetchCache().FlushStores() }()
	var calls atomic.Int64
	fetch := func() ([]byte, error) {
		calls.Add(1)
		time.Sleep(20 * time.Millisecond) // force overlap
		return []byte{1, 2, 3, 4}, nil
	}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			data, _, err := cacheChunkSized("wired", 4, fetch)
			if err != nil || len(data) != 4 {
				t.Errorf("data=%v err=%v", data, err)
			}
		}()
	}
	wg.Wait()
	if calls.Load() != 1 {
		t.Fatalf("fetch calls=%d, want 1 (singleflight)", calls.Load())
	}
	m := expertFetchCacheMetrics()
	if m.CDNBytes != 4 || m.Misses != 1 || m.Deduped != 7 {
		t.Fatalf("metrics=%+v", m)
	}
	if _, hit, err := cacheChunkSized("wired", 4, fetch); err != nil || !hit || calls.Load() != 1 {
		t.Fatalf("second demand hit=%v err=%v calls=%d", hit, err, calls.Load())
	}

	// Fresh home: same key must fetch again (isolated directory/index).
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	if _, hit, err := cacheChunkSized("wired", 4, fetch); err != nil || hit || calls.Load() != 2 {
		t.Fatalf("fresh home hit=%v err=%v calls=%d", hit, err, calls.Load())
	}
}

// Shard-aware prefetch must key/range slices exactly as demand does, so
// a prefetched expert is a demand hit with zero extra CDN traffic, even
// when gate/up/down live in different shards.
func TestShardPrefetchNextLayerDemandHits(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	var rangeCalls atomic.Int64
	c := defaultExpertFetchCache()
	c.cfg.FetchRange = func(_ string, _, length int64) ([]byte, error) {
		rangeCalls.Add(1)
		return make([]byte, length), nil
	}

	mk := func(name string, offset uint64) TensorInfo {
		return TensorInfo{Name: name, Dims: []uint64{2, 2, 4}, Type: 0, Offset: offset} // F32, slice=16B
	}
	gate := mk("blk.1.ffn_gate_exps.weight", 0)
	up := mk("blk.1.ffn_up_exps.weight", 0)
	down := mk("blk.1.ffn_down_exps.weight", 64)
	set := &shardSet{
		Model:  Model{Name: "test-moe", Repo: "test/repo", File: "model-00001.gguf"},
		Files:  []string{"model-00001.gguf", "model-00002.gguf"},
		Shards: []*GGUFInfo{{DataStart: 100}, {DataStart: 200}},
		byName: map[string]shardTensor{
			gate.Name: {Tensor: gate, Shard: 0, File: "model-00001.gguf", DataStart: 100},
			up.Name:   {Tensor: up, Shard: 1, File: "model-00002.gguf", DataStart: 200},
			down.Name: {Tensor: down, Shard: 1, File: "model-00002.gguf", DataStart: 200},
		},
	}
	// Previous token routed experts 2,3 at layer 1.
	c.RecordChoices(1, []ExpertChoice{{Expert: 2}, {Expert: 3}})
	if scheduled := set.prefetchNextLayer(0, []ExpertChoice{{Expert: 0}}); scheduled != 6 {
		t.Fatalf("scheduled=%d, want 6 (3 matrices x 2 experts)", scheduled)
	}
	c.FlushPrefetch()
	if rangeCalls.Load() != 6 {
		t.Fatalf("prefetch range calls=%d, want 6", rangeCalls.Load())
	}
	for _, name := range []string{gate.Name, up.Name, down.Name} {
		for _, expert := range []int{2, 3} {
			data, hit, err := set.fetchExpertSlice(name, expert)
			if err != nil || !hit || len(data) != 16 {
				t.Fatalf("demand %s expert %d: hit=%v len=%d err=%v", name, expert, hit, len(data), err)
			}
		}
	}
	if rangeCalls.Load() != 6 {
		t.Fatalf("demand after prefetch pulled CDN: calls=%d", rangeCalls.Load())
	}
	if m := c.Metrics(); m.PrefetchUsed != 6 || m.CDNBytes != 96 {
		t.Fatalf("metrics=%+v", m)
	}
	// Past the last layer / dense layer: nothing scheduled.
	if scheduled := set.prefetchNextLayer(1, []ExpertChoice{{Expert: 2}}); scheduled != 0 {
		t.Fatalf("scheduled=%d past last layer", scheduled)
	}
}

// LIGHTLLAMA_PREFETCH=0 records routing (for later) but schedules and
// fetches nothing.
func TestPrefetchEnvKillSwitch(t *testing.T) {
	t.Setenv("LIGHTLLAMA_PREFETCH", "0")
	var rangeCalls atomic.Int64
	c := newExpertFetchCache(fetchCacheConfig{
		Dir: t.TempDir(), BudgetBytes: 1 << 20, TouchInterval: -1,
		FetchRange: func(_ string, _, length int64) ([]byte, error) {
			rangeCalls.Add(1)
			return make([]byte, length), nil
		},
	})
	info := &GGUFInfo{Tensors: []TensorInfo{
		{Name: "blk.1.ffn_gate_exps.weight", Dims: []uint64{2, 2, 4}, Type: 0},
	}}
	model := Model{Name: "test-moe", Repo: "test/repo", File: "model.gguf"}
	_, scheduled := c.PrefetchNextLayer(model, info, 0, []ExpertChoice{{Expert: 1}})
	c.FlushPrefetch()
	if scheduled != 0 || rangeCalls.Load() != 0 {
		t.Fatalf("scheduled=%d rangeCalls=%d with LIGHTLLAMA_PREFETCH=0", scheduled, rangeCalls.Load())
	}
	if got := c.PredictExperts(0, nil); fmt.Sprint(got) != "[1]" {
		t.Fatalf("routing not recorded: %v", got)
	}
}

// Prefill cost, batch vs sequential, on the 10-layer fixture (trunk
// reload + lm-head per token is the sequential shape). In-memory get,
// so this understates the SSD/CDN win; it bounds the compute side.
func BenchmarkPrefillBatchVsSequential(b *testing.B) {
	prompt := []int{3, 1, 4, 1, 5, 2, 0, 3, 1, 4, 1, 5, 2, 0, 3, 1}
	b.Run("batch", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			f := deepDenseFixture()
			m, err := archModelFromTensors(f.info, f.tensors, nil)
			if err != nil {
				b.Fatal(err)
			}
			if _, err := m.prefillBatch(prompt, m.NewKV(), false, time.Now()); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("sequential", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			f := deepDenseFixture()
			m, err := archModelFromTensors(f.info, f.tensors, nil)
			if err != nil {
				b.Fatal(err)
			}
			kv := m.NewKV()
			for pos, token := range prompt {
				if _, err := m.Forward(token, pos, kv); err != nil {
					b.Fatal(err)
				}
			}
		}
	})
}

func TestParseCgroupMemLimit(t *testing.T) {
	cases := map[string]int64{
		"max\n":               0,
		"":                    0,
		"garbage":             0,
		"6442450944\n":        6442450944,
		"9223372036854771712": 0, // v1 unlimited sentinel
		"0":                   0,
		"-1":                  0,
		" 1073741824 ":        1073741824,
	}
	for body, want := range cases {
		if got := parseCgroupMemLimit(body); got != want {
			t.Fatalf("parseCgroupMemLimit(%q)=%d want %d", body, got, want)
		}
	}
}

// Generic-arch prompt-KV reuse: a second generation whose prompt
// extends the exact fed prefix must produce bit-identical output to
// a fresh full prefill, and record the reuse. A KVQuant change (new
// context plan) must invalidate instead of reusing stale KV.
func TestArchPromptKVReuseExact(t *testing.T) {
	greedy := SamplerConfig{Temperature: 0, RepeatPenalty: 1}
	f := denseQwenFixture()
	m, err := archModelFromTensors(f.info, f.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	prompt1 := []int{1, 2, 3}
	out1, _, err := m.Generate(prompt1, 3, greedy, []int{-1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(out1) != 3 {
		t.Fatalf("out1=%v", out1)
	}
	// fed = prompt1 + out1[:2] (last generated token is never fed).
	prompt2 := append(append(append([]int(nil), prompt1...), out1[:2]...), 4, 5)
	before := phaseStatsSnapshot()
	out2, _, err := m.Generate(prompt2, 3, greedy, []int{-1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	after := phaseStatsSnapshot()
	if d := diffPhase(before, after); d.PromptCacheHits != 1 || d.PromptCacheReusedToks != int64(len(prompt1)+2) {
		t.Fatalf("reuse not recorded: %+v", d)
	}
	fresh, err := archModelFromTensors(f.info, f.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	want, _, err := fresh.Generate(prompt2, 3, greedy, []int{-1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(out2) != fmt.Sprint(want) {
		t.Fatalf("reused-KV output %v != fresh prefill %v", out2, want)
	}
	// KVQuant change invalidates: same extending prompt, no reuse.
	m.KVQuant = "q8_0"
	before = phaseStatsSnapshot()
	if _, _, err := m.Generate(prompt2, 1, greedy, []int{-1}, nil); err != nil {
		t.Fatal(err)
	}
	if d := diffPhase(before, phaseStatsSnapshot()); d.PromptCacheHits != 0 {
		t.Fatalf("stale KV reused after KVQuant change: %+v", d)
	}
	// Kill switch: no reuse recorded.
	t.Setenv("LIGHTLLAMA_PROMPT_CACHE", "0")
	m2, err := archModelFromTensors(f.info, f.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := m2.Generate(prompt1, 2, greedy, []int{-1}, nil); err != nil {
		t.Fatal(err)
	}
	before = phaseStatsSnapshot()
	if _, _, err := m2.Generate(prompt2, 1, greedy, []int{-1}, nil); err != nil {
		t.Fatal(err)
	}
	if d := diffPhase(before, phaseStatsSnapshot()); d.PromptCacheHits != 0 {
		t.Fatalf("reuse despite LIGHTLLAMA_PROMPT_CACHE=0: %+v", d)
	}
}

// TTFT shape of prompt-KV reuse: turn 2 prompt extends the fed
// prefix by 2 tokens. "full" re-prefills all 34 positions on a fresh
// model; "suffix" reuses the cached KV and prefills only the 2 new
// positions (priming excluded from the timer).
func BenchmarkArchPromptKVReuse(b *testing.B) {
	greedy := SamplerConfig{Temperature: 0, RepeatPenalty: 1}
	prompt := make([]int, 34)
	for i := range prompt {
		prompt[i] = i % 6
	}
	b.Run("full-prefill", func(b *testing.B) {
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			f := deepDenseFixture()
			m, err := archModelFromTensors(f.info, f.tensors, nil)
			if err != nil {
				b.Fatal(err)
			}
			b.StartTimer()
			if _, _, err := m.Generate(prompt, 1, greedy, []int{-1}, nil); err != nil {
				b.Fatal(err)
			}
			b.StopTimer()
		}
	})
	b.Run("suffix-reuse", func(b *testing.B) {
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			f := deepDenseFixture()
			m, err := archModelFromTensors(f.info, f.tensors, nil)
			if err != nil {
				b.Fatal(err)
			}
			if _, _, err := m.Generate(prompt[:32], 1, greedy, []int{-1}, nil); err != nil {
				b.Fatal(err)
			}
			b.StartTimer()
			if _, _, err := m.Generate(prompt, 1, greedy, []int{-1}, nil); err != nil {
				b.Fatal(err)
			}
			b.StopTimer()
		}
	})
}
