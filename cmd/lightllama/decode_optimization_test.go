package main

import (
	"github.com/dunkelness/lightllama/internal/gpu"
	"math/rand"
	"slices"
	"sync/atomic"
	"testing"
	"time"
)

func ngramDraftKnownBefore(history []int, k, next int) []int {
	if k < 2 || len(history) < 5 {
		return nil
	}
	from := max(0, len(history)-4096)
	for order := min(8, (len(history)-2)/2); order >= 2; order-- {
		suffixStart := len(history) - order
		for i := suffixStart - order - 2; i >= from; i-- {
			start := i + order
			if history[start] != next {
				continue
			}
			match := true
			for j := 0; j < order; j++ {
				if history[i+j] != history[suffixStart+j] {
					match = false
					break
				}
			}
			if !match {
				continue
			}
			end := min(start+k, suffixStart)
			if end-start >= 2 {
				return append([]int(nil), history[start:end]...)
			}
		}
	}
	return nil
}

func TestNgramSingleScanParity(t *testing.T) {
	r := rand.New(rand.NewSource(42))
	for i := 0; i < 2000; i++ {
		n := r.Intn(250)
		if i%17 == 0 {
			n = 4100 + r.Intn(200)
		}
		ids := make([]int, n)
		vocab := 2 + r.Intn(40)
		for j := range ids {
			ids[j] = r.Intn(vocab)
		}
		next, k := r.Intn(vocab), r.Intn(7)
		got, want := ngramDraftKnown(ids, k, next), ngramDraftKnownBefore(ids, k, next)
		if !slices.Equal(got, want) {
			t.Fatalf("n=%d k=%d next=%d got=%v want=%v", n, k, next, got, want)
		}
	}
}

func BenchmarkNgramSingleScan(b *testing.B) {
	r := rand.New(rand.NewSource(42))
	ids := make([]int, 4096)
	for i := range ids {
		ids[i] = r.Intn(128)
	}
	for _, v := range []struct {
		name string
		f    func([]int, int, int) []int
	}{{"before", ngramDraftKnownBefore}, {"after", ngramDraftKnown}} {
		b.Run(v.name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				v.f(ids, 4, 27)
			}
		})
	}
}

func TestQwen4DecodeRollbackCheckpoint(t *testing.T) {
	t.Setenv("LIGHTLLAMA_PROMPT_CACHE", "1")
	t.Setenv("LIGHTLLAMA_PROMPT_CHECKPOINT", "1")
	t.Setenv("LIGHTLLAMA_PROMPT_CHECKPOINT_MB", "128")
	t.Setenv("LIGHTLLAMA_PROMPT_DECODE_CHECKPOINT", "1")
	t.Setenv("LIGHTLLAMA_PROMPT_DECODE_CHECKPOINT_TOKENS", "8")
	t.Setenv("LIGHTLLAMA_SPECULATIVE", "off")
	t.Setenv("LIGHTLLAMA_PREFILL_BATCH", "1")
	m := qwen4SyntheticModel(t, qwen4SyntheticInfo())
	prompt := []int{1, 2, 3, 4, 5, 6}
	cfg := SamplerConfig{Temperature: 0, RepeatPenalty: 1}
	if _, _, err := m.Generate(prompt, 21, cfg, nil, nil); err != nil {
		t.Fatal(err)
	}
	saved := append([]int(nil), m.cachedDecodeIDs...)
	if len(saved) != len(prompt)+16 {
		t.Fatalf("rolling checkpoint length %d", len(saved))
	}
	revised := append(append([]int(nil), saved...), (m.cachedIDs[len(saved)]+1)%m.Cfg.Vocab, 3)
	before := phaseStatsSnapshot()
	got, _, err := m.Generate(revised, 4, cfg, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if d := diffPhase(before, phaseStatsSnapshot()); d.PromptCacheReusedToks != int64(len(saved)) {
		t.Fatalf("reused %d want %d", d.PromptCacheReusedToks, len(saved))
	}
	fresh := qwen4SyntheticModel(t, qwen4SyntheticInfo())
	want, _, err := fresh.Generate(revised, 4, cfg, nil, nil)
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("got %v want %v err %v", got, want, err)
	}
}

func TestPredictorCrossLayerRowOrder(t *testing.T) {
	p := newExpertPredictor()
	// Different candidate exposed by each row, with strong evidence.
	p.trans[0] = map[int]map[int]float64{1: {3: 18}, 2: {4: 18}}
	p.transRowN[0] = map[int]float64{1: 20, 2: 20}
	a := p.predictProbs(1, []ExpertChoice{{Expert: 1, Weight: 0.5}, {Expert: 2, Weight: 0.5}}, 8)
	b := p.predictProbs(1, []ExpertChoice{{Expert: 2, Weight: 0.5}, {Expert: 1, Weight: 0.5}}, 8)
	if len(a) != 2 || len(b) != 2 || a[0].Expert != b[0].Expert || a[1].Expert != b[1].Expert || a[0].Score != b[0].Score || a[1].Score != b[1].Score {
		t.Fatalf("order-dependent prediction: %v / %v", a, b)
	}
}

func TestTrunkPrefetchHotNoWorker(t *testing.T) {
	t.Setenv("LIGHTLLAMA_TRUNK_PREFETCH_HOT_SKIP", "1")
	t.Setenv("LIGHTLLAMA_PREFETCH", "1")
	var calls atomic.Int64
	c := newQwen4RawCache(func(name string) (TensorInfo, []byte, error) { calls.Add(1); return TensorInfo{}, []byte{1, 2, 3}, nil }, 1024)
	if _, _, err := c.get("a"); err != nil {
		t.Fatal(err)
	}
	before := trunkPrefetchHotSkipped.Load()
	c.prefetch(2, []string{"a"})
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.prefetchStop != nil || c.entries["a"].layer != 2 || c.keepLayer != 2 || calls.Load() != 1 || trunkPrefetchHotSkipped.Load() != before+1 {
		t.Fatal("hot layer scheduled a worker or lost residency protection")
	}
}

func TestTrunkPrefetchDoesNotWaitForMetal(t *testing.T) {
	t.Setenv("LIGHTLLAMA_TRUNK_PREFETCH_NONBLOCK", "1")
	t.Setenv("LIGHTLLAMA_METAL_TRUNK_DIRECT", "1")
	t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS", "1")
	m := qwen4SyntheticModel(t, qwen4SyntheticInfo())
	m.src.getRaw = func(name string) (TensorInfo, []byte, error) { return TensorInfo{}, []byte{1}, nil }
	m.rawCache = newQwen4RawCache(m.src.getRaw, 1<<20)
	m.gpuTrunkNamespace = 1
	m.gpuTrunkIDs = map[string]int{}
	for i, name := range m.layerTensorNames(0) {
		m.gpuTrunkIDs[name] = i + 1
	}
	f := &fakeResidentBackend{Reference: gpu.NewReference()}
	d, _ := newGPUDispatcher(f, "prefetch", 1, 16<<20)
	old := activeGPUDispatcher.Swap(d)
	defer activeGPUDispatcher.Store(old)
	d.mu.Lock()
	done := make(chan struct{})
	before := trunkPrefetchBusySkipped.Load()
	go func() { m.prefetchLayer(0); close(done) }()
	select {
	case <-done:
		d.mu.Unlock()
	case <-time.After(time.Second):
		d.mu.Unlock()
		<-done
		t.Fatal("advisory prefetch blocked on Metal cache")
	}
	if trunkPrefetchBusySkipped.Load()-before != int64(len(m.layerTensorNames(0))) {
		t.Fatal("busy projection names were not skipped")
	}
}
