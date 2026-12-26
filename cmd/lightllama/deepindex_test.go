package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

// Synthetic model shapes (no weights, headers only in spirit): entry
// geometry mirrors a real modelIndex — tensor entries plus expert
// sub-entries, row-addressable embed/head, block geometry on tensors.
func deepSyntheticMoE(layers, experts int, vocab int64, partBytes int64) *modelIndex {
	idx := &modelIndex{Version: 1, ModelName: "synthetic-moe", Shards: []indexShard{{File: "m.gguf"}}}
	var off int64
	add := func(e indexEntry) {
		e.Shard = 0
		e.Start = off
		off += e.Length
		idx.Entries = append(idx.Entries, e)
	}
	rowBytes := int64(1152)
	add(indexEntry{Name: "token_embd.weight", Length: vocab * rowBytes, Layer: -1, Expert: -1,
		Class: tensorClassEmbed, Heat: indexHeatCritical, RowAddressable: true, Rows: vocab, RowBytes: rowBytes, BlockBytes: 144})
	for l := 0; l < layers; l++ {
		add(indexEntry{Name: fmt.Sprintf("blk.%d.attn_q.weight", l), Length: 144 * 29000, Layer: l, Expert: -1,
			Class: tensorClassAttention, Heat: indexHeatHot, Rows: 2048, RowBytes: 2048, BlockBytes: 144})
		add(indexEntry{Name: fmt.Sprintf("blk.%d.ffn_gate_inp.weight", l), Length: 1 << 20, Layer: l, Expert: -1,
			Class: tensorClassRouter, Heat: indexHeatCritical, BlockBytes: 4})
		for _, part := range []string{"gate", "up", "down"} {
			add(indexEntry{Name: fmt.Sprintf("blk.%d.ffn_%s_exps.weight", l, part),
				Length: int64(experts) * partBytes, Layer: l, Expert: -1,
				Class: tensorClassExpertRoute, Heat: indexHeatCold, BlockBytes: 144})
			for e := 0; e < experts; e++ {
				// Sub-entries tile the stacked tensor just added.
				start := off - int64(experts)*partBytes + int64(e)*partBytes
				idx.Entries = append(idx.Entries, indexEntry{
					Name: fmt.Sprintf("blk.%d.ffn_%s_exps.weight", l, part), Shard: 0,
					Start: start, Length: partBytes, Layer: l, Expert: e, Part: part,
					Class: tensorClassExpertRoute, Heat: indexHeatCold, BlockBytes: 144})
			}
		}
	}
	add(indexEntry{Name: "output.weight", Length: vocab * rowBytes, Layer: -1, Expert: -1,
		Class: tensorClassLMHead, Heat: indexHeatCritical, RowAddressable: true, Rows: vocab, RowBytes: rowBytes, BlockBytes: 144})
	return idx
}

func deepSyntheticDense(layers int, vocab int64, tensorBytes int64) *modelIndex {
	idx := &modelIndex{Version: 1, ModelName: "synthetic-dense", Shards: []indexShard{{File: "m.gguf"}}}
	var off int64
	add := func(e indexEntry) {
		e.Shard, e.Start = 0, off
		off += e.Length
		idx.Entries = append(idx.Entries, e)
	}
	rowBytes := int64(1152)
	add(indexEntry{Name: "token_embd.weight", Length: vocab * rowBytes, Layer: -1, Expert: -1,
		Class: tensorClassEmbed, Heat: indexHeatCritical, RowAddressable: true, Rows: vocab, RowBytes: rowBytes, BlockBytes: 144})
	for l := 0; l < layers; l++ {
		for _, n := range []string{"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"} {
			add(indexEntry{Name: fmt.Sprintf("blk.%d.%s.weight", l, n), Length: tensorBytes, Layer: l, Expert: -1,
				Class: tensorClassAttention, Heat: indexHeatHot, Rows: 4096, RowBytes: tensorBytes / 4096, BlockBytes: 144})
		}
	}
	add(indexEntry{Name: "output.weight", Length: vocab * rowBytes, Layer: -1, Expert: -1,
		Class: tensorClassLMHead, Heat: indexHeatCritical, RowAddressable: true, Rows: vocab, RowBytes: rowBytes, BlockBytes: 144})
	return idx
}

// deepTestCfg is the full library profile: every component
// materialised, including the ones the default route profile
// deliberately leaves unallocated (coact/token/rows/blocks/plans).
func deepTestCfg() deepIndexConfig {
	return deepIndexConfig{Enabled: true, BudgetBytes: deepIndexMaxBudgetBytes,
		Topics: deepIndexDefaultTopics, TokenBuckets: deepIndexDefaultTokenBuckets,
		Persist: true, Coact: true, Rows: true, Blocks: true, PlanCache: true}
}

func TestDeepIndexKillSwitchConfig(t *testing.T) {
	cases := []struct {
		env     map[string]string
		enabled bool
		budget  int64
	}{
		// Default ON (Santos): unset enables, ceiling 200 MiB.
		{map[string]string{}, true, deepIndexMaxBudgetBytes},
		{map[string]string{"LIGHTLLAMA_DEEP_INDEX": ""}, true, deepIndexMaxBudgetBytes},
		{map[string]string{"LIGHTLLAMA_DEEP_INDEX": "0"}, false, 0},
		{map[string]string{"LIGHTLLAMA_DEEP_INDEX": "off"}, false, 0},
		{map[string]string{"LIGHTLLAMA_DEEP_INDEX": "false"}, false, 0},
		{map[string]string{"LIGHTLLAMA_DEEP_INDEX": "banana"}, false, 0},
		{map[string]string{"LIGHTLLAMA_DEEP_INDEX": "1"}, true, deepIndexMaxBudgetBytes},
		{map[string]string{"LIGHTLLAMA_DEEP_INDEX_MB": "64"}, true, 64 << 20},
		{map[string]string{"LIGHTLLAMA_DEEP_INDEX": "1", "LIGHTLLAMA_DEEP_INDEX_MB": "9999"}, true, deepIndexMaxBudgetBytes},
		{map[string]string{"LIGHTLLAMA_DEEP_INDEX_MB": "0"}, false, 0},
		{map[string]string{"LIGHTLLAMA_DEEP_INDEX": "1", "LIGHTLLAMA_DEEP_INDEX_MB": "-5"}, false, 0},
		{map[string]string{"LIGHTLLAMA_DEEP_INDEX_TOPICS": "x"}, false, 0},
		{map[string]string{"LIGHTLLAMA_DEEP_INDEX_BLOCKS": "banana"}, false, 0},
	}
	for i, c := range cases {
		cfg := deepIndexConfigFrom(func(k string) string { return c.env[k] })
		if cfg.Enabled != c.enabled {
			t.Errorf("case %d: enabled=%v want %v (%s)", i, cfg.Enabled, c.enabled, cfg.Reason)
		}
		if c.enabled && cfg.BudgetBytes != c.budget {
			t.Errorf("case %d: budget=%d want %d", i, cfg.BudgetBytes, c.budget)
		}
	}
	idx := deepSyntheticMoE(4, 16, 1000, 144*228)
	d, rep := buildDeepIndex(idx, deepIndexConfig{})
	if d != nil || rep.Enabled {
		t.Fatalf("disabled config built something: %v %+v", d, rep)
	}
	// Nil receiver: every entry point is a no-op (kill-switch wiring).
	var nilD *deepIndex
	nilD.recordRoute(map[int][]int{0: {1}}, "x")
	nilD.recordObservation(deepObservation{Route: map[int][]int{0: {1}}, TokenID: -1})
	if nilD.Enabled() || nilD.Bytes() != 0 || nilD.predictExperts(0, deepPredictContext{TokenID: -1}, 4) != nil {
		t.Fatal("nil deep index not inert")
	}
}

func TestDeepIndexSyntheticScaleAndBudget(t *testing.T) {
	shapes := []struct {
		name string
		idx  *modelIndex
	}{
		// Qwen4-35B-A3B-like: 40 layers x 256 experts, vocab ~248k.
		{"qwen-like 40x256", deepSyntheticMoE(40, 256, 248320, 144*3640)},
		// DeepSeek-like: 40 layers x 384 experts.
		{"deepseek-like 40x384", deepSyntheticMoE(40, 384, 129280, 144*3640)},
		// Dense 30B-like: 40 layers, ~7 large tensors/layer.
		{"dense-like", deepSyntheticDense(40, 200000, 144*466000)},
	}
	for _, sh := range shapes {
		cfg := deepTestCfg()
		est := estimateDeepIndexReport(sh.idx, cfg)
		runtime.GC()
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		d, rep := buildDeepIndex(sh.idx, cfg)
		runtime.ReadMemStats(&after)
		if d == nil {
			t.Fatalf("%s: not built: %s", sh.name, rep.Reason)
		}
		t.Logf("%s entries=%d\n%s\nheap delta approx %.1f MiB (accounted %.1f MiB)",
			sh.name, len(sh.idx.Entries), rep, float64(int64(after.HeapAlloc)-int64(before.HeapAlloc))/(1<<20),
			float64(rep.Bytes)/(1<<20))
		if rep.Bytes > deepIndexMaxBudgetBytes {
			t.Errorf("%s: bytes %d over 200MiB ceiling", sh.name, rep.Bytes)
		}
		if est.Bytes != rep.Bytes {
			t.Errorf("%s: estimate %d != build %d (estimator drift)", sh.name, est.Bytes, rep.Bytes)
		}
		cb := deepIndexCostBenefit(sh.idx, cfg, deepLink{BandwidthBPS: 50 << 20, RTTms: 80})
		t.Logf("%s cost/benefit recommend=%v routed=%v breakeven=%.3f reasons=%v",
			sh.name, cb.Recommend, cb.Routed, cb.BreakEvenProb, cb.Reasons)
		d.Disable()
		if d.Enabled() || d.Bytes() != 0 {
			t.Errorf("%s: Disable did not free/kill", sh.name)
		}
	}
	// Tight budgets degrade, never exceed.
	idx := deepSyntheticMoE(40, 256, 248320, 144*3640)
	for _, mb := range []int64{64, 16, 4, 1} {
		cfg := deepTestCfg()
		cfg.BudgetBytes = mb << 20
		d, rep := buildDeepIndex(idx, cfg)
		t.Logf("budget %dMiB -> bytes=%d degraded=%v", mb, rep.Bytes, rep.Degraded)
		if rep.Bytes > cfg.BudgetBytes {
			t.Errorf("budget %dMiB exceeded: %d", mb, rep.Bytes)
		}
		if d != nil {
			d.Disable()
		}
	}
	cfg := deepTestCfg()
	cfg.BudgetBytes = 1
	if d, rep := buildDeepIndex(idx, cfg); d != nil {
		t.Errorf("1-byte budget built index: %+v", rep)
	}
}

// Structured routes: topic picks a cluster, token parity shifts it,
// each layer offsets deterministically (strong transitions).
func deepStructuredRoute(topic string, tokenID int64, layers, experts int) map[int][]int {
	base := 0
	if topic == "code" {
		base = experts / 2
	}
	shift := int(tokenID % 2)
	route := map[int][]int{}
	for l := 0; l < layers; l++ {
		var es []int
		for j := 0; j < 4; j++ {
			es = append(es, (base+shift+l*3+j*8)%experts)
		}
		route[l] = es
	}
	return route
}

func TestDeepIndexOnlineLearning(t *testing.T) {
	const layers, experts = 6, 32
	idx := deepSyntheticMoE(layers, experts, 2000, 144*228)
	d, _ := buildDeepIndex(idx, deepTestCfg())
	if d == nil {
		t.Fatal("not built")
	}
	rng := rand.New(rand.NewSource(42))
	observe := func(n int) (hits, actual int) {
		for i := 0; i < n; i++ {
			topic := "chat"
			if rng.Intn(2) == 0 {
				topic = "code"
			}
			token := int64(rng.Intn(1000))
			res := d.recordObservation(deepObservation{
				Route: deepStructuredRoute(topic, token, layers, experts),
				Topic: topic, TokenID: token, Conversation: "s1"})
			hits += res.Hits
			actual += res.Actual
		}
		return
	}
	h0, a0 := observe(20)
	h1, a1 := observe(400)
	p0, p1 := float64(h0)/float64(a0), float64(h1)/float64(a1)
	m := d.Metrics()
	t.Logf("precision first20=%.3f next400=%.3f metrics: %s", p0, p1, m)
	if p1 < 0.8 {
		t.Errorf("learned precision %.3f, want >=0.8 on structured routes", p1)
	}
	if p1 <= p0 {
		t.Errorf("precision did not improve: %.3f -> %.3f", p0, p1)
	}
	// Mixing weights: transitions should be trusted over fire in a
	// middle layer after training.
	_, w, ok := d.LayerMetrics(3)
	if !ok {
		t.Fatal("no layer metrics")
	}
	t.Logf("layer3 mix weights fire=%.3f trans=%.3f coact=%.3f topic=%.3f token=%.3f conv=%.3f",
		w[deepFeatFire], w[deepFeatTrans], w[deepFeatCoact], w[deepFeatTopic], w[deepFeatToken], w[deepFeatConv])
	// Prediction sanity: top-4 for code topic layer 0 are the code cluster.
	preds := d.predictExperts(0, deepPredictContext{Topic: "code", TokenID: 2}, 4)
	route := deepStructuredRoute("code", 2, layers, experts)[0]
	want := map[int]bool{}
	for _, e := range route {
		want[e] = true
	}
	got := 0
	for _, pr := range preds {
		if want[pr.Expert] {
			got++
		}
		if pr.Bytes != 3*(144*228) {
			t.Errorf("expert bytes %d want %d", pr.Bytes, 3*(144*228))
		}
	}
	if got < 3 {
		t.Errorf("top4 contains %d/4 true experts: %+v", got, preds)
	}
	// Conversation LRU eviction is bounded and counted.
	for i := 0; i < deepIndexMaxConversations+3; i++ {
		d.recordObservation(deepObservation{Route: deepStructuredRoute("chat", 1, layers, experts),
			TokenID: 1, Conversation: fmt.Sprintf("conv-%d", i)})
	}
	if d.Metrics().ConvEvictions == 0 {
		t.Error("conversation evictions not counted")
	}
}

func TestDeepIndexEVAndRetention(t *testing.T) {
	preds := []deepPrediction{
		{Layer: 0, Expert: 1, Prob: 0.9, Bytes: 2 << 20},
		{Layer: 0, Expert: 2, Prob: 0.05, Bytes: 2 << 20},
		{Layer: 0, Expert: 3, Prob: 0.5, Bytes: 2 << 20},
	}
	opts := deepEVOptions{BandwidthBPS: 50 << 20, RTTms: 80}
	dec := planPrefetchEV(preds, opts)
	if len(dec) == 0 || dec[0].Expert != 1 {
		t.Fatalf("EV selection wrong: %+v", dec)
	}
	for _, x := range dec {
		if x.EVms <= 0 {
			t.Errorf("non-positive EV selected: %+v", x)
		}
		if x.Expert == 2 {
			t.Errorf("p=0.05 expert prefetched, breakeven=%.3f", breakEvenProb(2<<20, opts))
		}
	}
	if planPrefetchEV(preds, deepEVOptions{}) != nil {
		t.Error("EV without bandwidth must refuse to guess")
	}
	opts.MaxBytes = 2 << 20
	if dec := planPrefetchEV(preds, opts); len(dec) != 1 {
		t.Errorf("MaxBytes not honoured: %+v", dec)
	}
	opts.MaxBytes = 0
	opts.PresentFraction = func(layer, expert int) float64 {
		if expert == 1 {
			return 1
		}
		return 0
	}
	for _, x := range planPrefetchEV(preds, opts) {
		if x.Expert == 1 {
			t.Error("fully resident expert selected for fetch")
		}
	}

	// Retention: trained-hot experts kept, cold evicted first.
	const layers, experts = 4, 32
	idx := deepSyntheticMoE(layers, experts, 2000, 144*228)
	d, _ := buildDeepIndex(idx, deepTestCfg())
	for i := 0; i < 200; i++ {
		d.recordObservation(deepObservation{Route: deepStructuredRoute("code", 2, layers, experts),
			Topic: "code", TokenID: 2, Conversation: "s"})
	}
	evict := d.evictionCandidates(deepPredictContext{Topic: "code", TokenID: 2, Conversation: "s"}, 8)
	hot := map[int]bool{}
	for _, e := range deepStructuredRoute("code", 2, layers, experts)[0] {
		hot[e] = true
	}
	for _, it := range evict {
		if it.Layer == 0 && hot[it.Expert] {
			t.Errorf("hot expert %d in first eviction candidates", it.Expert)
		}
	}
	keep, ev, keepBytes := d.retentionPlan(deepPredictContext{Topic: "code", TokenID: 2}, 1<<20)
	if keepBytes > 1<<20 || len(keep) == 0 || len(ev) == 0 {
		t.Errorf("retention plan wrong: keep=%d evict=%d bytes=%d", len(keep), len(ev), keepBytes)
	}
	// Waste ledger.
	d.recordPrefetchOutcome(1000, 250, 12, 3)
	m := d.Metrics()
	if m.PrefetchWastedB != 750 || m.WasteRatio() != 0.75 {
		t.Errorf("waste ledger wrong: %s", m)
	}
}

func TestDeepIndexPlansRowsBlocks(t *testing.T) {
	idx := deepSyntheticMoE(4, 16, 1000, 144*228)
	d, _ := buildDeepIndex(idx, deepTestCfg())
	det := d.deterministicPlan(0)
	if det == nil || det.Bytes == 0 || det.Requests != len(det.Ranges) {
		t.Fatalf("deterministic plan: %+v", det)
	}
	detGap := d.deterministicPlan(1 << 30)
	if detGap.Requests > det.Requests {
		t.Errorf("coalescing increased requests %d>%d", detGap.Requests, det.Requests)
	}
	for i := 0; i < 50; i++ {
		d.recordObservation(deepObservation{Route: deepStructuredRoute("code", 2, 4, 16),
			Topic: "code", TokenID: 2, Conversation: "s"})
	}
	tp := d.topicPlan(deepPredictContext{Topic: "code", TokenID: 2, Conversation: "s"}, 4, 0)
	if tp == nil || tp.Bytes == 0 || tp.ExpectedHitBytes <= 0 || tp.ExpectedHitBytes > float64(tp.Bytes) {
		t.Fatalf("topic plan: %+v", tp)
	}
	// Rows: embed entry 0.
	d.recordRows(0, []int64{5, 6, 7, 100})
	d.recordRows(0, []int64{5, 6, 7})
	if uses, _, _, ok := d.rowUse(0, 5); !ok || uses != 2 {
		t.Errorf("rowUse=%d ok=%v", uses, ok)
	}
	hot := d.hotRowRanges(0, 2, 0)
	if len(hot) != 1 || hot[0].Length != 3*1152 {
		t.Errorf("hot rows: %+v", hot)
	}
	// Blocks: attn entry 1, mark half present.
	e := idx.Entries[1]
	d.recordBlockRange(1, e.Start, e.Length/2, true, 1)
	frac, ok := d.blockPresentFraction(1, e.Start, e.Length)
	if !ok || frac < 0.49 || frac > 0.51 {
		t.Errorf("present fraction %.3f ok=%v", frac, ok)
	}
	missing := d.missingBlockRanges(1, e.Start, e.Length)
	var missBytes int64
	for _, r := range missing {
		missBytes += r.Length
	}
	if missBytes < e.Length/2-e.Length/100 || missBytes > e.Length/2+e.Length/100 {
		t.Errorf("missing bytes %d want ~%d", missBytes, e.Length/2)
	}
}

func TestDeepIndexSeedAndPersistence(t *testing.T) {
	idx := deepSyntheticMoE(4, 16, 1000, 144*228)
	// Seed shallow learned data on all 3 parts of expert 3 layer 1:
	// fire/coact must take max, not sum over parts.
	for i := range idx.Entries {
		e := &idx.Entries[i]
		if e.Layer == 1 && e.Expert == 3 && e.Class == tensorClassExpertRoute {
			e.UseCount = 10
			e.Coactive = []int{4}
			e.CoCounts = []int{7}
			e.Topic = "code"
		}
	}
	d, _ := buildDeepIndex(idx, deepTestCfg())
	if got := d.layers[1].Fire[3]; got != 10 {
		t.Errorf("seeded fire=%d want 10 (max over parts)", got)
	}
	if got := d.layers[1].Coact[3*16+4]; got != 7 {
		t.Errorf("seeded coact=%d want 7", got)
	}
	for i := 0; i < 100; i++ {
		d.recordObservation(deepObservation{Route: deepStructuredRoute("code", 2, 4, 16),
			Topic: "code", TokenID: 2, Conversation: "s"})
	}
	d.recordRows(0, []int64{1, 2, 3})
	e1 := idx.Entries[1]
	d.recordBlockRange(1, e1.Start, e1.Length/2, true, 1)
	d.recordPrefetchOutcome(4096, 1024, 5, 1)
	path := filepath.Join(t.TempDir(), "x.deep")
	if err := d.saveDeepIndex(path); err != nil {
		t.Fatal(err)
	}
	if fi, _ := os.Stat(path); fi != nil {
		t.Logf("persisted deep state: %d bytes (accounted RAM %d)", fi.Size(), d.Bytes())
	}
	d2, _ := buildDeepIndex(idx, deepTestCfg())
	if err := d2.loadDeepIndex(path); err != nil {
		t.Fatal(err)
	}
	if d2.Metrics() != d.Metrics() {
		t.Errorf("metrics roundtrip:\n got %s\nwant %s", d2.Metrics(), d.Metrics())
	}
	p1 := d.predictExperts(2, deepPredictContext{Topic: "code", TokenID: 2}, 4)
	p2 := d2.predictExperts(2, deepPredictContext{Topic: "code", TokenID: 2}, 4)
	for i := range p1 {
		if p1[i].Expert != p2[i].Expert {
			t.Errorf("prediction roundtrip differs at %d: %v vs %v", i, p1, p2)
			break
		}
	}
	if uses, _, _, _ := d2.rowUse(0, 1); uses != 1 {
		t.Errorf("row uses roundtrip=%d", uses)
	}
	// Presence must NOT survive persistence.
	if frac, _ := d2.blockPresentFraction(1, e1.Start, e1.Length); frac != 0 {
		t.Errorf("presence persisted (frac=%.3f): must be re-earned", frac)
	}
	// Corruption: error, state untouched.
	raw, _ := os.ReadFile(path)
	raw[len(raw)/2] ^= 0xFF
	bad := filepath.Join(t.TempDir(), "bad.deep")
	_ = os.WriteFile(bad, raw, 0o600)
	before := d2.Metrics()
	if err := d2.loadDeepIndex(bad); err == nil {
		t.Error("corrupt store loaded")
	}
	if d2.Metrics() != before {
		t.Error("failed load mutated state")
	}
	// Different model shape: fingerprint mismatch.
	other, _ := buildDeepIndex(deepSyntheticMoE(4, 32, 1000, 144*228), deepTestCfg())
	if err := other.loadDeepIndex(path); err == nil {
		t.Error("foreign store loaded")
	}
}

func BenchmarkDeepIndexBuildQwenLike(b *testing.B) {
	idx := deepSyntheticMoE(40, 256, 248320, 144*3640)
	for i := 0; i < b.N; i++ {
		d, rep := buildDeepIndex(idx, deepTestCfg())
		if d == nil {
			b.Fatal(rep.Reason)
		}
		d.Disable()
	}
}

func BenchmarkDeepIndexObserveQwenLike(b *testing.B) {
	idx := deepSyntheticMoE(40, 256, 248320, 144*3640)
	d, _ := buildDeepIndex(idx, deepTestCfg())
	route := map[int][]int{}
	for l := 0; l < 40; l++ {
		route[l] = []int{(l * 3) % 256, (l*3 + 8) % 256, (l*3 + 16) % 256, (l*3 + 24) % 256,
			(l*3 + 32) % 256, (l*3 + 40) % 256, (l*3 + 48) % 256, (l*3 + 56) % 256}
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		d.recordObservation(deepObservation{Route: route, Topic: "code", TokenID: int64(i % 10000), Conversation: "s"})
	}
}

func BenchmarkDeepIndexPredictAndPlan(b *testing.B) {
	idx := deepSyntheticMoE(40, 256, 248320, 144*3640)
	d, _ := buildDeepIndex(idx, deepTestCfg())
	route := map[int][]int{}
	for l := 0; l < 40; l++ {
		route[l] = []int{(l * 3) % 256, (l*3 + 8) % 256, (l*3 + 16) % 256, (l*3 + 24) % 256}
	}
	for i := 0; i < 200; i++ {
		d.recordObservation(deepObservation{Route: route, Topic: "code", TokenID: int64(i), Conversation: "s"})
	}
	b.Run("predict-layer", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			_ = d.predictExperts(20, deepPredictContext{PrevExperts: route[19], Topic: "code", TokenID: 7, Conversation: "s"}, 16)
		}
	})
	b.Run("topic-plan", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			_ = d.topicPlan(deepPredictContext{Topic: "code", TokenID: 7, Conversation: "s"}, 8, 0)
		}
	})
	b.Run("retention", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			_, _, _ = d.retentionPlan(deepPredictContext{Topic: "code", TokenID: 7}, 4<<30)
		}
	})
}

func BenchmarkDeepIndexRecordRouteQwenLike(b *testing.B) {
	idx := deepSyntheticMoE(40, 256, 248320, 144*3640)
	d, _ := buildDeepIndex(idx, deepTestCfg())
	route := map[int][]int{}
	for l := 0; l < 40; l++ {
		route[l] = []int{(l * 3) % 256, (l*3 + 8) % 256, (l*3 + 16) % 256, (l*3 + 24) % 256,
			(l*3 + 32) % 256, (l*3 + 40) % 256, (l*3 + 48) % 256, (l*3 + 56) % 256}
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		d.recordRoute(route, "code")
	}
}

func TestDeepIndexEVRejectsInvalidProbAndHardCap(t *testing.T) {
	opts := deepEVOptions{BandwidthBPS: 50 << 20, RTTms: 80}
	preds := []deepPrediction{
		{Layer: 0, Expert: 1, Prob: math.NaN(), Bytes: 1 << 20},
		{Layer: 0, Expert: 2, Prob: math.Inf(1), Bytes: 1 << 20},
		{Layer: 0, Expert: 3, Prob: 1.5, Bytes: 1 << 20},
		{Layer: 0, Expert: 4, Prob: -0.1, Bytes: 1 << 20},
		{Layer: 0, Expert: 5, Prob: 0.9, Bytes: 1 << 20},
	}
	dec := planPrefetchEV(preds, opts)
	if len(dec) != 1 || dec[0].Expert != 5 {
		t.Fatalf("invalid probs not rejected: %+v", dec)
	}
	// Invalid link pricing fails closed.
	for _, o := range []deepEVOptions{
		{BandwidthBPS: math.NaN(), RTTms: 80},
		{BandwidthBPS: math.Inf(1), RTTms: 80},
		{BandwidthBPS: 50 << 20, RTTms: math.NaN()},
		{BandwidthBPS: 50 << 20, RTTms: -1},
		{BandwidthBPS: 50 << 20, WasteFactor: math.NaN()},
		{BandwidthBPS: 50 << 20, WasteFactor: -2},
		{BandwidthBPS: 50 << 20, DeadlineMs: math.Inf(1)},
		{BandwidthBPS: 50 << 20, MinProb: math.NaN()},
		{BandwidthBPS: 50 << 20, MinProb: 1.5},
		{BandwidthBPS: 50 << 20, MaxBytes: -1},
	} {
		if got := planPrefetchEV(preds, o); got != nil {
			t.Errorf("invalid options %+v produced %+v", o, got)
		}
		if be := breakEvenProb(1<<20, o); be != 1 {
			t.Errorf("invalid options %+v breakeven=%v want 1", o, be)
		}
	}
	// Non-finite residency: candidate excluded, not fetched whole.
	o := opts
	o.PresentFraction = func(layer, expert int) float64 { return math.NaN() }
	if got := planPrefetchEV(preds, o); len(got) != 0 {
		t.Errorf("NaN present fraction produced %+v", got)
	}
	// Hard cap: huge/duplicate candidates cannot wrap past MaxBytes.
	o = deepEVOptions{BandwidthBPS: 1e18, RTTms: 80, MaxBytes: 1 << 20}
	dec = planPrefetchEV([]deepPrediction{
		{Layer: 0, Expert: 1, Prob: 1, Bytes: math.MaxInt64},
		{Layer: 0, Expert: 2, Prob: 1, Bytes: 1 << 20},
		{Layer: 0, Expert: 2, Prob: 1, Bytes: 1 << 20},
		{Layer: 0, Expert: 3, Prob: 1, Bytes: 1 << 20},
	}, o)
	var spent int64
	for _, x := range dec {
		spent += x.FetchBytes
	}
	if spent > o.MaxBytes || len(dec) != 1 {
		t.Fatalf("hard cap violated: spent=%d dec=%+v", spent, dec)
	}
	// Plans reject invalid-prob ranges; expected hit never exceeds bytes.
	p := finishDeepPlan("t", "", 0, []deepRange{
		{Shard: 0, Start: 0, Length: 100, Prob: math.NaN(), Expert: -1},
		{Shard: 0, Start: 100, Length: 100, Prob: 2, Expert: -1},
		{Shard: 0, Start: 200, Length: 100, Prob: 0.5, Expert: -1},
	}, 0)
	if p.Bytes != 100 || p.ExpectedHitBytes != 50 {
		t.Errorf("plan prob validation: %+v", p)
	}
}

func TestDeepIndexMetricsAndPersistenceValidation(t *testing.T) {
	idx := deepSyntheticMoE(4, 16, 1000, 144*228)
	d, _ := buildDeepIndex(idx, deepTestCfg())
	for i := 0; i < 20; i++ {
		d.recordObservation(deepObservation{Route: deepStructuredRoute("code", 2, 4, 16),
			Topic: "code", TokenID: 2, Conversation: "s"})
	}
	d.recordPrefetchOutcome(1000, 250, math.NaN(), math.Inf(1))
	m := d.Metrics()
	if m.PrefetchIssuedB != 1000 || m.PrefetchWastedB != 750 ||
		math.IsNaN(m.EVPredictedMs) || math.IsInf(m.EVRealizedMs, 0) {
		t.Errorf("NaN/Inf EV poisoned metrics: %s", m)
	}
	if err := validateDeepMetrics(m); err != nil {
		t.Errorf("own metrics invalid: %v", err)
	}
	// Derived ratios clamp even for a hand-built inconsistent ledger.
	bad := deepMetrics{TopKHits: 10, TopKPredicted: 4, TopKActual: 5,
		PrefetchHitB: math.MaxUint64, PrefetchWastedB: math.MaxUint64}
	if bad.Precision() != 1 || bad.Recall() != 1 || bad.WasteRatio() != 0.5 {
		t.Errorf("derived metrics not clamped: p=%v r=%v w=%v",
			bad.Precision(), bad.Recall(), bad.WasteRatio())
	}
	if err := validateDeepMetrics(bad); err == nil {
		t.Error("inconsistent metrics validated")
	}
	// Save refuses poisoned state.
	d.recordPrefetchOutcome(4096, 1024, 12345.678, 1)
	path := filepath.Join(t.TempDir(), "x.deep")
	if err := d.saveDeepIndex(path); err != nil {
		t.Fatal(err)
	}
	savedMetrics := d.Metrics()
	d.metrics.LogLossSum = math.NaN()
	if err := d.saveDeepIndex(path); err == nil {
		t.Error("save persisted NaN metrics")
	}
	d.metrics = savedMetrics
	d.mixW[0][0] = math.NaN()
	if err := d.saveDeepIndex(path); err == nil {
		t.Error("save persisted NaN mixing weight")
	}
	d.mixW[0][0] = deepDefaultMix[0]
	// Crafted store: valid CRC, NaN EV in metrics -> load rejects,
	// state untouched.
	raw, _ := os.ReadFile(path)
	var pat [8]byte
	binary.LittleEndian.PutUint64(pat[:], math.Float64bits(12345.678))
	i := bytes.Index(raw, pat[:])
	if i < 0 {
		t.Fatal("EV pattern not found in store")
	}
	binary.LittleEndian.PutUint64(raw[i:], math.Float64bits(math.NaN()))
	binary.LittleEndian.PutUint32(raw[len(raw)-4:], crc32.ChecksumIEEE(raw[:len(raw)-4]))
	crafted := filepath.Join(t.TempDir(), "crafted.deep")
	_ = os.WriteFile(crafted, raw, 0o600)
	d2, _ := buildDeepIndex(idx, deepTestCfg())
	if err := d2.loadDeepIndex(crafted); err == nil {
		t.Error("crafted NaN-metrics store loaded")
	}
	if d2.Metrics() != (deepMetrics{}) {
		t.Errorf("rejected load mutated metrics: %s", d2.Metrics())
	}
	// Truncated store with recomputed CRC: error, never panic.
	raw, _ = os.ReadFile(path)
	body := raw[:len(raw)/2]
	trunc := append(append([]byte(nil), body...), 0, 0, 0, 0)
	binary.LittleEndian.PutUint32(trunc[len(trunc)-4:], crc32.ChecksumIEEE(body))
	truncPath := filepath.Join(t.TempDir(), "trunc.deep")
	_ = os.WriteFile(truncPath, trunc, 0o600)
	if err := d2.loadDeepIndex(truncPath); err == nil {
		t.Error("truncated store loaded")
	}
	// Hard budget cap vs absurd row geometry: priced saturating,
	// dropped, never allocated or wrapped past the cap.
	huge := deepSyntheticMoE(2, 8, 1000, 144*228)
	huge.Entries[0].Rows = 1 << 60
	cfg := deepTestCfg()
	cfg.BudgetBytes = 1 << 20
	d3, rep := buildDeepIndex(huge, cfg)
	if rep.Bytes > cfg.BudgetBytes {
		t.Errorf("absurd shape exceeded cap: %d > %d", rep.Bytes, cfg.BudgetBytes)
	}
	if est := estimateDeepIndexReport(huge, cfg); est.Bytes != rep.Bytes {
		t.Errorf("estimate %d != build %d on absurd shape", est.Bytes, rep.Bytes)
	}
	if d3 != nil {
		if _, _, _, ok := d3.rowUse(0, 0); ok {
			t.Error("absurd row table materialised")
		}
		d3.Disable()
	}
}
