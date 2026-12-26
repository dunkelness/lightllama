package main

import (
	"bytes"
	"math"
	"path/filepath"
	"strings"
	"testing"
)

func coldItem(name, kind string, start, size int64) prewarmItem {
	return prewarmItem{Name: name, Kind: kind, File: "f.gguf", Start: start, Bytes: size,
		Key: name + ":k"}
}

func TestColdOrderCertainBeforeProbabilisticAndRank(t *testing.T) {
	items := []prewarmItem{
		coldItem("output.weight", prewarmKindLMHead, 9000, 5000),
		{Name: "blk.0.ffn_gate_exps.weight", Kind: prewarmKindExpert, File: "f.gguf",
			Bytes: 4000, Expert: 7, expertRank: 1, Key: "e7"},
		{Name: "blk.0.ffn_gate_exps.weight", Kind: prewarmKindExpert, File: "f.gguf",
			Bytes: 4000, Expert: 3, expertRank: 0, Key: "e3"},
		coldItem("output_norm.weight", prewarmKindDeterministic, 8000, 100),
		coldItem("blk.0.ffn_down_shexp.weight", prewarmKindDeterministic, 3000, 2000),
		coldItem("blk.0.ffn_gate_inp.weight", prewarmKindDeterministic, 2000, 300),
		coldItem("blk.0.attn_output.weight", prewarmKindDeterministic, 1000, 2000),
		coldItem("blk.0.attn_q.weight", prewarmKindDeterministic, 0, 1000),
	}
	items[0].RowStart = 0
	got := orderColdPrewarmItems(items, nil)
	var names []string
	for _, it := range got {
		names = append(names, it.Name)
	}
	want := []string{
		"blk.0.attn_q.weight",         // attn substage, q before output
		"blk.0.attn_output.weight",    //
		"blk.0.ffn_gate_inp.weight",   // router before FFN
		"blk.0.ffn_down_shexp.weight", // shared FFN
		"output_norm.weight",          // final, needed last
		"output.weight",               // head: certain, before experts
		"blk.0.ffn_gate_exps.weight",  // rank 0 expert (id 3)
		"blk.0.ffn_gate_exps.weight",  // rank 1 expert (id 7)
	}
	if strings.Join(names, ",") != strings.Join(want, ",") {
		t.Fatalf("order=%v want %v", names, want)
	}
	if got[6].Expert != 3 || got[7].Expert != 7 {
		t.Fatalf("trace rank lost: experts %d,%d want 3,7", got[6].Expert, got[7].Expert)
	}
	// Runtime priority: the big head starts early despite late deadline.
	head := coldItem("output.weight", prewarmKindLMHead, 0, 500_000_000)
	norm := coldItem("output_norm.weight", prewarmKindDeterministic, 0, 4096)
	if coldRuntimePriority(head, 40, 2.3e6, 30, nil) >=
		coldRuntimePriority(norm, 40, 2.3e6, 30, nil) {
		t.Fatal("runtime priority must start the long-pole head before the tiny final norm")
	}
}

func TestColdBudgetSelectionCertainAndTinyFirst(t *testing.T) {
	items := []prewarmItem{
		{Name: "blk.0.ffn_gate_exps.weight", Kind: prewarmKindExpert, Bytes: 900_000, Expert: 1, Key: "exp"},
		coldItem("blk.0.attn_q.weight", prewarmKindDeterministic, 0, 900_000),
		coldItem("blk.0.attn_norm.weight", prewarmKindDeterministic, 0, 1000),
	}
	prob := func(it prewarmItem) float64 { return 0.1 }
	sel := selectColdBudget(items, 901_000, 0, 2.3e6, 0.05, prob)
	if len(sel.Items) != 2 || sel.Bytes > 901_000 {
		t.Fatalf("sel=%+v", sel)
	}
	for _, it := range sel.Items {
		if it.Kind == prewarmKindExpert {
			t.Fatal("low-probability expert selected over certain trunk under cap")
		}
	}
	if sel.Items[0].Name != "blk.0.attn_norm.weight" {
		t.Fatalf("tiny certain tensor should rank first (RTT density), got %s", sel.Items[0].Name)
	}
	if sel.ExpectedSavedBytes != 901_000 {
		t.Fatalf("expected saved=%v", sel.ExpectedSavedBytes)
	}
}

func TestColdCoalesceRuns(t *testing.T) {
	items := []prewarmItem{
		coldItem("blk.0.attn_q.weight", prewarmKindDeterministic, 0, 1000),
		coldItem("blk.0.attn_k.weight", prewarmKindDeterministic, 1032, 1000), // 32B pad
		coldItem("blk.0.attn_v.weight", prewarmKindDeterministic, 5000, 1000), // big gap
		{Name: "output.weight", Kind: prewarmKindLMHead, File: "g.gguf", Start: 0, Bytes: 2000, Key: "h"},
	}
	runs := planColdCoalesce(items, 64, 0)
	if len(runs) != 3 {
		t.Fatalf("runs=%d want 3: %+v", len(runs), runs)
	}
	n, waste, saved := coldCoalesceStats(runs)
	if n != 4 || waste != 32 || saved != 1 {
		t.Fatalf("items=%d waste=%d saved=%d", n, waste, saved)
	}
	// Span cap splits the merged run.
	if runs := planColdCoalesce(items, 64, 1500); len(runs) != 4 {
		t.Fatalf("span-capped runs=%d want 4", len(runs))
	}
}

func TestColdTTFTEstimatorOverlapAndLabels(t *testing.T) {
	layers := make([]coldLayerInput, 10)
	for i := range layers {
		layers[i] = coldLayerInput{AttnBytes: 10_000_000, RouterBytes: 100_000,
			FFNBytes: 10_000_000, ExpertBytes: 5_000_000}
	}
	in := coldTTFTInput{
		HeaderBytes: 10_000_000, EmbedBytes: 100_000, FinalBytes: 100_000,
		HeadBytes: 100_000_000, HeadChunks: 100, Layers: layers,
		BandwidthBps: 2.3e6, PerConnBps: 2.3e6 / 4, Concurrency: 16, RTTSec: 0.05,
		BandwidthMeasured: true, BandwidthSource: "verifier plateau",
	}
	cur := estimateColdTTFT(in, coldCurrentPolicy())
	cold := estimateColdTTFT(in, coldPlannerPolicy())
	if cold.Seconds >= cur.Seconds {
		t.Fatalf("cold %.1fs must beat current %.1fs (head overlap + deep prefetch)",
			cold.Seconds, cur.Seconds)
	}
	// Head is 100MB at 2.3MB/s = 43s serial in current; overlap must
	// recover a large share of it.
	if cur.Seconds-cold.Seconds < 20 {
		t.Fatalf("overlap saving only %.1fs", cur.Seconds-cold.Seconds)
	}
	if cold.Seconds < cold.LowerBoundSec-1 {
		t.Fatalf("estimate %.1f below lower bound %.1f", cold.Seconds, cold.LowerBoundSec)
	}
	if !strings.Contains(cold.Basis, "measured-bandwidth") ||
		!strings.Contains(cold.Basis, "extrapolation") {
		t.Fatalf("basis label=%q", cold.Basis)
	}
	in.BandwidthMeasured = false
	if est := estimateColdTTFT(in, coldPlannerPolicy()); !strings.Contains(est.Basis, "assumed-bandwidth") {
		t.Fatalf("assumed basis=%q", est.Basis)
	}
	// Fully cached: only header/tokenizer remain.
	in.CachedFraction = map[string]float64{"attn": 1, "router": 1, "ffn": 1,
		"expert": 1, "head": 1, "final": 1, "embed": 1, "header": 1}
	if est := estimateColdTTFT(in, coldPlannerPolicy()); est.Seconds > 1 {
		t.Fatalf("fully cached estimate=%.2fs", est.Seconds)
	}
	// Prediction waste is accounted, never hidden.
	in.CachedFraction = nil
	pred := coldPlannerPolicy()
	pred.PredictExperts, pred.ExpertHitProb = true, 0.5
	est := estimateColdTTFT(in, pred)
	if est.ExpertWasteBytes != 50_000_000 {
		t.Fatalf("prediction waste=%d want 50MB", est.ExpertWasteBytes)
	}
	// Header strategies.
	// One-shot wins only when overfetch waste < saved step barriers:
	// 13.2MB guess wastes 0.2MB (~0.09s) to save 3 RTTs (0.15s).
	step, one, waste := estimateHeaderFetch(13_000_000, 13_200_000, 2.3e6, 0.05)
	if one >= step || waste != 200_000 {
		t.Fatalf("header step=%.2f one=%.2f waste=%d", step, one, waste)
	}
}

func TestColdVerifierFloors(t *testing.T) {
	floors := coldVerifierFloors()
	if len(floors) != 3 {
		t.Fatalf("floors=%d", len(floors))
	}
	byModel := map[string]coldVerifierFloor{}
	for _, f := range floors {
		byModel[f.Model] = f
	}
	// Qwen: (1.603+1.45)GB / 2.3MB/s = 22.1 min floor (22-28 with overhead).
	if m := byModel["qwen4-35b-a3b"].FloorMinutes(0); math.Abs(m-22.1) > 0.2 {
		t.Fatalf("qwen floor=%.1f min", m)
	}
	if m := byModel["deepseek-v4.1-flash"].FloorMinutes(0); m < 57 || m > 60 {
		t.Fatalf("deepseek floor=%.1f min", m)
	}
	if m := byModel["muse-glimmer-30b"].FloorMinutes(0); math.Abs(m-73.6) > 0.5 {
		t.Fatalf("glimmer floor=%.1f min", m)
	}
}

func TestColdPrewarmConcurrencyAdaptive(t *testing.T) {
	small := make([]prewarmItem, 100)
	for i := range small {
		small[i].Bytes = 100_000
	}
	if got := coldPrewarmConcurrency(small, 0); got != 16 {
		t.Fatalf("small-item concurrency=%d want 16", got)
	}
	large := []prewarmItem{{Bytes: 100 << 20}, {Bytes: 100 << 20}}
	if got := coldPrewarmConcurrency(large, 0); got != 8 {
		t.Fatalf("large-item concurrency=%d want 8", got)
	}
	if got := coldPrewarmConcurrency(small, 4); got != 4 {
		t.Fatalf("explicit concurrency=%d want 4", got)
	}
	if got := coldPrewarmConcurrency(small, 99); got != 16 {
		t.Fatalf("clamped concurrency=%d want 16", got)
	}
}

func TestColdMirrorAssignmentRejectsNonExact(t *testing.T) {
	items := []prewarmItem{
		coldItem("blk.0.attn_q.weight", prewarmKindDeterministic, 0, 10_000_000),
		coldItem("blk.1.attn_q.weight", prewarmKindDeterministic, 0, 10_000_000),
	}
	sources := []coldSource{
		{Name: "hf", Revision: "abc", BandwidthBps: 2.3e6, RTTSec: 0.05, Exact: true},
		{Name: "mirror", Revision: "abc", BandwidthBps: 10e6, RTTSec: 0.02, Exact: true},
		{Name: "requant", Revision: "abc", BandwidthBps: 100e6, Exact: false},
		{Name: "stale", Revision: "old", BandwidthBps: 100e6, Exact: true},
	}
	plan := assignColdSources(items, sources, "abc", "", 0)
	if len(plan.Rejected) != 2 {
		t.Fatalf("rejected=%v", plan.Rejected)
	}
	if plan.MakespanSec <= 0 || plan.MakespanSec > 10_000_000/2.3e6 {
		t.Fatalf("makespan=%.2f should beat single slow source", plan.MakespanSec)
	}
	var assigned int64
	for _, a := range plan.Assignments {
		assigned += a.Bytes
	}
	if assigned != 20_000_000 {
		t.Fatalf("assigned=%d", assigned)
	}
}

func TestColdQuantOptionsExactGuardrail(t *testing.T) {
	opts := evaluateColdQuantOptions(1_000_000_000, 2.3e6, 0.5, true)
	if !opts[0].Exact {
		t.Fatal("exact-required list must lead with an exact option")
	}
	for _, o := range opts {
		if o.Name == "alternate-quant-file" && o.Exact {
			t.Fatal("alternate quant must never be labelled exact")
		}
		if o.Name == "requantize-after-download" && o.Bytes < 1_000_000_000 {
			t.Fatal("requantize-after-download must not claim byte savings")
		}
	}
}

// Coalesced prewarm: one span fetch stores exact per-item keys, waste
// counted, MaxBytes reservation includes waste.
func TestPrewarmCoalescedSpanFetch(t *testing.T) {
	plan := &prewarmPlan{Model: Model{Name: "t"}, Scope: "t", Fingerprint: "0123456789abcdef"}
	for i, start := range []int64{0, 1032, 2064} {
		it := prewarmItem{Name: "blk.0.t" + string(rune('a'+i)) + ".weight",
			Kind: prewarmKindDeterministic, File: "f.gguf", Start: start, Bytes: 1000,
			Key: "k" + string(rune('a'+i))}
		plan.Items = append(plan.Items, it)
		plan.TotalBytes += it.Bytes
		plan.DetItems++
		plan.DetBytes += it.Bytes
	}
	spanCalls := 0
	opts := prewarmOptions{CoalesceGapBytes: 64, Concurrency: 2,
		fetchSpan: func(it prewarmItem, start, length int64) ([]byte, bool, error) {
			spanCalls++
			if start != 0 || length != 3064 {
				t.Fatalf("span [%d,%d)", start, start+length)
			}
			return bytes.Repeat([]byte{9}, int(length)), false, nil
		}}
	cache := testPrewarmCache(t, 1<<30)
	sum, err := runPrewarm(plan, cache, opts, filepath.Join(t.TempDir(), "m.json"),
		false, func(it prewarmItem) ([]byte, error) {
			t.Fatal("per-item fetch must not run when coalesced")
			return nil, nil
		}, nil, nil)
	if err != nil || !sum.Complete {
		t.Fatalf("sum=%+v err=%v", sum, err)
	}
	if spanCalls != 1 || sum.CoalesceRuns != 1 || sum.RequestsSaved != 2 ||
		sum.CoalesceWasteBytes != 64 {
		t.Fatalf("spanCalls=%d sum=%+v", spanCalls, sum)
	}
	if sum.FetchedBytes != 3064 { // items + gap waste, honest CDN bytes
		t.Fatalf("fetchedBytes=%d want 3064", sum.FetchedBytes)
	}
	for _, it := range plan.Items {
		if !cache.Has(it.Key, it.Bytes, false) {
			t.Fatalf("item %s not stored under exact key", it.Key)
		}
	}
	// Cap below span cost: nothing scheduled (waste reserved too).
	cache2 := testPrewarmCache(t, 1<<30)
	opts.MaxBytes = 3000
	sum, err = runPrewarm(plan, cache2, opts, "", false,
		func(it prewarmItem) ([]byte, error) { return bytes.Repeat([]byte{1}, int(it.Bytes)), nil },
		nil, nil)
	if err != nil || sum.FetchedItems != 0 || sum.DeferredItems != 3 {
		t.Fatalf("capped coalesce sum=%+v err=%v", sum, err)
	}
}

// Capped prewarm spends on certain bytes before traced experts.
func TestPrewarmCappedBudgetPrefersCertain(t *testing.T) {
	set := prewarmTestSet(t, false)
	opts := prewarmOptions{LayerLo: -1, LayerHi: -1,
		ExpertIDs: map[int][]int{0: {1}}, ExpertScope: "t:1",
		ExpertProb: map[string]float64{"0:1": 0.05}}
	plan, err := buildPrewarmPlan(set, opts)
	if err != nil {
		t.Fatal(err)
	}
	if plan.ExpertItems == 0 {
		t.Fatal("no expert items in plan")
	}
	// Head (certain) precedes experts in cold order.
	headIdx, expIdx := -1, -1
	for i, it := range plan.Items {
		if it.Kind == prewarmKindLMHead && headIdx < 0 {
			headIdx = i
		}
		if it.Kind == prewarmKindExpert && expIdx < 0 {
			expIdx = i
		}
	}
	if headIdx < 0 || expIdx < 0 || headIdx > expIdx {
		t.Fatalf("headIdx=%d expIdx=%d", headIdx, expIdx)
	}
	fake := &fakeFetch{}
	sum, err := runPrewarm(plan, testPrewarmCache(t, 1<<30),
		prewarmOptions{MaxBytes: plan.TotalBytes / 2, Concurrency: 1,
			ExpertProb: opts.ExpertProb, BandwidthMbps: 2.3},
		"", false, fake.fetch, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if sum.FetchedBytes > plan.TotalBytes/2 {
		t.Fatalf("cap overshot: %d", sum.FetchedBytes)
	}
	if sum.ColdTTFTSeconds <= 0 || !strings.Contains(sum.ColdTTFTBasis, "assumed-bandwidth") {
		t.Fatalf("cold estimate missing/unlabelled: %+v", sum)
	}
	if sum.Concurrency != 1 {
		t.Fatalf("concurrency=%d", sum.Concurrency)
	}
}

func TestAnalyzeColdScenariosLabelled(t *testing.T) {
	p := buildAnalyzePlanFromTensors(denseInfo(2, nil), analyzePlanOptions{RAMBytes: 1 << 30})
	if len(p.Cold.Scenarios) != 6 {
		t.Fatalf("scenarios=%d want 6 (3 bandwidths x 2 policies)", len(p.Cold.Scenarios))
	}
	for _, sc := range p.Cold.Scenarios {
		if sc.Seconds <= 0 || !strings.Contains(sc.Basis, "extrapolation") {
			t.Fatalf("scenario=%+v", sc)
		}
	}
	txt := formatAnalyzePlan(p)
	if !strings.Contains(txt, "plan cold policy=cold-planner") ||
		!strings.Contains(txt, "measured-bandwidth") {
		t.Fatalf("cold lines missing:\n%s", txt)
	}
}

func BenchmarkColdEstimator(b *testing.B) {
	layers := make([]coldLayerInput, 40)
	for i := range layers {
		layers[i] = coldLayerInput{AttnBytes: 20_000_000, RouterBytes: 100_000,
			FFNBytes: 20_000_000, ExpertBytes: 36_000_000}
	}
	in := coldTTFTInput{HeaderBytes: 11_000_000, HeadBytes: 500_000_000, HeadChunks: 150,
		Layers: layers, BandwidthBps: 2.3e6, PerConnBps: 2.3e6 / 4,
		Concurrency: 16, RTTSec: 0.05}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = estimateColdTTFT(in, coldPlannerPolicy())
	}
}

func BenchmarkOrderColdPrewarmItems(b *testing.B) {
	items := make([]prewarmItem, 0, 4000)
	for l := 0; l < 40; l++ {
		for _, suf := range []string{"attn_norm", "attn_q", "attn_k", "attn_v",
			"attn_output", "ffn_norm", "ffn_gate_inp", "ffn_gate_shexp",
			"ffn_up_shexp", "ffn_down_shexp"} {
			items = append(items, coldItem(
				"blk."+coldItoa(l)+"."+suf+".weight", prewarmKindDeterministic, 0, 1_000_000))
		}
		for e := 0; e < 8; e++ {
			items = append(items, prewarmItem{
				Name: "blk." + coldItoa(l) + ".ffn_gate_exps.weight",
				Kind: prewarmKindExpert, Bytes: 2_000_000, Expert: e, expertRank: e,
				Key: "e" + coldItoa(l) + "-" + coldItoa(e)})
		}
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = orderColdPrewarmItems(items, nil)
	}
}

func coldItoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [8]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}
