package main

// Synthetic, deterministic A/B experiments for docs/experiments.md.
//
// Each test is the offline arm of one falsifiable hypothesis (H1..H8
// there): two policies run over the SAME synthetic trace / byte layout,
// scored with the same metric, no network, no wall clock, no global
// randomness. A test failing means the hypothesis as stated is refuted
// for the pure planning functions — it never proves a TTFT claim on a
// real model; that needs the benchmark harness (docs/benchmark.md).
//
// Conventions: arm A = baseline/control, arm B = treatment. Thresholds
// are the pre-registered success criteria from docs/experiments.md, not
// tuned after the fact; if a threshold must move, move it in the doc
// first and say why.

import (
	"bytes"
	"fmt"
	"math"
	"testing"
	"time"
)

// expRecallAtN scores ranked expert ids against the set that actually
// fired: fraction of fired experts inside the first n predictions.
func expRecallAtN(ranked []int, fired []int, n int) float64 {
	if len(fired) == 0 {
		return 0
	}
	if n > len(ranked) {
		n = len(ranked)
	}
	top := map[int]bool{}
	for _, id := range ranked[:n] {
		top[id] = true
	}
	hits := 0
	for _, id := range fired {
		if top[id] {
			hits++
		}
	}
	return float64(hits) / float64(len(fired))
}

func expPredIDs(preds []indexExpertPrediction) []int {
	ids := make([]int, len(preds))
	for i, p := range preds {
		ids[i] = p.Expert
	}
	return ids
}

// expLCG is a fixed-seed generator so synthetic outcomes are identical
// on every machine and Go version (math/rand's algorithm is stable too,
// but an explicit LCG makes the determinism auditable in one place).
type expLCG struct{ state uint64 }

func (l *expLCG) next() float64 {
	l.state = l.state*6364136223846793005 + 1442695040888963407
	return float64(l.state>>11) / float64(uint64(1)<<53)
}

// --- H1: persistent index / usage stats survive a restart --------------
//
// A: fresh process, no history (empty stats) predicts next layer.
// B: same stats trained, saved to the sidecar, reloaded (simulated
// restart), then predicts. Success: B recall@4 >= 0.9 on held-out
// contexts and B - A >= 0.5; failure refutes "persistence buys
// prediction" for this signal shape.
func TestExperimentH1PersistentIndexRecall(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	// 8 contexts: prev expert c in layer 0 deterministically routes to
	// {c, c+8, c+16, c+24} in layer 1. Marginals are uniform, so only
	// transition/persisted history can predict it.
	train := newIndexUseStats()
	now := time.Unix(1_700_000_000, 0)
	for rep := 0; rep < 40; rep++ {
		for c := 0; c < 8; c++ {
			train.recordRouteAt([][]int{{c}, {c, c + 8, c + 16, c + 24}}, "", now)
		}
	}
	if err := train.save("exp-h1"); err != nil {
		t.Fatalf("save stats: %v", err)
	}
	reloaded, err := loadIndexUseStats("exp-h1")
	if err != nil {
		t.Fatalf("load stats: %v", err)
	}
	opts := indexPredictOptions{TopN: 32, NumExperts: 32, TopK: 4}
	var recallA, recallB float64
	for c := 0; c < 8; c++ {
		fired := []int{c, c + 8, c + 16, c + 24}
		recallA += expRecallAtN(expPredIDs(newIndexUseStats().predictNextLayer(0, []int{c}, "", opts)), fired, 4)
		recallB += expRecallAtN(expPredIDs(reloaded.predictNextLayer(0, []int{c}, "", opts)), fired, 4)
	}
	recallA /= 8
	recallB /= 8
	t.Logf("H1 recall@4 cold=%.3f persistent=%.3f", recallA, recallB)
	if recallB < 0.9 {
		t.Fatalf("H1 refuted: persistent recall@4 %.3f < 0.9", recallB)
	}
	if recallB-recallA < 0.5 {
		t.Fatalf("H1 refuted: persistence gain %.3f < 0.5 (cold %.3f)", recallB-recallA, recallA)
	}
	// The learned layer of the model index itself: recorded use must
	// rank the fired experts first with exact byte costs attached.
	idx := &modelIndex{}
	for e := 0; e < 32; e++ {
		for _, part := range []string{"gate", "up", "down"} {
			idx.Entries = append(idx.Entries, indexEntry{
				Name: fmt.Sprintf("blk.1.ffn_%s_exps", part), Layer: 1, Expert: e,
				Class: tensorClassExpertRoute, Part: part, Length: 1000, Heat: indexHeatCold,
			})
		}
	}
	for rep := 0; rep < 10; rep++ {
		idx.recordExpertUse(1, []int{3, 11, 19, 27}, "codigo", 1_700_000_000)
	}
	top := idx.topExpertCandidates(1, 4)
	got := map[int]bool{}
	for _, c := range top {
		got[c.Expert] = true
		if c.Bytes != 3000 {
			t.Fatalf("H1: candidate expert %d bytes %d, want exact 3000", c.Expert, c.Bytes)
		}
	}
	for _, e := range []int{3, 11, 19, 27} {
		if !got[e] {
			t.Fatalf("H1 refuted: recorded expert %d not in top-4 %v", e, top)
		}
	}
}

// --- H2: predictor signals (transition / coactivation / topic) and
// top-N width ----------------------------------------------------------
//
// Ablations over one trace where marginals are uniform by construction:
// history-only must stay near chance; adding the true signal must lift
// recall@4 to >= 0.9. Top-N sweep: recall non-decreasing in N,
// precision@N non-increasing — the prefetch byte budget, not the
// ranking, is what should stop N growing.
func TestExperimentH2PredictorSignalAblation(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)

	// Transition arm: prev expert determines next set (as H1).
	trans := newIndexUseStats()
	for rep := 0; rep < 40; rep++ {
		for c := 0; c < 8; c++ {
			trans.recordRouteAt([][]int{{c}, {c, c + 8, c + 16, c + 24}}, "", now)
		}
	}
	histOnly := indexPredictOptions{TopN: 32, NumExperts: 32, TopK: 4,
		Weights: indexPredictWeights{History: 1}}
	full := indexPredictOptions{TopN: 32, NumExperts: 32, TopK: 4}
	var rHist, rFull float64
	recallByN := map[int]float64{}
	for c := 0; c < 8; c++ {
		fired := []int{c, c + 8, c + 16, c + 24}
		rHist += expRecallAtN(expPredIDs(trans.predictNextLayer(0, []int{c}, "", histOnly)), fired, 4)
		ranked := expPredIDs(trans.predictNextLayer(0, []int{c}, "", full))
		rFull += expRecallAtN(ranked, fired, 4)
		for _, n := range []int{2, 4, 6, 8, 12} {
			recallByN[n] += expRecallAtN(ranked, fired, n) / 8
		}
	}
	rHist /= 8
	rFull /= 8
	t.Logf("H2 transition recall@4 history-only=%.3f full=%.3f recallByN=%v", rHist, rFull, recallByN)
	if rFull < 0.9 || rFull-rHist < 0.4 {
		t.Fatalf("H2 refuted (transition): full %.3f vs history-only %.3f", rFull, rHist)
	}
	prev := -1.0
	for _, n := range []int{2, 4, 6, 8, 12} {
		if recallByN[n] < prev {
			t.Fatalf("H2 refuted (top-N): recall@%d %.3f < recall at smaller N %.3f", n, recallByN[n], prev)
		}
		prev = recallByN[n]
	}

	// Topic arm: same prev expert, topic alone decides the next set.
	topicStats := newIndexUseStats()
	for rep := 0; rep < 40; rep++ {
		topicStats.recordRouteAt([][]int{{0}, {0, 1, 2, 3}}, "codigo", now)
		topicStats.recordRouteAt([][]int{{0}, {16, 17, 18, 19}}, "legal", now)
	}
	noTopic := indexPredictOptions{TopN: 32, NumExperts: 32, TopK: 4,
		Weights: indexPredictWeights{History: 1, Transition: 3, Coactive: 2}}
	var rNoTopic, rTopic float64
	for _, tc := range []struct {
		topic string
		fired []int
	}{{"codigo", []int{0, 1, 2, 3}}, {"legal", []int{16, 17, 18, 19}}} {
		rNoTopic += expRecallAtN(expPredIDs(topicStats.predictNextLayer(0, []int{0}, tc.topic, noTopic)), tc.fired, 4) / 2
		rTopic += expRecallAtN(expPredIDs(topicStats.predictNextLayer(0, []int{0}, tc.topic, full)), tc.fired, 4) / 2
	}
	t.Logf("H2 topic recall@4 topic-blind=%.3f topic-aware=%.3f", rNoTopic, rTopic)
	if rTopic < 0.9 || rTopic-rNoTopic < 0.3 {
		t.Fatalf("H2 refuted (topic): aware %.3f vs blind %.3f", rTopic, rNoTopic)
	}

	// Coactivation arm: companions of a fired expert vs marginal
	// frequency baseline. Clusters {0,1,2,3} and {16,17,18,19} fire
	// equally often, so marginals cannot tell companions apart.
	co := newIndexUseStats()
	for rep := 0; rep < 40; rep++ {
		co.recordAt(1, []int{0, 1, 2, 3}, now)
		co.recordAt(1, []int{16, 17, 18, 19}, now)
	}
	peers := co.topCoactive(1, 0, 3)
	if len(peers) != 3 {
		t.Fatalf("H2 coactivation: topCoactive returned %d peers, want 3", len(peers))
	}
	for _, p := range peers {
		if p.Expert < 1 || p.Expert > 3 {
			t.Fatalf("H2 refuted (coactivation): companion %d not in cluster {1,2,3}", p.Expert)
		}
	}
}

// --- H3: Range coalescing crossover ------------------------------------
//
// Same wanted slices, two links. Slow link + high RTT (VM CDN regime):
// merging must cut requests and model time (requests*RTT + bytes/BW).
// Fast link + tiny RTT: merging the same gaps must NOT happen (or must
// model as a loss), because gap bytes cost more than the RTT saved.
// Refutation: coalescing wins/loses in both regimes alike.
func TestExperimentH3CoalescingCrossover(t *testing.T) {
	var wants []distRangeWant
	for i := 0; i < 8; i++ {
		wants = append(wants, distRangeWant{
			Ref: distExpertRef{Layer: 1, ID: i},
			// 256 KiB slices separated by 64 KiB gaps.
			Start: int64(i) * (256<<10 + 64<<10), Length: 256 << 10, Prob: 0.9,
		})
	}
	modelTime := func(requests int, bytes int64, bw, rtt float64) float64 {
		return float64(requests)*rtt + float64(bytes)/bw
	}
	var wantedBytes int64
	for _, w := range wants {
		wantedBytes += w.Length
	}

	// Slow CDN: 2.3 MB/s, 300 ms RTT. Gap transfer 64KiB/2.3MB/s ≈
	// 28 ms << RTT, so merging is right.
	slowBW, slowRTT := 2.3e6, 0.3
	slow := planRangeCoalescing(wants, slowBW, slowRTT, 1.0)
	slowA := modelTime(len(wants), wantedBytes, slowBW, slowRTT)
	slowB := modelTime(slow.RequestsAfter, wantedBytes+slow.GapBytes, slowBW, slowRTT)
	t.Logf("H3 slow: requests %d->%d gap=%dB model %.3fs -> %.3fs saved=%.3fs",
		slow.RequestsBefore, slow.RequestsAfter, slow.GapBytes, slowA, slowB, slow.SavedSeconds)
	if slow.RequestsAfter >= slow.RequestsBefore || slowB >= slowA || slow.SavedSeconds <= 0 {
		t.Fatalf("H3 refuted (slow link): coalescing did not win: %+v", slow)
	}

	// Fast local/CDN: 1 GB/s, 1 ms RTT. Gap transfer 64 us... still
	// under 1 ms, so use 5 MiB gaps here to cross over honestly:
	// gap/BW = 5 ms > RTT 1 ms, merging must be refused.
	var far []distRangeWant
	for i := 0; i < 8; i++ {
		far = append(far, distRangeWant{
			Ref:   distExpertRef{Layer: 1, ID: i},
			Start: int64(i) * (256<<10 + 5<<20), Length: 256 << 10, Prob: 0.9,
		})
	}
	fast := planRangeCoalescing(far, 1e9, 0.001, 0)
	t.Logf("H3 fast/far: requests %d->%d gap=%dB", fast.RequestsBefore, fast.RequestsAfter, fast.GapBytes)
	if fast.RequestsAfter != fast.RequestsBefore || fast.GapBytes != 0 {
		t.Fatalf("H3 refuted (fast link): merged gaps that cost more than an RTT: %+v", fast)
	}

	// Index fetch planner + cold coalescer agree on the same layout:
	// gap threshold is the kill switch (0 = overlap-only).
	var ranges []indexWantedRange
	var items []prewarmItem
	for i, w := range wants {
		ranges = append(ranges, indexWantedRange{URL: "https://cdn.example/model.gguf",
			Start: w.Start, Length: w.Length, Heat: indexHeatHot, Name: fmt.Sprintf("e%d", i)})
		items = append(items, prewarmItem{File: "model.gguf", Start: w.Start, Bytes: w.Length})
	}
	merged := planIndexUsageFetches(ranges, indexUsageFetchOptions{GapThreshold: 64 << 10})
	split := planIndexUsageFetches(ranges, indexUsageFetchOptions{GapThreshold: 0})
	if merged.RequestCount != 1 || split.RequestCount != len(wants) {
		t.Fatalf("H3 refuted (index planner): merged=%d split=%d requests", merged.RequestCount, split.RequestCount)
	}
	if merged.WasteBytes != 7*(64<<10) || merged.UsefulBytes != wantedBytes {
		t.Fatalf("H3: waste/useful accounting wrong: %+v", merged)
	}
	runs := planColdCoalesce(items, 64<<10, 0)
	if n, waste, saved := coldCoalesceStats(runs); n != 8 || saved != 7 || waste != 7*(64<<10) {
		t.Fatalf("H3 refuted (cold coalesce): items=%d waste=%d saved=%d", n, waste, saved)
	}
}

// --- H4: prefetch admission (EV) vs admit-all ---------------------------
//
// 25 layer-batches of 8 speculative candidates each (the real unit:
// one deadline per layer, not one deadline for 200 experts — pooling
// them would let the slack window, not EV, decide). Probabilities are
// known; outcomes drawn once from them (fixed seed). A admits all
// (top-N unconditional), B is selectPrefetchEV per batch on a
// congested slow link. Success: B wastes >= 40% fewer CDN bytes than A
// while keeping >= 70% of A's realised hits. Cold (no-evidence)
// candidates must be refused without an explicit measured budget.
func TestExperimentH4PrefetchAdmissionEV(t *testing.T) {
	rng := &expLCG{state: 0x5eed}
	const sliceBytes = 1 << 20
	probs := []float64{0.95, 0.9, 0.8, 0.65, 0.45, 0.25, 0.1, 0.03}
	var batches [][]prefetchCandidate
	fired := map[int]bool{}
	id := 0
	for b := 0; b < 25; b++ {
		var batch []prefetchCandidate
		for _, p := range probs {
			batch = append(batch, prefetchCandidate{Expert: id, Prob: p, Bytes: sliceBytes})
			fired[id] = rng.next() < p
			id++
		}
		batches = append(batches, batch)
	}
	score := func(admitted []prefetchCandidate) (hits int, wasted int64) {
		for _, c := range admitted {
			if fired[c.Expert] {
				hits++
			} else {
				wasted += c.Bytes
			}
		}
		return hits, wasted
	}
	var hitsA, hitsB, admittedB int
	var wastedA, wastedB int64
	var expectedHits float64
	for _, batch := range batches {
		h, w := score(batch)
		hitsA += h
		wastedA += w
		plan := selectPrefetchEV(batch, prefetchEVBudget{
			BandwidthBps: 2.3e6, SlackSeconds: 2, Congestion: 0.8, MinProb: 0.05,
		})
		h, w = score(plan.Admitted)
		hitsB += h
		wastedB += w
		admittedB += len(plan.Admitted)
		expectedHits += plan.ExpectedHits
	}
	cands := batches[0] // for the congestion sweep below
	t.Logf("H4 admit-all hits=%d wasted=%dB | EV admitted=%d hits=%d wasted=%dB expectedHits=%.1f",
		hitsA, wastedA, admittedB, hitsB, wastedB, expectedHits)
	if wastedA == 0 || float64(wastedB) > 0.6*float64(wastedA) {
		t.Fatalf("H4 refuted: EV waste %dB not >=40%% below admit-all %dB", wastedB, wastedA)
	}
	if hitsA == 0 || float64(hitsB) < 0.7*float64(hitsA) {
		t.Fatalf("H4 refuted: EV kept only %d/%d hits (<70%%)", hitsB, hitsA)
	}
	// Congestion monotonicity: a busier link admits no more bytes.
	idle := selectPrefetchEV(cands, prefetchEVBudget{BandwidthBps: 2.3e6, SlackSeconds: 2, Congestion: 0.1})
	busy := selectPrefetchEV(cands, prefetchEVBudget{BandwidthBps: 2.3e6, SlackSeconds: 2, Congestion: 1.0})
	if busy.AdmittedBytes > idle.AdmittedBytes {
		t.Fatalf("H4 refuted: congestion raised admitted bytes %d > %d", busy.AdmittedBytes, idle.AdmittedBytes)
	}
	// Cold guesses: refused without budget, priced with one.
	cold := []prefetchCandidate{{Expert: 1, Prob: 0.03, Bytes: sliceBytes, Cold: true}}
	if p := selectPrefetchEV(cold, prefetchEVBudget{}); len(p.Admitted) != 0 || p.ColdRejected != 1 {
		t.Fatalf("H4 refuted: cold guess admitted without budget: %+v", p)
	}
	pol := distCachePolicy{PrefetchEnabled: true, AdmissionMinProb: 0.2}
	if ok, _ := distPrefetchAdmitEvidence(pol, 0.03, false, sliceBytes, 1<<30, 0, 0, 0, 0, 0.5); ok {
		t.Fatal("H4 refuted: evidence gate admitted cold guess on unmeasured link")
	}
	// Index EV decider agrees directionally: high prob downloads,
	// near-zero prob does not, budget is a hard cap.
	preds := []indexExpertPrediction{
		{Layer: 1, Expert: 1, Prob: 0.95}, {Layer: 1, Expert: 2, Prob: 0.01},
		{Layer: 1, Expert: 3, Prob: 0.9},
	}
	dec := decideIndexDownloads(preds, func(_, _ int) int64 { return sliceBytes },
		indexEVOptions{BandwidthBytesPerSec: 2.3e6, StallSeconds: 2, BudgetBytes: sliceBytes})
	downloads := 0
	for _, d := range dec {
		if d.Download {
			downloads++
		}
	}
	if downloads != 1 || dec[1].Download {
		t.Fatalf("H4 refuted: index EV decisions %+v", dec)
	}
}

// --- H5: progressive precision cannot buy exact TTFT on GGUF -----------
//
// The hypothesis "fetch a lower-precision copy first, exact token
// sooner" is refuted by construction today: every exact option costs
// the full active bytes; every cheaper option is labelled non-exact.
// Success criterion for this test = the guardrail holds (a cheaper
// option can never be silently selected as exact).
func TestExperimentH5ProgressivePrecisionExactness(t *testing.T) {
	const active = 1_680_000_000 // ~Qwen4 active bytes/token (analyze)
	opts := evaluateColdQuantOptions(active, 2.3e6, 0.5, true)
	if len(opts) == 0 || !opts[0].Exact {
		t.Fatalf("H5 refuted: first option under exactRequired is not exact: %+v", opts)
	}
	sawCheaperNonExact := false
	for _, o := range opts {
		if o.Exact && o.Bytes != active {
			t.Fatalf("H5 refuted: exact option %q claims %d bytes != active %d", o.Name, o.Bytes, active)
		}
		if !o.Exact && o.Bytes < active {
			sawCheaperNonExact = true
			t.Logf("H5 non-exact saving: %s %dB (%.0f%%) verdict=%q", o.Name, o.Bytes,
				100*(1-float64(o.Bytes)/active), o.Verdict)
		}
	}
	if !sawCheaperNonExact {
		t.Fatal("H5: alternate-quant option missing; experiment cannot price the trade")
	}
}

// --- H6: coactivation packs (LLXP) --------------------------------------
//
// Clustered trace: experts fire in fixed clusters but sit interleaved
// in id order. B (coactivation order) must cut read spans >= 50% vs A
// (id order) at maxGap=1 and round-trip bytes exactly. Permutation
// control: the same packer on a shuffled trace must NOT show the same
// span win on the clustered trace — otherwise the win is an artefact
// of packing, not of coactivation.
func TestExperimentH6CoactivationPackSpans(t *testing.T) {
	const experts = 32
	var blobs []distExpertBlob
	var refs []distExpertRef
	for e := 0; e < experts; e++ {
		ref := distExpertRef{Layer: 1, ID: e}
		refs = append(refs, ref)
		blobs = append(blobs, distExpertBlob{Ref: ref, Parts: [][]byte{
			bytes.Repeat([]byte{byte(e)}, 1000),      // gate
			bytes.Repeat([]byte{byte(e + 64)}, 1000), // up
			bytes.Repeat([]byte{byte(e + 128)}, 500), // down
		}})
	}
	// Clusters stride-interleaved in id order: {0,8,16,24}, {1,9,...}.
	var trace [][]distExpertRef
	for rep := 0; rep < 20; rep++ {
		for c := 0; c < 8; c++ {
			var ev []distExpertRef
			for _, e := range []int{c, c + 8, c + 16, c + 24} {
				ev = append(ev, distExpertRef{Layer: 1, ID: e})
			}
			trace = append(trace, ev)
		}
	}
	data, man, err := packExpertBundle(blobs, trace, 4096)
	if err != nil {
		t.Fatalf("pack: %v", err)
	}
	t.Logf("H6 spans %d->%d adjacency %.0f->%.0f bundle=%dB payload=%dB",
		man.SpansBefore, man.SpansAfter, man.CostBefore, man.CostAfter, len(data), experts*2500)
	if man.SpansAfter*2 > man.SpansBefore {
		t.Fatalf("H6 refuted: spans %d -> %d, want >=50%% cut", man.SpansBefore, man.SpansAfter)
	}
	bundle, err := openExpertBundle(data)
	if err != nil {
		t.Fatalf("open bundle: %v", err)
	}
	for _, b := range blobs {
		parts, err := bundle.Expert(b.Ref)
		if err != nil {
			t.Fatalf("expert %v: %v", b.Ref, err)
		}
		for i := range parts {
			if !bytes.Equal(parts[i], b.Parts[i]) {
				t.Fatalf("H6 refuted: expert %v part %d not byte-exact", b.Ref, i)
			}
		}
	}
	// Permutation control: order learned from a trace with the same
	// marginals but random companions (fixed seed) must do worse on
	// the clustered trace than the true coactivation order.
	rng := &expLCG{state: 42}
	var shuffled [][]distExpertRef
	for rep := 0; rep < 160; rep++ {
		seen := map[int]bool{}
		var ev []distExpertRef
		for len(ev) < 4 {
			e := int(rng.next() * experts)
			if e >= experts || seen[e] {
				continue
			}
			seen[e] = true
			ev = append(ev, distExpertRef{Layer: 1, ID: e})
		}
		shuffled = append(shuffled, ev)
	}
	controlOrder := distCoactivationOrder(refs, shuffled)
	trueOrder := distCoactivationOrder(refs, trace)
	spansControl := distReadSpans(controlOrder, trace, 1)
	spansTrue := distReadSpans(trueOrder, trace, 1)
	t.Logf("H6 control spans=%d true-order spans=%d (trace events=%d)", spansControl, spansTrue, len(trace))
	if spansTrue >= spansControl {
		t.Fatalf("H6 refuted: coactivation order (%d spans) no better than shuffled control (%d)",
			spansTrue, spansControl)
	}
}

// --- H7: cold schedule (overlap/deep prefetch) + warm cache -------------
//
// Estimator A/B (labelled extrapolation, not measurement): planner
// policy must beat current policy on identical byte geometry, expert
// prediction waste must be reported (never hidden), and a warm cache
// (CachedFraction=1) must collapse estimated TTFT toward compute-only.
func TestExperimentH7ColdScheduleEstimatorAB(t *testing.T) {
	in := coldTTFTInput{
		HeaderBytes: 6 << 20, EmbedBytes: 1 << 20, FinalBytes: 64 << 10,
		HeadBytes: 128 << 20, HeadChunks: 8,
		BandwidthBps: 2.3e6, Concurrency: 16, RTTSec: 0.3,
		BandwidthMeasured: true, BandwidthSource: "VM CDN ~2.3MB/s (docs/benchmark.md)",
	}
	for l := 0; l < 40; l++ {
		in.Layers = append(in.Layers, coldLayerInput{
			AttnBytes: 8 << 20, RouterBytes: 256 << 10, FFNBytes: 4 << 20,
			ExpertBytes: 24 << 20, AttnComputeSec: 0.05, FFNComputeSec: 0.05,
		})
	}
	current := estimateColdTTFT(in, coldCurrentPolicy())
	planner := estimateColdTTFT(in, coldPlannerPolicy())
	t.Logf("H7 estimator current=%.1fs planner=%.1fs bytes=%d requests=%d basis=%q",
		current.Seconds, planner.Seconds, planner.BytesFetched, planner.Requests, planner.Basis)
	if planner.Seconds >= current.Seconds {
		t.Fatalf("H7 refuted (estimator): planner %.1fs >= current %.1fs", planner.Seconds, current.Seconds)
	}
	predict := coldPlannerPolicy()
	predict.PredictExperts = true
	predict.ExpertHitProb = 0.5
	pred := estimateColdTTFT(in, predict)
	if pred.ExpertWasteBytes <= 0 {
		t.Fatalf("H7 refuted: prediction waste hidden (0 bytes at hit prob 0.5): %+v", pred)
	}
	warm := in
	warm.CachedFraction = map[string]float64{
		"header": 1, "embed": 1, "attn": 1, "router": 1,
		"ffn": 1, "expert": 1, "head": 1, "final": 1,
	}
	warmEst := estimateColdTTFT(warm, coldPlannerPolicy())
	t.Logf("H7 estimator warm=%.2fs vs cold planner=%.1fs", warmEst.Seconds, planner.Seconds)
	if warmEst.Seconds > 0.05*planner.Seconds {
		t.Fatalf("H7 refuted: warm estimate %.2fs not << cold %.1fs", warmEst.Seconds, planner.Seconds)
	}
	// Regime split (the honest part): on the slow VM link the planner
	// gain above is tiny because total bytes/bandwidth is the floor —
	// overlap cannot beat physics. On a fast link with the same RTT,
	// serial barriers dominate and overlap must win by >= 20%, or the
	// scheduling hypothesis is refuted where it should apply.
	fast := in
	fast.BandwidthBps = 200e6
	fast.BandwidthSource = "synthetic fast link"
	fastCurrent := estimateColdTTFT(fast, coldCurrentPolicy())
	fastPlanner := estimateColdTTFT(fast, coldPlannerPolicy())
	t.Logf("H7 estimator fast-link current=%.2fs planner=%.2fs (slow-link gain was %.1fs of %.1fs)",
		fastCurrent.Seconds, fastPlanner.Seconds, current.Seconds-planner.Seconds, current.Seconds)
	if fastPlanner.Seconds > 0.8*fastCurrent.Seconds {
		t.Fatalf("H7 refuted (fast link): planner %.2fs not >=20%% below current %.2fs",
			fastPlanner.Seconds, fastCurrent.Seconds)
	}
	if math.IsNaN(planner.Seconds) || planner.LowerBoundSec > planner.Seconds+1 {
		t.Fatalf("H7: estimator sanity: %+v", planner)
	}
}

// --- H8: kill switches actually switch ----------------------------------
//
// Every experiment arm above needs an env kill switch that restores
// the control behaviour without a rebuild. This pins the documented
// spellings (docs/experiments.md table) for the switches that exist
// today; switches that do not exist yet are listed there as gaps, not
// silently assumed.
func TestExperimentH8KillSwitches(t *testing.T) {
	for _, off := range []string{"0", "off", "false", "no", "OFF", " False "} {
		t.Setenv("LIGHTLLAMA_PREFETCH", off)
		if prefetchEnabled() {
			t.Fatalf("H8 refuted: LIGHTLLAMA_PREFETCH=%q still enabled", off)
		}
		t.Setenv("LIGHTLLAMA_LOCAL_FIRST", off)
		if localFirstEnabled() {
			t.Fatalf("H8 refuted: LIGHTLLAMA_LOCAL_FIRST=%q still enabled", off)
		}
	}
	for _, on := range []string{"", "1", "true", "yes"} {
		t.Setenv("LIGHTLLAMA_PREFETCH", on)
		if !prefetchEnabled() {
			t.Fatalf("H8 refuted: LIGHTLLAMA_PREFETCH=%q disabled prefetch", on)
		}
	}
	// Cold speculation is opt-IN (default off), the inverse default.
	t.Setenv("LIGHTLLAMA_PREFETCH_COLD", "")
	if coldPrefetchEnabled() {
		t.Fatal("H8 refuted: cold prefetch on by default")
	}
	t.Setenv("LIGHTLLAMA_PREFETCH_COLD", "1")
	if !coldPrefetchEnabled() {
		t.Fatal("H8 refuted: LIGHTLLAMA_PREFETCH_COLD=1 did not opt in")
	}
	// Probability floor: default, override, invalid falls back.
	t.Setenv("LIGHTLLAMA_PREFETCH_MIN_PROB", "")
	if got := prefetchMinProb(); got != 0.05 {
		t.Fatalf("H8: default min prob %v, want 0.05", got)
	}
	t.Setenv("LIGHTLLAMA_PREFETCH_MIN_PROB", "0.2")
	if got := prefetchMinProb(); got != 0.2 {
		t.Fatalf("H8 refuted: min prob override %v, want 0.2", got)
	}
	t.Setenv("LIGHTLLAMA_PREFETCH_MIN_PROB", "banana")
	if got := prefetchMinProb(); got != 0.05 {
		t.Fatalf("H8: invalid min prob %v, want default 0.05", got)
	}
}
