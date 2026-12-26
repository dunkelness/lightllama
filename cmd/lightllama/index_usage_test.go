package main

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestIndexUseStatsCoactivation(t *testing.T) {
	s := newIndexUseStats()
	now := time.Unix(1_700_000_000, 0)
	// Duplicate and negative ids must not double-count or self-pair.
	s.recordAt(3, []int{5, 2, 5, -1, 9}, now)
	s.recordAt(3, []int{2, 5}, now.Add(time.Minute))
	s.recordAt(4, []int{2, 7}, now) // same expert ids, other layer

	if got := s.count(3, 5); got != 2 {
		t.Errorf("count L3.E5 = %d, want 2", got)
	}
	if got := s.count(3, 9); got != 1 {
		t.Errorf("count L3.E9 = %d, want 1", got)
	}
	if got := s.count(4, 2); got != 1 {
		t.Errorf("count L4.E2 = %d, want 1 (layers are separate)", got)
	}
	if got := s.coactiveCount(3, 5, 2); got != 2 {
		t.Errorf("coactive L3 5-2 = %d, want 2", got)
	}
	if got := s.coactiveCount(3, 2, 5); got != 2 {
		t.Errorf("coactive L3 2-5 = %d, want 2 (both directions)", got)
	}
	if got := s.coactiveCount(3, 5, 5); got != 0 {
		t.Errorf("coactive self = %d, want 0", got)
	}
	if got := s.coactiveCount(3, 5, 9); got != 1 {
		t.Errorf("coactive L3 5-9 = %d, want 1", got)
	}
	if got := s.coactiveTotal(3, 5); got != 3 { // 2 with E2, 1 with E9
		t.Errorf("coactiveTotal L3.E5 = %d, want 3", got)
	}
	if s.LastUnix != now.Add(time.Minute).Unix() {
		t.Errorf("LastUnix = %d, want %d", s.LastUnix, now.Add(time.Minute).Unix())
	}

	top := s.topCoactive(3, 5, 0)
	wantTop := []indexCoactivePeer{{Expert: 2, Count: 2}, {Expert: 9, Count: 1}}
	if !reflect.DeepEqual(top, wantTop) {
		t.Errorf("topCoactive = %+v, want %+v", top, wantTop)
	}
	if got := s.topCoactive(3, 5, 1); len(got) != 1 || got[0].Expert != 2 {
		t.Errorf("topCoactive n=1 = %+v, want just E2", got)
	}

	// Empty / invalid recordings are no-ops, zero value is usable.
	var zero indexUseStats
	zero.recordAt(-1, []int{1}, now)
	zero.recordAt(0, nil, now)
	if len(zero.Counts) != 0 || zero.LastUnix != 0 {
		t.Errorf("invalid recordings changed stats: %+v", zero)
	}
	zero.recordAt(0, []int{1}, now)
	if zero.count(0, 1) != 1 {
		t.Errorf("zero-value stats did not record: %+v", zero)
	}

	if l, e, ok := parseIndexExpertKey(indexExpertKey(12, 34)); !ok || l != 12 || e != 34 {
		t.Errorf("expert key round-trip = %d,%d,%v", l, e, ok)
	}
	if _, _, ok := parseIndexExpertKey("blk.0.ffn"); ok {
		t.Error("non-expert key parsed as expert key")
	}
}

func TestIndexHeatPromotion(t *testing.T) {
	th := indexHeatThresholds{MinCount: 4, MinCoactive: 10}
	cases := []struct {
		name            string
		current         string
		count, coactive int64
		want            string
	}{
		{"critical stays with no use", indexHeatCritical, 0, 0, indexHeatCritical},
		{"critical stays when hot too", indexHeatCritical, 100, 100, indexHeatCritical},
		{"hot by count", indexHeatCold, 4, 0, indexHeatHot},
		{"hot by coactivation", indexHeatCold, 1, 10, indexHeatHot},
		{"cold below both bars", indexHeatCold, 3, 9, indexHeatCold},
		{"unused hot cools", indexHeatHot, 0, 0, indexHeatCold},
		{"used hot stays hot", indexHeatHot, 9, 0, indexHeatHot},
	}
	for _, c := range cases {
		if got := indexPromoteHeat(c.current, c.count, c.coactive, th); got != c.want {
			t.Errorf("%s: got %v, want %v", c.name, got, c.want)
		}
	}
	// Zero thresholds fall back to defaults, not "everything is hot".
	if got := indexPromoteHeat(indexHeatCold, 1, 1, indexHeatThresholds{}); got != indexHeatCold {
		t.Errorf("zero thresholds: got %v, want cold", got)
	}
	if got := indexPromoteHeat(indexHeatCold, defaultIndexHeatThresholds.MinCount, 0, indexHeatThresholds{}); got != indexHeatHot {
		t.Errorf("zero thresholds at default count: got %v, want hot", got)
	}

	// heatFor reads the recorded stats.
	s := newIndexUseStats()
	for i := 0; i < 4; i++ {
		s.recordAt(1, []int{7, 8}, time.Unix(int64(i), 0))
	}
	if got := s.heatFor(1, 7, indexHeatCold, th); got != indexHeatHot {
		t.Errorf("heatFor used expert = %v, want hot", got)
	}
	if got := s.heatFor(1, 99, indexHeatCold, th); got != indexHeatCold {
		t.Errorf("heatFor unseen expert = %v, want cold", got)
	}
	if got := s.heatFor(1, 99, indexHeatCritical, th); got != indexHeatCritical {
		t.Errorf("heatFor critical unseen = %v, want critical", got)
	}
	var nilStats *indexUseStats
	if got := nilStats.heatFor(0, 0, indexHeatCold, th); got != indexHeatCold {
		t.Errorf("nil stats heatFor = %v, want cold", got)
	}
}

func TestIndexUseStatsPersistence(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)

	// Missing sidecar: fresh stats, no error.
	s, err := loadIndexUseStats("owner/repo:model.gguf")
	if err != nil {
		t.Fatalf("load missing: %v", err)
	}
	if s.Counts == nil || s.Coactive == nil || len(s.Counts) != 0 {
		t.Fatalf("load missing = %+v, want empty initialised stats", s)
	}

	s.recordRouteAt([][]int{{1}, {3, 4}}, "codigo", time.Unix(1_700_000_100, 0))
	s.recordAt(2, []int{1, 3}, time.Unix(1_700_000_123, 0))
	s.recordAt(2, []int{1, 4}, time.Unix(1_700_000_456, 0))
	if err := s.save("owner/repo:model.gguf"); err != nil {
		t.Fatalf("save: %v", err)
	}

	path := indexUseStatsPath("owner/repo:model.gguf")
	if !strings.HasPrefix(path, filepath.Join(homeDir, "index")+string(os.PathSeparator)) {
		t.Errorf("sidecar path %q not under home()/index/", path)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("sidecar not written: %v", err)
	}
	// Atomic write leaves no temp files behind.
	entries, err := os.ReadDir(filepath.Dir(path))
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".tmp") {
			t.Errorf("temp file left behind: %s", e.Name())
		}
	}
	// Names that sanitise alike still get distinct sidecars.
	if indexUseStatsPath("a/b") == indexUseStatsPath("a_b") {
		t.Error("sanitised model names collide")
	}

	got, err := loadIndexUseStats("owner/repo:model.gguf")
	if err != nil {
		t.Fatalf("load saved: %v", err)
	}
	if !reflect.DeepEqual(got.Counts, s.Counts) ||
		!reflect.DeepEqual(got.Coactive, s.Coactive) ||
		!reflect.DeepEqual(got.Transitions, s.Transitions) ||
		!reflect.DeepEqual(got.Topics, s.Topics) ||
		!reflect.DeepEqual(got.LayerRoutings, s.LayerRoutings) ||
		got.LastUnix != s.LastUnix {
		t.Errorf("round-trip mismatch:\n got %+v\nwant %+v", got, s)
	}

	// Corrupt sidecar is an error, never silently discarded.
	if err := os.WriteFile(path, []byte("{not json"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := loadIndexUseStats("owner/repo:model.gguf"); err == nil {
		t.Error("load corrupt sidecar: want error, got nil")
	}
}

func TestPlanIndexFetchesCoalesceAndOrder(t *testing.T) {
	ranges := []indexWantedRange{
		{URL: "https://cdn/a.gguf", Start: 1000, Length: 100, Heat: indexHeatCold, Name: "cold-a"},
		{URL: "https://cdn/a.gguf", Start: 1150, Length: 100, Heat: indexHeatHot, Name: "hot-a"},   // gap 50
		{URL: "https://cdn/a.gguf", Start: 2000, Length: 100, Heat: indexHeatCold, Name: "cold-b"}, // gap 750
		{URL: "https://cdn/b.gguf", Start: 0, Length: 500, Heat: indexHeatCritical, Name: "trunk"},
		{URL: "https://cdn/b.gguf", Start: 400, Length: 200, Heat: indexHeatCold, Name: "overlap"}, // overlaps trunk
		{URL: "https://cdn/c.gguf", Start: 50, Length: 10, Heat: indexHeatHot, Name: "hot-c"},
		{URL: "", Start: 0, Length: 10, Name: "invalid-url"},
		{URL: "https://cdn/c.gguf", Start: -5, Length: 10, Name: "invalid-start"},
		{URL: "https://cdn/c.gguf", Start: 0, Length: 0, Name: "invalid-length"},
	}
	orig := append([]indexWantedRange(nil), ranges...)

	plan := planIndexUsageFetches(ranges, indexUsageFetchOptions{GapThreshold: 50})

	if !reflect.DeepEqual(ranges, orig) {
		t.Error("planIndexUsageFetches mutated its input")
	}
	// Merged: a.gguf [1000,1250) hot (max heat), a.gguf [2000,2100)
	// cold, b.gguf [0,600) critical, c.gguf [50,60) hot.
	if plan.RequestCount != 4 || len(plan.Requests) != 4 {
		t.Fatalf("requests = %d, want 4: %+v", plan.RequestCount, plan.Requests)
	}
	// Order: critical, then hot by start, then cold.
	wantNames := []string{"trunk", "hot-c", "cold-a", "cold-b"}
	for i, want := range wantNames {
		if got := plan.Requests[i].Names[0]; got != want {
			t.Errorf("request %d first name = %q, want %q (full plan %+v)", i, got, want, plan.Requests)
		}
	}
	merged := plan.Requests[2]
	if merged.Start != 1000 || merged.Length != 250 || merged.WasteBytes != 50 || merged.Heat != indexHeatHot {
		t.Errorf("coalesced request = %+v, want start 1000 len 250 waste 50 hot", merged)
	}
	if !reflect.DeepEqual(merged.Names, []string{"cold-a", "hot-a"}) {
		t.Errorf("coalesced names = %v, want [cold-a hot-a]", merged.Names)
	}
	critical := plan.Requests[0]
	if critical.Length != 600 || critical.WasteBytes != 0 {
		t.Errorf("overlap merge = %+v, want len 600 waste 0 (union, not sum)", critical)
	}
	// Totals: 600 + 10 + 250 + 100 = 960, waste 50, useful 910.
	if plan.TotalBytes != 960 || plan.WasteBytes != 50 || plan.UsefulBytes != 910 {
		t.Errorf("totals = total %d waste %d useful %d, want 960/50/910",
			plan.TotalBytes, plan.WasteBytes, plan.UsefulBytes)
	}
	if plan.InputRanges != len(ranges) || plan.DroppedRanges != 3 || plan.DroppedRequests != 0 {
		t.Errorf("input/dropped = %d/%d ranges, %d requests; want %d/3, 0",
			plan.InputRanges, plan.DroppedRanges, plan.DroppedRequests, len(ranges))
	}

	// Gap exactly at threshold merges; one byte over does not.
	at := planIndexUsageFetches([]indexWantedRange{
		{URL: "u", Start: 0, Length: 10, Name: "a"},
		{URL: "u", Start: 60, Length: 10, Name: "b"}, // gap 50
	}, indexUsageFetchOptions{GapThreshold: 50})
	if at.RequestCount != 1 || at.WasteBytes != 50 {
		t.Errorf("gap == threshold: %+v, want 1 request waste 50", at)
	}
	over := planIndexUsageFetches([]indexWantedRange{
		{URL: "u", Start: 0, Length: 10, Name: "a"},
		{URL: "u", Start: 61, Length: 10, Name: "b"}, // gap 51
	}, indexUsageFetchOptions{GapThreshold: 50})
	if over.RequestCount != 2 || over.WasteBytes != 0 {
		t.Errorf("gap > threshold: %+v, want 2 requests waste 0", over)
	}
	// Different URLs never merge, however close.
	two := planIndexUsageFetches([]indexWantedRange{
		{URL: "u1", Start: 0, Length: 10, Name: "a"},
		{URL: "u2", Start: 10, Length: 10, Name: "b"},
	}, indexUsageFetchOptions{GapThreshold: 1 << 20})
	if two.RequestCount != 2 {
		t.Errorf("different URLs merged: %+v", two)
	}
	// Priority orders within a heat tier, ahead of start.
	prio := planIndexUsageFetches([]indexWantedRange{
		{URL: "u", Start: 0, Length: 10, Heat: indexHeatHot, Priority: 1, Name: "low"},
		{URL: "u", Start: 1000, Length: 10, Heat: indexHeatHot, Priority: 9, Name: "high"},
	}, indexUsageFetchOptions{})
	if prio.Requests[0].Names[0] != "high" {
		t.Errorf("priority order = %+v, want high first", prio.Requests)
	}
}

func TestPlanIndexFetchesBudget(t *testing.T) {
	ranges := []indexWantedRange{
		{URL: "u", Start: 0, Length: 400, Heat: indexHeatCritical, Name: "critical"},
		{URL: "u", Start: 1000, Length: 400, Heat: indexHeatHot, Name: "hot"},
		{URL: "u", Start: 2000, Length: 400, Heat: indexHeatCold, Name: "cold"},
	}
	plan := planIndexUsageFetches(ranges, indexUsageFetchOptions{BudgetBytes: 800})
	if plan.RequestCount != 2 || plan.TotalBytes != 800 {
		t.Fatalf("budget 800: %+v, want critical+hot, 800 bytes", plan)
	}
	if plan.Requests[0].Names[0] != "critical" || plan.Requests[1].Names[0] != "hot" {
		t.Errorf("budget kept wrong requests: %+v", plan.Requests)
	}
	if plan.DroppedRequests != 1 || plan.DroppedRanges != 1 || plan.DroppedBytes != 400 {
		t.Errorf("dropped = %d req/%d ranges/%d bytes, want 1/1/400",
			plan.DroppedRequests, plan.DroppedRanges, plan.DroppedBytes)
	}

	// A request too big for the remaining budget is skipped, and a
	// smaller later one still fills it (no head-of-line blocking).
	skip := planIndexUsageFetches([]indexWantedRange{
		{URL: "u", Start: 0, Length: 900, Heat: indexHeatCritical, Name: "huge"},
		{URL: "u", Start: 2000, Length: 100, Heat: indexHeatCold, Name: "small"},
	}, indexUsageFetchOptions{BudgetBytes: 500})
	if skip.RequestCount != 1 || skip.Requests[0].Names[0] != "small" || skip.DroppedBytes != 900 {
		t.Errorf("skip-oversize plan = %+v, want only small, 900 dropped", skip)
	}

	// Waste counts against the budget: coalescing two 100-byte ranges
	// over a 50-byte gap costs 250, so a 240 budget drops it.
	wasteful := planIndexUsageFetches([]indexWantedRange{
		{URL: "u", Start: 0, Length: 100, Heat: indexHeatHot, Name: "a"},
		{URL: "u", Start: 150, Length: 100, Heat: indexHeatHot, Name: "b"},
	}, indexUsageFetchOptions{GapThreshold: 50, BudgetBytes: 240})
	if wasteful.RequestCount != 0 || wasteful.DroppedBytes != 250 || wasteful.DroppedRanges != 2 {
		t.Errorf("waste-vs-budget plan = %+v, want dropped 250 bytes / 2 ranges", wasteful)
	}

	// Zero budget means unlimited.
	all := planIndexUsageFetches(ranges, indexUsageFetchOptions{})
	if all.RequestCount != 3 || all.TotalBytes != 1200 || all.DroppedRequests != 0 {
		t.Errorf("unlimited plan = %+v, want 3 requests 1200 bytes", all)
	}
	// Empty input is an empty plan.
	if empty := planIndexUsageFetches(nil, indexUsageFetchOptions{BudgetBytes: 10}); empty.RequestCount != 0 || empty.TotalBytes != 0 {
		t.Errorf("empty plan = %+v", empty)
	}
}

func TestIndexRecordRouteTopicTransitions(t *testing.T) {
	s := newIndexUseStats()
	now := time.Unix(1_700_000_000, 0)
	// Topic labels normalise: case/whitespace variants share stats.
	s.recordRouteAt([][]int{{1, 2}, {7, 8}, {3}}, "  Código  Go ", now)
	s.recordRouteAt([][]int{{1, 5}, {7, 9}, {3}}, "código go", now)
	s.recordRouteAt([][]int{{2}, {}, {4}}, "", now) // empty layer breaks transitions

	if got := s.Transitions[indexExpertKey(0, 1)][7]; got != 2 {
		t.Errorf("transition L0.E1->L1.E7 = %d, want 2", got)
	}
	if got := s.Transitions[indexExpertKey(1, 7)][3]; got != 2 {
		t.Errorf("transition L1.E7->L2.E3 = %d, want 2", got)
	}
	if got := s.Transitions[indexExpertKey(0, 2)][4]; got != 0 {
		t.Errorf("transition across empty layer = %d, want 0", got)
	}
	if got := s.Topics["código go"][indexExpertKey(1, 7)]; got != 2 {
		t.Errorf("topic count L1.E7 = %d, want 2", got)
	}
	if got := s.TopicLayerRoutings["código go"][1]; got != 2 {
		t.Errorf("topic routings L1 = %d, want 2", got)
	}
	if got := s.LayerRoutings[0]; got != 3 {
		t.Errorf("layer routings L0 = %d, want 3", got)
	}
	if got := indexTopicKey("  A   B\tC "); got != "a b c" {
		t.Errorf("indexTopicKey = %q, want %q", got, "a b c")
	}
}

func TestIndexPredictNextLayer(t *testing.T) {
	s := newIndexUseStats()
	now := time.Unix(1_700_000_000, 0)
	// L0.E1 is always followed by L1.E7 (+ a rotating companion);
	// under topic "legal", L1.E9 fires instead.
	for i := 0; i < 20; i++ {
		s.recordRouteAt([][]int{{1}, {7, 10 + i%5}}, "codigo", now)
	}
	for i := 0; i < 20; i++ {
		s.recordRouteAt([][]int{{2}, {9, 20 + i%5}}, "legal", now)
	}

	preds := s.predictNextLayer(0, []int{1}, "codigo",
		indexPredictOptions{TopN: 3, NumExperts: 32, TopK: 2})
	if len(preds) != 3 {
		t.Fatalf("top-N preds = %d, want 3", len(preds))
	}
	if preds[0].Expert != 7 || preds[0].Layer != 1 {
		t.Errorf("top prediction = L%d.E%d, want L1.E7 (%+v)", preds[0].Layer, preds[0].Expert, preds)
	}
	if preds[0].Transition < 0.99 || preds[0].Topic < 0.99 {
		t.Errorf("E7 components transition/topic = %.2f/%.2f, want ~1",
			preds[0].Transition, preds[0].Topic)
	}
	if preds[0].Prob <= preds[1].Prob || preds[0].Prob > 0.99 {
		t.Errorf("E7 prob = %.3f, want highest and <= 0.99", preds[0].Prob)
	}

	// Same history, other topic + other previous expert: E9 wins.
	legal := s.predictNextLayer(0, []int{2}, "legal",
		indexPredictOptions{TopN: 1, NumExperts: 32, TopK: 2})
	if len(legal) != 1 || legal[0].Expert != 9 {
		t.Errorf("legal top prediction = %+v, want E9", legal)
	}

	// Calibration: probabilities over the whole universe sum to ~TopK.
	all := s.predictNextLayer(0, []int{1}, "codigo",
		indexPredictOptions{NumExperts: 32, TopK: 2})
	if len(all) != 32 {
		t.Fatalf("universe preds = %d, want 32", len(all))
	}
	var sum float64
	for _, p := range all {
		sum += p.Prob
	}
	if sum < 1.8 || sum > 2.01 {
		t.Errorf("calibrated prob sum = %.3f, want ~2 (TopK, cap slack)", sum)
	}
	// Unseen experts get a small prior, not zero, and rank last.
	last := all[len(all)-1]
	if last.Prob <= 0 || last.History <= 0 {
		t.Errorf("unseen expert prob/history = %.4f/%.4f, want > 0", last.Prob, last.History)
	}

	// No stats at all: uniform prior over the universe.
	empty := newIndexUseStats().predictNextLayer(0, []int{1}, "",
		indexPredictOptions{NumExperts: 8, TopK: 2})
	if len(empty) != 8 {
		t.Fatalf("empty-stats preds = %d, want 8", len(empty))
	}
	for _, p := range empty {
		if p.Prob < 0.24 || p.Prob > 0.26 {
			t.Errorf("empty-stats prob = %.3f, want ~0.25 (TopK/NumExperts)", p.Prob)
		}
	}
}

func TestDecideIndexDownloadsEV(t *testing.T) {
	preds := []indexExpertPrediction{
		{Layer: 1, Expert: 7, Prob: 0.9},  // likely, small: download
		{Layer: 1, Expert: 8, Prob: 0.05}, // unlikely, huge: no
		{Layer: 1, Expert: 9, Prob: 0.9},  // likely but already cached
		{Layer: 1, Expert: 10, Prob: 0.01},
	}
	sizes := map[int]int64{7: 1 << 20, 8: 200 << 20, 9: 0, 10: 1 << 20}
	sizeOf := func(layer, expert int) int64 { return sizes[expert] }

	d := decideIndexDownloads(preds, sizeOf, indexEVOptions{
		BandwidthBytesPerSec: 10 << 20, StallSeconds: 2, MinProb: 0.02,
	})
	if !d[0].Download || d[0].ExpectedValue <= 0 {
		t.Errorf("likely small expert: %+v, want download EV>0", d[0])
	}
	if d[1].Download || d[1].ExpectedValue >= 0 {
		t.Errorf("unlikely huge expert: %+v, want no download EV<0", d[1])
	}
	if d[2].Download {
		t.Errorf("cached expert: %+v, want no download", d[2])
	}
	if d[3].Download || d[3].Reason != "below min probability" {
		t.Errorf("below-min-prob expert: %+v", d[3])
	}
	// EV arithmetic: p*stall - (1-p)*transfer*waste.
	wantEV := 0.9*2 - 0.1*(float64(1<<20)/float64(10<<20))
	if diff := d[0].ExpectedValue - wantEV; diff < -1e-9 || diff > 1e-9 {
		t.Errorf("EV = %.6f, want %.6f", d[0].ExpectedValue, wantEV)
	}

	// Deadline: a download that cannot arrive in time saves only a
	// fraction of the stall, which can flip the decision.
	slow := []indexExpertPrediction{{Layer: 1, Expert: 7, Prob: 0.5}}
	big := func(layer, expert int) int64 { return 100 << 20 } // 10s at 10MiB/s
	noDeadline := decideIndexDownloads(slow, big, indexEVOptions{
		BandwidthBytesPerSec: 10 << 20, StallSeconds: 30,
	})
	deadline := decideIndexDownloads(slow, big, indexEVOptions{
		BandwidthBytesPerSec: 10 << 20, StallSeconds: 30, DeadlineSeconds: 1,
	})
	if !noDeadline[0].Download {
		t.Errorf("no-deadline: %+v, want download", noDeadline[0])
	}
	if deadline[0].Download {
		t.Errorf("tight deadline: %+v, want no download (saving scaled)", deadline[0])
	}

	// Budget goes by EV density: the small expert fits, the big
	// equally-likely one is dropped, order of results is preserved.
	two := []indexExpertPrediction{
		{Layer: 1, Expert: 8, Prob: 0.9},
		{Layer: 1, Expert: 7, Prob: 0.9},
	}
	budgetSizes := map[int]int64{7: 1 << 20, 8: 50 << 20}
	bd := decideIndexDownloads(two, func(l, e int) int64 { return budgetSizes[e] },
		indexEVOptions{BandwidthBytesPerSec: 10 << 20, StallSeconds: 60, BudgetBytes: 10 << 20})
	if bd[0].Download || bd[0].Reason != "over budget" {
		t.Errorf("big expert under budget: %+v, want dropped", bd[0])
	}
	if !bd[1].Download {
		t.Errorf("small expert under budget: %+v, want download", bd[1])
	}
}
