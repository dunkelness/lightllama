package main

// Default-on adaptive deep index: kill switch, RAM/model
// adaptation, 200 MiB ceiling, useful-bytes-only route profile,
// synthetic-trace benefit (recall / wasted bytes), no output
// change, stats Transitions wiring and the cut Prob feedback.

import (
	"math/rand"
	"strings"
	"testing"
)

func deepRouteCfg() deepIndexConfig {
	return deepIndexConfigFrom(func(string) string { return "" })
}

func TestDeepIndexDefaultAdaptiveBudget(t *testing.T) {
	idx := deepSyntheticMoE(40, 256, 248320, 144*3640)
	cfg := deepRouteCfg()
	if !cfg.Enabled || cfg.BudgetBytes != deepIndexMaxBudgetBytes {
		t.Fatalf("default cfg=%+v", cfg)
	}
	// Route profile: only route-fed components enabled.
	if cfg.TokenBuckets != 0 || cfg.Coact || cfg.Rows || cfg.AllRows || cfg.Blocks || cfg.PlanCache || !cfg.Persist {
		t.Fatalf("route profile allocates unconnected components: %+v", cfg)
	}
	// RAM adaptation: RAM/32 cap, never above the 200 MiB ceiling.
	for _, c := range []struct {
		ram    int64
		budget int64
	}{
		{0, deepIndexMaxBudgetBytes},        // unknown RAM: ceiling
		{16 << 30, deepIndexMaxBudgetBytes}, // Santos Mac mini class
		{6 << 30, 192 << 20},                // this VM class
		{2 << 30, 64 << 20},                 // small machine
		{512 << 20, 16 << 20},               // tiny machine degrades
		{64 << 20, 2 << 20},                 // floor path (RAM/32 = 2 MiB)
		{1 << 40, deepIndexMaxBudgetBytes},  // huge RAM still capped
	} {
		got, _ := adaptDeepIndexConfig(idx, cfg, c.ram)
		if !got.Enabled || got.BudgetBytes != c.budget {
			t.Errorf("ram=%d budget=%d want %d enabled=%v", c.ram, got.BudgetBytes, c.budget, got.Enabled)
		}
	}
	// Explicit smaller budget is never raised by adaptation.
	small := cfg
	small.BudgetBytes = 16 << 20
	if got, _ := adaptDeepIndexConfig(idx, small, 16<<30); got.BudgetBytes != 16<<20 {
		t.Errorf("explicit budget raised: %d", got.BudgetBytes)
	}
	// Dense model: adaptive default disables (nothing route-fed to
	// earn bytes); explicit library materialisation re-enables.
	dense := deepSyntheticDense(40, 200000, 144*466000)
	if got, note := adaptDeepIndexConfig(dense, cfg, 16<<30); got.Enabled ||
		!strings.Contains(note, "dense") {
		t.Errorf("dense adapt enabled=%v note=%q", got.Enabled, note)
	}
	lib := cfg
	lib.Blocks = true
	if got, _ := adaptDeepIndexConfig(dense, lib, 16<<30); !got.Enabled {
		t.Error("dense + explicit BLOCKS should stay enabled")
	}
	// Kill switch survives adaptation untouched.
	off := deepIndexConfigFrom(func(k string) string {
		if k == "LIGHTLLAMA_DEEP_INDEX" {
			return "0"
		}
		return ""
	})
	if got, _ := adaptDeepIndexConfig(idx, off, 16<<30); got.Enabled {
		t.Error("adaptation resurrected kill-switched deep index")
	}
}

func TestDeepIndexRouteProfileUsefulBytesOnly(t *testing.T) {
	idx := deepSyntheticMoE(40, 256, 248320, 144*3640) // Qwen-like
	cfg, _ := adaptDeepIndexConfig(idx, deepRouteCfg(), 16<<30)
	d, rep := buildDeepIndex(idx, cfg)
	if d == nil {
		t.Fatalf("not built: %s", rep.Reason)
	}
	defer d.Disable()
	t.Logf("route profile qwen-like:\n%s", rep)
	if rep.Bytes > deepIndexMaxBudgetBytes || rep.BudgetBytes > deepIndexMaxBudgetBytes {
		t.Fatalf("over ceiling: bytes=%d budget=%d", rep.Bytes, rep.BudgetBytes)
	}
	// Useful bytes only: every charged component feeds the route,
	// and the total is far below the ceiling (no padding/filler —
	// the old opt-in profile spent ~45 MiB on block heat alone).
	useful := map[string]bool{
		"fire+geometry": true, "transitions": true, "persistence": true,
		"topics": true, "learn": true, "conversation": true,
	}
	for _, c := range rep.Components {
		if !useful[c.Name] {
			t.Errorf("useless component charged: %s %d B", c.Name, c.Bytes)
		}
		if c.Bytes <= 0 {
			t.Errorf("component %s charged %d B", c.Name, c.Bytes)
		}
	}
	if rep.Bytes > 32<<20 {
		t.Errorf("route profile bytes=%d, want useful-only (<=32 MiB on qwen-like)", rep.Bytes)
	}
	// Skipped list names the zero-byte components.
	joined := strings.Join(rep.Skipped, "\n")
	for _, want := range []string{"coactivation: 0 B", "token: 0 B", "rows: 0 B", "blocks: 0 B", "plans: 0 B"} {
		if !strings.Contains(joined, want) {
			t.Errorf("skipped missing %q:\n%s", want, joined)
		}
	}
	// Nothing unconnected was allocated.
	if d.tokenFire != nil || len(d.blockTables) != 0 || len(d.rowTables) != 0 || d.planCap != 0 {
		t.Error("unconnected allocation present")
	}
	for i, l := range d.layers {
		if l.Coact != nil || l.Persist == nil || (i > 0 && l.Trans == nil) {
			t.Fatal("layer matrices wrong: coact must be nil, trans+persist present")
		}
	}
	if est := estimateDeepIndexReport(idx, cfg); est.Bytes != rep.Bytes {
		t.Errorf("estimate %d != build %d", est.Bytes, rep.Bytes)
	}
	// Hard cap: an absurd configured budget clamps to 200 MiB.
	huge := cfg
	huge.BudgetBytes = 1 << 40
	d2, rep2 := buildDeepIndex(idx, huge)
	if d2 == nil || rep2.BudgetBytes != deepIndexMaxBudgetBytes || rep2.Bytes > deepIndexMaxBudgetBytes {
		t.Fatalf("cap: rep=%+v", rep2)
	}
	d2.Disable()
	// Tight adaptive budget degrades, never exceeds.
	tight, _ := adaptDeepIndexConfig(idx, deepRouteCfg(), 512<<20) // 16 MiB
	d3, rep3 := buildDeepIndex(idx, tight)
	if rep3.Bytes > tight.BudgetBytes {
		t.Errorf("tight budget exceeded: %d > %d", rep3.Bytes, tight.BudgetBytes)
	}
	if d3 != nil {
		d3.Disable()
	}
}

// Synthetic trace with the structure the route profile is built
// for: expert clusters persist across tokens, shift occasionally,
// and depend on topic/conversation. Prequential evaluation: predict
// each layer from prev-layer + prev-token + topic + conversation
// before recording the token. Baseline is the same deep index
// without persistence/topic/conversation evidence (fire+transitions
// only), so the delta is the measured benefit of the route-fed
// components — recall@k up, wasted prefetch bytes down.
func TestDeepIndexSyntheticTraceBenefit(t *testing.T) {
	const layers, experts, topK = 4, 64, 4
	idx := deepSyntheticMoE(layers, experts, 2000, 144*228)
	routeCfg := deepRouteCfg()
	route, rep := buildDeepIndex(idx, routeCfg)
	if route == nil {
		t.Fatalf("route deep not built: %s", rep.Reason)
	}
	baseCfg := routeCfg
	baseCfg.Persist = false
	baseCfg.Topics = 0
	base, _ := buildDeepIndex(idx, baseCfg)
	if base == nil {
		t.Fatal("baseline deep not built")
	}
	expertBytes := int64(3 * 144 * 228)
	rng := rand.New(rand.NewSource(7))
	// Cluster base per layer; topic selects the half, persistence
	// keeps it, occasional drift moves it.
	base0 := make([]int, layers)
	for l := range base0 {
		base0[l] = l * 4
	}
	var prevRoute map[int][]int
	var hitsRoute, hitsBase, actual int
	var wastedRoute, wastedBase int64
	const tokens = 600
	for tok := 0; tok < tokens; tok++ {
		topic, half := "chat", 0
		if rng.Intn(2) == 0 {
			topic, half = "code", experts/2
		}
		routeNow := map[int][]int{}
		for l := 0; l < layers; l++ {
			if rng.Float64() < 0.15 { // drift
				base0[l] = (base0[l] + 8) % (experts / 2)
			}
			var es []int
			for j := 0; j < topK; j++ {
				es = append(es, half+(base0[l]+j)%(experts/2))
			}
			routeNow[l] = es
		}
		if tok >= 100 { // warm-up excluded from scoring
			for l := 0; l < layers; l++ {
				var prevLayer []int
				if l > 0 {
					prevLayer = routeNow[l-1]
				}
				actualSet := map[int]bool{}
				for _, e := range routeNow[l] {
					actualSet[e] = true
				}
				actual += topK
				preds := route.predictExperts(l, deepPredictContext{
					PrevExperts: prevLayer, PrevTokenExperts: prevRoute[l],
					Topic: topic, Conversation: "s1", TokenID: -1}, topK)
				for _, pr := range preds {
					if actualSet[pr.Expert] {
						hitsRoute++
					} else {
						wastedRoute += expertBytes
					}
				}
				predsB := base.predictExperts(l, deepPredictContext{
					PrevExperts: prevLayer, TokenID: -1}, topK)
				for _, pr := range predsB {
					if actualSet[pr.Expert] {
						hitsBase++
					} else {
						wastedBase += expertBytes
					}
				}
			}
		}
		route.recordRouteCtx(routeNow, prevRoute, topic, "s1", -1)
		base.recordRouteCtx(routeNow, prevRoute, "", "", -1)
		prevRoute = routeNow
	}
	recallRoute := float64(hitsRoute) / float64(actual)
	recallBase := float64(hitsBase) / float64(actual)
	t.Logf("synthetic trace: recall route=%.3f baseline=%.3f wasted route=%d baseline=%d bytes",
		recallRoute, recallBase, wastedRoute, wastedBase)
	if recallRoute < recallBase+0.10 {
		t.Errorf("route recall %.3f not >= baseline %.3f + 0.10", recallRoute, recallBase)
	}
	if wastedRoute >= wastedBase {
		t.Errorf("wasted bytes route=%d baseline=%d, want route < baseline", wastedRoute, wastedBase)
	}
}

// Deep evidence is a policy hint: recording/predicting must not
// mutate the routed choices (model output) or the counts it reads.
func TestDeepIndexNoOutputChange(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	t.Setenv("LIGHTLLAMA_DEEP_INDEX", "")
	set := modelIndexFixtureSet(t)
	w := attachModelIndex(set)
	if w == nil {
		t.Fatal("attach failed")
	}
	w.beginGeneration([]ChatMessage{{Role: "user", Content: "Escribe una función en Python"}})
	if w.deep == nil {
		t.Fatalf("deep not built: %q", w.deepNote)
	}
	choices := []ExpertChoice{{Expert: 1}, {Expert: 3}}
	orig := append([]ExpertChoice(nil), choices...)
	for token := 0; token < 20; token++ {
		set.recordIndexChoices(0, choices)
		set.recordIndexChoices(1, []ExpertChoice{{Expert: 2}})
		_ = set.predictNextExperts(0, choices, 3, nil)
		_ = set.evFilterExperts(1, set.predictNextExperts(0, choices, 3, nil), 2)
	}
	for i := range choices {
		if choices[i] != orig[i] {
			t.Fatalf("choices mutated: %v want %v", choices, orig)
		}
	}
	// Prediction is read-only over deep counts.
	var fireBefore uint64
	for _, l := range w.deep.layers {
		for _, f := range l.Fire {
			fireBefore += uint64(f)
		}
	}
	_ = set.predictNextExperts(0, choices, 3, nil)
	var fireAfter uint64
	for _, l := range w.deep.layers {
		for _, f := range l.Fire {
			fireAfter += uint64(f)
		}
	}
	if fireBefore != fireAfter {
		t.Errorf("predict mutated fire counts %d -> %d", fireBefore, fireAfter)
	}
	// No Prob feedback: predictions are not written back into the
	// index learned layer.
	for _, e := range w.idx.Entries {
		if e.Prob != 0 {
			t.Fatalf("Prob feedback written: entry %s expert %d prob %v", e.Name, e.Expert, e.Prob)
		}
	}
}

// Audit bug: stats.Transitions stayed empty because the wiring
// recorded per layer with recordWithTopic. It must now fill from
// consecutive-layer routings, with no spurious wrap transition.
func TestIndexWiringStatsTransitionsRecorded(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	set := modelIndexFixtureSet(t)
	w := attachModelIndex(set)
	if w == nil || w.stats == nil {
		t.Fatal("attach/stats failed")
	}
	w.beginGeneration([]ChatMessage{{Role: "user", Content: "hola"}})
	for token := 0; token < 5; token++ {
		set.recordIndexChoices(0, []ExpertChoice{{Expert: 1}})
		set.recordIndexChoices(1, []ExpertChoice{{Expert: 2}, {Expert: 3}})
	}
	tr := w.stats.Transitions[indexExpertKey(0, 1)]
	if tr[2] != 5 || tr[3] != 5 {
		t.Fatalf("transitions L0.E1=%v want {2:5 3:5}", tr)
	}
	if got := w.stats.Transitions[indexExpertKey(1, 2)]; len(got) != 0 {
		t.Fatalf("spurious wrap transition from layer1: %v", got)
	}
	// Counts were not double-recorded by the transition fix.
	if got := w.stats.count(0, 1); got != 5 {
		t.Fatalf("count L0.E1=%d want 5", got)
	}
	// Prev-prev token routing is threaded for the ml context.
	if got := w.prevPrevTokenLay[1]; len(got) != 2 || got[0] != 2 {
		t.Fatalf("prevPrevTokenLay[1]=%v", got)
	}
	ctx := w.mlContextFor(1, 2, nil, nil)
	if len(ctx.PrevPrevToken) != 2 || ctx.TokenKnown {
		t.Fatalf("mlContext prevPrev=%v tokenKnown=%v", ctx.PrevPrevToken, ctx.TokenKnown)
	}
}

// Regression: a MoE index whose stacked routed tensors have no
// per-expert sub-entries (expansion cap, non-tiling geometry, or an
// index saved before expansion) must still census as routed, so the
// default-on deep index builds instead of reporting deep=off as if
// the model were dense. With sub-entries present, stacked tensors
// must not double-count expert bytes.
func TestDeepIndexStackedRoutedWithoutSubEntries(t *testing.T) {
	const layers, experts, partBytes = 4, 16, 144 * 228
	full := deepSyntheticMoE(layers, experts, 2000, partBytes)
	for i := range full.Entries {
		if full.Entries[i].Class == tensorClassExpertRoute && full.Entries[i].Expert == -1 {
			full.Entries[i].Dims = []uint64{512, 256, experts}
		}
	}
	// Sub-entries present: bytes counted once (3 parts), not twice.
	sh := censusDeepShape(full)
	if !sh.routed || len(sh.layerNums) != layers || sh.experts[0] != experts ||
		sh.expertBytes[0][0] != 3*partBytes {
		t.Fatalf("with sub-entries: routed=%v layers=%v experts=%v bytes=%d",
			sh.routed, sh.layerNums, sh.experts, sh.expertBytes[0][0])
	}
	// Strip every sub-entry: same census from stacked tensors alone.
	stackedOnly := &modelIndex{Version: 1, ModelName: "stacked-moe",
		Shards: full.Shards}
	for _, e := range full.Entries {
		if e.Expert < 0 {
			stackedOnly.Entries = append(stackedOnly.Entries, e)
		}
	}
	sh = censusDeepShape(stackedOnly)
	if !sh.routed || len(sh.layerNums) != layers || sh.experts[0] != experts ||
		sh.expertBytes[0][0] != 3*partBytes {
		t.Fatalf("stacked only: routed=%v layers=%v experts=%v bytes=%v",
			sh.routed, sh.layerNums, sh.experts, sh.expertBytes)
	}
	cfg, note := adaptDeepIndexConfig(stackedOnly, deepRouteCfg(), 16<<30)
	if !cfg.Enabled {
		t.Fatalf("stacked MoE adapted to deep off: %q", note)
	}
	d, rep := buildDeepIndex(stackedOnly, cfg)
	if d == nil {
		t.Fatalf("stacked MoE deep not built: %s", rep.Reason)
	}
	defer d.Disable()
	if len(d.layers) != layers || d.layers[0].Experts != experts {
		t.Fatalf("deep layers=%d experts=%v", len(d.layers), d.layers[0].Experts)
	}
	// Visible pre-generation state: default-on pending, never off.
	t.Setenv("LIGHTLLAMA_DEEP_INDEX", "")
	w := &indexWiring{idx: stackedOnly, ml: &indexMLState{}}
	if s := w.routeStatus(); !strings.Contains(s, "deep=default-on,pending") ||
		strings.Contains(s, "deep=off") {
		t.Fatalf("pre-generation MoE route status=%q", s)
	}
	// Dense stays honestly off, with the dense reason.
	wDense := &indexWiring{idx: deepSyntheticDense(2, 2000, 144*4660), ml: &indexMLState{}}
	if s := wDense.routeStatus(); !strings.Contains(s, "deep=off(dense model") {
		t.Fatalf("dense route status=%q", s)
	}
	// ensureOptIns (session open) makes it actual: deep=on + bytes.
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	w.model = Model{Name: "stacked-moe"}
	w.ensureOptIns()
	if w.deep == nil {
		t.Fatalf("ensureOptIns did not build deep: %q", w.deepNote)
	}
	if s := w.routeStatus(); !strings.Contains(s, "deep=on bytes=") {
		t.Fatalf("post-ensure route status=%q", s)
	}
}
