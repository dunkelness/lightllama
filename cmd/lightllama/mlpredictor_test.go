package main

// Online ML predictor fixtures (mlpredictor.go / mlpredictor_plan.go).
// Synthetic routing with known ground truth per feature family
// (topic, conversation, token, transition, persistence); accuracy,
// EV decisions, retention/eviction, waste metrics and continuous
// persistence are measured on the fixture, not asserted.

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func mlChoices(ids ...int) []ExpertChoice {
	out := make([]ExpertChoice, len(ids))
	for i, id := range ids {
		out[i] = ExpertChoice{Expert: id, Weight: 1}
	}
	return out
}

func mlTopSet(preds []predictedExpert, n int) map[int]bool {
	out := map[int]bool{}
	for i := 0; i < n && i < len(preds); i++ {
		out[preds[i].Expert] = true
	}
	return out
}

// Each feature family must be learnable online from routing alone:
// alternating two regimes that differ only in that feature, the
// predictor must separate them.
func TestMLPredictorLearnsContextFeatures(t *testing.T) {
	cases := []struct {
		name string
		ctxA mlContext
		setA []int
		ctxB mlContext
		setB []int
	}{
		{
			name: "topic",
			ctxA: mlContext{Layer: 3, Topic: "code"}, setA: []int{1, 2},
			ctxB: mlContext{Layer: 3, Topic: "legal"}, setB: []int{5, 6},
		},
		{
			name: "conversation",
			ctxA: mlContext{Layer: 3, Conversation: "chat-a"}, setA: []int{3, 4},
			ctxB: mlContext{Layer: 3, Conversation: "chat-b"}, setB: []int{7, 8},
		},
		{
			name: "token",
			ctxA: mlContext{Layer: 3, TokenID: 100, TokenKnown: true}, setA: []int{9, 10},
			ctxB: mlContext{Layer: 3, TokenID: 200, TokenKnown: true}, setB: []int{11, 12},
		},
		{
			name: "transition",
			ctxA: mlContext{Layer: 3, PrevLayer: mlChoices(0)}, setA: []int{1, 2},
			ctxB: mlContext{Layer: 3, PrevLayer: mlChoices(3)}, setB: []int{4, 5},
		},
		{
			name: "prev_token",
			ctxA: mlContext{Layer: 3, PrevToken: mlChoices(1, 2)}, setA: []int{1, 2},
			ctxB: mlContext{Layer: 3, PrevToken: mlChoices(5, 6)}, setB: []int{5, 6},
		},
		{
			name: "layer",
			ctxA: mlContext{Layer: 3}, setA: []int{1, 2},
			ctxB: mlContext{Layer: 4}, setB: []int{5, 6},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := newMLPredictor(mlPredictorConfig{NumExperts: 32, TopK: 2})
			for i := 0; i < 300; i++ {
				m.observe(tc.ctxA, mlChoices(tc.setA...))
				m.observe(tc.ctxB, mlChoices(tc.setB...))
			}
			for _, tc2 := range []struct {
				ctx mlContext
				set []int
			}{{tc.ctxA, tc.setA}, {tc.ctxB, tc.setB}} {
				preds := m.predict(tc2.ctx, 0)
				top := mlTopSet(preds, 2)
				for _, e := range tc2.set {
					if !top[e] {
						t.Fatalf("top2=%v, want set %v (preds[:4]=%+v)", top, tc2.set, preds[:4])
					}
				}
				sum := 0.0
				for _, pe := range preds {
					sum += pe.Prob
					if pe.Cold {
						t.Fatalf("trained layer still cold: %+v", pe)
					}
				}
				if sum < 1.9 || sum > 2.1 {
					t.Fatalf("calibrated prob sum=%.3f, want ~topK=2", sum)
				}
				t.Logf("%s top=%d p=%.3f second p=%.3f sum=%.3f", tc.name, preds[0].Expert, preds[0].Prob, preds[1].Prob, sum)
				if preds[0].Prob < 0.5 {
					t.Fatalf("top prob=%.3f, want confident after 300 obs/regime", preds[0].Prob)
				}
			}
		})
	}
}

// Sampled-negative training (for very wide layers) still learns the
// ranking, even though raw probabilities bias upward.
func TestMLPredictorNegativeSamplingLearns(t *testing.T) {
	m := newMLPredictor(mlPredictorConfig{NumExperts: 256, TopK: 2, NegativeSamples: 8})
	ctx := mlContext{Layer: 1, Topic: "code"}
	for i := 0; i < 400; i++ {
		m.observe(ctx, mlChoices(1, 2))
	}
	p1, _ := m.prob(ctx, 1)
	p20, _ := m.prob(ctx, 20)
	if p1 <= p20 {
		t.Fatalf("sampled training: p(1)=%.4f <= p(20)=%.4f", p1, p20)
	}
	if top := mlTopSet(m.predict(ctx, 2), 2); !top[1] || !top[2] {
		t.Fatalf("sampled training top2=%v want {1,2}", top)
	}
}

// Cold layers: uniform prior, flagged, and downloads refused without
// an explicit speculation budget — near-random bytes never queue
// ahead of demand.
func TestMLPredictorColdAndDownloadEV(t *testing.T) {
	m := newMLPredictor(mlPredictorConfig{NumExperts: 32, TopK: 2})
	ctx := mlContext{Layer: 2, Topic: "code"}
	preds := m.predict(ctx, 0)
	if len(preds) != 32 || !preds[0].Cold {
		t.Fatalf("cold predict len=%d cold=%v", len(preds), preds[0].Cold)
	}
	if preds[0].Prob < 0.05 || preds[0].Prob > 0.08 {
		t.Fatalf("cold prob=%.3f want topK/32=0.0625", preds[0].Prob)
	}
	cands := []mlDownloadCandidate{
		{Layer: 2, Expert: 1, Bytes: 1 << 20},
		{Layer: 2, Expert: 2, Bytes: 1 << 20, OnSSD: true},
	}
	plan := m.planDownloads(ctx, cands, mlDownloadBudget{BandwidthBps: 10e6, Congestion: 0.5})
	for _, d := range plan.Decisions {
		if d.Candidate.Expert == 1 && (d.Admit || d.Reason != "cold") {
			t.Fatalf("cold download admitted: %+v", d)
		}
		if d.Candidate.Expert == 2 && (!d.Admit || d.Reason != "already_ssd") {
			t.Fatalf("resident not admitted free: %+v", d)
		}
	}
	plan = m.planDownloads(ctx, cands, mlDownloadBudget{BandwidthBps: 10e6, Congestion: 0.1, AllowCold: true})
	admitted := false
	for _, d := range plan.Decisions {
		if d.Candidate.Expert == 1 && d.Admit && d.Reason == "download" {
			admitted = true
		}
	}
	if !admitted {
		t.Fatalf("explicit cold budget did not admit: %+v", plan.Decisions)
	}

	// EV pricing with caller probabilities: high-prob admitted,
	// low-prob refused, byte cap binds.
	m.observe(ctx, mlChoices(1, 2)) // no longer cold
	evCands := []mlDownloadCandidate{
		{Layer: 2, Expert: 1, Bytes: 600_000, HasProb: true, Prob: 0.9},
		{Layer: 2, Expert: 3, Bytes: 600_000, HasProb: true, Prob: 0.9},
		{Layer: 2, Expert: 4, Bytes: 600_000, HasProb: true, Prob: 0.01},
	}
	plan = m.planDownloads(ctx, evCands, mlDownloadBudget{
		BandwidthBps: 10e6, Congestion: 0.5, MinProb: 0.05, MaxBytes: 1_000_000,
	})
	byExpert := map[int]mlDownloadDecision{}
	for _, d := range plan.Decisions {
		byExpert[d.Candidate.Expert] = d
	}
	if !byExpert[1].Admit || byExpert[1].NetEVSec <= 0 {
		t.Fatalf("high-prob candidate: %+v", byExpert[1])
	}
	if byExpert[3].Admit || byExpert[3].Reason != "budget" {
		t.Fatalf("over-cap candidate: %+v", byExpert[3])
	}
	if byExpert[4].Admit || byExpert[4].Reason != "min_prob" {
		t.Fatalf("low-prob candidate: %+v", byExpert[4])
	}
	if plan.EV.AdmittedBytes != 600_000 || plan.EV.ExpectedWastedByte <= 0 {
		t.Fatalf("EV plan bytes=%d waste=%.0f", plan.EV.AdmittedBytes, plan.EV.ExpectedWastedByte)
	}
}

// Hit/waste metrics are scored against actual routing, including
// expired notes (fetched for a window that provably passed).
func TestMLPredictorMetricsHitWaste(t *testing.T) {
	m := newMLPredictor(mlPredictorConfig{NumExperts: 8, TopK: 2})
	ctx := mlContext{Layer: 1}
	m.notePrediction(ctx,
		[]predictedExpert{{Expert: 1, Prob: 0.9}, {Expert: 2, Prob: 0.1}},
		map[int]int64{1: 100, 2: 50})
	m.observe(ctx, mlChoices(1, 3))
	st := m.metricsSnapshot()
	if st.Hits != 1 || st.Predicted != 2 || st.Actual != 2 {
		t.Fatalf("hits/predicted/actual=%d/%d/%d want 1/2/2", st.Hits, st.Predicted, st.Actual)
	}
	if st.Precision() != 0.5 || st.Recall() != 0.5 {
		t.Fatalf("precision/recall=%.3f/%.3f", st.Precision(), st.Recall())
	}
	if st.Brier() < 0.009 || st.Brier() > 0.011 {
		t.Fatalf("brier=%.4f want 0.01", st.Brier())
	}
	if st.UsefulBytes != 100 || st.WastedBytes != 50 || st.DownloadHitRate() != 0.5 {
		t.Fatalf("useful/wasted/hitrate=%d/%d/%.3f", st.UsefulBytes, st.WastedBytes, st.DownloadHitRate())
	}
	// Replacing an unscored note and closing both expire as waste.
	m.notePrediction(ctx, []predictedExpert{{Expert: 4, Prob: 0.5}}, map[int]int64{4: 70})
	m.notePrediction(ctx, []predictedExpert{{Expert: 5, Prob: 0.5}}, map[int]int64{5: 30})
	if err := m.close(); err != nil {
		t.Fatal(err)
	}
	st = m.metricsSnapshot()
	if st.PendingExpired != 2 || st.WastedBytes != 150 || st.DownloadMisses != 3 {
		t.Fatalf("expired=%d wasted=%d misses=%d want 2/150/3 (%s)",
			st.PendingExpired, st.WastedBytes, st.DownloadMisses, st)
	}
	if st.WasteRatio() <= 0.5 {
		t.Fatalf("waste ratio=%.3f", st.WasteRatio())
	}
}

// Retention: probable-reuse experts keep RAM/SSD, improbable ones
// evict worst-first under budget, and regret/keep-waste are measured.
func TestMLPredictorRetentionEviction(t *testing.T) {
	m := newMLPredictor(mlPredictorConfig{NumExperts: 32, TopK: 2})
	ctx := mlContext{Layer: 2, Topic: "code"}
	for i := 0; i < 300; i++ {
		m.observe(ctx, mlChoices(1, 2))
	}
	if rp := m.reuseProb(ctx, 1, 16); rp < 0.9 {
		t.Fatalf("reuse prob frequent expert=%.3f want >0.9", rp)
	}
	if rp, rpLong := m.reuseProb(ctx, 30, 16), m.reuseProb(ctx, 30, 512); rpLong < rp {
		t.Fatalf("reuse prob not horizon-monotonic: 16tok=%.4f 512tok=%.4f", rp, rpLong)
	}

	residents := []mlResident{
		{Layer: 2, Expert: 1, Bytes: 100, InRAM: true, OnSSD: true, AgeTokens: -1},
		{Layer: 2, Expert: 2, Bytes: 100, OnSSD: true, AgeTokens: -1},
		{Layer: 2, Expert: 29, Bytes: 100, OnSSD: true, AgeTokens: -1},
		{Layer: 2, Expert: 30, Bytes: 100, InRAM: true, OnSSD: true, AgeTokens: -1},
	}
	budget := mlRetentionBudget{RAMBytes: 100, SSDBytes: 200}
	plan := m.planRetention(ctx, residents, budget)
	action := map[int]mlRetentionAction{}
	for _, d := range plan.Decisions {
		action[d.Resident.Expert] = d.Action
	}
	if action[1] != mlKeepRAM && action[1] != mlDemoteSSD {
		t.Fatalf("expert1 action=%s want RAM or SSD keep (%+v)", action[1], plan.Decisions)
	}
	if action[2] != mlPromoteRAM && action[2] != mlKeepSSD {
		t.Fatalf("expert2 action=%s want RAM or SSD keep", action[2])
	}
	if action[29] != mlEvict || action[30] != mlEvict {
		t.Fatalf("improbable actions 29=%s 30=%s want evict", action[29], action[30])
	}
	if plan.RAMKeptBytes != 100 || plan.SSDKeptBytes != 200 || plan.EvictedBytes != 200 {
		t.Fatalf("ram/ssd/evicted bytes=%d/%d/%d want 100/200/200",
			plan.RAMKeptBytes, plan.SSDKeptBytes, plan.EvictedBytes)
	}
	if len(plan.Evictions) != 2 || plan.Evictions[0].EvictRank != 0 ||
		plan.Evictions[0].ReuseProbSSD > plan.Evictions[1].ReuseProbSSD {
		t.Fatalf("evictions not worst-first: %+v", plan.Evictions)
	}

	// Measurement: RAM keep scored next observe; evicted expert
	// firing again inside the horizon is regret.
	m.noteRetentionPlan(ctx, plan, budget)
	m.observe(ctx, mlChoices(1, 30)) // 30 was evicted: regret; RAM keep (1 or 2) scored
	st := m.metricsSnapshot()
	if st.Evictions != 2 || st.EvictionRegrets != 1 || st.RegretBytes != 100 {
		t.Fatalf("evictions/regrets/bytes=%d/%d/%d want 2/1/100", st.Evictions, st.EvictionRegrets, st.RegretBytes)
	}
	if st.RAMKeeps != 1 || st.RAMKeepHits+st.RAMKeepMisses != 1 {
		t.Fatalf("ram keeps=%d hits=%d misses=%d", st.RAMKeeps, st.RAMKeepHits, st.RAMKeepMisses)
	}

	// Threshold eviction even with unlimited space, and age discount.
	strict := mlRetentionBudget{MinReuseRAM: 0.99, MinReuseSSD: 0.99}
	plan = m.planRetention(ctx, residents, strict)
	for _, d := range plan.Decisions {
		if (d.Resident.Expert == 29 || d.Resident.Expert == 30) && d.Action != mlEvict {
			t.Fatalf("strict threshold kept improbable %d: %s", d.Resident.Expert, d.Action)
		}
	}
	aged := []mlResident{
		{Layer: 2, Expert: 1, Bytes: 100, InRAM: true, OnSSD: true, AgeTokens: 100000, AgeKnown: true},
		{Layer: 2, Expert: 2, Bytes: 100, InRAM: true, OnSSD: true, AgeTokens: 0, AgeKnown: true},
	}
	plan = m.planRetention(ctx, aged, mlRetentionBudget{RAMBytes: 100, SSDBytes: 200})
	byExpert := map[int]mlRetentionDecision{}
	for _, d := range plan.Decisions {
		byExpert[d.Resident.Expert] = d
	}
	if byExpert[1].ReuseProbRAM >= byExpert[2].ReuseProbRAM {
		t.Fatalf("aged reuse %.3f >= fresh %.3f", byExpert[1].ReuseProbRAM, byExpert[2].ReuseProbRAM)
	}
	if byExpert[2].Action != mlKeepRAM {
		t.Fatalf("fresh expert action=%s want keep_ram", byExpert[2].Action)
	}
}

// Continuous persistence: count and interval triggers write without
// any shutdown hook; reload reproduces predictions; foreign/corrupt
// profiles are refused; age decays weights.
func TestMLPredictorContinuousPersistence(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "ml.json")
	now := time.Unix(1_700_000_000, 0)
	cfg := mlPredictorConfig{
		ModelKey: "model-a", NumExperts: 32, TopK: 2,
		PersistPath: path, PersistEveryObs: 10, PersistInterval: -1,
		nowFn: func() time.Time { return now },
	}
	m, err := loadMLPredictor(cfg)
	if err != nil {
		t.Fatal(err)
	}
	ctx := mlContext{Layer: 2, Topic: "code"}
	for i := 0; i < 25; i++ {
		m.observe(ctx, mlChoices(1, 2))
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("continuous persistence did not write: %v", err)
	}
	if st := m.metricsSnapshot(); st.PersistSaves < 2 || st.PersistErrors != 0 {
		t.Fatalf("saves=%d errors=%d", st.PersistSaves, st.PersistErrors)
	}
	if info, _ := os.Stat(path); info.Mode().Perm() != 0o600 {
		t.Fatalf("profile mode=%o want 600", info.Mode().Perm())
	}
	if err := m.flush(); err != nil {
		t.Fatal(err)
	}
	pBefore, _ := m.prob(ctx, 1)

	m2, err := loadMLPredictor(cfg)
	if err != nil {
		t.Fatal(err)
	}
	pAfter, cold := m2.prob(ctx, 1)
	if cold || pAfter < pBefore-0.05 || pAfter > pBefore+0.05 {
		t.Fatalf("reloaded p=%.3f before=%.3f cold=%v", pAfter, pBefore, cold)
	}
	if st := m2.metricsSnapshot(); st.Observations != 25 {
		t.Fatalf("reloaded observations=%d want 25", st.Observations)
	}
	if top := mlTopSet(m2.predict(ctx, 2), 2); !top[1] || !top[2] {
		t.Fatalf("reloaded top2=%v", top)
	}

	// Foreign model and wrong hash size are refused, not applied.
	bad := cfg
	bad.ModelKey = "model-b"
	if _, err := loadMLPredictor(bad); err == nil {
		t.Fatal("foreign model profile accepted")
	}
	bad = cfg
	bad.HashBits = 12
	if _, err := loadMLPredictor(bad); err == nil {
		t.Fatal("wrong hash_bits profile accepted")
	}
	// Missing file = fresh start; corrupt file = error.
	missing := cfg
	missing.PersistPath = filepath.Join(dir, "nope.json")
	if _, err := loadMLPredictor(missing); err != nil {
		t.Fatalf("missing profile: %v", err)
	}
	corrupt := filepath.Join(dir, "corrupt.json")
	if err := os.WriteFile(corrupt, []byte("{nope"), 0o600); err != nil {
		t.Fatal(err)
	}
	bad = cfg
	bad.PersistPath = corrupt
	if _, err := loadMLPredictor(bad); err == nil {
		t.Fatal("corrupt profile accepted")
	}

	// Interval trigger with a fake clock.
	path2 := filepath.Join(dir, "ml2.json")
	cfg2 := mlPredictorConfig{
		ModelKey: "model-a", NumExperts: 32, TopK: 2,
		PersistPath: path2, PersistEveryObs: -1, PersistInterval: time.Minute,
		nowFn: func() time.Time { return now },
	}
	m3 := newMLPredictor(cfg2)
	m3.observe(ctx, mlChoices(1, 2))
	if _, err := os.Stat(path2); !os.IsNotExist(err) {
		t.Fatalf("interval save fired early: %v", err)
	}
	now = now.Add(2 * time.Minute)
	m3.observe(ctx, mlChoices(1, 2))
	if _, err := os.Stat(path2); err != nil {
		t.Fatalf("interval save did not fire: %v", err)
	}

	// Age decay: backdate the profile 30 days, weights halve and
	// confidence moves toward uniform.
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var prof mlProfile
	if err := json.Unmarshal(data, &prof); err != nil {
		t.Fatal(err)
	}
	prof.SavedAtUnix -= 30 * 86400
	data, _ = json.Marshal(prof)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	m4, err := loadMLPredictor(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if pOld, _ := m4.prob(ctx, 1); pOld >= pBefore {
		t.Fatalf("aged profile p=%.3f, want < fresh %.3f", pOld, pBefore)
	}
}

// Integration adapters: blend with expertPredictor, observeBoth, and
// modelIndex probability/candidate/resident plumbing.
func TestMLPredictorIntegration(t *testing.T) {
	heur := newExpertPredictor()
	m := newMLPredictor(mlPredictorConfig{NumExperts: 32, TopK: 2})
	ctx := mlContext{Layer: 2, Topic: "code", PrevLayer: mlChoices(0)}
	// Cold ML: heuristic passes through unchanged.
	heur.record(2, mlChoices(1, 2))
	if got := m.predictBlended(heur, ctx, mlChoices(0), -1, 2); len(got) == 0 {
		t.Fatal("cold-ML blend returned nothing")
	}
	for i := 0; i < 200; i++ {
		m.observeBoth(heur, ctx, mlChoices(1, 2))
	}
	blended := m.predictBlended(heur, ctx, mlChoices(0), -1, 4)
	if len(blended) != 4 {
		t.Fatalf("blended len=%d want 4", len(blended))
	}
	for i := 1; i < len(blended); i++ {
		if blended[i].Prob > blended[i-1].Prob {
			t.Fatalf("blended not sorted: %+v", blended)
		}
	}
	if top := mlTopSet(blended, 2); !top[1] || !top[2] {
		t.Fatalf("blended top2=%v want {1,2}", top)
	}

	// Model index: exact bytes in, probabilities out.
	idx := &modelIndex{Entries: []indexEntry{
		{Layer: 2, Expert: 1, Class: tensorClassExpertRoute, Part: "gate", Length: 100},
		{Layer: 2, Expert: 1, Class: tensorClassExpertRoute, Part: "down", Length: 50},
		{Layer: 2, Expert: 2, Class: tensorClassExpertRoute, Part: "gate", Length: 100},
		{Layer: 2, Expert: 30, Class: tensorClassExpertRoute, Part: "gate", Length: 100},
		{Layer: 2, Expert: -1, Class: "dense", Length: 999},
	}}
	if n := m.applyToModelIndex(idx, ctx); n != 4 {
		t.Fatalf("applyToModelIndex updated %d entries want 4", n)
	}
	cands := idx.topExpertCandidates(2, 0)
	if len(cands) != 3 || cands[0].Prob < cands[len(cands)-1].Prob {
		t.Fatalf("index candidates not prob-ranked: %+v", cands)
	}
	dl := downloadCandidatesFromModelIndex(idx, 2, map[int]mlResidency{2: {OnSSD: true}})
	byExpert := map[int]mlDownloadCandidate{}
	for _, c := range dl {
		byExpert[c.Expert] = c
	}
	if byExpert[1].Bytes != 150 || !byExpert[2].OnSSD {
		t.Fatalf("download candidates: %+v", byExpert)
	}
	res := residentsFromModelIndex(idx, 2, map[int]mlResidency{
		1: {InRAM: true, OnSSD: true}, 30: {OnSSD: true},
	})
	if len(res) != 2 {
		t.Fatalf("residents=%+v want 2", res)
	}
	plan := m.planDownloads(ctx, dl, mlDownloadBudget{BandwidthBps: 10e6, Congestion: 0.5, MinProb: 0.05})
	for _, d := range plan.Decisions {
		if d.Candidate.Expert == 30 && d.Admit {
			t.Fatalf("improbable expert 30 download admitted: %+v", d)
		}
		if d.Candidate.Expert == 1 && !d.Admit {
			t.Fatalf("probable expert 1 download refused: %+v", d)
		}
	}
	m.noteDownloadPlan(ctx, plan)
	m.observe(ctx, mlChoices(1, 2))
	if st := m.metricsSnapshot(); st.DownloadHits < 1 {
		t.Fatalf("download plan not scored: %s", st)
	}
}

func TestMLPredictorEnvConfigAndConcurrency(t *testing.T) {
	t.Setenv("LIGHTLLAMA_ML_PREDICTOR", "")
	if _, ok := mlPredictorConfigFromEnv("m", 32, 2); ok {
		t.Fatal("disabled env reported enabled")
	}
	t.Setenv("LIGHTLLAMA_ML_PREDICTOR", "1")
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	cfg, ok := mlPredictorConfigFromEnv("repo/model-q4", 32, 2)
	if !ok || cfg.NumExperts != 32 || filepath.Base(filepath.Dir(cfg.PersistPath)) != "ml-predictor" {
		t.Fatalf("env cfg=%+v ok=%v", cfg, ok)
	}

	m := newMLPredictor(mlPredictorConfig{NumExperts: 32, TopK: 2})
	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			ctx := mlContext{Layer: g % 2, Topic: "code", Conversation: "c"}
			for i := 0; i < 100; i++ {
				m.observe(ctx, mlChoices(1, 2))
				_ = m.predict(ctx, 4)
				_ = m.planRetention(ctx, []mlResident{{Layer: ctx.Layer, Expert: 1, Bytes: 10, InRAM: true, AgeTokens: -1}}, mlRetentionBudget{})
			}
		}(g)
	}
	wg.Wait()
	if st := m.metricsSnapshot(); st.Observations != 400 {
		t.Fatalf("concurrent observations=%d want 400", st.Observations)
	}
}
