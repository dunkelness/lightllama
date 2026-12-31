package main

// Calibrated prediction / EV admission / route profile fixtures
// (predictor.go). Synthetic routing with known ground truth; accuracy
// and calibration are measured on the fixture, not asserted.

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// Cold start: no evidence for the target layer means the same-id
// guess is near-random and must not spend bandwidth. predict()
// suppresses it (and counts the suppression); predictProbs returns it
// flagged Cold at an honest prior probability; explicit opt-in
// re-admits it and its hits are scored separately.
func TestPredictorColdGuessSuppressed(t *testing.T) {
	p := newExpertPredictor()
	cur := make([]ExpertChoice, 8)
	for i := range cur {
		cur[i] = ExpertChoice{Expert: i, Weight: 1}
	}
	if got := p.predict(1, cur, 10); len(got) != 0 {
		t.Fatalf("cold predict=%v, want suppressed (no evidence)", got)
	}
	if st := p.statsSnapshot(); st.ColdSuppressed != 8 {
		t.Fatalf("cold suppressed=%d want 8 (%s)", st.ColdSuppressed, st)
	}
	ranked := p.predictProbs(1, cur, 10)
	if len(ranked) != 8 {
		t.Fatalf("cold predictProbs len=%d want 8", len(ranked))
	}
	for _, pe := range ranked {
		if !pe.Cold {
			t.Fatalf("cold guess not flagged: %+v", pe)
		}
		if pe.Prob < 0.05 || pe.Prob > 0.08 {
			t.Fatalf("cold prob=%.3f, want near-random topK/128=0.0625", pe.Prob)
		}
	}

	// Explicit operator budget re-admits, scored as cold.
	t.Setenv("LIGHTLLAMA_PREFETCH_COLD", "1")
	got := p.predict(1, cur, 10)
	if len(got) != 8 {
		t.Fatalf("opt-in cold predict=%v want 8 experts", got)
	}
	p.notePrediction(1, got)
	p.record(1, []ExpertChoice{{Expert: 3}, {Expert: 40}})
	st := p.statsSnapshot()
	if st.ColdNoted != 8 || st.ColdHits != 1 {
		t.Fatalf("cold scoring noted=%d hits=%d want 8/1 (%s)", st.ColdNoted, st.ColdHits, st)
	}

	// Evidence ends the cold regime: after one recorded routing the
	// layer predicts from its own history, not suppression.
	t.Setenv("LIGHTLLAMA_PREFETCH_COLD", "0")
	p2 := newExpertPredictor()
	p2.record(1, []ExpertChoice{{Expert: 2, Weight: 0.6}, {Expert: 3, Weight: 0.4}})
	got = p2.predict(1, []ExpertChoice{{Expert: 0}, {Expert: 1}}, 4)
	if fmt.Sprint(got) != "[2 3]" {
		t.Fatalf("evidence predict=%v want [2 3]", got)
	}
	if st := p2.statsSnapshot(); st.ColdSuppressed != 0 {
		t.Fatalf("evidence prediction counted cold: %s", st)
	}
}

// Cross-layer lift: expert 9 fires every token (popular, independent),
// 10 fires iff layer0 routed 0, 11 iff layer0 routed 1. After a
// {9,11} token, predicting for layer0=0 must rank the implied 10
// ahead of last token's 11, despite 11's persistence.
func TestPredictorLiftBeatsPersistenceAndPopularity(t *testing.T) {
	p := newExpertPredictor()
	record := func(tok int) {
		p.record(0, []ExpertChoice{{Expert: tok % 2, Weight: 1}})
		p.record(1, []ExpertChoice{{Expert: 9, Weight: 0.5}, {Expert: 10 + tok%2, Weight: 0.5}})
	}
	for tok := 0; tok < 60; tok++ {
		record(tok)
	}
	// Last token (59) routed layer1 {9,11}; next is tok=60: layer0=0.
	ranked := p.predictProbs(1, []ExpertChoice{{Expert: 0, Weight: 1}}, 3)
	if len(ranked) != 3 || ranked[0].Expert != 9 || ranked[1].Expert != 10 || ranked[2].Expert != 11 {
		t.Fatalf("ranked=%+v want [9 10 11]", ranked)
	}
	if ranked[1].Prob <= ranked[2].Prob {
		t.Fatalf("implied expert prob %.3f <= excluded %.3f", ranked[1].Prob, ranked[2].Prob)
	}
	t.Logf("probs 9=%.3f 10=%.3f 11=%.3f", ranked[0].Prob, ranked[1].Prob, ranked[2].Prob)
}

// Calibration on a deterministic alternating mapping: noted
// probabilities must be neither wildly over- nor under-confident.
func TestPredictorCalibrationMeasured(t *testing.T) {
	p := newExpertPredictor()
	record := func(tok int) {
		p.record(0, []ExpertChoice{{Expert: tok % 2, Weight: 1}})
		p.record(1, []ExpertChoice{{Expert: 10 + tok%2, Weight: 1}})
	}
	for tok := 0; tok < 30; tok++ {
		record(tok)
	}
	for tok := 30; tok < 90; tok++ {
		ranked := p.predictProbs(1, []ExpertChoice{{Expert: tok % 2, Weight: 1}}, 1)
		p.notePrediction(1, []int{ranked[0].Expert})
		record(tok)
	}
	st := p.statsSnapshot()
	t.Logf("%s rank0=%d/%d", st, st.RankHits[0], st.RankTotal[0])
	if st.Precision() < 0.95 {
		t.Fatalf("precision=%.3f want >=0.95 on deterministic mapping", st.Precision())
	}
	if st.Brier() < 0 || st.Brier() > 0.2 {
		t.Fatalf("brier=%.4f want <=0.2", st.Brier())
	}
	if r := st.CalibrationRatio(); r < 0.5 || r > 1.6 {
		t.Fatalf("calibration ratio=%.3f want 0.5..1.6", r)
	}
}

// EV admission: deadline + congestion price speculation; cold
// candidates need an explicit budget.
func TestSelectPrefetchEV(t *testing.T) {
	const mib = 1 << 20
	cands := []prefetchCandidate{
		{Expert: 1, Prob: 0.9, Bytes: mib},
		{Expert: 2, Prob: 0.5, Bytes: mib},
		{Expert: 3, Prob: 0.1, Bytes: mib},
		{Expert: 4, Prob: 0.02, Bytes: mib},
		{Expert: 5, Prob: 0.0625, Bytes: mib, Cold: true},
		{Expert: 6, Prob: 0.3, Bytes: mib, Cached: true},
	}
	plan := selectPrefetchEV(cands, prefetchEVBudget{
		BandwidthBps: 10 * mib, SlackSeconds: 0.25, MinProb: 0.05, Congestion: 0.5,
	})
	// 6 cached (free), 1 and 2 land inside slack with positive EV;
	// 3 arrives past slack with negative EV, 4 below floor, 5 cold
	// without budget.
	if len(plan.Admitted) != 3 || plan.AdmittedBytes != 2*mib {
		t.Fatalf("admitted=%+v bytes=%d want 3 experts/2MiB", plan.Admitted, plan.AdmittedBytes)
	}
	if plan.ColdRejected != 1 || plan.ColdRejectedBytes != mib || plan.ColdAdmitted != 0 {
		t.Fatalf("cold accounting rejected=%d/%d admitted=%d", plan.ColdRejected, plan.ColdRejectedBytes, plan.ColdAdmitted)
	}
	if plan.ExpectedWastedByte < 0.59*mib || plan.ExpectedWastedByte > 0.61*mib {
		t.Fatalf("expected wasted=%.0f want ~0.6MiB", plan.ExpectedWastedByte)
	}
	if plan.ExpectedSavedSec <= 0 {
		t.Fatalf("expected saved=%.4f want >0", plan.ExpectedSavedSec)
	}

	// Complete measured budget + idle link: cold speculation is
	// priced, not banned — EV positive admits it.
	plan = selectPrefetchEV(cands[4:5], prefetchEVBudget{
		BandwidthBps: 10 * mib, SlackSeconds: 1, MaxBytes: 4 * mib, Congestion: 0.01,
	})
	if plan.ColdAdmitted != 1 {
		t.Fatalf("cold under measured idle budget not admitted: %+v", plan)
	}
	// Same budget on a congested link: EV negative, refused.
	plan = selectPrefetchEV(cands[4:5], prefetchEVBudget{
		BandwidthBps: 10 * mib, SlackSeconds: 1, MaxBytes: 4 * mib, Congestion: 0.9,
	})
	if plan.ColdAdmitted != 0 || plan.ColdRejected != 1 {
		t.Fatalf("cold on congested link admitted: %+v", plan)
	}
	// Byte cap truncates speculation, cached still free.
	plan = selectPrefetchEV(cands, prefetchEVBudget{MaxBytes: mib, MinProb: 0.05})
	if plan.AdmittedBytes != mib {
		t.Fatalf("byte cap admitted=%d want 1MiB", plan.AdmittedBytes)
	}
}

// Persistent route profile: a fresh predictor seeded from the profile
// predicts the conditional expert with zero records this run; wrong
// model key and stale profiles are refused.
func TestRouteProfileColdStart(t *testing.T) {
	p := newExpertPredictor()
	for tok := 0; tok < 80; tok++ {
		p.record(0, []ExpertChoice{{Expert: tok % 2, Weight: 1}})
		p.record(1, []ExpertChoice{{Expert: 9, Weight: 0.5}, {Expert: 10 + tok%2, Weight: 0.5}})
	}
	path := filepath.Join(t.TempDir(), "profile.json")
	if err := p.saveRouteProfile(path, "repo/model-q4.gguf"); err != nil {
		t.Fatal(err)
	}
	if fi, err := os.Stat(path); err != nil || fi.Mode().Perm() != 0o600 {
		t.Fatalf("profile mode=%v err=%v want 0600", fi.Mode().Perm(), err)
	}

	fresh := newExpertPredictor()
	if _, err := fresh.loadRouteProfile(path, "repo/other.gguf"); err == nil {
		t.Fatal("profile for another model accepted")
	}
	n, err := fresh.loadRouteProfile(path, "repo/model-q4.gguf")
	if err != nil || n != 2 {
		t.Fatalf("load layers=%d err=%v", n, err)
	}
	// No records this run, yet evidence-based (not cold) prediction.
	ranked := fresh.predictProbs(1, []ExpertChoice{{Expert: 0, Weight: 1}}, 2)
	if len(ranked) != 2 || ranked[0].Cold {
		t.Fatalf("profile prediction=%+v want evidence-based", ranked)
	}
	found10 := ranked[0].Expert == 10 || ranked[1].Expert == 10
	if !found10 {
		t.Fatalf("profile prediction=%+v want conditional expert 10 in top2", ranked)
	}
	if got := fresh.predict(1, []ExpertChoice{{Expert: 0, Weight: 1}}, 2); len(got) != 2 {
		t.Fatalf("profile predict=%v want 2 (not cold-suppressed)", got)
	}

	// Stale profile refused.
	data, _ := os.ReadFile(path)
	var prof routeProfile
	if err := json.Unmarshal(data, &prof); err != nil {
		t.Fatal(err)
	}
	prof.SavedAt = time.Now().Add(-400 * 24 * time.Hour).Unix()
	data, _ = json.Marshal(prof)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := newExpertPredictor().loadRouteProfile(path, "repo/model-q4.gguf"); err == nil {
		t.Fatal("stale profile accepted")
	}
}

func TestMoEPredictorCalibrationFastMatchesReference(t *testing.T) {
 for _,n:=range []int{1,8,16,256} {
  for _,k:=range []int{1,8,16} {
   for _,span:=range []float64{0,4,50,1000} {
    a:=make([]predictedExpert,n)
    for i:=range a {a[i].Expert=i;a[i].Score=2-float64(i)*span/float64(max(1,n-1))}
    b:=append([]predictedExpert(nil),a...)
    calibrateProbs(a,k);calibrateProbsReference(b,k)
    for i:=range a {if math.Abs(a[i].Prob-b[i].Prob)>1e-8 {t.Fatalf("n=%d k=%d span=%g i=%d: %g != %g",n,k,span,i,a[i].Prob,b[i].Prob)}}
   }
  }
 }
}

// VM benchmark (not M1): trained 128-expert layer, top-8 routing.
func BenchmarkPredictProbsTrained(b *testing.B) {
	p := newExpertPredictor()
	choices := func(tok, layer int) []ExpertChoice {
		out := make([]ExpertChoice, 8)
		for i := range out {
			out[i] = ExpertChoice{Expert: (tok*7 + layer*13 + i*17) % 128, Weight: 0.125}
		}
		return out
	}
	for tok := 0; tok < 400; tok++ {
		p.record(0, choices(tok, 0))
		p.record(1, choices(tok, 1))
	}
	cur := choices(401, 0)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if got := p.predictProbs(1, cur, 10); len(got) != 10 {
			b.Fatal(len(got))
		}
	}
}
