package main

import (
	"reflect"
	"testing"
)

func TestTokenRouteHints(t *testing.T) {
	var p tokenRouteHints
	k := makeTokenRouteKey(30, []int{1, 2})
	route := func(ids ...int) [][]ExpertChoice {
		out := make([][]ExpertChoice, 1)
		for _, id := range ids {
			out[0] = append(out[0], ExpertChoice{Expert: id})
		}
		return out
	}
	p.observe(k, route(1, 2, 3))
	if len(p.predict(k)[0]) != 0 {
		t.Fatal("one observation must not predict")
	}
	p.observe(k, route(4, 2, 1, 7))
	if got := p.predict(k)[0]; !reflect.DeepEqual(got, []int{2, 1}) {
		t.Fatalf("stable hints %v", got)
	}
	got := p.predict(k)[0]
	got[0] = 99
	if p.predict(k)[0][0] != 2 {
		t.Fatal("prediction aliases training state")
	}
	if len(p.predict(makeTokenRouteKey(30, []int{3}))[0]) != 0 {
		t.Fatal("different context must not hit")
	}
	p.observe(k, route(99, 4))
	if got := p.predict(k)[0]; !reflect.DeepEqual(got, []int{4}) {
		t.Fatalf("stale hints %v", got)
	}
	collision := tokenRouteKey{token: k.token + tokenRouteSlots, prev: k.prev}
	p.observe(collision, route(8, 9))
	if len(p.predict(k)[0]) != 0 {
		t.Fatal("colliding key was reused")
	}
}

func TestTokenRouteBackoffAndBudget(t *testing.T) {
	var p tokenRouteHints
	k1 := makeTokenRouteKey(5, []int{1})
	k2 := makeTokenRouteKey(5, []int{2})
	k3 := makeTokenRouteKey(5, []int{3})
	choices := make([][]ExpertChoice, tokenRouteLayers)
	for l := range choices {
		choices[l] = []ExpertChoice{{Expert: l + 1}, {Expert: l + 20}}
	}
	p.observe(k1, choices)
	p.observe(k2, choices)
	got := limitTokenRouteHints(p.predictBackoff(k3))
	total := 0
	for l, ids := range got {
		if len(ids) != 1 || ids[0] != l+1 {
			t.Fatalf("layer %d: %v", l, ids)
		}
		total += len(ids)
	}
	if total != tokenRouteMaxCandidates {
		t.Fatal("budget", total)
	}
	if len(p.predict(k3)[0]) != 0 {
		t.Fatal("backoff polluted exact pair")
	}
}
func TestTokenRouteAcceptedOnly(t *testing.T) {
	m := &qwen4Model{}
	steps := []qwen4Step{{Choices: [][]ExpertChoice{{{Expert: 1}}}}, {Choices: [][]ExpertChoice{{{Expert: 2}}}}, {Choices: [][]ExpertChoice{{{Expert: 3}}}}}
	for i := 0; i < 2; i++ {
		m.learnAcceptedTokenRoutes([]int{6}, []int{7, 8}, steps)
	}
	got := m.tokenRoutes.predict(makeTokenRouteKey(8, []int{7}))
	if !reflect.DeepEqual(got[0], []int{2}) {
		t.Fatal(got)
	}
	if len(m.tokenRoutes.predict(makeTokenRouteKey(9, []int{8}))[0]) != 0 {
		t.Fatal("rejected token learned")
	}
}

func TestTokenRouteWorkerBounded(t *testing.T) {
	t.Setenv("LIGHTLLAMA_TOKEN_ROUTE_CDN", "1")
	started, release := make(chan struct{}), make(chan struct{})
	m := &qwen4Model{}
	m.src.prefetchTokenRoutes = func(h [tokenRouteLayers][]int) int64 { close(started); <-release; return 0 }
	var h [tokenRouteLayers][]int
	h[2] = []int{9}
	m.stageTokenRoutePlan(h)
	<-started
	before := tokenRouteCDNSkipped.Load()
	m.stageTokenRoutePlan(h)
	if tokenRouteCDNSkipped.Load() != before+1 {
		t.Fatal("second worker not skipped")
	}
	close(release)
}
