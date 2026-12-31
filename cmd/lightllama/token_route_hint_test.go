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
