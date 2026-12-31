package main

import (
	"sync"
	"sync/atomic"
)

var earlyRouteStageCandidates atomic.Int64

type earlyExpertRoutes struct {
	mu             sync.Mutex
	last, previous [4][]int
	hits, total    [4]int
}

// Rank current actual choices by recurrence in the two previous real
// routes. The original router order breaks ties; no guessed router
// choice is ever used for inference.
func recurringEarlyExperts(current, last, previous []int, warm bool) []int {
	var ranked []int
	contains := func(ids []int, id int) bool {
		for _, v := range ids {
			if v == id {
				return true
			}
		}
		return false
	}
	for _, id := range current {
		if contains(last, id) && contains(previous, id) {
			ranked = append(ranked, id)
		}
	}
	for _, id := range current {
		if contains(last, id) && !contains(previous, id) {
			ranked = append(ranked, id)
		}
	}
	if warm {
		for _, id := range current {
			if !contains(last, id) {
				ranked = append(ranked, id)
			}
		}
	}
	return ranked
}

// The later layers of this token have already run. Under its output
// projection predict the next token's first layers from exact recent
// routes. Use local-only staging and the existing pressure/probe gates.
// Filter GPU-resident candidates before spending the eight-expert limit.
func (m *qwen4Model) stageEarlyRoutes(choices [][]ExpertChoice) bool {
	if m.expCache == nil || m.expCache.residentLoader == nil || nativeResources.level.Load() != 0 || !speedEnvEnabled("LIGHTLLAMA_EARLY_ROUTE_STAGE") {
		return false
	}
	p := &m.earlyRoutes
	p.mu.Lock()
	var selected [4][]int
	var limits [4]int
	for l := 0; l < min(len(choices), len(p.last)); l++ {
		ids, _ := dedupChoices(choices[l])
		for _, id := range p.last[l] {
			p.total[l]++
			for _, actual := range ids {
				if actual == id {
					p.hits[l]++
					break
				}
			}
		}
		if p.total[l] >= 128 {
			p.total[l] /= 2
			p.hits[l] /= 2
		}
		warm := l == 0 && p.total[l] < 24
		if warm || (p.total[l] >= 24 && p.hits[l]*2 >= p.total[l]) {
			selected[l] = recurringEarlyExperts(ids, p.last[l], p.previous[l], warm)
			limits[l] = 3
			if warm {
				limits[l] = 2
			}
		}
		p.previous[l] = p.last[l]
		p.last[l] = append([]int(nil), ids...)
	}
	p.mu.Unlock()
	remaining := 8
	for l, ids := range selected {
		if len(ids) == 0 || remaining == 0 {
			continue
		}
		ids = filterGPUResidentPredictions(m.gpuExpertNamespace, l, ids)
		ids = ids[:min(len(ids), limits[l], remaining)]
		if len(ids) > 0 {
			remaining -= len(ids)
			earlyRouteStageCandidates.Add(int64(len(ids)))
			m.expCache.stagePredicted(l, ids)
		}
	}
	return true
}
