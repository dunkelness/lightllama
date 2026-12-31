package main

import (
	"os"
	"sync"
	"sync/atomic"
)

// Experimental bounded, per-model cache. The key is available before layer
// zero. It predicts I/O only; the true contextual router always runs.
const tokenRouteSlots = 256
const tokenRouteLayers = 4

type tokenRouteKey struct{ token, prev int }
type tokenRouteEntry struct {
	key          tokenRouteKey
	seen         uint8
	last, stable [tokenRouteLayers][]int
}
type tokenRouteHints struct {
	mu    sync.Mutex
	slots [tokenRouteSlots]tokenRouteEntry
}

var tokenRouteQueries, tokenRoutePredictions, tokenRouteHits, tokenRouteStaged atomic.Int64

func tokenRouteHintEnabled() bool {
	return os.Getenv("LIGHTLLAMA_TOKEN_ROUTE_HINT") == "1" && prefetchEnabled()
}
func makeTokenRouteKey(token int, prev []int) tokenRouteKey {
	k := tokenRouteKey{token: token, prev: -1}
	if len(prev) > 0 {
		k.prev = prev[len(prev)-1]
	}
	return k
}
func (k tokenRouteKey) slot() int {
	return int((uint64(k.token)*0x9e3779b1 ^ uint64(k.prev)*0x85ebca77) % tokenRouteSlots)
}
func (p *tokenRouteHints) predict(k tokenRouteKey) (out [tokenRouteLayers][]int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	e := &p.slots[k.slot()]
	if e.seen < 2 || e.key != k {
		return
	}
	for l, ids := range e.stable {
		// At most two stable experts per layer. Return owned slices because
		// staging may filter in place and another session may train concurrently.
		out[l] = append([]int(nil), ids[:min(2, len(ids))]...)
	}
	return
}
func (p *tokenRouteHints) observe(k tokenRouteKey, choices [][]ExpertChoice) {
	p.mu.Lock()
	defer p.mu.Unlock()
	e := &p.slots[k.slot()]
	if e.key != k || e.seen == 0 {
		*e = tokenRouteEntry{key: k}
	}
	for l := 0; l < min(len(choices), tokenRouteLayers); l++ {
		ids, _ := dedupChoices(choices[l])
		e.stable[l] = e.stable[l][:0]
		for _, id := range ids {
			for _, old := range e.last[l] {
				if id == old {
					e.stable[l] = append(e.stable[l], id)
					break
				}
			}
		}
		e.last[l] = append(e.last[l][:0], ids...)
	}
	if e.seen < 2 {
		e.seen++
	}
}
func (m *qwen4Model) stageTokenRouteHints(k tokenRouteKey) (hints [tokenRouteLayers][]int) {
	tokenRouteQueries.Add(1)
	hints = m.tokenRoutes.predict(k)
	for l, ids := range hints {
		tokenRoutePredictions.Add(int64(len(ids)))
		if m.expCache == nil || nativeResources.level.Load() != 0 || len(ids) == 0 {
			continue
		}
		// Preserve the original predictions for accuracy measurement.
		candidates := filterGPUResidentPredictions(m.gpuExpertNamespace, l, append([]int(nil), ids...))
		tokenRouteStaged.Add(int64(len(candidates)))
		m.expCache.stagePredicted(l, candidates)
	}
	return
}
func (m *qwen4Model) observeTokenRouteHints(k tokenRouteKey, hints [tokenRouteLayers][]int, choices [][]ExpertChoice) {
	for l := 0; l < min(len(choices), tokenRouteLayers); l++ {
		for _, id := range hints[l] {
			for _, c := range choices[l] {
				if c.Expert == id {
					tokenRouteHits.Add(1)
					break
				}
			}
		}
	}
	m.tokenRoutes.observe(k, choices)
}
