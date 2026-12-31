package main

import (
	"os"
	"sync"
	"sync/atomic"
)

// Bounded per-model I/O hints. The real router, weights and sampler
// are never changed. Only observed routes are learned.
const tokenRouteSlots = 1024
const tokenRouteLayers = 8
const tokenRouteMaxCandidates = 8
const tokenRouteBatchSamples = 16

type tokenRouteKey struct{ token, prev int }
type tokenRouteEntry struct {
	key          tokenRouteKey
	seen         uint8
	last, stable [tokenRouteLayers][]int
}
type tokenRouteHints struct {
	mu                                               sync.Mutex
	storeMu                                          sync.Mutex
	storePath                                        string
	storeVocab, storeExperts, storeLayers, storeTopK int
	dirty                                            int
	slots, backoff                                   [tokenRouteSlots]tokenRouteEntry
}

var tokenRouteQueries, tokenRoutePredictions, tokenRouteHits, tokenRouteStaged atomic.Int64
var tokenRouteLearned, tokenRouteBatchSamplesSeen, tokenRouteCDNBytes, tokenRouteCDNSkipped atomic.Int64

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
func tokenOnlyKey(k tokenRouteKey) tokenRouteKey { return tokenRouteKey{token: k.token, prev: -2} }
func routeEntryPrediction(e *tokenRouteEntry, k tokenRouteKey) (out [tokenRouteLayers][]int) {
	if e.seen < 2 || e.key != k {
		return
	}
	for l, ids := range e.stable {
		out[l] = append([]int(nil), ids[:min(2, len(ids))]...)
	}
	return
}
func (p *tokenRouteHints) predict(k tokenRouteKey) [tokenRouteLayers][]int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return routeEntryPrediction(&p.slots[k.slot()], k)
}
func (p *tokenRouteHints) predictBackoff(k tokenRouteKey) (out [tokenRouteLayers][]int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	out = routeEntryPrediction(&p.slots[k.slot()], k)
	b := tokenOnlyKey(k)
	fallback := routeEntryPrediction(&p.backoff[b.slot()], b)
	for l := range out {
		if len(out[l]) == 0 && len(fallback[l]) > 0 {
			out[l] = fallback[l][:1]
		}
	}
	return
}
func trainTokenRouteEntry(e *tokenRouteEntry, k tokenRouteKey, routes [tokenRouteLayers][]int) {
	if e.key != k || e.seen == 0 {
		*e = tokenRouteEntry{key: k}
	}
	for l, ids := range routes {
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
func (p *tokenRouteHints) observe(k tokenRouteKey, choices [][]ExpertChoice) {
	var routes [tokenRouteLayers][]int
	for l := 0; l < min(len(choices), tokenRouteLayers); l++ {
		routes[l], _ = dedupChoices(choices[l])
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	trainTokenRouteEntry(&p.slots[k.slot()], k, routes)
	b := tokenOnlyKey(k)
	trainTokenRouteEntry(&p.backoff[b.slot()], b, routes)
	p.dirty++
}

// Round-robin: cover each upcoming layer before adding second choices.
func limitTokenRouteHints(hints [tokenRouteLayers][]int) (out [tokenRouteLayers][]int) {
	remaining := tokenRouteMaxCandidates
	for rank := 0; rank < 2; rank++ {
		for l, ids := range hints {
			if remaining > 0 && len(ids) > rank {
				out[l] = append(out[l], ids[rank])
				remaining--
			}
		}
	}
	return
}
func (m *qwen4Model) stageTokenRoutePlan(hints [tokenRouteLayers][]int) {
	if nativeResources.level.Load() != 0 {
		return
	}
	networkOn := os.Getenv("LIGHTLLAMA_TOKEN_ROUTE_CDN") == "1" && m.src.prefetchTokenRoutes != nil
	if m.expCache == nil && !networkOn {
		return
	}
	any := false
	for _, ids := range hints {
		if len(ids) > 0 {
			any = true
			break
		}
	}
	if !any {
		return
	}
	if !m.tokenRouteCDNBusy.CompareAndSwap(false, true) {
		tokenRouteCDNSkipped.Add(1)
		return
	}
	// One coordinator per model, no joins on inference. The hints own
	// their slices; cache operations and probes are entirely off-path.
	go func() {
		defer m.tokenRouteCDNBusy.Store(false)
		var network [tokenRouteLayers][]int
		for l, ids := range hints {
			if nativeResources.level.Load() != 0 {
				return
			}
			if len(ids) == 0 {
				continue
			}
			candidates := filterGPUResidentPredictions(m.gpuExpertNamespace, l, append([]int(nil), ids...))
			if m.expCache != nil {
				tokenRouteStaged.Add(int64(len(candidates)))
				m.expCache.stagePredicted(l, candidates)
			}
			if l >= 2 {
				network[l] = candidates
			}
		}
		if networkOn {
			tokenRouteCDNBytes.Add(m.src.prefetchTokenRoutes(network))
		}
	}()
}
func (m *qwen4Model) predictTokenRoute(k tokenRouteKey) [tokenRouteLayers][]int {
	tokenRouteQueries.Add(1)
	hints := limitTokenRouteHints(m.tokenRoutes.predictBackoff(k))
	for _, ids := range hints {
		tokenRoutePredictions.Add(int64(len(ids)))
	}
	return hints
}
func (m *qwen4Model) stageTokenRouteHints(k tokenRouteKey) [tokenRouteLayers][]int {
	hints := m.predictTokenRoute(k)
	m.stageTokenRoutePlan(hints)
	return hints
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
	tokenRouteLearned.Add(1)
}

type tokenRouteBatch struct {
	positions []int
	keys      []tokenRouteKey
	guesses   [][tokenRouteLayers][]int
	observed  [][][]ExpertChoice
}

func (m *qwen4Model) startTokenRouteBatch(tokens, prev []int) *tokenRouteBatch {
	if len(tokens) == 0 {
		return nil
	}
	b := &tokenRouteBatch{}
	n := min(len(tokens), tokenRouteBatchSamples)
	var union [tokenRouteLayers][]int
	for i := 0; i < n; i++ {
		pos := len(tokens) - 1
		if n > 1 {
			pos = i * (len(tokens) - 1) / (n - 1)
		}
		prefix := prev
		if pos > 0 {
			prefix = tokens[:pos]
		}
		k := makeTokenRouteKey(tokens[pos], prefix)
		hints := m.predictTokenRoute(k)
		b.positions = append(b.positions, pos)
		b.keys = append(b.keys, k)
		b.guesses = append(b.guesses, hints)
		b.observed = append(b.observed, make([][]ExpertChoice, min(m.Cfg.Layers, tokenRouteLayers)))
		for l, ids := range hints {
			for _, id := range ids {
				found := false
				for _, old := range union[l] {
					if old == id {
						found = true
						break
					}
				}
				if !found && len(union[l]) < 2 {
					union[l] = append(union[l], id)
				}
			}
		}
	}
	m.stageTokenRoutePlan(limitTokenRouteHints(union))
	return b
}
func (b *tokenRouteBatch) capture(layer int, choices [][]ExpertChoice) {
	if layer >= tokenRouteLayers {
		return
	}
	for i, pos := range b.positions {
		if layer < len(b.observed[i]) && pos < len(choices) {
			b.observed[i][layer] = choices[pos]
		}
	}
}
func (m *qwen4Model) finishTokenRouteBatch(b *tokenRouteBatch) {
	for i, k := range b.keys {
		m.observeTokenRouteHints(k, b.guesses[i], b.observed[i])
		tokenRouteBatchSamplesSeen.Add(1)
	}
}
func (m *qwen4Model) learnAcceptedTokenRoutes(prefix, ids []int, steps []qwen4Step) {
	for i := 0; i < min(len(ids), len(steps)); i++ {
		previous := prefix
		if i > 0 {
			previous = ids[:i]
		}
		m.tokenRoutes.observe(makeTokenRouteKey(ids[i], previous), steps[i].Choices)
		tokenRouteLearned.Add(1)
	}
}

// Proposed tokens are useful I/O hints even before verification. Never
// train the predictor or score precision from an unaccepted draft.
func (m *qwen4Model) stageDraftTokenRoutes(ids, prev []int) {
	var union [tokenRouteLayers][]int
	for i, id := range ids[:min(len(ids), 4)] {
		prefix := prev
		if i > 0 {
			prefix = ids[:i]
		}
		hints := m.tokenRoutes.predictBackoff(makeTokenRouteKey(id, prefix))
		for l, cs := range hints {
			for _, c := range cs {
				found := false
				for _, prior := range union[l] {
					if prior == c {
						found = true
						break
					}
				}
				if !found && len(union[l]) < 2 {
					union[l] = append(union[l], c)
				}
			}
		}
	}
	hints := limitTokenRouteHints(union)
	for _, ids := range hints {
		gpuResidencyDraftHints.Add(int64(len(ids)))
	}
	m.stageTokenRoutePlan(hints)
}
