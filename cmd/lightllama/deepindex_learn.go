package main

// Online ML over the deep index: per-layer mixing of feature experts
// (fire prior, layer->layer transitions, within-layer coactivation,
// topic profile, hashed token-id counts, conversation EMA,
// previous-token persistence), learned
// prequentially — predict layer L from what is known before L routes,
// score against the actual route, then update. That ordering is the
// honesty rule: metrics below are never scored on data already folded
// into the counts for that layer.
//
// The learner is deliberately small and inspectable: each feature
// emits a distribution over experts, per-layer Hedge (exponentiated
// gradient) weights mix them, and the mixed distribution scaled by
// the layer's mean top-k is the firing probability the EV planner
// prices. No feature can dominate forever: weights follow measured
// log-loss per layer, so a model/topic where transitions are useless
// learns to ignore them. State is bounded by the deep-index budget
// (token counts are the only large piece) and persisted by
// deepindex_store.go; conversation EMA is session state and is NOT
// persisted (it describes the current chat, and LRU-evicts).

import (
	"fmt"
	"math"
	"sort"
)

// Feature indices into mixing weights / feature-loss EMAs.
const (
	deepFeatFire = iota
	deepFeatTrans
	deepFeatCoact
	deepFeatTopic
	deepFeatToken
	deepFeatConv
	deepFeatPersist
	deepFeatures
)

var deepFeatureNames = [deepFeatures]string{"fire", "transition", "coactivation", "topic", "token", "conversation", "persistence"}

// Prior mixing weights before any observation: transitions,
// persistence and the conversation carry most signal in routed
// models; fire is the floor. In the default route profile the
// coactivation/token features are absent (not materialised), so
// their weight renormalises onto the present features.
var deepDefaultMix = [deepFeatures]float64{0.10, 0.30, 0.05, 0.15, 0.10, 0.15, 0.15}

// deepConversation is one session's expert EMA: ema[layerOff[p]+e],
// decayed per routed token, so recent turns of THIS conversation
// outweigh the global/topic profile without erasing it.
type deepConversation struct {
	ema       []float32
	tokens    uint64
	lastEpoch uint32
}

const deepConvDecay = 0.90

// deepMetrics is the hit/waste ledger. Prediction quality
// (precision/recall at k=len(actual), log-loss, Brier) is measured
// prequentially in recordObservation; prefetch bytes are accounted by
// recordPrefetchOutcome so wasted speculation is a number, not a vibe.
type deepMetrics struct {
	Tokens            uint64
	LayerObservations uint64
	TopKHits          uint64
	TopKPredicted     uint64
	TopKActual        uint64
	LogLossSum        float64 // summed mean-per-layer log loss
	BrierSum          float64
	PrefetchDecisions uint64
	PrefetchIssuedB   uint64
	PrefetchHitB      uint64
	PrefetchWastedB   uint64
	EVPredictedMs     float64
	EVRealizedMs      float64
	ConvEvictions     uint64
}

type deepLayerMetrics struct {
	Observations uint64
	TopKHits     uint64
	TopKPredict  uint64
	LogLossSum   float64
}

// Derived metrics are clamped to their mathematical range even if
// the ledger was hand-built or loaded from a crafted file: a ratio
// above 1 or a NaN mean must never be reported as measured quality.
// (Load/save validation rejects such ledgers outright; this is the
// belt-and-braces for in-memory values.)
func deepRatio(num, den uint64) float64 {
	if den == 0 || num == 0 {
		return 0
	}
	if num >= den {
		return 1
	}
	return float64(num) / float64(den)
}
func (m deepMetrics) Precision() float64 { return deepRatio(m.TopKHits, m.TopKPredicted) }
func (m deepMetrics) Recall() float64    { return deepRatio(m.TopKHits, m.TopKActual) }
func (m deepMetrics) MeanLogLoss() float64 {
	if m.LayerObservations == 0 || !finiteDeepFloat(m.LogLossSum) || m.LogLossSum < 0 {
		return 0
	}
	return m.LogLossSum / float64(m.LayerObservations)
}

// WasteRatio is wasted/(hit+wasted) prefetch bytes; 0 when nothing
// was ever prefetched. This is the number that should kill or keep
// speculative fetching for a given model/link.
func (m deepMetrics) WasteRatio() float64 {
	// Overflow-safe: hit+wasted can wrap in a crafted ledger.
	if m.PrefetchWastedB == 0 {
		return 0
	}
	if m.PrefetchHitB == 0 {
		return 1
	}
	w := float64(m.PrefetchWastedB)
	return w / (w + float64(m.PrefetchHitB))
}

func (m deepMetrics) String() string {
	evPred, evReal := m.EVPredictedMs, m.EVRealizedMs
	if !finiteDeepFloat(evPred) {
		evPred = 0
	}
	if !finiteDeepFloat(evReal) {
		evReal = 0
	}
	return fmt.Sprintf("tokens=%d layer_obs=%d precision@k=%.3f recall@k=%.3f logloss=%.3f "+
		"prefetch issued=%dB hit=%dB wasted=%dB waste_ratio=%.3f ev_pred=%.1fms ev_real=%.1fms conv_evictions=%d",
		m.Tokens, m.LayerObservations, m.Precision(), m.Recall(), m.MeanLogLoss(),
		m.PrefetchIssuedB, m.PrefetchHitB, m.PrefetchWastedB, m.WasteRatio(),
		evPred, evReal, m.ConvEvictions)
}

// deepMaxLogLossPerObs bounds one layer observation's log-loss:
// probs are floored at 1e-9 in scoring, so -ln(1e-9) ~= 20.73.
const deepMaxLogLossPerObs = 21.0

// validateDeepMetrics checks the invariants recordObservation /
// recordPrefetchOutcome actually maintain. Used on save (never
// persist a poisoned ledger) and on load (never resurrect one).
// EV sums may be negative (a realised loss) but must be finite.
func validateDeepMetrics(m deepMetrics) error {
	if !finiteDeepFloat(m.LogLossSum) || !finiteDeepFloat(m.BrierSum) ||
		!finiteDeepFloat(m.EVPredictedMs) || !finiteDeepFloat(m.EVRealizedMs) {
		return fmt.Errorf("deep index metrics: non-finite float field")
	}
	if m.LogLossSum < 0 || m.BrierSum < 0 {
		return fmt.Errorf("deep index metrics: negative loss sum")
	}
	if m.TopKHits > m.TopKPredicted || m.TopKHits > m.TopKActual {
		return fmt.Errorf("deep index metrics: hits exceed predicted/actual")
	}
	if m.LayerObservations == 0 && (m.LogLossSum != 0 || m.BrierSum != 0 ||
		m.TopKHits != 0 || m.TopKPredicted != 0 || m.TopKActual != 0) {
		return fmt.Errorf("deep index metrics: scores without observations")
	}
	if m.LogLossSum > deepMaxLogLossPerObs*float64(m.LayerObservations) ||
		m.BrierSum > float64(m.LayerObservations)*1.001 {
		return fmt.Errorf("deep index metrics: loss sum impossible for observation count")
	}
	if m.PrefetchHitB > m.PrefetchIssuedB ||
		m.PrefetchWastedB != m.PrefetchIssuedB-m.PrefetchHitB {
		return fmt.Errorf("deep index metrics: prefetch bytes inconsistent (hit+wasted != issued)")
	}
	if m.PrefetchIssuedB > 0 && m.PrefetchDecisions == 0 {
		return fmt.Errorf("deep index metrics: prefetch bytes without decisions")
	}
	return nil
}

func validateDeepLayerMetrics(lm deepLayerMetrics) error {
	if !finiteDeepFloat(lm.LogLossSum) || lm.LogLossSum < 0 {
		return fmt.Errorf("deep index metrics: layer log-loss invalid")
	}
	if lm.TopKHits > lm.TopKPredict {
		return fmt.Errorf("deep index metrics: layer hits exceed predicted")
	}
	if lm.Observations == 0 && (lm.LogLossSum != 0 || lm.TopKHits != 0 || lm.TopKPredict != 0) {
		return fmt.Errorf("deep index metrics: layer scores without observations")
	}
	if lm.LogLossSum > deepMaxLogLossPerObs*float64(lm.Observations) {
		return fmt.Errorf("deep index metrics: layer log-loss impossible for observation count")
	}
	return nil
}

// Metrics returns a snapshot of the hit/waste ledger.
func (d *deepIndex) Metrics() deepMetrics {
	if d == nil {
		return deepMetrics{}
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.metrics
}

// LayerMetrics returns per-layer prediction quality + current mixing
// weights (which feature each layer has learned to trust).
func (d *deepIndex) LayerMetrics(layer int) (deepLayerMetrics, [deepFeatures]float64, bool) {
	if d == nil {
		return deepLayerMetrics{}, [deepFeatures]float64{}, false
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	p, ok := d.layerPos[layer]
	if !ok || d.disabled || p >= len(d.layerMetrics) {
		return deepLayerMetrics{}, [deepFeatures]float64{}, false
	}
	return d.layerMetrics[p], d.mixW[p], true
}

// recordPrefetchOutcome closes the loop on one speculative fetch (or
// batch): bytes issued, bytes that were actually used before eviction,
// and predicted vs realised saved stall. Wasted = issued-hit.
func (d *deepIndex) recordPrefetchOutcome(issuedBytes, hitBytes int64, predictedEVms, realizedSavedMs float64) {
	if d == nil {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.disabled {
		return
	}
	if issuedBytes < 0 {
		issuedBytes = 0
	}
	if hitBytes < 0 {
		hitBytes = 0
	}
	if hitBytes > issuedBytes {
		hitBytes = issuedBytes
	}
	// A non-finite EV audit value must not poison the ledger (it
	// would persist and invalidate every later comparison): the byte
	// accounting still counts, the EV contribution is dropped.
	if !finiteDeepFloat(predictedEVms) {
		predictedEVms = 0
	}
	if !finiteDeepFloat(realizedSavedMs) {
		realizedSavedMs = 0
	}
	addSat := func(dst *uint64, v uint64) {
		if v > ^uint64(0)-*dst {
			*dst = ^uint64(0)
		} else {
			*dst += v
		}
	}
	// Saturate issued/hit/wasted together so hit+wasted == issued
	// survives saturation instead of wrapping into nonsense. Once
	// issued is saturated the ledger stops growing (decisions still
	// count): byte totals are then a floor, never a wrapped lie.
	if uint64(issuedBytes) <= ^uint64(0)-d.metrics.PrefetchIssuedB {
		d.metrics.PrefetchIssuedB += uint64(issuedBytes)
		d.metrics.PrefetchHitB += uint64(hitBytes)
		d.metrics.PrefetchWastedB += uint64(issuedBytes - hitBytes)
	}
	addSat(&d.metrics.PrefetchDecisions, 1)
	if s := d.metrics.EVPredictedMs + predictedEVms; finiteDeepFloat(s) {
		d.metrics.EVPredictedMs = s
	}
	if s := d.metrics.EVRealizedMs + realizedSavedMs; finiteDeepFloat(s) {
		d.metrics.EVRealizedMs = s
	}
}

// deepPredictContext is everything known before a layer routes.
type deepPredictContext struct {
	PrevExperts      []int  // previous MoE layer's actual experts (same token)
	PrevTokenExperts []int  // THIS layer's actual experts on the previous token
	KnownExperts     []int  // already-known experts of THIS layer (partial route)
	Topic            string // prompt topic tag, "" = unknown
	TokenID          int64  // current token id, -1 = unknown
	Conversation     string // session id, "" = none
}

// deepPrediction is one expert's firing probability + exact byte cost.
type deepPrediction struct {
	Layer  int
	Expert int
	Prob   float64
	Bytes  int64
}

// deepObservation is one routed token: the full route plus context.
// This is the online-learning entry point (recordRoute is the
// counts-only fast path with no scoring/mixing update).
type deepObservation struct {
	Route        map[int][]int
	PrevRoute    map[int][]int // previous token's route (persistence), may be nil
	Topic        string
	TokenID      int64 // -1 unknown
	Conversation string
}

type deepObservationResult struct {
	Layers  int
	Hits    int // top-k hits summed over layers
	Actual  int
	LogLoss float64 // mean over observed layers
	Scored  bool    // false when disabled / no MoE layers
}

func (d *deepIndex) tokenBucket(tokenID int64) int {
	if d.tokenBuckets <= 0 || tokenID < 0 {
		return -1
	}
	// SplitMix64 finaliser: token ids are dense/small, hash before mod
	// so consecutive ids do not land in consecutive buckets.
	x := uint64(tokenID) + 0x9E3779B97F4A7C15
	x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
	x = (x ^ (x >> 27)) * 0x94D049BB133111EB
	x ^= x >> 31
	return int(x % uint64(d.tokenBuckets))
}

func (d *deepIndex) convStateLocked(id string, create bool) *deepConversation {
	if id == "" || d.convs == nil {
		return nil
	}
	if c, ok := d.convs[id]; ok {
		// LRU touch.
		for i, s := range d.convOrder {
			if s == id {
				d.convOrder = append(append(d.convOrder[:i], d.convOrder[i+1:]...), id)
				break
			}
		}
		return c
	}
	if !create {
		return nil
	}
	total := 0
	for _, l := range d.layers {
		total += l.Experts
	}
	c := &deepConversation{ema: make([]float32, total), lastEpoch: d.epoch}
	if len(d.convOrder) >= deepIndexMaxConversations {
		oldest := d.convOrder[0]
		d.convOrder = d.convOrder[1:]
		delete(d.convs, oldest)
		d.metrics.ConvEvictions++
	}
	d.convs[id] = c
	d.convOrder = append(d.convOrder, id)
	return c
}

func (d *deepIndex) convOffset(p int) int {
	off := 0
	for i := 0; i < p; i++ {
		off += d.layers[i].Experts
	}
	return off
}

// avgK is the layer's mean routed experts per token (learned), the
// scale from mixed distribution to firing probability.
func (l *deepLayer) avgK() float64 {
	if l.Routings == 0 {
		k := 8.0
		if float64(l.Experts) < k {
			k = float64(l.Experts)
		}
		return k
	}
	var sum uint64
	for _, f := range l.Fire {
		sum += uint64(f)
	}
	// Seeded fire counts inflate sum before real routings dominate;
	// clamp to a sane routing width.
	k := float64(sum) / float64(l.Routings)
	if k < 1 {
		k = 1
	}
	if k > float64(l.Experts) {
		k = float64(l.Experts)
	}
	if k > 64 {
		k = 64
	}
	return k
}

// scratchLocked returns reusable buffers sized for E experts. All
// predict/observe paths hold mu, so sharing is safe; returned
// distributions are overwritten by the next call and must be consumed
// immediately (every caller does).
func (d *deepIndex) scratchLocked(E int) {
	if cap(d.scratchProbs) < E {
		for f := range d.scratchDists {
			d.scratchDists[f] = make([]float64, E)
		}
		d.scratchProbs = make([]float64, E)
		d.scratchAcc = make([]float64, E)
		d.scratchOrder = make([]int, E)
		d.scratchValid = make([]int, 0, E)
		d.scratchPrev = make([]int, 0, E)
		d.scratchSeen = make([]bool, E)
	}
}

// featureDists builds each present feature's expert distribution for
// layer p. Smoothing alpha keeps unseen experts at small nonzero
// probability (log-loss stays finite, exploration stays possible).
func (d *deepIndex) featureDistsLocked(p int, ctx deepPredictContext) ([deepFeatures][]float64, [deepFeatures]bool) {
	l := d.layers[p]
	E := l.Experts
	var dists [deepFeatures][]float64
	var present [deepFeatures]bool
	d.scratchLocked(E)
	smooth := func(dst []float64, counts func(e int) float64, total, alpha float64) []float64 {
		if total <= 0 {
			return nil
		}
		q := dst[:E]
		den := total + alpha
		for e := 0; e < E; e++ {
			q[e] = (counts(e) + alpha/float64(E)) / den
		}
		return q
	}
	// Fire prior: always present (uniform when no history).
	{
		var tot float64
		for _, f := range l.Fire {
			tot += float64(f)
		}
		q := d.scratchDists[deepFeatFire][:E]
		den := tot + 8
		for e := 0; e < E; e++ {
			q[e] = (float64(l.Fire[e]) + 8/float64(E)) / den
		}
		dists[deepFeatFire], present[deepFeatFire] = q, true
	}
	if l.Trans != nil && p > 0 && len(ctx.PrevExperts) > 0 {
		prev := d.layers[p-1]
		acc := d.scratchAcc[:E]
		for e := range acc {
			acc[e] = 0
		}
		var tot float64
		for _, pe := range ctx.PrevExperts {
			if pe < 0 || pe >= prev.Experts || l.TransTotals[pe] == 0 {
				continue
			}
			w := 1.0 / float64(l.TransTotals[pe])
			for e := 0; e < E; e++ {
				acc[e] += float64(l.Trans[pe*E+e]) * w
			}
			tot++
		}
		if tot > 0 {
			for e := range acc {
				acc[e] /= tot
			}
			dists[deepFeatTrans] = smooth(d.scratchDists[deepFeatTrans], func(e int) float64 { return acc[e] * 100 }, 100, 4)
			present[deepFeatTrans] = dists[deepFeatTrans] != nil
		}
	}
	if l.Coact != nil && len(ctx.KnownExperts) > 0 {
		acc := d.scratchAcc[:E]
		for e := range acc {
			acc[e] = 0
		}
		var tot float64
		for _, ke := range ctx.KnownExperts {
			if ke < 0 || ke >= E || l.CoactTotals[ke] == 0 {
				continue
			}
			w := 1.0 / float64(l.CoactTotals[ke])
			for e := 0; e < E; e++ {
				acc[e] += float64(l.Coact[ke*E+e]) * w
			}
			tot++
		}
		if tot > 0 {
			for e := range acc {
				acc[e] /= tot
			}
			dists[deepFeatCoact] = smooth(d.scratchDists[deepFeatCoact], func(e int) float64 { return acc[e] * 100 }, 100, 4)
			present[deepFeatCoact] = dists[deepFeatCoact] != nil
		}
	}
	if ctx.Topic != "" && d.topics > 0 {
		tb := d.topicBucket(ctx.Topic)
		base := d.topicOff[p] + tb*E
		var tot float64
		for e := 0; e < E; e++ {
			tot += float64(d.topicFire[base+e])
		}
		dists[deepFeatTopic] = smooth(d.scratchDists[deepFeatTopic], func(e int) float64 { return float64(d.topicFire[base+e]) }, tot, 4)
		present[deepFeatTopic] = dists[deepFeatTopic] != nil
	}
	if tb := d.tokenBucket(ctx.TokenID); tb >= 0 && d.tokenFire != nil {
		base := d.tokenOff[p] + tb*E
		var tot float64
		for e := 0; e < E; e++ {
			tot += float64(d.tokenFire[base+e])
		}
		dists[deepFeatToken] = smooth(d.scratchDists[deepFeatToken], func(e int) float64 { return float64(d.tokenFire[base+e]) }, tot, 16)
		present[deepFeatToken] = dists[deepFeatToken] != nil
	}
	if l.Persist != nil && len(ctx.PrevTokenExperts) > 0 {
		acc := d.scratchAcc[:E]
		for e := range acc {
			acc[e] = 0
		}
		var tot float64
		for _, pe := range ctx.PrevTokenExperts {
			if pe < 0 || pe >= E || l.PersistTot[pe] == 0 {
				continue
			}
			w := 1.0 / float64(l.PersistTot[pe])
			for e := 0; e < E; e++ {
				acc[e] += float64(l.Persist[pe*E+e]) * w
			}
			tot++
		}
		if tot > 0 {
			for e := range acc {
				acc[e] /= tot
			}
			dists[deepFeatPersist] = smooth(d.scratchDists[deepFeatPersist], func(e int) float64 { return acc[e] * 100 }, 100, 4)
			present[deepFeatPersist] = dists[deepFeatPersist] != nil
		}
	}
	if c := d.convStateLocked(ctx.Conversation, false); c != nil && c.tokens > 0 {
		off := d.convOffset(p)
		var tot float64
		for e := 0; e < E; e++ {
			tot += float64(c.ema[off+e])
		}
		dists[deepFeatConv] = smooth(d.scratchDists[deepFeatConv], func(e int) float64 { return float64(c.ema[off+e]) * 100 }, tot*100, 4)
		present[deepFeatConv] = dists[deepFeatConv] != nil
	}
	return dists, present
}

// mixedProbs mixes present feature distributions with the layer's
// learned weights and scales by avgK into firing probabilities.
func (d *deepIndex) mixedProbsLocked(p int, dists [deepFeatures][]float64, present [deepFeatures]bool) []float64 {
	l := d.layers[p]
	E := l.Experts
	var w [deepFeatures]float64
	var wsum float64
	if p < len(d.mixW) {
		w = d.mixW[p]
	} else {
		w = deepDefaultMix
	}
	// Poisoned weights (NaN/Inf/negative, e.g. from a crafted store
	// that predates load validation) fall back to the prior mix
	// rather than emitting NaN probabilities downstream.
	for f := 0; f < deepFeatures; f++ {
		if !finiteDeepFloat(w[f]) || w[f] < 0 {
			w = deepDefaultMix
			break
		}
	}
	for f := 0; f < deepFeatures; f++ {
		if present[f] {
			wsum += w[f]
		}
	}
	if wsum <= 0 || !finiteDeepFloat(wsum) {
		w, wsum = deepDefaultMix, 0
		for f := 0; f < deepFeatures; f++ {
			if present[f] {
				wsum += w[f]
			}
		}
	}
	d.scratchLocked(E)
	probs := d.scratchProbs[:E]
	for e := range probs {
		probs[e] = 0
	}
	k := l.avgK()
	for f := 0; f < deepFeatures; f++ {
		if !present[f] || w[f] == 0 {
			continue
		}
		wf := w[f] / wsum * k
		for e := 0; e < E; e++ {
			probs[e] += wf * dists[f][e]
		}
	}
	for e := range probs {
		// Guarantee the contract predictExperts/EV rely on: every
		// emitted probability is finite and inside [0,1].
		if !finiteDeepFloat(probs[e]) || probs[e] < 0 {
			probs[e] = 0
		} else if probs[e] > 0.999 {
			probs[e] = 0.999
		}
	}
	return probs
}

// predictExperts ranks a layer's experts by learned firing probability
// (desc, expert id tie-break), top k (k<=0 = all). Nil when disabled
// or the layer is not a routed layer in the index.
func (d *deepIndex) predictExperts(layer int, ctx deepPredictContext, k int) []deepPrediction {
	if d == nil {
		return nil
	}
	d.mu.Lock() // conv LRU touch mutates order
	defer d.mu.Unlock()
	if d.disabled {
		return nil
	}
	p, ok := d.layerPos[layer]
	if !ok {
		return nil
	}
	dists, present := d.featureDistsLocked(p, ctx)
	probs := d.mixedProbsLocked(p, dists, present)
	l := d.layers[p]
	out := make([]deepPrediction, l.Experts)
	for e := 0; e < l.Experts; e++ {
		out[e] = deepPrediction{Layer: layer, Expert: e, Prob: probs[e], Bytes: l.ExpertBytes[e]}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Prob != out[j].Prob {
			return out[i].Prob > out[j].Prob
		}
		return out[i].Expert < out[j].Expert
	})
	if k > 0 && k < len(out) {
		out = out[:k]
	}
	return out
}

// updateLayerCountsLocked folds one layer's actual route into every
// count structure. Shared by recordRoute (counts only) and
// recordObservation (after scoring that layer).
func (d *deepIndex) updateLayerCountsLocked(p int, experts, prevExperts, prevTokenExperts []int, topic string, tokenID int64, conv *deepConversation) {
	l := d.layers[p]
	l.Routings++
	tb := -1
	if topic != "" && d.topics > 0 {
		tb = d.topicBucket(topic)
	}
	tokB := d.tokenBucket(tokenID)
	valid := experts[:0:0]
	for _, e := range experts {
		if e >= 0 && e < l.Experts {
			valid = append(valid, e)
		}
	}
	for _, e := range valid {
		if l.Fire[e] < 1<<32-1 {
			l.Fire[e]++
		}
		l.LastEpoch[e] = d.epoch
		if tb >= 0 {
			cell := &d.topicFire[d.topicOff[p]+tb*l.Experts+e]
			if *cell == 65535 {
				d.halveTopicsLocked()
			}
			(*cell)++
		}
		if tokB >= 0 && d.tokenFire != nil {
			base := d.tokenOff[p] + tokB*l.Experts
			if d.tokenFire[base+e] == 255 {
				for i := 0; i < l.Experts; i++ {
					d.tokenFire[base+i] >>= 1
				}
			}
			d.tokenFire[base+e]++
		}
		if l.Coact != nil {
			for _, o := range valid {
				if o == e {
					continue
				}
				cell := &l.Coact[e*l.Experts+o]
				if *cell == 65535 {
					d.halveCoactLocked(l)
				}
				(*cell)++
				l.CoactTotals[e]++
			}
		}
		if l.Persist != nil {
			for _, pe := range prevTokenExperts {
				if pe < 0 || pe >= l.Experts {
					continue
				}
				cell := &l.Persist[pe*l.Experts+e]
				if *cell == 65535 {
					d.halvePersistLocked(l)
				}
				(*cell)++
				l.PersistTot[pe]++
			}
		}
		if p > 0 && l.Trans != nil {
			prev := d.layers[p-1]
			for _, pe := range prevExperts {
				if pe < 0 || pe >= prev.Experts {
					continue
				}
				cell := &l.Trans[pe*l.Experts+e]
				if *cell == 65535 {
					d.halveTransLocked(l)
				}
				(*cell)++
				l.TransTotals[pe]++
			}
		}
	}
	if conv != nil && len(valid) > 0 {
		off := d.convOffset(p)
		for e := 0; e < l.Experts; e++ {
			conv.ema[off+e] *= deepConvDecay
		}
		add := float32(1-deepConvDecay) / float32(len(valid))
		for _, e := range valid {
			conv.ema[off+e] += add
		}
		conv.lastEpoch = d.epoch
	}
}

// recordObservation is the online-learning step for one token: for
// each routed layer in order, predict from context (previous layer's
// actual experts, topic, token, conversation), score prequentially,
// Hedge-update the layer's mixing weights from per-feature log-loss,
// then fold the actual route into the counts. Layers absent from the
// route break the transition chain, exactly as in recordRoute.
func (d *deepIndex) recordObservation(obs deepObservation) deepObservationResult {
	var res deepObservationResult
	if d == nil {
		return res
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.disabled || len(d.layers) == 0 {
		return res
	}
	d.epoch++
	d.gen++
	d.metrics.Tokens++
	if obs.Topic != "" && d.topics > 0 {
		d.topicTot[d.topicBucket(obs.Topic)]++
	}
	conv := d.convStateLocked(obs.Conversation, true)
	if conv != nil {
		conv.tokens++
	}
	var prevExperts []int
	var lossSum float64
	for p, l := range d.layers {
		experts, ok := obs.Route[l.Layer]
		if !ok || len(experts) == 0 {
			prevExperts = nil
			continue
		}
		d.scratchLocked(l.Experts)
		valid := d.scratchValid[:0]
		actual := d.scratchSeen[:l.Experts]
		for _, e := range experts {
			if e >= 0 && e < l.Experts && !actual[e] {
				actual[e] = true
				valid = append(valid, e)
			}
		}
		// seen flags are cleared at the end of this layer iteration;
		// prevExperts gets its own buffer because valid is reused.
		if len(valid) == 0 {
			prevExperts = nil
			continue
		}
		ctx := deepPredictContext{PrevExperts: prevExperts, PrevTokenExperts: obs.PrevRoute[l.Layer],
			Topic: obs.Topic, TokenID: obs.TokenID, Conversation: obs.Conversation}
		dists, present := d.featureDistsLocked(p, ctx)
		probs := d.mixedProbsLocked(p, dists, present)
		// Score: top-k hits (k=len(actual)), log-loss, Brier.
		d.scratchLocked(l.Experts)
		order := d.scratchOrder[:l.Experts]
		for i := range order {
			order[i] = i
		}
		sort.Slice(order, func(a, b int) bool {
			if probs[order[a]] != probs[order[b]] {
				return probs[order[a]] > probs[order[b]]
			}
			return order[a] < order[b]
		})
		hits := 0
		for _, e := range order[:len(valid)] {
			if actual[e] {
				hits++
			}
		}
		var ll float64
		for _, e := range valid {
			ll -= math.Log(math.Max(probs[e], 1e-9))
		}
		ll /= float64(len(valid))
		var brier float64
		for e := 0; e < l.Experts; e++ {
			y := 0.0
			if actual[e] {
				y = 1
			}
			brier += (probs[e] - y) * (probs[e] - y)
		}
		brier /= float64(l.Experts)
		res.Layers++
		res.Hits += hits
		res.Actual += len(valid)
		lossSum += ll
		d.metrics.LayerObservations++
		d.metrics.TopKHits += uint64(hits)
		d.metrics.TopKPredicted += uint64(len(valid))
		d.metrics.TopKActual += uint64(len(valid))
		d.metrics.LogLossSum += ll
		d.metrics.BrierSum += brier
		if p < len(d.layerMetrics) {
			lm := &d.layerMetrics[p]
			lm.Observations++
			lm.TopKHits += uint64(hits)
			lm.TopKPredict += uint64(len(valid))
			lm.LogLossSum += ll
		}
		// Hedge update from per-feature log-loss (present features).
		if p < len(d.mixW) {
			k := l.avgK()
			var losses [deepFeatures]float64
			minLoss := math.Inf(1)
			for f := 0; f < deepFeatures; f++ {
				if !present[f] {
					continue
				}
				var fl float64
				for _, e := range valid {
					v := k * dists[f][e]
					if !finiteDeepFloat(v) || v < 1e-9 {
						v = 1e-9 // NaN dist must not poison weights/loss
					}
					fl -= math.Log(v)
				}
				losses[f] = fl / float64(len(valid))
				if losses[f] < minLoss {
					minLoss = losses[f]
				}
				if d.learnSteps[p] == 0 || !finiteDeepFloat(d.featLoss[p][f]) {
					d.featLoss[p][f] = losses[f]
				} else {
					d.featLoss[p][f] += 0.05 * (losses[f] - d.featLoss[p][f])
				}
			}
			eta := 2.0 / math.Sqrt(float64(d.learnSteps[p])+4)
			if eta > 0.5 {
				eta = 0.5
			}
			var wsum float64
			for f := 0; f < deepFeatures; f++ {
				if present[f] {
					d.mixW[p][f] *= math.Exp(-eta * (losses[f] - minLoss))
				}
				if !finiteDeepFloat(d.mixW[p][f]) {
					d.mixW[p][f] = deepDefaultMix[f]
				}
				// Floor: a feature that is useless today (new topic,
				// new conversation) must be able to come back.
				if d.mixW[p][f] < 0.01 {
					d.mixW[p][f] = 0.01
				}
				wsum += d.mixW[p][f]
			}
			if wsum <= 0 || !finiteDeepFloat(wsum) {
				d.mixW[p] = deepDefaultMix
			} else {
				for f := range d.mixW[p] {
					d.mixW[p][f] /= wsum
				}
			}
			d.learnSteps[p]++
		}
		d.updateLayerCountsLocked(p, valid, prevExperts, obs.PrevRoute[l.Layer], obs.Topic, obs.TokenID, conv)
		for _, e := range valid {
			actual[e] = false
		}
		prevExperts = append(d.scratchPrev[:0], valid...)
	}
	if res.Layers > 0 {
		res.Scored = true
		res.LogLoss = lossSum / float64(res.Layers)
	}
	return res
}
