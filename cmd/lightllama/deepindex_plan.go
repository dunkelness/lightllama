package main

// Fetch plans, expected-value prefetch selection, retention/eviction
// scoring and the cost/benefit estimate for the deep index.
//
// A plan is a coalesced set of byte ranges (shard, start, length)
// with the probability that made each range worth fetching. Plans are
// cached inside the reserved plan budget and invalidated by the
// record generation: any observed route makes cached plans stale,
// they are rebuilt on next use, never served stale.

import (
	"fmt"
	"math"
	"sort"
)

type deepRange struct {
	Shard  int
	Start  int64
	Length int64
	Prob   float64 // firing probability of the owning expert (1 = deterministic)
	Kind   string  // deterministic | expert | row | block-missing
	Layer  int
	Expert int // -1 when not an expert range
}

type deepPlan struct {
	Kind             string
	Ranges           []deepRange // coalesced, sorted by (shard,start)
	Bytes            int64       // including coalescing gap bytes
	GapBytes         int64
	Requests         int // == len(Ranges) after coalescing
	ExpectedHitBytes float64
	gen              uint64
	key              string
}

// validDeepProb is the single gate for probabilities entering EV,
// plans and retention: NaN/Inf/outside [0,1] are rejected, never
// clamped into a plausible-looking value. (NaN comparisons are all
// false, so a bare `p < min` / `ev <= 0` check lets NaN through.)
func validDeepProb(p float64) bool {
	return !math.IsNaN(p) && !math.IsInf(p, 0) && p >= 0 && p <= 1
}

func finiteDeepFloat(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func (p *deepPlan) bytesEstimate() int64 {
	// deepRange is 64 B; 80 B/range + 512 B base also covers the plan
	// struct, key string and map entry, so the cache reserve is a
	// hard cap on accounted plan RAM, not an underestimate.
	return int64(len(p.Ranges))*80 + 512
}

// coalesceDeepRanges sorts by (shard,start) and merges ranges that
// overlap, touch, or are separated by at most maxGap bytes. Gap bytes
// are counted honestly in the plan total: coalescing trades bytes for
// requests, it does not create free data.
func coalesceDeepRanges(in []deepRange, maxGap int64) (out []deepRange, gapBytes int64) {
	if len(in) == 0 {
		return nil, 0
	}
	if maxGap < 0 {
		maxGap = 0
	}
	rs := append([]deepRange(nil), in...)
	sort.Slice(rs, func(i, j int) bool {
		if rs[i].Shard != rs[j].Shard {
			return rs[i].Shard < rs[j].Shard
		}
		return rs[i].Start < rs[j].Start
	})
	for _, r := range rs {
		// Reject (do not clamp) ranges with an invalid probability or
		// geometry that would overflow end/gap arithmetic.
		if r.Length <= 0 || r.Start < 0 || r.Shard < 0 || !validDeepProb(r.Prob) ||
			r.Length > math.MaxInt64-r.Start {
			continue
		}
		if n := len(out); n > 0 {
			last := &out[n-1]
			lastEnd := last.Start + last.Length
			if r.Shard == last.Shard && r.Start-lastEnd <= maxGap {
				if r.Start > lastEnd {
					gapBytes += r.Start - lastEnd
				}
				if end := r.Start + r.Length; end > lastEnd {
					last.Length = end - last.Start
				}
				if r.Prob > last.Prob {
					last.Prob = r.Prob
				}
				continue
			}
		}
		out = append(out, r)
	}
	return out, gapBytes
}

func finishDeepPlan(kind, key string, gen uint64, ranges []deepRange, maxGap int64) *deepPlan {
	coalesced, gap := coalesceDeepRanges(ranges, maxGap)
	p := &deepPlan{Kind: kind, Ranges: coalesced, GapBytes: gap, Requests: len(coalesced), gen: gen, key: key}
	for _, r := range coalesced {
		if r.Length > math.MaxInt64-p.Bytes {
			p.Bytes = math.MaxInt64
		} else {
			p.Bytes += r.Length
		}
		p.ExpectedHitBytes += r.Prob * float64(r.Length)
	}
	if !finiteDeepFloat(p.ExpectedHitBytes) || p.ExpectedHitBytes > float64(p.Bytes) {
		// Unreachable with valid probs; keep the invariant explicit.
		p.ExpectedHitBytes = math.Min(math.Max(p.ExpectedHitBytes, 0), float64(p.Bytes))
		if math.IsNaN(p.ExpectedHitBytes) {
			p.ExpectedHitBytes = 0
		}
	}
	return p
}

// cachedPlanLocked returns a fresh cached plan or builds, caches
// (evicting other plans to stay inside the reserve) and returns it.
// A plan larger than the whole reserve is returned uncached.
func (d *deepIndex) cachedPlanLocked(key string, build func() *deepPlan) *deepPlan {
	if p, ok := d.plans[key]; ok && p.gen == d.gen {
		return p
	}
	p := build()
	if p == nil {
		return nil
	}
	if old, ok := d.plans[key]; ok {
		d.planBytes -= old.bytesEstimate()
		delete(d.plans, key)
	}
	if p.bytesEstimate() > d.planCap {
		return p
	}
	for d.planBytes+p.bytesEstimate() > d.planCap {
		evicted := false
		for k, v := range d.plans {
			d.planBytes -= v.bytesEstimate()
			delete(d.plans, k)
			evicted = true
			break
		}
		if !evicted {
			break
		}
	}
	d.plans[key] = p
	d.planBytes += p.bytesEstimate()
	return p
}

// deterministicPlan is the critical+hot trunk fetch set (row-addressable
// tables excluded: only touched rows are ever fetched). This is the
// prewarm plan, coalesced.
func (d *deepIndex) deterministicPlan(maxGap int64) *deepPlan {
	if d == nil {
		return nil
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.disabled || d.idx == nil {
		return nil
	}
	key := fmt.Sprintf("det:%d", maxGap)
	return d.cachedPlanLocked(key, func() *deepPlan {
		var ranges []deepRange
		for _, e := range d.idx.Entries {
			if e.Expert >= 0 && e.Class == tensorClassExpertRoute {
				continue
			}
			if e.RowAddressable || e.Length <= 0 {
				continue
			}
			if e.Heat != indexHeatCritical && e.Heat != indexHeatHot {
				continue
			}
			ranges = append(ranges, deepRange{Shard: e.Shard, Start: e.Start, Length: e.Length,
				Prob: 1, Kind: "deterministic", Layer: e.Layer, Expert: -1})
		}
		return finishDeepPlan("deterministic", key, d.gen, ranges, maxGap)
	})
}

// expertRangesLocked expands predicted experts to their part ranges.
func (d *deepIndex) expertRangesLocked(preds []deepPrediction) []deepRange {
	var ranges []deepRange
	for _, pr := range preds {
		p, ok := d.layerPos[pr.Layer]
		if !ok {
			continue
		}
		l := d.layers[p]
		if pr.Expert < 0 || pr.Expert >= l.Experts {
			continue
		}
		for _, ei := range l.ExpertParts[pr.Expert] {
			e := d.idx.Entries[ei]
			ranges = append(ranges, deepRange{Shard: e.Shard, Start: e.Start, Length: e.Length,
				Prob: pr.Prob, Kind: "expert", Layer: pr.Layer, Expert: pr.Expert})
		}
	}
	return ranges
}

// layerPlan is the top-k predicted experts of one layer as coalesced
// ranges, priced with their probabilities.
func (d *deepIndex) layerPlan(layer int, ctx deepPredictContext, k int, maxGap int64) *deepPlan {
	if d == nil {
		return nil
	}
	// predictExperts takes the lock itself; plan cache is keyed only
	// for context-free plans, contextual plans are built fresh.
	preds := d.predictExperts(layer, ctx, k)
	if preds == nil {
		return nil
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.disabled || d.idx == nil {
		return nil
	}
	return finishDeepPlan("layer", "", d.gen, d.expertRangesLocked(preds), maxGap)
}

// promptPlan chains predictions across layers for a prompt context
// (topic/token/conversation): each layer's top-k predicted experts
// become the next layer's PrevExperts, so transition structure
// shapes the whole plan. Returns the per-layer predictions (for
// retention pricing) and the coalesced range plan (bytes, gap bytes,
// expected hit bytes). Transient: built per generation, never
// cached unless the caller enabled the plan reserve for other
// plans. This is the "what will this prompt probably need" plan;
// it prices and retains, it does not fetch — fetching stays with
// the single per-layer EV gate in index_wiring.go, so prompt-plan
// bytes are never double-counted as prefetch.
func (d *deepIndex) promptPlan(ctx deepPredictContext, kPerLayer int, maxGap int64) ([]deepPrediction, *deepPlan) {
	if d == nil {
		return nil, nil
	}
	d.mu.RLock()
	layers := make([]int, len(d.layers))
	for i, l := range d.layers {
		layers[i] = l.Layer
	}
	disabled := d.disabled
	d.mu.RUnlock()
	if disabled || len(layers) == 0 {
		return nil, nil
	}
	var allPreds []deepPrediction
	prev := ctx.PrevExperts
	for _, layer := range layers {
		c := ctx
		c.PrevExperts = prev
		preds := d.predictExperts(layer, c, kPerLayer)
		allPreds = append(allPreds, preds...)
		prev = prev[:0]
		for _, pr := range preds {
			prev = append(prev, pr.Expert)
		}
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.disabled || d.idx == nil {
		return nil, nil
	}
	return allPreds, finishDeepPlan("prompt", "", d.gen, d.expertRangesLocked(allPreds), maxGap)
}

// topicPlan is promptPlan's range set only (library callers).
func (d *deepIndex) topicPlan(ctx deepPredictContext, kPerLayer int, maxGap int64) *deepPlan {
	_, plan := d.promptPlan(ctx, kPerLayer, maxGap)
	if plan != nil {
		plan.Kind = "topic"
	}
	return plan
}

// hotRowRanges returns coalesced ranges of rows used at least minUses
// times in one row-addressable entry: the pin/prefetch set for embed
// and LM-head rows. Adjacent hot rows merge; gaps up to maxGapRows
// cold rows are bridged (counted as gap bytes).
func (d *deepIndex) hotRowRanges(entry int, minUses uint32, maxGapRows int64) []deepRange {
	if d == nil {
		return nil
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.disabled {
		return nil
	}
	t := d.rowsByEntry[entry]
	if t == nil {
		return nil
	}
	var ranges []deepRange
	var runStart, lastHot int64 = -1, -1
	flush := func() {
		if runStart >= 0 {
			ranges = append(ranges, deepRange{Shard: t.Shard, Start: t.Start + runStart*t.RowBytes,
				Length: (lastHot - runStart + 1) * t.RowBytes, Prob: 1, Kind: "row", Layer: -1, Expert: -1})
		}
	}
	for r := int64(0); r < t.Rows; r++ {
		if t.Uses[r] < minUses {
			continue
		}
		if runStart < 0 {
			runStart, lastHot = r, r
		} else if r-lastHot-1 <= maxGapRows {
			lastHot = r
		} else {
			flush()
			runStart, lastHot = r, r
		}
	}
	flush()
	return ranges
}

// missingBlockRanges returns the byte ranges inside [start,length) of
// one entry whose block units are not marked present: the exact
// partial-fetch set at unit granularity. Coarser units may overfetch
// inside a unit; that is the recorded degradation, not hidden.
func (d *deepIndex) missingBlockRanges(entry int, start, length int64) []deepRange {
	if d == nil {
		return nil
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.disabled {
		return nil
	}
	t := d.blocksByEntry[entry]
	if t == nil {
		return nil
	}
	lo, hi, ok := t.unitSpan(start, length)
	if !ok {
		return nil
	}
	unitBytes := t.BlockBytes * t.UnitBlocks
	var ranges []deepRange
	var runStart int64 = -1
	for u := lo; u <= hi+1; u++ {
		missing := u <= hi && t.Present[u/64]>>(u%64)&1 == 0
		if missing && runStart < 0 {
			runStart = u
		}
		if !missing && runStart >= 0 {
			s := t.Start + runStart*unitBytes
			end := t.Start + u*unitBytes
			if end > t.Start+t.Length {
				end = t.Start + t.Length
			}
			ranges = append(ranges, deepRange{Shard: t.Shard, Start: s, Length: end - s,
				Prob: 1, Kind: "block-missing", Layer: -1, Expert: -1})
			runStart = -1
		}
	}
	return ranges
}

// --- expected value -------------------------------------------------

// deepEVOptions prices speculation on a concrete link. Bandwidth and
// RTT must be measured/declared by the caller: with no bandwidth the
// planner refuses to guess and returns no decisions.
type deepEVOptions struct {
	BandwidthBPS float64 // bytes/sec available to prefetch
	RTTms        float64 // demand-fetch round trip saved on a hit
	WasteFactor  float64 // cost of a wasted byte vs a useful one (0 => 1)
	MaxBytes     int64   // byte budget for this batch (0 = unbounded)
	DeadlineMs   float64 // fetch must land within this to count (0 = no deadline)
	MinProb      float64
	// PresentFraction, when set, discounts bytes already resident.
	PresentFraction func(layer, expert int) float64
}

type deepEVDecision struct {
	Layer      int
	Expert     int
	Prob       float64
	Bytes      int64 // full expert bytes
	FetchBytes int64 // bytes actually to fetch (resident part excluded)
	FetchMs    float64
	SaveMs     float64 // stall saved if it hits
	EVms       float64 // expected value in ms of stall
	EVPerByte  float64
}

// validDeepEVOptions fails closed on any non-finite or nonsensical
// link pricing: NaN bandwidth/RTT/waste/deadline/MinProb and negative
// values produce no decisions at all, never a NaN EV ranking.
// WasteFactor 0 keeps its documented meaning (=> 1); MaxBytes 0 is
// unbounded, negative is invalid.
func validDeepEVOptions(o deepEVOptions) bool {
	return finiteDeepFloat(o.BandwidthBPS) && o.BandwidthBPS > 0 &&
		finiteDeepFloat(o.RTTms) && o.RTTms >= 0 &&
		finiteDeepFloat(o.WasteFactor) && o.WasteFactor >= 0 &&
		finiteDeepFloat(o.DeadlineMs) && o.DeadlineMs >= 0 &&
		validDeepProb(o.MinProb) && o.MaxBytes >= 0
}

// breakEvenProb is the firing probability at which prefetching one
// expert is EV-neutral on this link: p*save = (1-p)*waste*fetch.
// Invalid pricing returns 1 (never prefetch).
func breakEvenProb(fetchBytes int64, o deepEVOptions) float64 {
	if fetchBytes <= 0 || !validDeepEVOptions(o) {
		return 1
	}
	fetchMs := float64(fetchBytes) / o.BandwidthBPS * 1000
	save := o.RTTms + fetchMs
	waste := o.WasteFactor
	if waste == 0 {
		waste = 1
	}
	be := waste * fetchMs / (save + waste*fetchMs)
	if !validDeepProb(be) {
		return 1
	}
	return be
}

// planPrefetchEV selects positive-EV experts from predictions, greedy
// by EV per fetched byte under MaxBytes. Model: a hit saves the
// demand stall (RTT + fetch time); a miss wastes the fetch time's
// bandwidth (scaled by WasteFactor, >1 when the link is contended or
// eviction pressure is real). A deadline discounts probability by the
// fraction of the fetch that can land in time. Selected decisions are
// returned in selection order; record outcomes with
// recordPrefetchOutcome so predicted EV is audited against realised.
func planPrefetchEV(preds []deepPrediction, o deepEVOptions) []deepEVDecision {
	if !validDeepEVOptions(o) {
		return nil
	}
	waste := o.WasteFactor
	if waste == 0 {
		waste = 1
	}
	var cands []deepEVDecision
	for _, pr := range preds {
		// Reject invalid probabilities outright: NaN would slip past
		// every comparison below, >1 inflates EV, <0 is nonsense.
		if !validDeepProb(pr.Prob) || pr.Prob < o.MinProb || pr.Bytes <= 0 {
			continue
		}
		fetch := pr.Bytes
		if o.PresentFraction != nil {
			f := o.PresentFraction(pr.Layer, pr.Expert)
			if !finiteDeepFloat(f) {
				continue // unknown residency: do not speculate
			}
			if f < 0 {
				f = 0
			}
			if f > 1 {
				f = 1
			}
			fetch = int64(float64(pr.Bytes) * (1 - f))
		}
		if fetch <= 0 {
			continue // already resident: nothing to speculate on
		}
		fetchMs := float64(fetch) / o.BandwidthBPS * 1000
		save := o.RTTms + fetchMs
		p := pr.Prob
		if o.DeadlineMs > 0 && fetchMs > o.DeadlineMs {
			p *= o.DeadlineMs / fetchMs
		}
		ev := p*save - (1-p)*waste*fetchMs
		evPerByte := ev / float64(fetch)
		if !finiteDeepFloat(fetchMs) || !finiteDeepFloat(save) ||
			!finiteDeepFloat(ev) || !finiteDeepFloat(evPerByte) || ev <= 0 {
			continue
		}
		cands = append(cands, deepEVDecision{Layer: pr.Layer, Expert: pr.Expert, Prob: pr.Prob,
			Bytes: pr.Bytes, FetchBytes: fetch, FetchMs: fetchMs, SaveMs: save,
			EVms: ev, EVPerByte: evPerByte})
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].EVPerByte != cands[j].EVPerByte {
			return cands[i].EVPerByte > cands[j].EVPerByte
		}
		return cands[i].EVms > cands[j].EVms
	})
	var out []deepEVDecision
	var spent int64
	seen := make(map[[2]int]bool, len(cands))
	for _, c := range cands {
		// One fetch per expert: a duplicated prediction must not be
		// charged (or fetched) twice against the cap.
		key := [2]int{c.Layer, c.Expert}
		if seen[key] {
			continue
		}
		// Hard cap, overflow-safe: spent <= MaxBytes is an invariant,
		// so MaxBytes-spent never underflows and spent+FetchBytes is
		// never computed where it could wrap past the cap.
		if o.MaxBytes > 0 && c.FetchBytes > o.MaxBytes-spent {
			continue
		}
		seen[key] = true
		spent += c.FetchBytes
		out = append(out, c)
	}
	return out
}

// --- retention / eviction -------------------------------------------

// deepRetentionItem scores one expert for keeping resident (SSD cache
// or RAM): predicted probability under a context, aged by recency,
// divided by bytes. Evict lowest value density first.
type deepRetentionItem struct {
	Layer        int
	Expert       int
	Bytes        int64
	Prob         float64
	AgeEpochs    uint32
	Score        float64 // prob * age decay
	ValueDensity float64 // score per MiB
}

// retentionItems scores every expert. ctx (topic/token/conversation)
// personalises probabilities; zero ctx = global fire/transition-free
// prior. Age decay half-life ~10k routed tokens: an expert hot last
// month and cold since is eviction fodder even with a big fire count.
func (d *deepIndex) retentionItems(ctx deepPredictContext) []deepRetentionItem {
	if d == nil {
		return nil
	}
	d.mu.RLock()
	layers := make([]int, len(d.layers))
	for i, l := range d.layers {
		layers[i] = l.Layer
	}
	epoch := d.epoch
	disabled := d.disabled
	d.mu.RUnlock()
	if disabled {
		return nil
	}
	var items []deepRetentionItem
	for _, layer := range layers {
		preds := d.predictExperts(layer, ctx, 0)
		d.mu.RLock()
		p := d.layerPos[layer]
		l := d.layers[p]
		for _, pr := range preds {
			age := epoch - l.LastEpoch[pr.Expert]
			if l.LastEpoch[pr.Expert] == 0 {
				age = epoch
			}
			score := 0.0
			if validDeepProb(pr.Prob) {
				score = pr.Prob * math.Exp(-float64(age)/10000)
			}
			density := 0.0
			if pr.Bytes > 0 && finiteDeepFloat(score) {
				density = score / (float64(pr.Bytes) / (1 << 20))
			}
			if !finiteDeepFloat(score) {
				score = 0
			}
			if !finiteDeepFloat(density) {
				density = 0
			}
			items = append(items, deepRetentionItem{Layer: layer, Expert: pr.Expert,
				Bytes: pr.Bytes, Prob: pr.Prob, AgeEpochs: age, Score: score, ValueDensity: density})
		}
		d.mu.RUnlock()
	}
	return items
}

// evictionCandidates returns the n lowest-value-density experts:
// evict these first. Ties break toward larger bytes (free more).
func (d *deepIndex) evictionCandidates(ctx deepPredictContext, n int) []deepRetentionItem {
	items := d.retentionItems(ctx)
	sort.Slice(items, func(i, j int) bool {
		if items[i].ValueDensity != items[j].ValueDensity {
			return items[i].ValueDensity < items[j].ValueDensity
		}
		return items[i].Bytes > items[j].Bytes
	})
	if n > 0 && n < len(items) {
		items = items[:n]
	}
	return items
}

// retentionPlan greedily keeps highest value density under a byte
// capacity; the rest is the eviction set, in eviction order.
func (d *deepIndex) retentionPlan(ctx deepPredictContext, capacityBytes int64) (keep, evict []deepRetentionItem, keepBytes int64) {
	items := d.retentionItems(ctx)
	sort.Slice(items, func(i, j int) bool {
		if items[i].ValueDensity != items[j].ValueDensity {
			return items[i].ValueDensity > items[j].ValueDensity
		}
		return items[i].Bytes < items[j].Bytes
	})
	if capacityBytes < 0 {
		capacityBytes = 0
	}
	for _, it := range items {
		// Hard capacity, overflow-safe (keepBytes <= capacityBytes).
		if it.Bytes >= 0 && it.Bytes <= capacityBytes-keepBytes {
			keep = append(keep, it)
			keepBytes += it.Bytes
		} else {
			evict = append(evict, it)
		}
	}
	// Eviction order: lowest density first.
	sort.Slice(evict, func(i, j int) bool { return evict[i].ValueDensity < evict[j].ValueDensity })
	return keep, evict, keepBytes
}

// --- cost / benefit ---------------------------------------------------

type deepLink struct {
	BandwidthBPS float64
	RTTms        float64
}

type deepCostBenefit struct {
	Report              deepIndexReport // analytic, no allocation
	Routed              bool
	Layers              int
	ExpertsTotal        int
	DeterministicBytes  int64
	RowAddressableBytes int64
	RoutedBytes         int64
	TypicalExpertBytes  int64
	BreakEvenProb       float64 // 0 when no link given
	Recommend           bool
	Reasons             []string
}

// estimateDeepIndexReport mirrors buildDeepIndex sizing analytically.
// A test asserts estimate == build bytes on synthetic shapes so the
// two cannot silently drift.
func estimateDeepIndexReport(idx *modelIndex, cfg deepIndexConfig) deepIndexReport {
	rep := deepIndexReport{BudgetBytes: cfg.BudgetBytes}
	if idx == nil || cfg.BudgetBytes <= 0 {
		return rep
	}
	if cfg.BudgetBytes > deepIndexMaxBudgetBytes {
		cfg.BudgetBytes = deepIndexMaxBudgetBytes
		rep.BudgetBytes = cfg.BudgetBytes
	}
	sh := censusDeepShape(idx)
	rep.Skipped = deepSkippedComponents(idx, sh, cfg)
	remaining := cfg.BudgetBytes
	spend := func(name string, units, bytes int64, note string) bool {
		if bytes < 0 || bytes > remaining {
			return false
		}
		remaining -= bytes
		rep.Bytes += bytes
		rep.Components = append(rep.Components, deepComponentCost{name, units, bytes, note})
		return true
	}
	if !spend("fire+geometry", int64(len(sh.layerNums)), deepFireBytes(sh), "per-expert counts and exact bytes") {
		rep.Reason = "budget below irreducible core (fire counts + expert geometry)"
		return rep
	}
	if tb := deepTransBytes(sh); tb > 0 {
		if !spend("transitions", tb/2, tb, "dense layer->layer expert matrix, uint16") {
			rep.Degraded = append(rep.Degraded, "transitions dropped: over budget")
		}
	}
	if cfg.Persist {
		if pb := deepPersistBytes(sh); pb > 0 {
			if !spend("persistence", pb/2, pb, "dense prev-token same-layer expert matrix, uint16") {
				rep.Degraded = append(rep.Degraded, "persistence dropped: over budget")
			}
		}
	}
	if cb := deepCoactBytes(sh); cfg.Coact && cb > 0 {
		if !spend("coactivation", cb/2, cb, "dense within-layer expert matrix, uint16") {
			rep.Degraded = append(rep.Degraded, "coactivation dropped: over budget")
		}
	}
	topics := cfg.Topics
	for topics > 0 && deepTopicBytes(sh, topics) > remaining {
		topics /= 2
	}
	if topics > 0 && len(sh.layerNums) > 0 {
		if topics < cfg.Topics {
			rep.Degraded = append(rep.Degraded, fmt.Sprintf("topics %d->%d buckets: budget", cfg.Topics, topics))
		}
		spend("topics", deepTopicBytes(sh, topics)/2, deepTopicBytes(sh, topics), "per-topic expert profile, uint16")
	} else if cfg.Topics > 0 && len(sh.layerNums) > 0 {
		rep.Degraded = append(rep.Degraded, "topics dropped: over budget")
	}
	if len(sh.layerNums) > 0 {
		learnBytes := deepLearnBytes(sh)
		if !spend("learn", int64(len(sh.layerNums)), learnBytes, "per-layer mixing weights, feature loss, metrics") {
			rep.Degraded = append(rep.Degraded, "online mixing weights dropped: over budget")
		}
		tokenCap := remaining
		if c := cfg.BudgetBytes / 4; tokenCap > c {
			tokenCap = c
		}
		buckets := cfg.TokenBuckets
		for buckets > 0 && deepTokenBytes(sh, buckets) > tokenCap {
			buckets /= 2
		}
		if buckets > 0 {
			if buckets < cfg.TokenBuckets {
				rep.Degraded = append(rep.Degraded, fmt.Sprintf("token buckets %d->%d: budget", cfg.TokenBuckets, buckets))
			}
			spend("token", deepTokenBytes(sh, buckets), deepTokenBytes(sh, buckets), "hashed token->expert counts, uint8")
		} else if cfg.TokenBuckets > 0 {
			rep.Degraded = append(rep.Degraded, "token learning dropped: over budget")
		}
		var convCells int64
		for _, e := range sh.experts {
			convCells = deepSatAdd(convCells, int64(e))
		}
		if !spend("conversation", convCells, deepSatMul(convCells, 4*deepIndexMaxConversations), "per-session expert EMA reserve (8 sessions)") {
			rep.Degraded = append(rep.Degraded, "conversation state dropped: over budget")
		}
	}
	addRows := func(entries []int, name, note string) {
		if len(entries) == 0 {
			return
		}
		slim := false
		if deepRowBytes(idx, entries, false) > remaining {
			slim = true
			if deepRowBytes(idx, entries, true) > remaining {
				rep.Degraded = append(rep.Degraded, name+" dropped: over budget")
				return
			}
			rep.Degraded = append(rep.Degraded, name+" slim (uses only, no recency/heat): budget")
		}
		var rows int64
		for _, ei := range entries {
			rows = deepSatAdd(rows, idx.Entries[ei].Rows)
		}
		spend(name, rows, deepRowBytes(idx, entries, slim), note)
	}
	if cfg.Rows {
		addRows(sh.rowEntries, "rows", "row-addressable tables, 9 B/row (4 slim)")
	}
	var planCap int64
	if cfg.PlanCache {
		planCap = deepPlanReserveBytes(idx, cfg.BudgetBytes)
	}
	if planCap > remaining {
		planCap = remaining
	}
	if planCap > 0 {
		spend("plans", planCap/32, planCap, "cached coalesced fetch plans (reserve)")
	}
	if cfg.AllRows {
		addRows(sh.allRowExtra, "rows-all", "every matrix tensor's rows (opt-in)")
	}
	if cfg.Blocks && sh.totalBlocks > 0 {
		capBytes := cfg.BudgetBytes * 2 / 5
		if capBytes > remaining {
			capBytes = remaining
		}
		unit := int64(1)
		done := false
		for unit <= 1<<20 && !done {
			var units, bytes int64
			for _, ei := range sh.blockEntry {
				e := idx.Entries[ei]
				blocks := e.Length / int64(e.BlockBytes)
				u := (blocks + unit - 1) / unit
				units = deepSatAdd(units, u)
				bytes = deepSatAdd(bytes, deepBlockBytesFor(u))
			}
			if bytes <= capBytes {
				if unit > 1 {
					rep.Degraded = append(rep.Degraded, fmt.Sprintf("blocks coarsened: 1 unit = %d quant blocks", unit))
				}
				spend("blocks", units, bytes, "2-bit heat + 1-bit present per unit")
				done = true
			}
			unit *= 2
		}
		if !done {
			rep.Degraded = append(rep.Degraded, "blocks dropped: no room under 40% cap")
		}
	}
	rep.Enabled = true
	return rep
}

// adaptDeepIndexConfig makes the default-on profile adaptive to
// the machine and the model, without ever raising the user's
// ceiling:
//   - dense model (no routed experts) and no explicit library
//     materialisation requested: disabled. Deep evidence cannot
//     feed expert prediction there, so every byte would be filler;
//     RAM stays with KV/resident trunk.
//   - known RAM: budget capped at RAM/32 (KV may use RAM/4; the
//     deep index gets an eighth of that), floored at 1 MiB so a
//     tiny machine degrades components instead of vanishing, and
//     never above the 200 MiB hard ceiling. Unknown RAM (non-Linux
//     totalRAMBytes) keeps the configured ceiling; useful-component
//     sizing still bounds actual allocation far below it on
//     typical MoE shapes.
//
// The returned note is for stderr diagnostics.
func adaptDeepIndexConfig(idx *modelIndex, cfg deepIndexConfig, ramBytes int64) (deepIndexConfig, string) {
	if !cfg.Enabled || idx == nil {
		return cfg, cfg.Reason
	}
	sh := censusDeepShape(idx)
	if !sh.routed && !cfg.Coact && !cfg.Rows && !cfg.AllRows && !cfg.Blocks && !cfg.PlanCache && cfg.TokenBuckets <= 0 {
		cfg.Enabled = false
		cfg.Reason = "dense model: no routed experts, deep evidence cannot feed prediction (RAM left to KV; LIGHTLLAMA_DEEP_INDEX_BLOCKS/ROWS=1 for library materialisation)"
		return cfg, cfg.Reason
	}
	if cfg.BudgetBytes > deepIndexMaxBudgetBytes {
		cfg.BudgetBytes = deepIndexMaxBudgetBytes
	}
	note := cfg.Reason
	if ramBytes > 0 {
		capBytes := ramBytes / 32
		if capBytes < 1<<20 {
			capBytes = 1 << 20
		}
		if cfg.BudgetBytes > capBytes {
			cfg.BudgetBytes = capBytes
			note = fmt.Sprintf("adaptive budget %d B (RAM/32 cap, ceiling 200 MiB; LIGHTLLAMA_DEEP_INDEX=0 to disable)", capBytes)
			cfg.Reason = note
		}
	}
	return cfg, note
}

// deepIndexCostBenefit answers "is the deep index worth its RAM for
// this model" without allocating it. The benefit side is structural
// (what becomes predictable/priceable), never a promised speedup:
// realised benefit is what Metrics() measures after enabling.
func deepIndexCostBenefit(idx *modelIndex, cfg deepIndexConfig, link deepLink) deepCostBenefit {
	var cb deepCostBenefit
	if idx == nil {
		cb.Reasons = append(cb.Reasons, "no model index")
		return cb
	}
	if cfg.BudgetBytes <= 0 {
		cfg.BudgetBytes = deepIndexMaxBudgetBytes
	}
	cb.Report = estimateDeepIndexReport(idx, cfg)
	sh := censusDeepShape(idx)
	cb.Routed = sh.routed
	cb.Layers = len(sh.layerNums)
	for _, e := range sh.experts {
		cb.ExpertsTotal += e
	}
	for _, e := range idx.Entries {
		switch {
		case e.Class == tensorClassExpertRoute && e.Expert >= 0:
			cb.RoutedBytes += e.Length
		case e.RowAddressable:
			cb.RowAddressableBytes += e.Length
		case e.Expert == -1 && (e.Heat == indexHeatCritical || e.Heat == indexHeatHot):
			cb.DeterministicBytes += e.Length
		}
	}
	if cb.ExpertsTotal > 0 {
		cb.TypicalExpertBytes = cb.RoutedBytes / int64(cb.ExpertsTotal)
	}
	if finiteDeepFloat(link.BandwidthBPS) && link.BandwidthBPS > 0 &&
		finiteDeepFloat(link.RTTms) && link.RTTms >= 0 && cb.TypicalExpertBytes > 0 {
		cb.BreakEvenProb = breakEvenProb(cb.TypicalExpertBytes,
			deepEVOptions{BandwidthBPS: link.BandwidthBPS, RTTms: link.RTTms})
	}
	if !cb.Routed {
		cb.Reasons = append(cb.Reasons,
			"dense model: no routed experts, so transitions/persistence/topic/conversation learning have nothing to predict; the adaptive default disables the deep index here",
			"only explicit library materialisation (rows, block presence, deterministic plan) remains — usually worth a small budget, not 200 MiB; RAM is better spent on KV/resident trunk")
		if cb.RowAddressableBytes > 2<<30 {
			cb.Recommend = true
			cb.Reasons = append(cb.Reasons, "row-addressable tables exceed 2 GiB: hot-row materialisation alone can justify a modest budget")
		}
		return cb
	}
	has := map[string]bool{}
	for _, c := range cb.Report.Components {
		has[c.Name] = true
	}
	if has["transitions"] && has["topics"] {
		cb.Recommend = true
		cb.Reasons = append(cb.Reasons, fmt.Sprintf(
			"routed model (%d layers, %d experts): route-fed learning state fits in %d of %d budget bytes (ceiling, not target); prediction, EV prefetch and retention become priceable per expert",
			cb.Layers, cb.ExpertsTotal, cb.Report.Bytes, cb.Report.BudgetBytes))
	} else {
		cb.Reasons = append(cb.Reasons, "budget too small for transitions+topics together: raise LIGHTLLAMA_DEEP_INDEX_MB or accept degraded prediction")
	}
	for _, skipped := range cb.Report.Skipped {
		cb.Reasons = append(cb.Reasons, "not materialised (does not feed the route): "+skipped)
	}
	if cb.BreakEvenProb > 0 {
		cb.Reasons = append(cb.Reasons, fmt.Sprintf(
			"on the given link a typical expert (%d B) breaks even at firing probability %.3f; predictions below that must not be prefetched",
			cb.TypicalExpertBytes, cb.BreakEvenProb))
	}
	cb.Reasons = append(cb.Reasons,
		"opportunity cost: these bytes are not KV/context; the kill criterion is measured prediction quality (route precision/recall and wasted-byte ledger in metricsString), and LIGHTLLAMA_DEEP_INDEX=0 is the switch",
		"block heat/presence is the least valuable component: not materialised by default, capped/coarsened first when explicitly enabled")
	return cb
}
