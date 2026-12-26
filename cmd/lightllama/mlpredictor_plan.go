package main

// Decisions priced from the ML predictor (mlpredictor.go): whether a
// speculative download is worth its CDN bytes (expected value), which
// resident experts earn RAM / SSD retention by probable reuse, and
// which improbable ones to evict first. Plus the minimal, safe
// integration adapters for expertPredictor (hybrid.go/predictor.go)
// and modelIndex (modelindex.go) — new-file only, no hot-path edits.
//
// The economics reuse predictor.go's selectPrefetchEV for download
// admission (value-density order, slack decay, congestion shadow
// price, cold-guess suppression) so there is exactly one EV rule in
// the codebase; what the ML layer adds is the probability itself:
// P(used within the horizon), learned per layer/token/topic/
// conversation with measured recurrence, instead of next-token only.

import "sort"

// Planning defaults when the caller has no measured link/disk speed.
// They only set the RAM-vs-SSD-vs-CDN exchange rate; callers with
// real measurements should pass them.
const (
	mlDefaultBandwidthBps = 25e6  // cold CDN link
	mlDefaultSSDReadBps   = 500e6 // local NVMe sequential-ish read
)

// --- download EV -------------------------------------------------------------

// mlDownloadCandidate is one expert that could be fetched before it
// is demanded. Bytes is the exact CDN cost (modelIndex knows it).
type mlDownloadCandidate struct {
	Layer  int
	Expert int
	Bytes  int64
	InRAM  bool
	OnSSD  bool
	// HasProb/Prob override the model with a caller-supplied
	// P(used within the budget horizon) — e.g. from a router trace
	// or the heuristic predictor. Without it the ML reuse
	// probability over the horizon is used.
	HasProb bool
	Prob    float64
}

// mlDownloadBudget is the link/deadline context downloads are priced
// against. Zero BandwidthBps/SlackSeconds = planning defaults / no
// deadline decay; MaxBytes 0 = no hard cap (selectPrefetchEV rule).
type mlDownloadBudget struct {
	HorizonTokens int64   // reuse window the download must pay off in; default 32
	BandwidthBps  float64 // measured CDN throughput
	SlackSeconds  float64 // compute time before the layer is needed
	MaxBytes      int64
	MinProb       float64 // reuse-probability floor regardless of EV
	Congestion    float64 // 0 idle link .. 1 waste delays demand byte-for-byte
	AllowCold     bool    // explicitly budget no-evidence speculation
}

func (b mlDownloadBudget) normalized() mlDownloadBudget {
	if b.HorizonTokens <= 0 {
		b.HorizonTokens = 32
	}
	if b.BandwidthBps <= 0 {
		b.BandwidthBps = mlDefaultBandwidthBps
	}
	b.Congestion = clampFloat(b.Congestion, 0, 1)
	return b
}

// mlDownloadDecision is one candidate with its verdict and economics.
type mlDownloadDecision struct {
	Candidate          mlDownloadCandidate
	Prob               float64 // P(used within horizon) the decision used
	Cold               bool    // no routing evidence behind Prob
	Admit              bool
	Reason             string // download | already_ram | already_ssd | cold | min_prob | budget | ev
	ExpectedSavedSec   float64
	ExpectedWasteBytes float64
	NetEVSec           float64 // p*saved - congestion*(1-p)*fetch
}

// mlDownloadPlan is the admission result. EV is predictor.go's plan
// (fetch order, expected hits/waste/saved) for the admitted set.
type mlDownloadPlan struct {
	Decisions []mlDownloadDecision // admitted first, in fetch order
	EV        prefetchEVPlan
}

// planDownloads prices candidates for ctx's layer and admits the
// positive-EV prefix under the budget. Residents (RAM/SSD) are
// admitted free and never counted as downloads. Note the result with
// noteDownloadPlan so hit/waste is measured, not assumed.
func (m *mlPredictor) planDownloads(ctx mlContext, cands []mlDownloadCandidate, budget mlDownloadBudget) mlDownloadPlan {
	budget = budget.normalized()
	m.mu.Lock()
	probs, cold := m.probsLocked(ctx)
	decisions := make([]mlDownloadDecision, 0, len(cands))
	evCands := make([]prefetchCandidate, 0, len(cands))
	for _, c := range cands {
		d := mlDownloadDecision{Candidate: c}
		if c.HasProb {
			d.Prob = clampFloat(c.Prob, 0, 0.999)
		} else {
			d.Prob = m.reuseProbLocked(ctx, c.Expert, budget.HorizonTokens, probs, -1)
			d.Cold = cold
		}
		fetchSec := float64(c.Bytes) / budget.BandwidthBps
		d.ExpectedSavedSec = d.Prob * fetchSec
		d.ExpectedWasteBytes = (1 - d.Prob) * float64(c.Bytes)
		d.NetEVSec = d.ExpectedSavedSec - budget.Congestion*(1-d.Prob)*fetchSec
		decisions = append(decisions, d)
		evCands = append(evCands, prefetchCandidate{
			Expert: c.Expert,
			Prob:   d.Prob,
			Bytes:  c.Bytes,
			Cached: c.InRAM || c.OnSSD,
			Cold:   d.Cold,
		})
	}
	m.mu.Unlock()

	ev := selectPrefetchEV(evCands, prefetchEVBudget{
		BandwidthBps: budget.BandwidthBps,
		SlackSeconds: budget.SlackSeconds,
		MaxBytes:     budget.MaxBytes,
		MinProb:      budget.MinProb,
		Congestion:   budget.Congestion,
		AllowCold:    budget.AllowCold,
	})
	admitted := map[int]bool{}
	for _, c := range ev.Admitted {
		admitted[c.Expert] = true
	}
	for i := range decisions {
		d := &decisions[i]
		d.Admit = admitted[d.Candidate.Expert]
		switch {
		case d.Candidate.InRAM:
			d.Reason = "already_ram"
		case d.Candidate.OnSSD:
			d.Reason = "already_ssd"
		case d.Admit:
			d.Reason = "download"
		case d.Cold && !budget.AllowCold:
			d.Reason = "cold"
		case d.Prob < budget.MinProb:
			d.Reason = "min_prob"
		case budget.MaxBytes > 0 && ev.AdmittedBytes+d.Candidate.Bytes > budget.MaxBytes:
			d.Reason = "budget"
		default:
			d.Reason = "ev"
		}
	}
	// Admitted first in fetch order (EV plan order), then rejected
	// by probability: the caller fetches Decisions[:len(EV.Admitted)]
	// top-down and can log the rest.
	fetchRank := map[int]int{}
	for i, c := range ev.Admitted {
		fetchRank[c.Expert] = i
	}
	sort.SliceStable(decisions, func(i, j int) bool {
		ri, iok := fetchRank[decisions[i].Candidate.Expert]
		rj, jok := fetchRank[decisions[j].Candidate.Expert]
		if iok != jok {
			return iok
		}
		if iok {
			return ri < rj
		}
		return decisions[i].Prob > decisions[j].Prob
	})
	return mlDownloadPlan{Decisions: decisions, EV: ev}
}

// noteDownloadPlan registers an admitted plan for hit/waste scoring
// on the next observe of the layer. Only real CDN downloads carry
// bytes; residents are noted as predictions with no bandwidth stake.
func (m *mlPredictor) noteDownloadPlan(ctx mlContext, plan mlDownloadPlan) {
	var preds []predictedExpert
	downloaded := map[int]int64{}
	for _, d := range plan.Decisions {
		if !d.Admit {
			continue
		}
		preds = append(preds, predictedExpert{Expert: d.Candidate.Expert, Prob: d.Prob, Cold: d.Cold})
		if d.Reason == "download" {
			downloaded[d.Candidate.Expert] = d.Candidate.Bytes
		}
	}
	m.notePrediction(ctx, preds, downloaded)
}

// --- RAM/SSD retention + eviction ---------------------------------------------

// mlResident is one expert currently held in RAM and/or on SSD.
type mlResident struct {
	Layer  int
	Expert int
	Bytes  int64
	InRAM  bool
	OnSSD  bool
	// AgeTokens is tokens since last use if the caller tracks it
	// more precisely than the predictor; -1 (or any negative) uses
	// the predictor's own recurrence age. Zero is a real age.
	AgeTokens int64
	AgeKnown  bool
}

// mlRetentionBudget sizes the tiers. RAMBytes/SSDBytes 0 = unlimited
// (the selectPrefetchEV MaxBytes convention); thresholds still evict
// the truly improbable even when space is free, because a resident
// nobody will reuse only hides the working set from accounting and
// blocks nothing but its own slot in every future plan.
type mlRetentionBudget struct {
	RAMBytes int64
	SSDBytes int64
	// Reuse horizons: RAM pays off soon or not at all; SSD is the
	// long memory across prompts/conversations.
	HorizonRAMTokens int64   // default 16
	HorizonSSDTokens int64   // default 512
	MinReuseRAM      float64 // default 0.02
	MinReuseSSD      float64 // default 0.005
	BandwidthBps     float64 // CDN refetch cost if evicted from SSD
	SSDReadBps       float64 // reload cost if demoted from RAM
}

func (b mlRetentionBudget) normalized() mlRetentionBudget {
	if b.HorizonRAMTokens <= 0 {
		b.HorizonRAMTokens = 16
	}
	if b.HorizonSSDTokens <= 0 {
		b.HorizonSSDTokens = 512
	}
	if b.MinReuseRAM <= 0 {
		b.MinReuseRAM = 0.02
	}
	if b.MinReuseSSD <= 0 {
		b.MinReuseSSD = 0.005
	}
	if b.BandwidthBps <= 0 {
		b.BandwidthBps = mlDefaultBandwidthBps
	}
	if b.SSDReadBps <= 0 {
		b.SSDReadBps = mlDefaultSSDReadBps
	}
	return b
}

type mlRetentionAction string

const (
	mlKeepRAM    mlRetentionAction = "keep_ram"
	mlPromoteRAM mlRetentionAction = "promote_ram" // SSD -> RAM
	mlDemoteSSD  mlRetentionAction = "demote_ssd"  // RAM -> SSD only
	mlKeepSSD    mlRetentionAction = "keep_ssd"
	mlEvict      mlRetentionAction = "evict" // drop every copy
)

// mlRetentionDecision is one resident's verdict with the reuse
// probabilities and expected saved seconds behind it.
type mlRetentionDecision struct {
	Resident         mlResident
	Action           mlRetentionAction
	ReuseProbRAM     float64 // P(used within RAM horizon)
	ReuseProbSSD     float64 // P(used within SSD horizon)
	ExpectedSavedSec float64 // RAM saving + SSD saving, approximate
	DropSSDCopy      bool    // kept in RAM but SSD copy not worth its slot
	EvictRank        int     // among evictions: 0 = evict first; -1 otherwise
}

// mlRetentionPlan: Decisions sorted by SSD value density (best
// first); Evictions worst-first, the order to actually drop them.
type mlRetentionPlan struct {
	Decisions        []mlRetentionDecision
	Evictions        []mlRetentionDecision
	RAMKeptBytes     int64
	SSDKeptBytes     int64
	EvictedBytes     int64
	ExpectedSavedSec float64
}

// planRetention decides RAM/SSD retention for residents of ctx's
// layer by probable reuse. Value density is expected saved seconds
// per byte: RAM retention avoids an SSD read (or a CDN refetch for
// RAM-only residents), SSD retention avoids a CDN refetch. Each tier
// keeps its highest-density residents above its reuse threshold
// until its byte budget fills; the rest demote or evict, improbable
// first. Register the plan with noteRetentionPlan so RAM-keep waste
// and eviction regret are measured.
func (m *mlPredictor) planRetention(ctx mlContext, residents []mlResident, budget mlRetentionBudget) mlRetentionPlan {
	budget = budget.normalized()
	m.mu.Lock()
	probs, _ := m.probsLocked(ctx)
	type scored struct {
		d          mlRetentionDecision
		ramDensity float64
		ssdDensity float64
		ramKeep    bool
		ssdKeep    bool
	}
	all := make([]*scored, 0, len(residents))
	for _, r := range residents {
		age := int64(-1)
		if r.AgeKnown {
			age = r.AgeTokens
		}
		pRAM := m.reuseProbLocked(ctx, r.Expert, budget.HorizonRAMTokens, probs, age)
		pSSD := m.reuseProbLocked(ctx, r.Expert, budget.HorizonSSDTokens, probs, age)
		// Cost avoided per byte if reused: RAM hit avoids reading
		// SSD (or refetching, for RAM-only residents); SSD hit
		// avoids the CDN.
		ramCostPerByte := 1 / budget.SSDReadBps
		if !r.OnSSD {
			ramCostPerByte = 1 / budget.BandwidthBps
		}
		s := &scored{
			ramDensity: pRAM * ramCostPerByte,
			ssdDensity: pSSD / budget.BandwidthBps,
		}
		s.d.Resident = r
		s.d.ReuseProbRAM = pRAM
		s.d.ReuseProbSSD = pSSD
		s.d.EvictRank = -1
		all = append(all, s)
	}
	m.mu.Unlock()

	admitTier := func(density func(*scored) float64, prob func(*scored) float64, minProb float64, budgetBytes int64, keep func(*scored)) {
		order := append([]*scored(nil), all...)
		sort.Slice(order, func(i, j int) bool {
			di, dj := density(order[i]), density(order[j])
			if di != dj {
				return di > dj
			}
			if order[i].d.Resident.Bytes != order[j].d.Resident.Bytes {
				return order[i].d.Resident.Bytes < order[j].d.Resident.Bytes
			}
			return order[i].d.Resident.Expert < order[j].d.Resident.Expert
		})
		var used int64
		for _, s := range order {
			if prob(s) < minProb {
				continue // improbable: evict/demote even if space is free
			}
			if budgetBytes > 0 && used+s.d.Resident.Bytes > budgetBytes {
				continue // skip oversized, smaller residents may still fit
			}
			used += s.d.Resident.Bytes
			keep(s)
		}
	}
	admitTier(
		func(s *scored) float64 { return s.ramDensity },
		func(s *scored) float64 { return s.d.ReuseProbRAM },
		budget.MinReuseRAM, budget.RAMBytes,
		func(s *scored) { s.ramKeep = true },
	)
	admitTier(
		func(s *scored) float64 { return s.ssdDensity },
		func(s *scored) float64 { return s.d.ReuseProbSSD },
		budget.MinReuseSSD, budget.SSDBytes,
		func(s *scored) { s.ssdKeep = true },
	)

	var plan mlRetentionPlan
	for _, s := range all {
		r := s.d.Resident
		ramSaved, ssdSaved := 0.0, 0.0
		if s.ramKeep {
			plan.RAMKeptBytes += r.Bytes
			cost := float64(r.Bytes) / budget.SSDReadBps
			if !r.OnSSD {
				cost = float64(r.Bytes) / budget.BandwidthBps
			}
			ramSaved = s.d.ReuseProbRAM * cost
			if r.InRAM {
				s.d.Action = mlKeepRAM
			} else {
				s.d.Action = mlPromoteRAM
			}
			s.d.DropSSDCopy = r.OnSSD && !s.ssdKeep
		}
		if s.ssdKeep {
			plan.SSDKeptBytes += r.Bytes
			ssdSaved = s.d.ReuseProbSSD * float64(r.Bytes) / budget.BandwidthBps
			if !s.ramKeep {
				if r.InRAM {
					s.d.Action = mlDemoteSSD
				} else {
					s.d.Action = mlKeepSSD
				}
			}
		}
		if !s.ramKeep && !s.ssdKeep {
			s.d.Action = mlEvict
			plan.EvictedBytes += r.Bytes
		}
		s.d.ExpectedSavedSec = ramSaved + ssdSaved
		plan.ExpectedSavedSec += s.d.ExpectedSavedSec
		plan.Decisions = append(plan.Decisions, s.d)
	}
	// Decisions best-first by SSD density; evictions worst-first.
	densityOf := map[int]float64{}
	for _, s := range all {
		densityOf[s.d.Resident.Expert] = s.ssdDensity
	}
	sort.SliceStable(plan.Decisions, func(i, j int) bool {
		di, dj := densityOf[plan.Decisions[i].Resident.Expert], densityOf[plan.Decisions[j].Resident.Expert]
		if di != dj {
			return di > dj
		}
		return plan.Decisions[i].Resident.Expert < plan.Decisions[j].Resident.Expert
	})
	for i := len(plan.Decisions) - 1; i >= 0; i-- {
		if plan.Decisions[i].Action == mlEvict {
			plan.Decisions[i].EvictRank = len(plan.Evictions)
			plan.Evictions = append(plan.Evictions, plan.Decisions[i])
		}
	}
	return plan
}

// noteRetentionPlan registers a plan for measurement: RAM keeps are
// scored on the next observe of the layer (hit = fired, miss = RAM
// held for nothing), evictions are watched for regret (needed again
// within the SSD horizon) and counted immediately.
func (m *mlPredictor) noteRetentionPlan(ctx mlContext, plan mlRetentionPlan, budget mlRetentionBudget) {
	budget = budget.normalized()
	m.mu.Lock()
	defer m.mu.Unlock()
	var keeps []mlResident
	for _, d := range plan.Decisions {
		switch d.Action {
		case mlKeepRAM, mlPromoteRAM:
			keeps = append(keeps, d.Resident)
			m.metrics.RAMKeeps++
		case mlEvict:
			m.metrics.Evictions++
			m.metrics.EvictedBytes += d.Resident.Bytes
			m.evicted[mlGapKey(ctx.Layer, d.Resident.Expert)] = mlEvicted{
				layer:       ctx.Layer,
				bytes:       d.Resident.Bytes,
				expiryClock: m.layerClock[ctx.Layer] + budget.HorizonSSDTokens,
			}
		}
	}
	if len(keeps) > 0 {
		m.keeps[mlPendingKey(ctx)] = keeps
	}
}

// --- integration: expertPredictor (hybrid.go / predictor.go) ------------------

// predictBlended blends ML probabilities with the heuristic
// predictor's calibrated probabilities in log-odds space and
// recalibrates to the expected topK. mlWeight < 0 = automatic:
// confidence grows with layer observations, capped at 0.8 so the
// heuristic's exact last-set knowledge always keeps a voice. A cold
// heuristic (no evidence) yields pure ML; a cold ML layer yields the
// heuristic unchanged.
func (m *mlPredictor) predictBlended(p *expertPredictor, ctx mlContext, current []ExpertChoice, mlWeight float64, limit int) []predictedExpert {
	heur := p.predictProbs(ctx.Layer, current, 0)
	heurCold := len(heur) > 0 && heur[0].Cold

	m.mu.Lock()
	mlProbs, mlCold := m.probsLocked(ctx)
	obs := m.layerObs[ctx.Layer]
	topK := m.topKLocked(ctx)
	m.mu.Unlock()

	if mlCold || len(mlProbs) == 0 {
		if limit > 0 && len(heur) > limit {
			heur = heur[:limit]
		}
		return heur
	}
	if heurCold || len(heur) == 0 {
		return m.predict(ctx, limit)
	}
	w := mlWeight
	if w < 0 {
		w = 0.8 * float64(obs) / (float64(obs) + 200)
	}
	w = clampFloat(w, 0, 1)

	heurProb := map[int]float64{}
	for _, pe := range heur {
		heurProb[pe.Expert] = pe.Prob
	}
	// Experts one side never ranked get a small floor, not zero:
	// absence from a topK-sized heuristic list is weak evidence.
	floor := clampFloat(float64(topK)/float64(maxInt(len(mlProbs), 1))*0.1, 1e-4, 0.05)
	universe := map[int]bool{}
	for e := range mlProbs {
		universe[e] = true
	}
	for e := range heurProb {
		universe[e] = true
	}
	ranked := make([]predictedExpert, 0, len(universe))
	for e := range universe {
		mp, ok := mlProbs[e]
		if !ok {
			mp = floor
		}
		hp, ok := heurProb[e]
		if !ok {
			hp = floor
		}
		score := w*logit(clampFloat(mp, 1e-4, 0.999)) + (1-w)*logit(clampFloat(hp, 1e-4, 0.999))
		ranked = append(ranked, predictedExpert{Expert: e, Score: score})
	}
	sort.Slice(ranked, func(i, j int) bool {
		if ranked[i].Score != ranked[j].Score {
			return ranked[i].Score > ranked[j].Score
		}
		return ranked[i].Expert < ranked[j].Expert
	})
	calibrateProbs(ranked, topK)
	if limit > 0 && len(ranked) > limit {
		ranked = ranked[:limit]
	}
	return ranked
}

// observeBoth folds one routing into both predictors. Order matters
// only for scoring: each scores its own noted prediction against the
// actual routing before learning from it.
func (m *mlPredictor) observeBoth(p *expertPredictor, ctx mlContext, choices []ExpertChoice) {
	m.observe(ctx, choices)
	p.record(ctx.Layer, choices)
}

// --- integration: modelIndex (modelindex.go) ----------------------------------

// applyToModelIndex writes the ML calibrated probability of every
// expert of ctx's layer into the index entries (the Prob field
// topExpertCandidates ranks by). One pass over entries; returns
// expert entries updated. Persist by re-saving the index as usual.
func (m *mlPredictor) applyToModelIndex(idx *modelIndex, ctx mlContext) int {
	if idx == nil {
		return 0
	}
	m.mu.Lock()
	probs, _ := m.probsLocked(ctx)
	m.mu.Unlock()
	n := 0
	for i := range idx.Entries {
		e := &idx.Entries[i]
		if e.Layer != ctx.Layer || e.Expert < 0 || e.Class != tensorClassExpertRoute {
			continue
		}
		if p, ok := probs[e.Expert]; ok {
			e.Prob = clampFloat(p, 0, 1)
			n++
		}
	}
	return n
}

// mlResidency is where an expert's bytes currently live, as known by
// the fetch cache / chunk store (the model index does not track it).
type mlResidency struct {
	InRAM bool
	OnSSD bool
}

// downloadCandidatesFromModelIndex builds download candidates for a
// layer with exact byte costs from the index, ready for
// planDownloads. residency may be nil (everything treated as absent).
func downloadCandidatesFromModelIndex(idx *modelIndex, layer int, residency map[int]mlResidency) []mlDownloadCandidate {
	if idx == nil {
		return nil
	}
	cands := idx.topExpertCandidates(layer, 0)
	out := make([]mlDownloadCandidate, 0, len(cands))
	for _, c := range cands {
		r := residency[c.Expert]
		out = append(out, mlDownloadCandidate{
			Layer: layer, Expert: c.Expert, Bytes: c.Bytes,
			InRAM: r.InRAM, OnSSD: r.OnSSD,
		})
	}
	return out
}

// residentsFromModelIndex builds retention residents for a layer from
// exact index byte costs plus caller-known residency. Experts with
// no residency entry are skipped (nothing held, nothing to evict).
func residentsFromModelIndex(idx *modelIndex, layer int, residency map[int]mlResidency) []mlResident {
	if idx == nil || len(residency) == 0 {
		return nil
	}
	var out []mlResident
	for _, c := range idx.topExpertCandidates(layer, 0) {
		r, ok := residency[c.Expert]
		if !ok || (!r.InRAM && !r.OnSSD) {
			continue
		}
		out = append(out, mlResident{
			Layer: layer, Expert: c.Expert, Bytes: c.Bytes,
			InRAM: r.InRAM, OnSSD: r.OnSSD, AgeTokens: -1,
		})
	}
	return out
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
