package main

// Calibrated expert prediction, expected-value prefetch admission and
// the persistent route profile (companion to hybrid.go's predictor
// state and record path).
//
// Why probabilities, not ranks: on a cold CDN link the scarce resource
// is bytes-before-deadline. Prefetching rank topK+2 unconditionally
// spends the same bytes whether the extras fire 40% or 2% of tokens,
// and those bytes queue ahead of demand fetches for the experts that
// did route. A calibrated P(expert routes next) lets admission price
// each speculative expert: expected stall saved vs expected wasted
// bandwidth (selectPrefetchEV), and lets the plain predict() path drop
// hopeless extras before any fetch is scheduled.
//
// Scoring is log-odds flavoured (see predictProbsLocked); calibration
// then forces the probabilities over the candidate universe (plus
// phantom unseen experts) to sum to the expected set size, which is
// the one hard constraint routing gives us for free: exactly topK
// experts fire. Calibration quality is measured, not assumed:
// predictorStats tracks per-rank precision, mean predicted probability
// of hits vs misses, Brier score over noted predictions and
// expected-vs-actual hits.

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"time"
)

// predictedExpert is one ranked expert with its calibrated inclusion
// probability. Prob < 0 means "ranked, probability unknown" (a
// prediction noted without going through predictProbs).
type predictedExpert struct {
	Expert int     `json:"expert"`
	Prob   float64 `json:"prob"`
	Score  float64 `json:"score,omitempty"`
	// Cold marks a no-evidence guess (same expert ids as the current
	// layer, with no routing history, transition row or profile for
	// the target layer). Expert ids carry no cross-layer semantics,
	// so a cold guess is near-random: it must not spend CDN bytes
	// unless a caller explicitly budgets for speculation
	// (LIGHTLLAMA_PREFETCH_COLD=1, or selectPrefetchEV with an
	// explicit byte/link budget). predict() suppresses cold guesses
	// by default; predictProbs still returns them, flagged, at an
	// honest near-random probability for EV pricing.
	Cold bool `json:"cold,omitempty"`
}

// predictorStats is the measured quality of noted predictions.
// Brier/calibration cover noted predictions only (the experts prefetch
// acted on); experts that routed without being predicted are counted
// in Actual vs Hits (recall), not in Brier.
type predictorStats struct {
	Scored    int64 // layers scored
	Predicted int64
	Hits      int64
	Actual    int64

	RankHits  [24]int64
	RankTotal [24]int64

	ProbN       int64   // noted predictions carrying a probability
	ProbHits    int64   // of those, how many hit
	ProbSum     float64 // sum of predicted probabilities (≈ expected hits)
	ProbHitSum  float64 // sum of probabilities of predictions that hit
	ProbMissSum float64
	BrierSum    float64

	// Cold (no-evidence) speculation accounting: suppressed guesses
	// never reached the network; noted ones did (explicit budget or
	// opt-in) and are scored separately so their near-random hit
	// rate is visible instead of diluting evidence-based precision.
	ColdSuppressed int64
	ColdNoted      int64
	ColdHits       int64
}

func (s *predictorStats) observe(rank int, pe predictedExpert, hit bool) {
	prob := pe.Prob
	if pe.Cold {
		s.ColdNoted++
		if hit {
			s.ColdHits++
		}
	}
	if rank < len(s.RankTotal) {
		s.RankTotal[rank]++
		if hit {
			s.RankHits[rank]++
		}
	}
	if prob < 0 {
		return
	}
	s.ProbN++
	if hit {
		s.ProbHits++
	}
	s.ProbSum += prob
	y := 0.0
	if hit {
		y = 1
		s.ProbHitSum += prob
	} else {
		s.ProbMissSum += prob
	}
	s.BrierSum += (prob - y) * (prob - y)
}

// Precision is hits/predicted over noted predictions (-1 = no data).
func (s predictorStats) Precision() float64 {
	if s.Predicted == 0 {
		return -1
	}
	return float64(s.Hits) / float64(s.Predicted)
}

// Recall is hits/actual over scored layers (-1 = no data).
func (s predictorStats) Recall() float64 {
	if s.Actual == 0 {
		return -1
	}
	return float64(s.Hits) / float64(s.Actual)
}

// Brier is the mean squared probability error over noted predictions
// with probabilities (-1 = no data). Lower is better; a constant
// p=precision forecast scores precision*(1-precision).
func (s predictorStats) Brier() float64 {
	if s.ProbN == 0 {
		return -1
	}
	return s.BrierSum / float64(s.ProbN)
}

// CalibrationRatio is expected hits (sum of probabilities) over
// actual hits among probability-carrying predictions: 1.0 is
// calibrated, >1 overconfident, <1 underconfident. -1 = no data.
func (s predictorStats) CalibrationRatio() float64 {
	if s.ProbN == 0 || s.ProbHits == 0 {
		return -1
	}
	return s.ProbSum / float64(s.ProbHits)
}

func (s predictorStats) String() string {
	return fmt.Sprintf("predict_scored=%d predict_precision=%.3f predict_recall=%.3f predict_brier=%.4f predict_calibration=%.3f predict_cold_suppressed=%d predict_cold_noted=%d predict_cold_hits=%d",
		s.Scored, s.Precision(), s.Recall(), s.Brier(), s.CalibrationRatio(),
		s.ColdSuppressed, s.ColdNoted, s.ColdHits)
}

// statsSnapshot returns the predictor's measured quality so far.
func (p *expertPredictor) statsSnapshot() predictorStats {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.stats
}

// expectedSetSize is the topK the calibration sums to: last set size
// for the layer, else the current layer's set size, else 8.
func (p *expertPredictor) expectedSetSize(layer int, current []ExpertChoice) int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.expectedSetSizeLocked(layer, current)
}

func (p *expertPredictor) expectedSetSizeLocked(layer int, current []ExpertChoice) int {
	if lp := p.layers[layer]; lp != nil && len(lp.last) > 0 {
		return len(lp.last)
	}
	if ids, _ := dedupChoices(current); len(ids) > 0 {
		return len(ids)
	}
	return 8
}

const (
	predTransWeight  = 3.0 // lift contribution scale
	predTransSmooth  = 6.0 // pseudo-records of marginal prior per transition row
	predScoreTemp    = 1.25
	predMarginalW    = 1.1
	predPrevWeight   = 0.75
	predStableWeight = 0.25 // in both prev and last
	predEMAWeight    = 0.9
)

// marginalLocked is the smoothed marginal inclusion probability of an
// expert at a layer, and the confidence (0..1) the frequency sample
// earns. No history: prob 0, confidence 0.
func marginalLocked(lp *layerPred, id int) (prob, conf float64) {
	if lp == nil || lp.freqN <= 0 {
		return 0, 0
	}
	prob = (lp.freq[id] + 0.25) / (lp.freqN + 0.5)
	conf = lp.freqN / (lp.freqN + 20)
	return prob, conf
}

func logit(p float64) float64 {
	p = clampFloat(p, 0.01, 0.99)
	return math.Log(p / (1 - p))
}

// predictProbs ranks experts for layer with calibrated probabilities.
// limit <= 0 means topK-sized (see predict). The full ranked list is
// remembered per layer so notePrediction can attach probabilities to
// the prefix prefetch actually schedules.
func (p *expertPredictor) predictProbs(layer int, current []ExpertChoice, limit int) []predictedExpert {
	curIDs, curW := dedupChoices(current)
	p.mu.Lock()
	defer p.mu.Unlock()
	lp := p.layers[layer]
	expectedK := p.expectedSetSizeLocked(layer, current)
	if limit <= 0 {
		limit = expectedK
	}

	score := make(map[int]float64, 128)
	if lp != nil {
		stay := 0.45 // prior until measured
		if lp.stayN > 0 {
			stay = lp.stay
		}
		// A layer whose router repeats itself earns a strong
		// persistence term; a churning layer (stay≈0) must let
		// cross-layer lift and marginals decide instead of
		// blindly re-warming last token's set.
		persistW := 1.1 + 2.3*stay
		for _, id := range lp.last {
			relW := lp.lastW[id] * float64(len(lp.last)) // avg 1
			score[id] += persistW * (0.65 + 0.35*math.Min(relW, 2))
		}
		for _, id := range lp.prev {
			// last/prev are topK-sized: linear membership beats a
			// map allocation per layer per token.
			inLast := false
			for _, lastID := range lp.last {
				if lastID == id {
					inLast = true
					break
				}
			}
			if inLast {
				score[id] += predStableWeight
			} else {
				score[id] += predPrevWeight
			}
		}
		for id, v := range lp.ema {
			score[id] += predEMAWeight * v
		}
		// Marginal prior, confidence-weighted so a handful of
		// records cannot masquerade as a frequency.
		for id := range score {
			if prob, conf := marginalLocked(lp, id); conf > 0 {
				score[id] += predMarginalW * conf * logit(prob)
			}
		}
	}

	// Cross-layer lift: for each expert routed in layer-1 this token
	// (router-weight averaged), log P(to|from)/P(to), smoothed toward
	// the marginal. Popular-but-independent experts get lift ≈ 0;
	// experts this layer's routing actually implies get lift > 0;
	// candidates absent from a well-observed row get negative lift.
	if rows := p.trans[layer-1]; rows != nil && len(curIDs) > 0 {
		rowN := p.transRowN[layer-1]
		// Build the whole candidate universe before applying absence
		// evidence. Otherwise a candidate introduced by a later row
		// escaped earlier rows' negative evidence.
		for _, from := range curIDs {
			if rowN[from]>0 {for to:=range rows[from] {if _,ok:=score[to];!ok{score[to]=0}}}
		}
		// Negative evidence is the same constant for every candidate a
		// row never produced. Accumulate it once (negSum) and subtract
		// it back only for experts the row did produce, instead of
		// scanning the whole candidate universe per row:
		// O(candidates + row entries), not O(rows x candidates).
		// Summation grouping changes at float64-ulp level; this only
		// ranks speculative prefetch, exact demand routing is untouched.
		negSum := 0.0
		for _, from := range curIDs {
			row := rows[from]
			n := rowN[from]
			if n <= 0 {
				continue
			}
			wf := curW[from]
			neg := 0.0
			if n >= 8 {
				// Negative evidence: log(alpha/(n+alpha)).
				neg = predTransWeight * wf * clampFloat(math.Log(predTransSmooth/(n+predTransSmooth)), -1.5, 0)
				negSum += neg
			}
			for to, c := range row {
				marg, _ := marginalLocked(lp, to)
				if marg <= 0 {
					// No marginal sample for the target layer
					// (profile/trace seeded transitions only):
					// fall back to the row's own base rate.
					marg = clampFloat(float64(expectedK)/64, 0.01, 0.9)
				}
				pIncl := (c + predTransSmooth*marg) / (n + predTransSmooth)
				lift := clampFloat(math.Log(pIncl/marg), -1.5, 2.0)
				score[to] += predTransWeight*wf*lift - neg
			}
		}
		if negSum != 0 {
			for id := range score {
				score[id] += negSum
			}
		}
	}

	if len(score) == 0 {
		// No evidence at all for this layer: no last set, no
		// marginals, no transition row from the current routing, no
		// profile. Same ids as the current layer is the only guess
		// available and expert ids have no cross-layer meaning, so
		// it is near-random: P(route) ≈ topK/expertCount, with
		// expertCount unknown here and 128 as the prior. Flagged
		// Cold so admission suppresses it unless speculation is
		// explicitly budgeted; the old behaviour scheduled the
		// whole same-id set on every cold layer, burning CDN bytes
		// ahead of demand for a coin flip.
		coldProb := clampFloat(float64(expectedK)/128, 0.01, 0.25)
		out := make([]predictedExpert, 0, len(curIDs))
		for _, id := range curIDs {
			out = append(out, predictedExpert{Expert: id, Prob: coldProb, Cold: true})
		}
		if len(out) > limit {
			out = out[:limit]
		}
		p.lastProbs[layer] = append(p.lastProbs[layer][:0], out...)
		return out
	}

	ranked := make([]predictedExpert, 0, len(score))
	for id, s := range score {
		ranked = append(ranked, predictedExpert{Expert: id, Score: s})
	}
	// Calibrate the whole universe (order-independent), then select
	// only the returned prefix: a full sort of every candidate per
	// layer per token bought nothing beyond the top-limit order,
	// which exact insertion selection reproduces (score desc,
	// expert asc on ties).
	calibrateProbs(ranked, expectedK)
	if len(ranked) > limit {
		top := make([]predictedExpert, 0, limit)
		for _, pe := range ranked {
			if len(top) == limit {
				last := top[limit-1]
				if pe.Score < last.Score || (pe.Score == last.Score && pe.Expert > last.Expert) {
					continue
				}
			}
			pos := len(top)
			if pos == limit {
				pos = limit - 1
			} else {
				top = append(top, pe)
			}
			for pos > 0 {
				prev := top[pos-1]
				if prev.Score > pe.Score || (prev.Score == pe.Score && prev.Expert < pe.Expert) {
					break
				}
				top[pos] = prev
				pos--
			}
			top[pos] = pe
		}
		ranked = top
	} else {
		sort.Slice(ranked, func(i, j int) bool {
			if ranked[i].Score != ranked[j].Score {
				return ranked[i].Score > ranked[j].Score
			}
			return ranked[i].Expert < ranked[j].Expert
		})
	}
	p.lastProbs[layer] = append(p.lastProbs[layer][:0], ranked...)
	return ranked
}

// calibrateProbs maps scores to inclusion probabilities summing (with
// phantom unseen experts) to the expected set size: p_i =
// sigmoid((score_i - t)/temp), t by bisection. Phantoms stand for
// experts with no history that can still route; without them a
// 2-candidate universe at topK=2 would claim p≈1 for both.
// Factoring the logistic around the highest score avoids exp() for
// every expert at every bisection step. Preserve the same root and
// phantom mass; extreme/nonfinite scores use the reference routine.
func calibrateProbs(ranked []predictedExpert,expectedK int) {
 if len(ranked)==0 || expectedK<=0 {return}
 phantoms:=max(0,min(3*expectedK,3*expectedK-len(ranked)))
 // Order-independent: callers may calibrate an unsorted universe and
 // select the top prefix afterwards. Sorted input gives identical
 // ref/min to the previous ranked[0]/ranked[last] form.
 ref,minScore:=ranked[0].Score,ranked[0].Score
 for _,pe:=range ranked {
  if math.IsNaN(pe.Score)||math.IsInf(pe.Score,0) {calibrateProbsReference(ranked,expectedK);return}
  if pe.Score>ref {ref=pe.Score}
  if pe.Score<minScore {minScore=pe.Score}
 }
 lo,hi:=minScore-20,ref+20
 if hi-lo>600*predScoreTemp {calibrateProbsReference(ranked,expectedK);return}
 exps:=make([]float64,len(ranked))
 for i,p:=range ranked {
  e:=math.Exp((p.Score-ref)/predScoreTemp)
  if e==0 || math.IsInf(e,0) || math.IsNaN(e) {calibrateProbsReference(ranked,expectedK);return}
  exps[i]=e
 }
 ph:=math.Exp((minScore-1.5-ref)/predScoreTemp)
 target:=float64(expectedK)
 // Safeguarded Newton: preserve the bracket and the same probability
 // tolerance, but use the logistic derivative to avoid dozens of scans.
 mid:=(lo+hi)/2
 for i:=0;i<80;i++ {
  if mid==lo||mid==hi {break}
  x:=math.Exp((mid-ref)/predScoreTemp)
  pp:=ph/(ph+x)
  sum:=float64(phantoms)*pp
  slope:=float64(phantoms)*pp*(1-pp)
  for _,e:=range exps {p:=e/(e+x);sum+=p;slope+=p*(1-p)}
  if math.Abs(sum-target)<1e-10 {lo,hi=mid,mid;break}
  if sum>target {lo=mid}else{hi=mid}
  next:=(lo+hi)/2
  // Avoid Newton's slow saturated-tail steps and retain bisection
  // convergence for ill-conditioned or out-of-range target masses.
  if i<16 && slope>1e-12 {
   n:=mid+(sum-target)*predScoreTemp/slope
   if n>lo && n<hi {next=n}
  }
  mid=next
 }
 x:=math.Exp(((lo+hi)/2-ref)/predScoreTemp)
 for i,e:=range exps {ranked[i].Prob=e/(e+x)}
}

func calibrateProbsReference(ranked []predictedExpert, expectedK int) {
	if len(ranked) == 0 || expectedK <= 0 {
		return
	}
	phantoms := 3*expectedK - len(ranked)
	if phantoms < 0 {
		phantoms = 0
	}
	if phantoms > 3*expectedK {
		phantoms = 3 * expectedK
	}
	// Order-independent max/min (sorted input: identical to first/last).
	maxScore, minScore := ranked[0].Score, ranked[0].Score
	for _, pe := range ranked {
		if pe.Score > maxScore {
			maxScore = pe.Score
		}
		if pe.Score < minScore {
			minScore = pe.Score
		}
	}
	phantomScore := minScore - 1.5
	target := float64(expectedK)
	sum := func(t float64) float64 {
		s := float64(phantoms) / (1 + math.Exp(-(phantomScore-t)/predScoreTemp))
		for _, pe := range ranked {
			s += 1 / (1 + math.Exp(-(pe.Score-t)/predScoreTemp))
		}
		return s
	}
	lo, hi := minScore-20, maxScore+20
	for i := 0; i < 80; i++ {
		mid := (lo + hi) / 2
		if sum(mid) > target {
			lo = mid
		} else {
			hi = mid
		}
	}
	t := (lo + hi) / 2
	for i := range ranked {
		ranked[i].Prob = 1 / (1 + math.Exp(-(ranked[i].Score-t)/predScoreTemp))
	}
}

// --- Expected-value prefetch admission ------------------------------------

// prefetchCandidate is one speculative expert priced for admission.
// Bytes is the CDN cost if fetched (0/cached = already on SSD/local:
// free to "prefetch", always admitted, consumes no budget).
type prefetchCandidate struct {
	Expert int
	Prob   float64 // calibrated P(routes before eviction)
	Bytes  int64
	Cached bool
	// Cold: no routing evidence behind Prob (near-random guess).
	// Rejected unless the budget explicitly funds speculation:
	// AllowCold, or a complete measured budget (MaxBytes +
	// BandwidthBps + SlackSeconds) under which EV still prices
	// positive. Cached cold candidates cost nothing and pass.
	Cold bool
}

// prefetchEVBudget is the link/deadline context admission prices
// against. Zero BandwidthBps or SlackSeconds means "unknown": only
// MinProb and MaxBytes gate, and expected values are reported in
// bytes instead of seconds.
type prefetchEVBudget struct {
	BandwidthBps float64 // measured CDN throughput
	SlackSeconds float64 // compute time before the layer is needed
	MaxBytes     int64   // hard cap on admitted CDN bytes (0 = none)
	MinProb      float64 // probability floor regardless of EV
	// Congestion is the shadow price of wasted bandwidth, 0..1:
	// 0 = idle link, waste is free; 1 = every wasted byte delays
	// demand byte-for-byte. Cold TTFT on a busy link wants ~0.5-1;
	// background warm-up on an idle link wants ~0.1.
	Congestion float64
	// AllowCold explicitly budgets no-evidence speculation (e.g. an
	// idle-link warm-up the operator asked for). Without it, cold
	// candidates need the complete measured budget described on
	// prefetchCandidate.Cold.
	AllowCold bool
}

// prefetchEVPlan is the admission result with its expected economics,
// so a caller can log why speculation was trimmed.
type prefetchEVPlan struct {
	Admitted           []prefetchCandidate // in fetch order
	Rejected           []prefetchCandidate
	AdmittedBytes      int64
	ExpectedHits       float64 // sum of admitted probabilities
	ExpectedWastedByte float64 // sum (1-p)*bytes over admitted CDN fetches
	ExpectedSavedSec   float64 // expected demand stall avoided (0 if bw unknown)
	ColdAdmitted       int     // no-evidence candidates admitted under explicit budget
	ColdRejected       int     // no-evidence candidates refused (bytes not spent)
	ColdRejectedBytes  int64
}

// selectPrefetchEV admits speculative experts by expected value.
//
// Candidates are considered in value-density order (prob per byte;
// equal-size experts: prob order). A candidate arriving at
// cumBytes/bandwidth saves, if it routes, the demand stall it removes:
// full bytes/bandwidth when it lands before the deadline, decaying
// linearly after it (the demand fetch it partially replaces still
// queues behind it). It costs congestion*(1-p)*bytes/bandwidth in
// expected wasted link time. Admit while expected saved > expected
// cost, prob >= MinProb and the byte cap holds. Cached candidates are
// always admitted first at zero cost.
func selectPrefetchEV(cands []prefetchCandidate, b prefetchEVBudget) prefetchEVPlan {
	var plan prefetchEVPlan
	ordered := append([]prefetchCandidate(nil), cands...)
	sort.SliceStable(ordered, func(i, j int) bool {
		if ordered[i].Cached != ordered[j].Cached {
			return ordered[i].Cached
		}
		di := ordered[i].Prob / float64(max64(ordered[i].Bytes, 1))
		dj := ordered[j].Prob / float64(max64(ordered[j].Bytes, 1))
		if di != dj {
			return di > dj
		}
		return ordered[i].Expert < ordered[j].Expert
	})
	congestion := clampFloat(b.Congestion, 0, 1)
	var cum int64
	for _, c := range ordered {
		if math.IsNaN(c.Prob) || c.Prob < 0 || c.Prob > 1 {
			// Impossible probability never admits, cached or not:
			// it would poison ExpectedHits/waste accounting.
			plan.Rejected = append(plan.Rejected, c)
			continue
		}
		if c.Cached || c.Bytes <= 0 {
			plan.Admitted = append(plan.Admitted, c)
			plan.ExpectedHits += c.Prob
			continue
		}
		admit := c.Prob >= b.MinProb
		if c.Cold && !b.AllowCold &&
			!(b.MaxBytes > 0 && b.BandwidthBps > 0 && b.SlackSeconds > 0) {
			// No evidence and no explicit speculation budget:
			// near-random bytes never queue ahead of demand.
			admit = false
		}
		if admit && b.MaxBytes > 0 && cum+c.Bytes > b.MaxBytes {
			admit = false // hard cap, including the first candidate
		}
		saved := 0.0
		if admit && b.BandwidthBps > 0 {
			fetchSec := float64(c.Bytes) / b.BandwidthBps
			arrival := float64(cum+c.Bytes) / b.BandwidthBps
			saved = fetchSec
			if b.SlackSeconds > 0 && arrival > b.SlackSeconds {
				saved = clampFloat(b.SlackSeconds+fetchSec-arrival, 0, fetchSec)
			}
			cost := congestion * (1 - c.Prob) * fetchSec
			if c.Prob*saved <= cost {
				admit = false
			}
		}
		if !admit {
			plan.Rejected = append(plan.Rejected, c)
			if c.Cold {
				plan.ColdRejected++
				plan.ColdRejectedBytes += c.Bytes
			}
			continue
		}
		if c.Cold {
			plan.ColdAdmitted++
		}
		cum += c.Bytes
		plan.Admitted = append(plan.Admitted, c)
		plan.AdmittedBytes += c.Bytes
		plan.ExpectedHits += c.Prob
		plan.ExpectedWastedByte += (1 - c.Prob) * float64(c.Bytes)
		plan.ExpectedSavedSec += c.Prob * saved
	}
	return plan
}

// --- Persistent route profile ----------------------------------------------
//
// Cold start is where prediction is worth most and knows least: the
// first token has no last set, no transitions, only the same-id guess.
// A route profile persists the slow statistics (marginal frequencies,
// EMA, cross-layer transitions, stay rates) across runs, keyed by a
// model identity the caller supplies (repo+file+quant: routing is a
// property of the exact weights). Last/prev sets are NOT persisted:
// they describe the previous prompt, not this one. Counts decay by
// age on load (30-day half-life) so a stale profile fades instead of
// confidently mispredicting a changed workload.
//
// Wiring (fetch_cache.go, not done here — that file is another
// owner's): in defaultExpertFetchCache after seedFromTrace, and a
// throttled save from RecordChoices. Exact patch in the task report.

const routeProfileVersion = 1

type routeProfileLayer struct {
	Layer   int             `json:"layer"`
	EMA     map[int]float64 `json:"ema,omitempty"`
	Freq    map[int]float64 `json:"freq,omitempty"`
	FreqN   float64         `json:"freq_n,omitempty"`
	Stay    float64         `json:"stay,omitempty"`
	StayN   int             `json:"stay_n,omitempty"`
	Records int             `json:"records,omitempty"`
}

type routeProfileTrans struct {
	FromLayer int             `json:"from_layer"`
	From      int             `json:"from"`
	RowN      float64         `json:"row_n"`
	To        map[int]float64 `json:"to"`
}

type routeProfile struct {
	Version  int                 `json:"version"`
	ModelKey string              `json:"model_key"`
	SavedAt  int64               `json:"saved_at_unix"`
	Layers   []routeProfileLayer `json:"layers"`
	Trans    []routeProfileTrans `json:"trans,omitempty"`
}

// topEntries returns the n strongest entries of m (deterministic).
func topEntries(m map[int]float64, n int) map[int]float64 {
	if len(m) == 0 {
		return nil
	}
	type kv struct {
		k int
		v float64
	}
	all := make([]kv, 0, len(m))
	for k, v := range m {
		all = append(all, kv{k, v})
	}
	sort.Slice(all, func(i, j int) bool {
		if all[i].v != all[j].v {
			return all[i].v > all[j].v
		}
		return all[i].k < all[j].k
	})
	if len(all) > n {
		all = all[:n]
	}
	out := make(map[int]float64, len(all))
	for _, e := range all {
		out[e.k] = e.v
	}
	return out
}

// saveRouteProfile writes the predictor's slow statistics atomically
// (tmp + rename, 0600). Bounded: top-128 EMA/freq per layer, top-32
// targets per transition row, rows with <2 observations dropped.
func (p *expertPredictor) saveRouteProfile(path, modelKey string) error {
	p.mu.Lock()
	prof := routeProfile{Version: routeProfileVersion, ModelKey: modelKey, SavedAt: time.Now().Unix()}
	var layerIDs []int
	for id := range p.layers {
		layerIDs = append(layerIDs, id)
	}
	sort.Ints(layerIDs)
	for _, id := range layerIDs {
		lp := p.layers[id]
		prof.Layers = append(prof.Layers, routeProfileLayer{
			Layer: id, EMA: topEntries(lp.ema, 128), Freq: topEntries(lp.freq, 128),
			FreqN: lp.freqN, Stay: lp.stay, StayN: lp.stayN, Records: lp.records,
		})
	}
	var fromLayers []int
	for id := range p.trans {
		fromLayers = append(fromLayers, id)
	}
	sort.Ints(fromLayers)
	for _, fl := range fromLayers {
		var froms []int
		for from := range p.trans[fl] {
			froms = append(froms, from)
		}
		sort.Ints(froms)
		for _, from := range froms {
			rowN := p.transRowN[fl][from]
			if rowN < 2 {
				continue
			}
			prof.Trans = append(prof.Trans, routeProfileTrans{
				FromLayer: fl, From: from, RowN: rowN,
				To: topEntries(p.trans[fl][from], 32),
			})
		}
	}
	p.mu.Unlock()

	data, err := json.Marshal(prof)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// loadRouteProfile seeds the predictor from a saved profile. It
// refuses a profile for a different modelKey (routing does not
// transfer across weights/quants) and decays counts by age with a
// 30-day half-life. Returns layers seeded. A missing/corrupt file is
// an error the caller may log and ignore: a prior must never break
// startup, but it must never silently seed the wrong model either.
func (p *expertPredictor) loadRouteProfile(path, modelKey string) (int, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	if len(data) > 64<<20 {
		return 0, fmt.Errorf("route profile %s too large (%d B)", path, len(data))
	}
	var prof routeProfile
	if err := json.Unmarshal(data, &prof); err != nil {
		return 0, fmt.Errorf("route profile %s: %w", path, err)
	}
	if prof.Version != routeProfileVersion {
		return 0, fmt.Errorf("route profile %s version %d, want %d", path, prof.Version, routeProfileVersion)
	}
	if modelKey != "" && prof.ModelKey != modelKey {
		return 0, fmt.Errorf("route profile %s is for model %q, not %q", path, prof.ModelKey, modelKey)
	}
	// Persisted learned state is untrusted: reject poisoned values
	// (negative ids, negative/huge/non-finite counts) instead of
	// seeding the predictor with them.
	validCount := func(v float64) bool {
		return !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0 && v <= 1e7
	}
	for _, pl := range prof.Layers {
		if pl.Layer < 0 || pl.Records < 0 || pl.StayN < 0 ||
			!validCount(pl.FreqN) || math.IsNaN(pl.Stay) || pl.Stay < 0 || pl.Stay > 1 {
			return 0, fmt.Errorf("route profile %s: poisoned layer %d", path, pl.Layer)
		}
		for id, v := range pl.EMA {
			if id < 0 || !validCount(v) {
				return 0, fmt.Errorf("route profile %s: poisoned ema layer %d expert %d", path, pl.Layer, id)
			}
		}
		for id, v := range pl.Freq {
			if id < 0 || !validCount(v) {
				return 0, fmt.Errorf("route profile %s: poisoned freq layer %d expert %d", path, pl.Layer, id)
			}
		}
	}
	for _, tr := range prof.Trans {
		if tr.FromLayer < 0 || tr.From < 0 || !validCount(tr.RowN) {
			return 0, fmt.Errorf("route profile %s: poisoned transition %d/%d", path, tr.FromLayer, tr.From)
		}
		for to, v := range tr.To {
			if to < 0 || !validCount(v) {
				return 0, fmt.Errorf("route profile %s: poisoned transition target %d", path, to)
			}
		}
	}
	ageDays := float64(time.Now().Unix()-prof.SavedAt) / 86400
	if ageDays < 0 {
		ageDays = 0
	}
	decay := math.Pow(0.5, ageDays/30)
	if decay < 0.01 {
		return 0, fmt.Errorf("route profile %s too stale (%.0f days)", path, ageDays)
	}

	p.mu.Lock()
	defer p.mu.Unlock()
	for _, pl := range prof.Layers {
		lp := p.layers[pl.Layer]
		if lp == nil {
			lp = &layerPred{ema: map[int]float64{}, freq: map[int]float64{}}
			p.layers[pl.Layer] = lp
		}
		for id, v := range pl.EMA {
			lp.ema[id] += v * decay
		}
		for id, v := range pl.Freq {
			lp.freq[id] += v * decay
		}
		lp.freqN += pl.FreqN * decay
		if lp.stayN == 0 && pl.StayN > 0 {
			lp.stay, lp.stayN = pl.Stay, pl.StayN
		}
		lp.records += pl.Records
	}
	for _, tr := range prof.Trans {
		rows := p.trans[tr.FromLayer]
		if rows == nil {
			rows = map[int]map[int]float64{}
			p.trans[tr.FromLayer] = rows
		}
		rowN := p.transRowN[tr.FromLayer]
		if rowN == nil {
			rowN = map[int]float64{}
			p.transRowN[tr.FromLayer] = rowN
		}
		row := rows[tr.From]
		if row == nil {
			row = map[int]float64{}
			rows[tr.From] = row
		}
		for to, v := range tr.To {
			row[to] += v * decay
		}
		rowN[tr.From] += tr.RowN * decay
	}
	// A loaded profile must not leave a fake previous layer behind.
	p.hasLast = false
	return len(prof.Layers), nil
}
