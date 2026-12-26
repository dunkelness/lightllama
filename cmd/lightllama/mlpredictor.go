package main

// Online ML expert predictor: a logistic-regression model trained
// continuously, token by token, on the router choices this process
// actually makes. It complements (does not replace) hybrid.go's
// heuristic expertPredictor and predictor.go's calibrated scoring /
// EV admission:
//
//   - hybrid.go/predictor.go: hand-built statistics (last set, EMA,
//     marginals, cross-layer lift) mapped to calibrated probabilities.
//   - here: learned weights. Every observed routing is a training
//     example (chosen experts = positives, the rest = negatives) and
//     one AdaGrad step is taken immediately, so the model tracks the
//     current model + workload + conversation instead of a fixed
//     formula. Features are hashed into a bounded table, so memory is
//     capped no matter how many topics/conversations/tokens are seen.
//
// Features for P(expert e fires at layer L), all learned per expert:
//
//   - bias per (layer, expert): the marginal popularity of e at L;
//   - transition: each expert routed at L-1 this token votes for e
//     (weight = its router weight, rescaled so the average vote is 1);
//   - persistence/oscillation: experts routed at L on the previous
//     token (and the one before, half weight) vote for e;
//   - topic: hash(normalised topic, layer, expert) — "code", "legal",
//     a project name... whatever label the caller supplies (this file
//     does not classify text; indexTopicKey normalises the label);
//   - conversation: hash(conversation id, layer, expert), so a long
//     chat develops its own expert profile within a few tokens;
//   - token: hash(token id, layer, expert) when the caller knows the
//     token being processed, plus a log-scale token-position bucket
//     and a prompt-vs-decode flag.
//
// Raw logits go through predictor.go's calibrateProbs, so predicted
// probabilities over the layer sum to the expected topK — the one
// hard constraint routing gives for free. A layer with no observations
// at all is Cold: uniform topK/numExperts, flagged, and EV admission
// (mlpredictor_plan.go) refuses to spend CDN bytes on it unless the
// caller explicitly budgets speculation, exactly like predictor.go.
//
// Retention is learned too: per (layer, expert) the predictor tracks
// the gap between firings (EMA) and how long ago it last fired, so
// reuseProb can price "will this resident expert be needed again
// within H tokens?" from both the model probability and the measured
// recurrence. mlpredictor_plan.go turns that into download EV,
// RAM/SSD retention and eviction decisions.
//
// Persistence is continuous and automatic: with PersistPath set, the
// sparse weights + metrics + recurrence stats are written atomically
// (tmp + rename, 0600) every PersistEveryObs observations or
// PersistInterval, whichever comes first, checked on Observe — no
// background goroutine, no shutdown hook required to be safe (Flush
// forces a write). The file is keyed by ModelKey: routing does not
// transfer across weights/quants, so a mismatched profile is refused,
// never silently applied. Weights decay with a 30-day half-life on
// load and fade slowly in-process (forgetting), so a changed workload
// is relearned instead of fought.
//
// Wiring is deliberately not done in fetch_cache.go (another owner's
// hot path, and topic/conversation/token context does not exist
// there). mlpredictor_plan.go provides the safe adapters:
// predictBlended / observeBoth for expertPredictor, applyToModelIndex
// / downloadCandidatesFromModelIndex for modelIndex, and
// mlPredictorConfigFromEnv. docs/ml-predictor.md gives the exact
// call-site patch for the integrator.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// mlContext is everything known about the routing decision being
// predicted or observed. Only Layer is required; every other field is
// optional evidence and its absence simply drops that feature.
type mlContext struct {
	Layer        int
	NumExperts   int // experts in this layer; 0 = config / seen experts
	TopK         int // experts expected to fire; 0 = config / learned
	TokenID      int64
	TokenKnown   bool // TokenID is meaningful (0 is a real token)
	TokenPos     int64
	Prompt       bool // prompt processing vs decode
	Topic        string
	Conversation string
	// PrevLayer is this token's routing at Layer-1 (transition
	// evidence); PrevToken / PrevPrevToken are this layer's routing
	// on the previous tokens (persistence / oscillation evidence).
	PrevLayer     []ExpertChoice
	PrevToken     []ExpertChoice
	PrevPrevToken []ExpertChoice
}

// mlPredictorConfig bounds and tunes the learner. Zero values get the
// documented defaults; negative values disable the optional behaviours
// noted per field.
type mlPredictorConfig struct {
	ModelKey   string // identity the persisted profile is keyed to
	NumExperts int    // default layer size; 0 = learn from observations
	TopK       int    // default set size; 0 = learn (initial guess 8)

	HashBits     uint    // weight table 1<<HashBits; default 18, clamp 10..22
	LearningRate float64 // AdaGrad eta; default 0.35, clamp (0, 2]
	L2           float64 // per-update shrinkage; 0 = default 1e-5, <0 = off
	// NegativeSamples: 0 = train against every non-chosen expert
	// (exact logistic gradient; 256 experts is cheap). >0 = that many
	// sampled negatives plus hard negatives (prev-layer/prev-token
	// experts that did not fire); raw probabilities then bias upward
	// and only the calibrated ranking should be trusted.
	NegativeSamples int
	Seed            uint64 // negative-sampling RNG; 0 = fixed default

	// Forgetting: every ForgetEveryObs observations all weights (and
	// AdaGrad accumulators) scale by ForgetFactor, so stale
	// topic/conversation evidence fades and the model can relearn a
	// changed workload. 0 = defaults (8192, 0.99); <0 disables.
	ForgetEveryObs int64
	ForgetFactor   float64

	// Continuous persistence. PersistPath "" = in-memory only.
	PersistPath     string
	PersistEveryObs int64         // 0 = default 1024; <0 disables count trigger
	PersistInterval time.Duration // 0 = default 60s; <0 disables time trigger

	nowFn func() time.Time // tests
}

func (c mlPredictorConfig) normalized() mlPredictorConfig {
	if c.HashBits == 0 {
		c.HashBits = 18
	}
	if c.HashBits < 10 {
		c.HashBits = 10
	}
	if c.HashBits > 22 {
		c.HashBits = 22
	}
	if c.LearningRate <= 0 {
		c.LearningRate = 0.35
	}
	if c.LearningRate > 2 {
		c.LearningRate = 2
	}
	if c.L2 == 0 {
		c.L2 = 1e-5
	}
	if c.L2 < 0 {
		c.L2 = 0
	}
	if c.Seed == 0 {
		c.Seed = 0x6c696768746c6c61 // "lightlla"
	}
	if c.ForgetEveryObs == 0 {
		c.ForgetEveryObs = 8192
	}
	if c.ForgetFactor <= 0 || c.ForgetFactor >= 1 {
		c.ForgetFactor = 0.99
	}
	if c.PersistEveryObs == 0 {
		c.PersistEveryObs = 1024
	}
	if c.PersistInterval == 0 {
		c.PersistInterval = 60 * time.Second
	}
	if c.nowFn == nil {
		c.nowFn = time.Now
	}
	return c
}

// mlMetrics is the measured quality of everything the predictor
// caused or advised: prediction accuracy/calibration, download
// hit/waste in bytes, RAM-keep waste and eviction regret. Nothing
// here is estimated; every counter is scored against routing that
// actually happened (or, for PendingExpired, provably never did
// within the scored window).
type mlMetrics struct {
	Observations int64 `json:"observations"`

	ScoredLayers int64   `json:"scored_layers"`
	Predicted    int64   `json:"predicted"`
	Hits         int64   `json:"hits"`
	Actual       int64   `json:"actual"`
	ProbN        int64   `json:"prob_n"`
	ProbSum      float64 `json:"prob_sum"`
	BrierSum     float64 `json:"brier_sum"`
	LogLossSum   float64 `json:"logloss_sum"`

	Downloads       int64 `json:"downloads"`
	DownloadHits    int64 `json:"download_hits"`
	DownloadMisses  int64 `json:"download_misses"`
	DownloadedBytes int64 `json:"downloaded_bytes"`
	UsefulBytes     int64 `json:"useful_bytes"`
	WastedBytes     int64 `json:"wasted_bytes"`
	PendingExpired  int64 `json:"pending_expired"`

	Evictions        int64 `json:"evictions"`
	EvictedBytes     int64 `json:"evicted_bytes"`
	EvictionRegrets  int64 `json:"eviction_regrets"`
	RegretBytes      int64 `json:"regret_bytes"`
	RAMKeeps         int64 `json:"ram_keeps"`
	RAMKeepHits      int64 `json:"ram_keep_hits"`
	RAMKeepMisses    int64 `json:"ram_keep_misses"`
	RAMKeepWasteByte int64 `json:"ram_keep_waste_bytes"`

	PersistSaves  int64 `json:"persist_saves"`
	PersistErrors int64 `json:"persist_errors"`
}

// Precision is hits/predicted over noted predictions (-1 = no data).
func (m mlMetrics) Precision() float64 {
	if m.Predicted == 0 {
		return -1
	}
	return float64(m.Hits) / float64(m.Predicted)
}

// Recall is hits/actual over scored layers (-1 = no data).
func (m mlMetrics) Recall() float64 {
	if m.Actual == 0 {
		return -1
	}
	return float64(m.Hits) / float64(m.Actual)
}

// Brier is mean squared probability error over noted predictions.
func (m mlMetrics) Brier() float64 {
	if m.ProbN == 0 {
		return -1
	}
	return m.BrierSum / float64(m.ProbN)
}

// LogLoss is mean -log P(outcome) over noted predictions.
func (m mlMetrics) LogLoss() float64 {
	if m.ProbN == 0 {
		return -1
	}
	return m.LogLossSum / float64(m.ProbN)
}

// CalibrationRatio is expected hits / actual hits among noted
// predictions: 1.0 calibrated, >1 overconfident, <1 underconfident.
func (m mlMetrics) CalibrationRatio() float64 {
	if m.ProbN == 0 || m.Hits == 0 {
		return -1
	}
	return m.ProbSum / float64(m.Hits)
}

// DownloadHitRate is the share of noted downloads that fired.
func (m mlMetrics) DownloadHitRate() float64 {
	if m.Downloads == 0 {
		return -1
	}
	return float64(m.DownloadHits) / float64(m.Downloads)
}

// WasteRatio is wasted / downloaded bytes: the bandwidth tax of
// speculation, measured.
func (m mlMetrics) WasteRatio() float64 {
	if m.DownloadedBytes == 0 {
		return -1
	}
	return float64(m.WastedBytes) / float64(m.DownloadedBytes)
}

// EvictionRegretRate is the share of evictions that were needed again
// within their retention horizon.
func (m mlMetrics) EvictionRegretRate() float64 {
	if m.Evictions == 0 {
		return -1
	}
	return float64(m.EvictionRegrets) / float64(m.Evictions)
}

func (m mlMetrics) String() string {
	return fmt.Sprintf("ml_obs=%d ml_precision=%.3f ml_recall=%.3f ml_brier=%.4f ml_logloss=%.4f ml_calibration=%.3f ml_download_hit=%.3f ml_waste_ratio=%.3f ml_wasted_bytes=%d ml_eviction_regret=%.3f ml_persist_saves=%d ml_persist_errors=%d",
		m.Observations, m.Precision(), m.Recall(), m.Brier(), m.LogLoss(),
		m.CalibrationRatio(), m.DownloadHitRate(), m.WasteRatio(),
		m.WastedBytes, m.EvictionRegretRate(), m.PersistSaves, m.PersistErrors)
}

// mlGap is the learned recurrence of one (layer, expert): how often
// it fires and the EMA gap (in tokens of that layer) between firings.
type mlGap struct {
	Count     int64
	GapEMA    float64 // 0 = fewer than two firings seen
	LastClock int64   // layer clock at last firing; -1 = never
}

type mlPending struct {
	preds      []predictedExpert
	downloaded map[int]int64 // expert -> CDN bytes actually spent
}

type mlEvicted struct {
	layer       int
	bytes       int64
	expiryClock int64 // layer clock after which regret no longer counts
}

// mlPredictor is the online learner. Safe for concurrent use.
type mlPredictor struct {
	mu  sync.Mutex
	cfg mlPredictorConfig

	w    []float64 // hashed weights
	g2   []float64 // AdaGrad squared-gradient accumulators
	mask uint64
	rng  uint64

	layerObs   map[int]int64
	layerTopK  map[int]int
	layerClock map[int]int64 // observations per layer = its token clock
	seen       map[int]map[int]bool
	gaps       map[uint64]*mlGap

	pending map[string]*mlPending   // layer+conversation -> noted prediction
	keeps   map[string][]mlResident // layer+conversation -> RAM keeps to score
	evicted map[uint64]mlEvicted    // layer<<32|expert -> regret watch

	metrics mlMetrics

	persistMu       sync.Mutex
	persistSeq      int64 // snapshots taken
	persistWritten  int64 // highest snapshot seq durably written
	lastPersistObs  int64
	lastPersistTime time.Time
}

func newMLPredictor(cfg mlPredictorConfig) *mlPredictor {
	cfg = cfg.normalized()
	n := 1 << cfg.HashBits
	return &mlPredictor{
		cfg:             cfg,
		w:               make([]float64, n),
		g2:              make([]float64, n),
		mask:            uint64(n - 1),
		rng:             cfg.Seed,
		layerObs:        map[int]int64{},
		layerTopK:       map[int]int{},
		layerClock:      map[int]int64{},
		seen:            map[int]map[int]bool{},
		gaps:            map[uint64]*mlGap{},
		pending:         map[string]*mlPending{},
		keeps:           map[string][]mlResident{},
		evicted:         map[uint64]mlEvicted{},
		lastPersistTime: cfg.nowFn(),
	}
}

// loadMLPredictor constructs a predictor and, when PersistPath names
// an existing profile, seeds it from disk. A missing file is a fresh
// start, not an error; a corrupt or foreign-model file is an error
// the caller may log and ignore — a prior must never break startup,
// but must never silently seed the wrong model either.
func loadMLPredictor(cfg mlPredictorConfig) (*mlPredictor, error) {
	m := newMLPredictor(cfg)
	if cfg.PersistPath == "" {
		return m, nil
	}
	if err := m.load(cfg.PersistPath); err != nil {
		if os.IsNotExist(err) {
			return m, nil
		}
		return m, err
	}
	return m, nil
}

// --- hashing / features ----------------------------------------------------

const (
	mlSaltBias     = 0x9e3779b97f4a7c15
	mlSaltLayer    = 0xc2b2ae3d27d4eb4f
	mlSaltExpert   = 0x165667b19e3779f9
	mlSaltTrans    = 0x85ebca77c2b2ae63
	mlSaltPrevTok  = 0x27d4eb2f165667c5
	mlSaltPrevPrev = 0x9fb21c651e98df25
	mlSaltTopic    = 0xd6e8feb86659fd93
	mlSaltConv     = 0xa5a3564e27f8862b
	mlSaltToken    = 0x9e3779b185ebca87
	mlSaltPos      = 0xc2b2ae3d27d4eb4d
	mlSaltPrompt   = 0x165667919e3779f9
)

// mlMix is splitmix64 finalisation over seed+a+b: cheap, avalanche-y,
// deterministic across runs and platforms (persisted weights depend on
// it, so it must never change within a profile version).
func mlMix(seed, a, b uint64) uint64 {
	x := seed + 0x9e3779b97f4a7c15
	x ^= a + 0x9e3779b97f4a7c15 + (x << 6) + (x >> 2)
	x ^= b + 0x9e3779b97f4a7c15 + (x << 6) + (x >> 2)
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

func mlStringSeed(salt uint64, s string) uint64 {
	h := salt ^ 0xcbf29ce484222325
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 0x100000001b3
	}
	return h
}

// mlFeature is one context signal. The weight index is
// mix(seed, layer, expert) unless shared (global/layer bias: same
// index for every expert, gradient averaged over the candidate set).
type mlFeature struct {
	seed   uint64
	value  float64
	shared bool
}

func (m *mlPredictor) featureIndex(f mlFeature, layer, expert int) int {
	if f.shared {
		return int(f.seed & m.mask)
	}
	return int(mlMix(f.seed, uint64(int64(layer)), uint64(int64(expert))) & m.mask)
}

// voteFeatures turns a routing set into per-expert vote features:
// value = router weight rescaled so the average vote is 1 (uniform
// topK routing votes 1 per expert), clamped so one dominant router
// weight cannot drown the other signals.
func voteFeatures(salt uint64, choices []ExpertChoice, scale float64) []mlFeature {
	ids, w := dedupChoices(choices)
	if len(ids) == 0 {
		return nil
	}
	out := make([]mlFeature, 0, len(ids))
	for _, id := range ids {
		v := clampFloat(w[id]*float64(len(ids)), 0, 3) * scale
		if v <= 0 {
			continue
		}
		out = append(out, mlFeature{seed: mlMix(salt, uint64(int64(id)), 0), value: v})
	}
	return out
}

func (m *mlPredictor) features(ctx mlContext) []mlFeature {
	feats := []mlFeature{
		{seed: mlSaltBias, value: 1, shared: true},
		{seed: mlMix(mlSaltLayer, uint64(int64(ctx.Layer)), 0), value: 1, shared: true},
		{seed: mlSaltExpert, value: 1},
	}
	feats = append(feats, voteFeatures(mlSaltTrans, ctx.PrevLayer, 1)...)
	feats = append(feats, voteFeatures(mlSaltPrevTok, ctx.PrevToken, 1)...)
	feats = append(feats, voteFeatures(mlSaltPrevPrev, ctx.PrevPrevToken, 0.5)...)
	if topic := indexTopicKey(ctx.Topic); topic != "" {
		feats = append(feats, mlFeature{seed: mlStringSeed(mlSaltTopic, topic), value: 1})
	}
	if conv := strings.TrimSpace(ctx.Conversation); conv != "" {
		// Slightly weaker than topic: a conversation profile is
		// real but must not memorise one chat at the expense of
		// the general model (forgetting also fades it).
		feats = append(feats, mlFeature{seed: mlStringSeed(mlSaltConv, conv), value: 0.7})
	}
	if ctx.TokenKnown {
		feats = append(feats, mlFeature{seed: mlMix(mlSaltToken, uint64(ctx.TokenID), 0), value: 0.7})
	}
	if ctx.TokenPos > 0 {
		bucket := int64(0)
		for p := ctx.TokenPos; p > 1; p >>= 1 {
			bucket++
		}
		if bucket > 24 {
			bucket = 24
		}
		feats = append(feats, mlFeature{seed: mlMix(mlSaltPos, uint64(bucket), 0), value: 0.3})
	}
	if ctx.Prompt {
		feats = append(feats, mlFeature{seed: mlSaltPrompt, value: 0.5})
	}
	return feats
}

func mlSigmoid(x float64) float64 {
	if x >= 0 {
		return 1 / (1 + math.Exp(-x))
	}
	e := math.Exp(x)
	return e / (1 + e)
}

func (m *mlPredictor) logitLocked(feats []mlFeature, layer, expert int) float64 {
	s := 0.0
	for _, f := range feats {
		s += m.w[m.featureIndex(f, layer, expert)] * f.value
	}
	return clampFloat(s, -30, 30)
}

// universeLocked is the candidate expert set for a layer: the full
// 0..NumExperts-1 when the size is known (config or context), else
// every expert seen firing there plus any the context mentions.
func (m *mlPredictor) universeLocked(ctx mlContext) []int {
	n := ctx.NumExperts
	if n <= 0 {
		n = m.cfg.NumExperts
	}
	if n > 0 {
		out := make([]int, n)
		for i := range out {
			out[i] = i
		}
		return out
	}
	set := map[int]bool{}
	for e := range m.seen[ctx.Layer] {
		set[e] = true
	}
	for _, group := range [][]ExpertChoice{ctx.PrevLayer, ctx.PrevToken, ctx.PrevPrevToken} {
		for _, c := range group {
			if c.Expert >= 0 {
				set[c.Expert] = true
			}
		}
	}
	out := make([]int, 0, len(set))
	for e := range set {
		out = append(out, e)
	}
	sort.Ints(out)
	return out
}

func (m *mlPredictor) topKLocked(ctx mlContext) int {
	if ctx.TopK > 0 {
		return ctx.TopK
	}
	if k := m.layerTopK[ctx.Layer]; k > 0 {
		return k
	}
	if m.cfg.TopK > 0 {
		return m.cfg.TopK
	}
	return 8
}

// probsLocked returns calibrated P(fire) per candidate expert and
// whether the layer is cold (never observed: uniform prior, no
// evidence behind any ranking).
func (m *mlPredictor) probsLocked(ctx mlContext) (map[int]float64, bool) {
	universe := m.universeLocked(ctx)
	if len(universe) == 0 {
		return nil, true
	}
	topK := m.topKLocked(ctx)
	if m.layerObs[ctx.Layer] == 0 {
		p := clampFloat(float64(topK)/float64(len(universe)), 0.001, 0.99)
		out := make(map[int]float64, len(universe))
		for _, e := range universe {
			out[e] = p
		}
		return out, true
	}
	feats := m.features(ctx)
	ranked := make([]predictedExpert, 0, len(universe))
	for _, e := range universe {
		ranked = append(ranked, predictedExpert{Expert: e, Score: m.logitLocked(feats, ctx.Layer, e)})
	}
	sort.Slice(ranked, func(i, j int) bool {
		if ranked[i].Score != ranked[j].Score {
			return ranked[i].Score > ranked[j].Score
		}
		return ranked[i].Expert < ranked[j].Expert
	})
	calibrateProbs(ranked, topK)
	out := make(map[int]float64, len(ranked))
	for _, pe := range ranked {
		out[pe.Expert] = pe.Prob
	}
	return out, false
}

// predict ranks experts for ctx.Layer by calibrated probability,
// most likely first. limit <= 0 returns the whole universe. Cold
// layers return the uniform prior flagged Cold (see file header).
func (m *mlPredictor) predict(ctx mlContext, limit int) []predictedExpert {
	m.mu.Lock()
	defer m.mu.Unlock()
	probs, cold := m.probsLocked(ctx)
	if len(probs) == 0 {
		return nil
	}
	feats := m.features(ctx)
	out := make([]predictedExpert, 0, len(probs))
	for e, p := range probs {
		pe := predictedExpert{Expert: e, Prob: p, Cold: cold}
		if !cold {
			pe.Score = m.logitLocked(feats, ctx.Layer, e)
		}
		out = append(out, pe)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Prob != out[j].Prob {
			return out[i].Prob > out[j].Prob
		}
		return out[i].Expert < out[j].Expert
	})
	if limit > 0 && len(out) > limit {
		out = out[:limit]
	}
	return out
}

// prob is the calibrated P(expert fires at ctx.Layer).
func (m *mlPredictor) prob(ctx mlContext, expert int) (float64, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	probs, cold := m.probsLocked(ctx)
	return probs[expert], cold
}

// reuseProb estimates P(expert fires at least once within the next
// horizonTokens tokens of this layer) — the retention question. It
// blends the model probability (1-(1-p)^H under independence) with
// the measured recurrence (exponential with the learned mean gap,
// discounted when the expert is already overdue), weighted by how
// much recurrence evidence exists. ageOverride >= 0 replaces the
// internally tracked age (caller knows the resident's real age).
func (m *mlPredictor) reuseProb(ctx mlContext, expert int, horizonTokens int64) float64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	probs, _ := m.probsLocked(ctx)
	return m.reuseProbLocked(ctx, expert, horizonTokens, probs, -1)
}

func (m *mlPredictor) reuseProbLocked(ctx mlContext, expert int, horizonTokens int64, probs map[int]float64, ageOverride int64) float64 {
	if horizonTokens <= 0 {
		horizonTokens = 1
	}
	p := probs[expert]
	model := 1 - math.Pow(1-clampFloat(p, 0, 0.999), float64(horizonTokens))
	g := m.gaps[mlGapKey(ctx.Layer, expert)]
	if g == nil || g.Count == 0 {
		return clampFloat(model, 0, 0.999)
	}
	meanGap := g.GapEMA
	if meanGap <= 0 {
		// Fired but no gap measured yet: fall back to the rate.
		if obs := m.layerObs[ctx.Layer]; obs > 0 {
			meanGap = float64(obs) / float64(g.Count)
		}
	}
	if meanGap <= 0 {
		return clampFloat(model, 0, 0.999)
	}
	empirical := 1 - math.Exp(-float64(horizonTokens)/meanGap)
	age := ageOverride
	if age < 0 && g.LastClock >= 0 {
		age = m.layerClock[ctx.Layer] - g.LastClock
	}
	if age > 0 {
		// Overdue experts are likelier to be done for this topic
		// than a memoryless process suggests; discount smoothly.
		empirical *= math.Exp(-float64(age) / (3 * meanGap))
	}
	w := float64(g.Count) / (float64(g.Count) + 20)
	return clampFloat(w*empirical+(1-w)*model, 0, 0.999)
}

func mlGapKey(layer, expert int) uint64 {
	return uint64(uint32(layer))<<32 | uint64(uint32(expert))
}

func mlPendingKey(ctx mlContext) string {
	return strconv.Itoa(ctx.Layer) + "\x00" + strings.TrimSpace(ctx.Conversation)
}

// --- learning ---------------------------------------------------------------

func (m *mlPredictor) nextRandLocked() uint64 {
	m.rng += 0x9e3779b97f4a7c15
	x := m.rng
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

// updateLocked takes one AdaGrad step on one weight.
func (m *mlPredictor) updateLocked(idx int, grad float64) {
	if grad == 0 || math.IsNaN(grad) || math.IsInf(grad, 0) {
		return
	}
	m.g2[idx] += grad * grad
	step := m.cfg.LearningRate * grad / (math.Sqrt(m.g2[idx]) + 0.05)
	m.w[idx] = clampFloat(m.w[idx]-step, -12, 12)
}

// observe folds one actual routing into the model: scores any noted
// prediction / RAM keeps / eviction watches for the layer, then takes
// one online gradient step (positives = chosen, negatives = the rest
// of the universe or a sampled+hard subset), updates recurrence
// stats, and persists if the continuous-persistence triggers fired.
// Persist failures are counted in metrics, never returned: learning
// must not break generation. Use flush for an explicit durable write.
func (m *mlPredictor) observe(ctx mlContext, choices []ExpertChoice) {
	ids, _ := dedupChoices(choices)
	if ctx.Layer < 0 || len(ids) == 0 {
		return
	}
	actual := make(map[int]bool, len(ids))
	for _, id := range ids {
		actual[id] = true
	}

	m.mu.Lock()
	m.layerClock[ctx.Layer]++
	clock := m.layerClock[ctx.Layer]
	m.scorePendingLocked(ctx, actual, len(ids))
	m.scoreKeepsLocked(ctx, actual)
	m.scoreEvictionsLocked(ctx, actual, clock)

	// Training set.
	universe := m.universeLocked(ctx)
	feats := m.features(ctx)
	train := ids
	if m.cfg.NegativeSamples > 0 && len(universe) > len(ids) {
		neg := map[int]bool{}
		// Hard negatives: experts context suggested that did not fire.
		for _, group := range [][]ExpertChoice{ctx.PrevLayer, ctx.PrevToken} {
			for _, c := range group {
				if c.Expert >= 0 && !actual[c.Expert] {
					neg[c.Expert] = true
				}
			}
		}
		for tries := 0; len(neg) < m.cfg.NegativeSamples && tries < m.cfg.NegativeSamples*8; tries++ {
			e := universe[int(m.nextRandLocked()%uint64(len(universe)))]
			if !actual[e] {
				neg[e] = true
			}
		}
		for e := range neg {
			train = append(train, e)
		}
	} else {
		train = universe
		for _, id := range ids { // positives outside a known universe still train
			found := false
			for _, e := range universe {
				if e == id {
					found = true
					break
				}
			}
			if !found {
				train = append(train, id)
			}
		}
	}

	sharedGrad := map[int]float64{}
	for _, e := range train {
		y := 0.0
		if actual[e] {
			y = 1
		}
		p := mlSigmoid(m.logitLocked(feats, ctx.Layer, e))
		d := p - y
		for _, f := range feats {
			idx := m.featureIndex(f, ctx.Layer, e)
			if f.shared {
				sharedGrad[idx] += d * f.value
				continue
			}
			grad := d*f.value + m.cfg.L2*m.w[idx]*math.Abs(f.value)
			m.updateLocked(idx, grad)
		}
	}
	// Shared bias features get the mean gradient once, not one step
	// per candidate (which would make the bias learn numExperts
	// times faster than everything else).
	if len(train) > 0 {
		for idx, g := range sharedGrad {
			m.updateLocked(idx, g/float64(len(train)))
		}
	}

	// Bookkeeping: seen/topK/recurrence.
	if m.seen[ctx.Layer] == nil {
		m.seen[ctx.Layer] = map[int]bool{}
	}
	for _, id := range ids {
		m.seen[ctx.Layer][id] = true
		key := mlGapKey(ctx.Layer, id)
		g := m.gaps[key]
		if g == nil {
			g = &mlGap{LastClock: -1}
			m.gaps[key] = g
		}
		if g.LastClock >= 0 {
			gap := float64(clock - g.LastClock)
			if g.GapEMA <= 0 {
				g.GapEMA = gap
			} else {
				g.GapEMA += 0.2 * (gap - g.GapEMA)
			}
		}
		g.Count++
		g.LastClock = clock
	}
	m.layerObs[ctx.Layer]++
	m.layerTopK[ctx.Layer] = len(ids)
	m.metrics.Observations++

	if m.cfg.ForgetEveryObs > 0 && m.metrics.Observations%m.cfg.ForgetEveryObs == 0 {
		f := m.cfg.ForgetFactor
		for i := range m.w {
			m.w[i] *= f
			m.g2[i] *= f
		}
	}

	snap, seq, due := m.persistDueLocked()
	m.mu.Unlock()
	if due {
		m.writeSnapshot(snap, seq)
	}
}

// notePrediction registers a prediction the caller acted on, to be
// scored by the next observe for the same layer+conversation.
// downloaded maps expert -> CDN bytes actually spent fetching it
// (absent/0 = already resident, no bandwidth at stake). Replacing an
// unscored note expires it: its downloads count as waste, because
// they provably were not used in the window they were fetched for.
func (m *mlPredictor) notePrediction(ctx mlContext, preds []predictedExpert, downloaded map[int]int64) {
	if len(preds) == 0 {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	key := mlPendingKey(ctx)
	if old, ok := m.pending[key]; ok {
		m.expirePendingLocked(old)
	}
	dl := make(map[int]int64, len(downloaded))
	for e, b := range downloaded {
		if b > 0 {
			dl[e] = b
		}
	}
	m.pending[key] = &mlPending{preds: append([]predictedExpert(nil), preds...), downloaded: dl}
}

func (m *mlPredictor) expirePendingLocked(p *mlPending) {
	m.metrics.PendingExpired++
	for _, b := range p.downloaded {
		m.metrics.Downloads++
		m.metrics.DownloadMisses++
		m.metrics.DownloadedBytes += b
		m.metrics.WastedBytes += b
	}
}

func (m *mlPredictor) scorePendingLocked(ctx mlContext, actual map[int]bool, actualN int) {
	key := mlPendingKey(ctx)
	p, ok := m.pending[key]
	if !ok {
		return
	}
	delete(m.pending, key)
	hits := 0
	for _, pe := range p.preds {
		hit := actual[pe.Expert]
		if hit {
			hits++
		}
		if pe.Prob >= 0 {
			prob := clampFloat(pe.Prob, 1e-6, 1-1e-6)
			y := 0.0
			if hit {
				y = 1
			}
			m.metrics.ProbN++
			m.metrics.ProbSum += prob
			m.metrics.BrierSum += (prob - y) * (prob - y)
			m.metrics.LogLossSum += -(y*math.Log(prob) + (1-y)*math.Log(1-prob))
		}
		if b := p.downloaded[pe.Expert]; b > 0 {
			m.metrics.Downloads++
			m.metrics.DownloadedBytes += b
			if hit {
				m.metrics.DownloadHits++
				m.metrics.UsefulBytes += b
			} else {
				m.metrics.DownloadMisses++
				m.metrics.WastedBytes += b
			}
		}
	}
	m.metrics.ScoredLayers++
	m.metrics.Predicted += int64(len(p.preds))
	m.metrics.Hits += int64(hits)
	m.metrics.Actual += int64(actualN)
}

func (m *mlPredictor) scoreKeepsLocked(ctx mlContext, actual map[int]bool) {
	key := mlPendingKey(ctx)
	keeps, ok := m.keeps[key]
	if !ok {
		return
	}
	delete(m.keeps, key)
	for _, r := range keeps {
		if actual[r.Expert] {
			m.metrics.RAMKeepHits++
		} else {
			m.metrics.RAMKeepMisses++
			m.metrics.RAMKeepWasteByte += r.Bytes
		}
	}
}

func (m *mlPredictor) scoreEvictionsLocked(ctx mlContext, actual map[int]bool, clock int64) {
	for e := range actual {
		key := mlGapKey(ctx.Layer, e)
		if ev, ok := m.evicted[key]; ok {
			if clock <= ev.expiryClock {
				m.metrics.EvictionRegrets++
				m.metrics.RegretBytes += ev.bytes
			}
			delete(m.evicted, key)
		}
	}
	// Periodic prune of expired watches for this layer.
	if clock%256 == 0 {
		for key, ev := range m.evicted {
			if ev.layer == ctx.Layer && clock > ev.expiryClock {
				delete(m.evicted, key)
			}
		}
	}
}

// metricsSnapshot returns the measured quality so far.
func (m *mlPredictor) metricsSnapshot() mlMetrics {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.metrics
}

// layerObservations is how much evidence a layer has (0 = cold).
func (m *mlPredictor) layerObservations(layer int) int64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.layerObs[layer]
}

// --- continuous persistence --------------------------------------------------

const mlProfileVersion = 1

type mlGapPersist struct {
	Layer     int     `json:"l"`
	Expert    int     `json:"e"`
	Count     int64   `json:"c"`
	GapEMA    float64 `json:"g,omitempty"`
	AgeClocks int64   `json:"age"` // clocks since last firing at save time
}

type mlProfile struct {
	Version      int            `json:"version"`
	ModelKey     string         `json:"model_key"`
	HashBits     uint           `json:"hash_bits"`
	NumExperts   int            `json:"num_experts,omitempty"`
	SavedAtUnix  int64          `json:"saved_at_unix"`
	Observations int64          `json:"observations"`
	RNG          uint64         `json:"rng"`
	LayerObs     map[int]int64  `json:"layer_obs,omitempty"`
	LayerTopK    map[int]int    `json:"layer_topk,omitempty"`
	LayerClock   map[int]int64  `json:"layer_clock,omitempty"`
	Seen         map[int][]int  `json:"seen,omitempty"`
	Gaps         []mlGapPersist `json:"gaps,omitempty"`
	Idx          []int          `json:"idx,omitempty"`
	W            []float64      `json:"w,omitempty"`
	G            []float64      `json:"g,omitempty"`
	Metrics      mlMetrics      `json:"metrics"`
}

func mlRound6(v float64) float64 { return math.Round(v*1e6) / 1e6 }

// snapshotLocked copies the persistable state. Caller holds mu; the
// marshal + write happen outside it.
func (m *mlPredictor) snapshotLocked() mlProfile {
	prof := mlProfile{
		Version:      mlProfileVersion,
		ModelKey:     m.cfg.ModelKey,
		HashBits:     m.cfg.HashBits,
		NumExperts:   m.cfg.NumExperts,
		SavedAtUnix:  m.cfg.nowFn().Unix(),
		Observations: m.metrics.Observations,
		RNG:          m.rng,
		LayerObs:     map[int]int64{},
		LayerTopK:    map[int]int{},
		LayerClock:   map[int]int64{},
		Seen:         map[int][]int{},
		Metrics:      m.metrics,
	}
	for l, v := range m.layerObs {
		prof.LayerObs[l] = v
	}
	for l, v := range m.layerTopK {
		prof.LayerTopK[l] = v
	}
	for l, v := range m.layerClock {
		prof.LayerClock[l] = v
	}
	for l, set := range m.seen {
		list := make([]int, 0, len(set))
		for e := range set {
			list = append(list, e)
		}
		sort.Ints(list)
		prof.Seen[l] = list
	}
	for key, g := range m.gaps {
		layer, expert := int(key>>32), int(uint32(key))
		age := int64(-1)
		if g.LastClock >= 0 {
			age = m.layerClock[layer] - g.LastClock
		}
		prof.Gaps = append(prof.Gaps, mlGapPersist{
			Layer: layer, Expert: expert, Count: g.Count,
			GapEMA: mlRound6(g.GapEMA), AgeClocks: age,
		})
	}
	sort.Slice(prof.Gaps, func(i, j int) bool {
		if prof.Gaps[i].Layer != prof.Gaps[j].Layer {
			return prof.Gaps[i].Layer < prof.Gaps[j].Layer
		}
		return prof.Gaps[i].Expert < prof.Gaps[j].Expert
	})
	for i, w := range m.w {
		if math.Abs(w) < 1e-6 {
			continue // pruned: relearns in one step if it matters
		}
		prof.Idx = append(prof.Idx, i)
		prof.W = append(prof.W, mlRound6(w))
		prof.G = append(prof.G, mlRound6(m.g2[i]))
	}
	return prof
}

// persistDueLocked reports whether continuous persistence should fire
// now, and if so returns the snapshot. Attempt markers move even if
// the write later fails, so a full disk is retried on the next
// interval, not on every observation.
func (m *mlPredictor) persistDueLocked() (mlProfile, int64, bool) {
	if m.cfg.PersistPath == "" {
		return mlProfile{}, 0, false
	}
	due := false
	if m.cfg.PersistEveryObs > 0 && m.metrics.Observations-m.lastPersistObs >= m.cfg.PersistEveryObs {
		due = true
	}
	if m.cfg.PersistInterval > 0 && m.cfg.nowFn().Sub(m.lastPersistTime) >= m.cfg.PersistInterval {
		due = true
	}
	if !due {
		return mlProfile{}, 0, false
	}
	m.lastPersistObs = m.metrics.Observations
	m.lastPersistTime = m.cfg.nowFn()
	m.persistSeq++
	return m.snapshotLocked(), m.persistSeq, true
}

// writeSnapshot marshals and atomically writes one snapshot,
// serialised against other writers; a stale snapshot never overwrites
// a newer one. Errors are counted in metrics.
func (m *mlPredictor) writeSnapshot(prof mlProfile, seq int64) error {

	m.persistMu.Lock()
	defer m.persistMu.Unlock()
	if seq <= m.persistWritten && seq != 0 {
		return nil
	}
	err := writeMLProfile(m.cfg.PersistPath, prof)
	m.mu.Lock()
	if err != nil {
		m.metrics.PersistErrors++
	} else {
		m.metrics.PersistSaves++
		if seq > m.persistWritten {
			m.persistWritten = seq
		}
	}
	m.mu.Unlock()
	return err
}

func writeMLProfile(path string, prof mlProfile) error {
	data, err := json.Marshal(prof)
	if err != nil {
		return err
	}
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// flush forces a durable write now (shutdown, conversation end).
// No-op without PersistPath.
func (m *mlPredictor) flush() error {
	if m.cfg.PersistPath == "" {
		return nil
	}
	m.mu.Lock()
	m.lastPersistObs = m.metrics.Observations
	m.lastPersistTime = m.cfg.nowFn()
	m.persistSeq++
	seq := m.persistSeq
	prof := m.snapshotLocked()
	m.mu.Unlock()
	return m.writeSnapshot(prof, seq)
}

// close expires unscored pending predictions as waste (their window
// has provably passed) and flushes. The predictor remains usable.
func (m *mlPredictor) close() error {
	m.mu.Lock()
	for key, p := range m.pending {
		m.expirePendingLocked(p)
		delete(m.pending, key)
	}
	m.keeps = map[string][]mlResident{}
	m.mu.Unlock()
	return m.flush()
}

// load seeds the predictor from a profile file. Refuses a different
// modelKey or hash size; decays weights with a 30-day half-life by
// age. See loadMLPredictor for the startup-friendly wrapper.
func (m *mlPredictor) load(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if len(data) > 256<<20 {
		return fmt.Errorf("ml profile %s too large (%d B)", path, len(data))
	}
	var prof mlProfile
	if err := json.Unmarshal(data, &prof); err != nil {
		return fmt.Errorf("ml profile %s: %w", path, err)
	}
	if prof.Version != mlProfileVersion {
		return fmt.Errorf("ml profile %s version %d, want %d", path, prof.Version, mlProfileVersion)
	}
	if m.cfg.ModelKey != "" && prof.ModelKey != m.cfg.ModelKey {
		return fmt.Errorf("ml profile %s is for model %q, not %q", path, prof.ModelKey, m.cfg.ModelKey)
	}
	if prof.HashBits != m.cfg.HashBits {
		return fmt.Errorf("ml profile %s hash_bits %d, want %d", path, prof.HashBits, m.cfg.HashBits)
	}
	if len(prof.Idx) != len(prof.W) || len(prof.Idx) != len(prof.G) {
		return fmt.Errorf("ml profile %s corrupt: idx/w/g length mismatch", path)
	}
	ageDays := float64(m.cfg.nowFn().Unix()-prof.SavedAtUnix) / 86400
	if ageDays < 0 {
		ageDays = 0
	}
	decay := math.Pow(0.5, ageDays/30)

	m.mu.Lock()
	defer m.mu.Unlock()
	for i, idx := range prof.Idx {
		if idx < 0 || idx >= len(m.w) {
			continue
		}
		w, g := prof.W[i], prof.G[i]
		if math.IsNaN(w) || math.IsInf(w, 0) || math.IsNaN(g) || math.IsInf(g, 0) || g < 0 {
			continue
		}
		m.w[idx] = clampFloat(w*decay, -12, 12)
		m.g2[idx] = g
	}
	for l, v := range prof.LayerObs {
		m.layerObs[l] = v
	}
	for l, v := range prof.LayerTopK {
		m.layerTopK[l] = v
	}
	for l, v := range prof.LayerClock {
		m.layerClock[l] = v
	}
	for l, list := range prof.Seen {
		set := map[int]bool{}
		for _, e := range list {
			if e >= 0 {
				set[e] = true
			}
		}
		m.seen[l] = set
	}
	for _, gp := range prof.Gaps {
		g := &mlGap{Count: gp.Count, GapEMA: gp.GapEMA, LastClock: -1}
		if gp.AgeClocks >= 0 {
			g.LastClock = m.layerClock[gp.Layer] - gp.AgeClocks
		}
		m.gaps[mlGapKey(gp.Layer, gp.Expert)] = g
	}
	if prof.RNG != 0 {
		m.rng = prof.RNG
	}
	m.metrics = prof.Metrics
	m.lastPersistObs = m.metrics.Observations
	m.lastPersistTime = m.cfg.nowFn()
	return nil
}

// mlPredictorConfigFromEnv builds a config from the environment:
//
//	LIGHTLLAMA_ML_PREDICTOR=1        enable (anything else = disabled)
//	LIGHTLLAMA_ML_PREDICTOR_PATH     profile path (default
//	                                 home()/ml-predictor/<sha256(modelKey)>.json)
//	LIGHTLLAMA_ML_PREDICTOR_HASH_BITS, LIGHTLLAMA_ML_PREDICTOR_PERSIST_EVERY
//
// numExperts/topK come from the model being served (architecture /
// model index), which only the caller knows.
func mlPredictorConfigFromEnv(modelKey string, numExperts, topK int) (mlPredictorConfig, bool) {
	v := strings.TrimSpace(os.Getenv("LIGHTLLAMA_ML_PREDICTOR"))
	if v != "1" && !strings.EqualFold(v, "true") {
		return mlPredictorConfig{}, false
	}
	cfg := mlPredictorConfig{ModelKey: modelKey, NumExperts: numExperts, TopK: topK}
	cfg.PersistPath = strings.TrimSpace(os.Getenv("LIGHTLLAMA_ML_PREDICTOR_PATH"))
	if cfg.PersistPath == "" {
		sum := sha256.Sum256([]byte(modelKey))
		cfg.PersistPath = filepath.Join(home(), "ml-predictor", hex.EncodeToString(sum[:16])+".json")
	}
	if s := strings.TrimSpace(os.Getenv("LIGHTLLAMA_ML_PREDICTOR_HASH_BITS")); s != "" {
		if n, err := strconv.Atoi(s); err == nil && n > 0 {
			cfg.HashBits = uint(n)
		}
	}
	if s := strings.TrimSpace(os.Getenv("LIGHTLLAMA_ML_PREDICTOR_PERSIST_EVERY")); s != "" {
		if n, err := strconv.ParseInt(s, 10, 64); err == nil {
			cfg.PersistEveryObs = n
		}
	}
	return cfg, true
}
