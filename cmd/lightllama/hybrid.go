package main

// Hybrid local/remote weight source + expert prediction (fase híbrida).
//
// Local first, CDN only for what is missing:
//   - A model already on disk (complete GGUF, or the contiguous prefix
//     of an interrupted fallback download, "<file>.part") serves every
//     Range it fully covers from SSD. Only ranges the local file does
//     not cover go to the CDN. Before this, the native path ignored a
//     downloaded GGUF and re-fetched the same bytes by Range into the
//     chunk cache: same weights paid twice in network and twice in
//     disk.
//   - Locally served slices are NOT copied into the chunk cache (the
//     model file already is the SSD copy; fetch_cache.go counts them
//     as local_hits/local_bytes and bypasses storage). Prefetch of a
//     locally present slice is skipped entirely: zero network, zero
//     duplicate disk.
//   - Budgets: disk = chunk-cache LRU budget (fetch_cache.go) plus a
//     free-space reserve (LIGHTLLAMA_DISK_RESERVE_MB, default 1 GiB:
//     a store that would eat the reserve is bypassed, served from
//     RAM). Network = prefetch is the only discretionary traffic, so
//     it is capped in flight (LIGHTLLAMA_PREFETCH_INFLIGHT_MB,
//     default 256 MiB of queued+fetching prefetch bytes) and
//     optionally per layer call (LIGHTLLAMA_PREFETCH_BUDGET_MB,
//     default unlimited). Demand fetches are never budget-refused:
//     refusing one would break generation, not save it.
//   - Kill switch: LIGHTLLAMA_LOCAL_FIRST=0 restores CDN-only ranges.
//
// Local candidates, in order (first that fully covers the range wins;
// a candidate that exists but is too short never shadows a longer one):
//   1. $LIGHTLLAMA_LOCAL_MODELS dirs (path-list), by base file name
//   2. home()/models/<fallbackModelDir>/<base> (fallback download dir,
//      namespaced by cacheID+file, see consensus.go/main.go runModel)
//   3. home()/models/<base> (legacy single-file location; tokenizer.go
//      and runModel already trust it)
// then the same three with ".part" appended. A candidate must carry
// GGUF magic; identity beyond that is the directory namespace, the
// same trust the fallback path already places in these files. A range
// straddling the end of a .part is fetched whole from the CDN (no
// stitching: slices stay atomic and accounting stays exact).
//
// Expert prediction (expertPredictor below, scoring in predictor.go)
// replaces "last token's set for that layer, verbatim" with calibrated
// inclusion probabilities over:
//   - last token's set for the layer (weight-aware, scaled by the
//     layer's measured stay rate: a churning router earns less trust),
//   - the set before that (oscillation A/B/A/B keeps B's rivals warm),
//   - a fast router-weight EMA plus a slow marginal inclusion
//     frequency per layer,
//   - cross-layer lift log P(expert in L+1 | expert routed in L this
//     token) / P(expert in L+1), router-weight averaged and smoothed
//     toward the marginal. Lift, not raw co-occurrence: a popular
//     expert that fires regardless of L must not outrank a rarer
//     expert that L actually implies. Absence from a well-observed
//     transition row is negative evidence, likewise smoothed.
// Scores are mapped to probabilities whose sum is the expected set
// size (predictor.go), so admission can price speculation by expected
// value instead of rank alone. Prefetch takes topK +
// LIGHTLLAMA_PREFETCH_EXTRA (default 2) ranked experts, extras
// scheduled last and dropped outright below
// LIGHTLLAMA_PREFETCH_MIN_PROB (default 0.05; 0 disables the trim), so
// budgets truncate speculation before the likely set and hopeless
// extras never spend CDN bytes at all. With no evidence for a layer
// at all (cold start, no profile/trace prior), the same-id guess is
// near-random — expert ids have no cross-layer meaning — and is
// suppressed entirely unless LIGHTLLAMA_PREFETCH_COLD=1 explicitly
// budgets it; suppressed/noted/hit cold guesses are counted in
// predictorStats. Every prediction prefetch acts
// on is scored against the routing that actually happens
// (predict_hits/predict_total in fetch metrics, per-rank precision and
// calibration in predictorStats), so accuracy is measured on real
// runs, never asserted.
// LIGHTLLAMA_EXPERT_TRACE_PRIOR=<file> seeds the predictor by replaying
// a previous run's LIGHTLLAMA_EXPERT_TRACE output (opt-in: a trace is
// only valid for the model that produced it). predictor.go also has a
// compact persistent route profile (save/load) for cold starts; wiring
// it into the fetch cache needs a model key the predictor does not
// have, so that hook lives at the cache call site.

import (
	"bufio"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
)

func localFirstEnabled() bool { return speedEnvEnabled("LIGHTLLAMA_LOCAL_FIRST") }

// localModelCandidates lists where a local copy of m's file may live,
// complete files first, then .part prefixes. Deduped, order preserved.
func localModelCandidates(m Model) []string {
	if m.File == "" {
		return nil
	}
	base := filepath.Base(m.File)
	var dirs []string
	if v := strings.TrimSpace(os.Getenv("LIGHTLLAMA_LOCAL_MODELS")); v != "" {
		dirs = append(dirs, filepath.SplitList(v)...)
	}
	// runModel namespaces by the model as named (shard 1 in practice);
	// a shard-N Model must still find the set's directory, so try the
	// first shard's namespace and this shard's own.
	first := m
	if files, err := expandShardFiles(m.File); err == nil && len(files) > 0 {
		first.File = files[0]
	}
	dirs = append(dirs,
		filepath.Join(home(), "models", fallbackModelDir(first)),
		filepath.Join(home(), "models", fallbackModelDir(m)),
		filepath.Join(home(), "models"),
	)
	seen := map[string]bool{}
	var out []string
	add := func(p string) {
		if p != "" && !seen[p] {
			seen[p] = true
			out = append(out, p)
		}
	}
	for _, suffix := range []string{"", ".part"} {
		for _, d := range dirs {
			if d == "" {
				continue
			}
			add(filepath.Join(d, base+suffix))
		}
		// Same extra candidates local_gguf.go trusts: File with a
		// subdirectory under models/, and a direct local .gguf path.
		add(filepath.Join(home(), "models", filepath.FromSlash(m.File)+suffix))
		if filepath.IsAbs(m.File) || strings.HasSuffix(strings.ToLower(m.File), ".gguf") {
			add(m.File + suffix)
		}
	}
	return out
}

// localFileState caches GGUF-magic validation per path+size+mtime so
// the per-slice candidate scan is stat-only after first sight.
type localFileState struct {
	size  int64
	mtime int64
	ok    bool
}

var (
	localFileMu    sync.Mutex
	localFileCache = map[string]localFileState{}
)

// localCandidateSize returns the usable size of a candidate file, or
// -1 when absent/not a GGUF. Magic is re-checked only when size or
// mtime changes (a growing .part revalidates, cheaply).
func localCandidateSize(path string) int64 {
	fi, err := os.Stat(path)
	if err != nil || !fi.Mode().IsRegular() || fi.Size() < 4 {
		return -1
	}
	localFileMu.Lock()
	st, seen := localFileCache[path]
	localFileMu.Unlock()
	if seen && st.size == fi.Size() && st.mtime == fi.ModTime().UnixNano() {
		if st.ok {
			return fi.Size()
		}
		return -1
	}
	ok := false
	if f, err := os.Open(path); err == nil {
		var magic [4]byte
		if _, err := f.ReadAt(magic[:], 0); err == nil && string(magic[:]) == "GGUF" {
			ok = true
		}
		_ = f.Close()
	}
	localFileMu.Lock()
	localFileCache[path] = localFileState{size: fi.Size(), mtime: fi.ModTime().UnixNano(), ok: ok}
	localFileMu.Unlock()
	if !ok {
		return -1
	}
	return fi.Size()
}

// localRangePath returns the first candidate fully covering
// [start, start+length), or "" when the range must come from the CDN.
func localRangePath(m Model, start, length int64) string {
	if !localFirstEnabled() || start < 0 || length <= 0 {
		return ""
	}
	for _, p := range localModelCandidates(m) {
		if size := localCandidateSize(p); size >= start+length {
			return p
		}
	}
	return ""
}

// A prediction pass may inspect hundreds of slices in the same shard.
 // Snapshot the maximum valid local prefix once per shard per pass.
 // Demand still rechecks the filesystem and reads the requested bytes;
 // neither stale hints nor a growing .part file can change model output.
type localRangeSnapshot map[[2]string]int64

func (snapshot localRangeSnapshot) available(m Model,start,length int64) bool {
 if !localFirstEnabled() || start<0 || length<=0 {return false}
 key:=[2]string{m.cacheID(),m.File}
 size,ok:=snapshot[key]
 if !ok {
  size=-1
  for _,p:=range localModelCandidates(m) {size=max64(size,localCandidateSize(p))}
  snapshot[key]=size
 }
 return start<=size && length<=size-start
}

// localRangeAvailable is the stat-only probe prefetch/prewarm use to
// skip work the local file already covers.
func localRangeAvailable(m Model, start, length int64) bool {
	return localRangePath(m, start, length) != ""
}

// localModelRange reads [start, start+length) from a local copy.
// ok=false means "not covered locally, use the CDN" — including a
// local read error, which must never fail generation when the CDN
// can serve the same bytes.
func localModelRange(m Model, start, length int64) ([]byte, bool) {
	p := localRangePath(m, start, length)
	if p == "" {
		return nil, false
	}
	f, err := os.Open(p)
	if err != nil {
		return nil, false
	}
	defer f.Close()
	buf := make([]byte, length)
	if _, err := f.ReadAt(buf, start); err != nil {
		return nil, false
	}
	return buf, true
}

// localModelBytes reports how much of the model (all shards) is
// already on local disk: per shard, the largest valid candidate
// (complete file or .part prefix). For the analyze plan's hybrid
// accounting; bytes are file bytes, headers included.
func localModelBytes(m Model) (bytes int64, shardsPresent, shardsTotal int) {
	models, err := shardModels(m)
	if err != nil || len(models) == 0 {
		models = []Model{m}
	}
	shardsTotal = len(models)
	if !localFirstEnabled() {
		return 0, 0, shardsTotal
	}
	for _, sm := range models {
		var best int64
		for _, p := range localModelCandidates(sm) {
			if size := localCandidateSize(p); size > best {
				best = size
			}
		}
		if best > 0 {
			bytes += best
			shardsPresent++
		}
	}
	return bytes, shardsPresent, shardsTotal
}

// --- Budgets ---------------------------------------------------------------

const (
	defaultPrefetchInflightBytes = 256 << 20
	// 1 GiB cap: the old flat 64 MiB reserve let the chunk cache
	// take a Mac to zero free bytes, after which even the
	// model-index save failed with ENOSPC and the OS had no
	// swap/log room. 1 GiB keeps index saves, logs and the OS
	// alive; the effective budget (cache_disk.go) shrinks the
	// cache to honour it, and the default scales down to 5% of
	// total on small/tmpfs volumes so caching still works there.
	// LIGHTLLAMA_DISK_RESERVE_MB overrides (<=0 disables).
	defaultDiskReserveBytes = 1 << 30
)

// hybridEnvMB reads a MiB budget: unset/invalid = fallback, <=0 =
// unlimited (returned as -1) when allowUnlimited, else fallback.
func hybridEnvMB(name string, fallback int64) int64 {
	if v := strings.TrimSpace(os.Getenv(name)); v != "" {
		if n, err := strconv.ParseInt(v, 10, 64); err == nil {
			if n <= 0 {
				return -1
			}
			return n << 20
		}
	}
	return fallback
}

// prefetchCallBudgetBytes caps CDN bytes one PrefetchLayer call may
// schedule (ranked order: speculation is truncated first).
// Explicit MB wins, <=0 = unlimited. Otherwise use measured network
// capacity and shared pressure; unknown cold-start stays unlimited.
func prefetchCallBudgetBytes() int64 {
	if strings.TrimSpace(os.Getenv("LIGHTLLAMA_PREFETCH_BUDGET_MB")) != "" ||
		!speedEnvEnabled("LIGHTLLAMA_RANGE_ADAPTIVE") {
		return hybridEnvMB("LIGHTLLAMA_PREFETCH_BUDGET_MB", -1)
	}
	gate := globalCDNGate.Load()
	_, waiting := gate.load()
	return adaptivePrefetchBudget(globalCDNThroughput.snapshot(), gate.activeLimit(), waiting, nativeResources.level.Load())
}

// prefetchExtraExperts is how many ranked experts beyond topK prefetch
// speculates on. Default 2; 0 = old exact-topK behaviour.
func prefetchExtraExperts() int {
	if v := strings.TrimSpace(os.Getenv("LIGHTLLAMA_PREFETCH_EXTRA")); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			if n < 0 {
				return 0
			}
			if n > 16 {
				return 16
			}
			return n
		}
	}
	if speedEnvEnabled("LIGHTLLAMA_RANGE_ADAPTIVE") {
		gate := globalCDNGate.Load()
		_, waiting := gate.load()
		if waiting > 0 || nativeResources.level.Load() != 0 {
			return 0
		}
	}
	return 2
}

// diskReserveBytes is the configured reserve cap (env or the
// 1 GiB default). The reserve actually honoured for a volume is
// diskReserveBytesFor (cache_disk.go), which scales the default
// down on small/tmpfs volumes.
func diskReserveBytes() int64 {
	return hybridEnvMB("LIGHTLLAMA_DISK_RESERVE_MB", defaultDiskReserveBytes)
}

// --- Expert predictor ------------------------------------------------------

const (
	predEMADecay     = 0.75  // per recorded token for that layer
	predFreqDecay    = 0.995 // slow marginal-frequency decay per record
	predTransDecayAt = 128   // transition records per layer pair before halving
	predMaxEMA       = 512   // prune threshold per layer
)

type layerPred struct {
	ema     map[int]float64
	freq    map[int]float64 // decayed inclusion counts (marginal prior)
	freqN   float64         // decayed record count, freq's denominator
	last    []int           // last token's experts, router-weight order
	lastW   map[int]float64
	prev    []int
	stay    float64 // EMA of |last ∩ new| / |last|: router persistence
	stayN   int
	records int
}

// expertPredictor is the ranked router-history predictor. Safe for
// concurrent use; Record/Predict are O(topK + candidates).
type expertPredictor struct {
	mu        sync.Mutex
	layers    map[int]*layerPred
	trans     map[int]map[int]map[int]float64 // fromLayer -> from -> to -> count
	transRowN map[int]map[int]float64         // fromLayer -> from -> records containing from
	transN    map[int]int                     // records since last halving, per fromLayer
	pending   map[int][]predictedExpert       // predictions awaiting actual routing
	lastProbs map[int][]predictedExpert       // latest predictProbs per layer, for notePrediction
	stats     predictorStats
	// last recorded routing, for cross-layer transition learning:
	// layers record in order within a token, so layer L arriving
	// right after L-1 is the same token's pair.
	lastLayer   int
	lastChoices []ExpertChoice
	hasLast     bool
}

func newExpertPredictor() *expertPredictor {
	return &expertPredictor{
		layers:    map[int]*layerPred{},
		trans:     map[int]map[int]map[int]float64{},
		transRowN: map[int]map[int]float64{},
		transN:    map[int]int{},
		pending:   map[int][]predictedExpert{},
		lastProbs: map[int][]predictedExpert{},
	}
}

// prefetchMinProb is the calibrated-probability floor for speculative
// extras beyond the expected set size. Default 0.05: an extra that
// fires less than 1 token in 20 is not worth CDN bytes ahead of demand
// on a cold link (it can still be demand-fetched, and the SSD cache
// keeps it if a later token does route it). 0 disables the trim.
func prefetchMinProb() float64 {
	if v := strings.TrimSpace(os.Getenv("LIGHTLLAMA_PREFETCH_MIN_PROB")); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil && f >= 0 && f <= 1 {
			return f
		}
	}
	return 0.05
}

// dedupChoices collapses repeated experts (max weight wins) and
// normalizes weights to sum 1 (uniform when weights are absent).
func dedupChoices(choices []ExpertChoice) ([]int, map[int]float64) {
	w := map[int]float64{}
	var ids []int
	for _, c := range choices {
		if c.Expert < 0 {
			continue
		}
		weight := float64(c.Weight)
		if math.IsNaN(weight) || weight < 0 {
			weight = 0
		}
		if _, ok := w[c.Expert]; !ok {
			ids = append(ids, c.Expert)
			w[c.Expert] = weight
		} else if weight > w[c.Expert] {
			w[c.Expert] = weight
		}
	}
	sum := 0.0
	for _, id := range ids {
		sum += w[id]
	}
	if sum <= 0 {
		for _, id := range ids {
			w[id] = 1.0 / float64(len(ids))
		}
	} else {
		for _, id := range ids {
			w[id] /= sum
		}
	}
	// Stable: equal weights keep first-seen (router) order.
	sort.SliceStable(ids, func(i, j int) bool {
		return w[ids[i]] > w[ids[j]]
	})
	return ids, w
}

// record folds one layer's actual routing into the predictor and
// scores any pending prediction for that layer. Returns
// (hits, predicted, actual, scored).
func (p *expertPredictor) record(layer int, choices []ExpertChoice) (int, int, int, bool) {
	ids, w := dedupChoices(choices)
	if len(ids) == 0 {
		return 0, 0, 0, false
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	hits, predicted, scored := 0, 0, false
	if pend, ok := p.pending[layer]; ok {
		delete(p.pending, layer)
		actual := map[int]bool{}
		for _, id := range ids {
			actual[id] = true
		}
		for rank, pe := range pend {
			hit := actual[pe.Expert]
			if hit {
				hits++
			}
			p.stats.observe(rank, pe, hit)
		}
		p.stats.Scored++
		p.stats.Hits += int64(hits)
		p.stats.Predicted += int64(len(pend))
		p.stats.Actual += int64(len(ids))
		predicted, scored = len(pend), true
	}

	// Cross-layer transition from the previous layer of this token.
	if p.hasLast && layer == p.lastLayer+1 && len(p.lastChoices) > 0 {
		fromIDs, _ := dedupChoices(p.lastChoices)
		rows := p.trans[p.lastLayer]
		if rows == nil {
			rows = map[int]map[int]float64{}
			p.trans[p.lastLayer] = rows
		}
		rowN := p.transRowN[p.lastLayer]
		if rowN == nil {
			rowN = map[int]float64{}
			p.transRowN[p.lastLayer] = rowN
		}
		for _, from := range fromIDs {
			row := rows[from]
			if row == nil {
				row = map[int]float64{}
				rows[from] = row
			}
			rowN[from]++
			for _, to := range ids {
				row[to]++
			}
		}
		p.transN[p.lastLayer]++
		if p.transN[p.lastLayer] >= predTransDecayAt {
			p.transN[p.lastLayer] = 0
			for from, row := range rows {
				for to, v := range row {
					if v *= 0.5; v < 0.01 {
						delete(row, to)
					} else {
						row[to] = v
					}
				}
				if len(row) == 0 {
					delete(rows, from)
				}
			}
			for from, v := range rowN {
				if v *= 0.5; v < 0.01 {
					delete(rowN, from)
				} else {
					rowN[from] = v
				}
			}
		}
	}
	p.lastLayer, p.lastChoices, p.hasLast = layer, append([]ExpertChoice(nil), choices...), true

	lp := p.layers[layer]
	if lp == nil {
		lp = &layerPred{ema: map[int]float64{}, freq: map[int]float64{}}
		p.layers[layer] = lp
	}
	if lp.freq == nil {
		lp.freq = map[int]float64{}
	}
	// Measured persistence of this layer's router, before last moves.
	if len(lp.last) > 0 {
		inNew := map[int]bool{}
		for _, id := range ids {
			inNew[id] = true
		}
		overlap := 0
		for _, id := range lp.last {
			if inNew[id] {
				overlap++
			}
		}
		frac := float64(overlap) / float64(len(lp.last))
		if lp.stayN == 0 {
			lp.stay = frac
		} else {
			lp.stay += 0.2 * (frac - lp.stay)
		}
		lp.stayN++
	}
	for e, v := range lp.ema {
		if v *= predEMADecay; v < 0.001 {
			delete(lp.ema, e)
		} else {
			lp.ema[e] = v
		}
	}
	for e, v := range lp.freq {
		if v *= predFreqDecay; v < 0.01 {
			delete(lp.freq, e)
		} else {
			lp.freq[e] = v
		}
	}
	lp.freqN = lp.freqN*predFreqDecay + 1
	for _, id := range ids {
		lp.ema[id] += w[id]
		lp.freq[id]++
	}
	prunePredMap(lp.ema)
	prunePredMap(lp.freq)
	lp.prev, lp.last, lp.lastW = lp.last, ids, w
	lp.records++
	return hits, predicted, len(ids), scored
}

// prunePredMap keeps the strongest half once a per-layer map passes
// predMaxEMA; the rest is noise by construction.
func prunePredMap(m map[int]float64) {
	if len(m) <= predMaxEMA {
		return
	}
	type kv struct {
		e int
		v float64
	}
	all := make([]kv, 0, len(m))
	for e, v := range m {
		all = append(all, kv{e, v})
	}
	sort.Slice(all, func(i, j int) bool { return all[i].v > all[j].v })
	for _, kv := range all[predMaxEMA/2:] {
		delete(m, kv.e)
	}
}

// notePrediction registers a prediction prefetch acted on, to be
// scored when the layer actually routes. When the ids are the prefix
// predictProbs just produced for this layer, their calibrated
// probabilities ride along for calibration metrics; otherwise the
// prediction is scored for hits only (Prob < 0).
func (p *expertPredictor) notePrediction(layer int, predicted []int) {
	if len(predicted) == 0 {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	pend := make([]predictedExpert, len(predicted))
	last := p.lastProbs[layer]
	for i, id := range predicted {
		pend[i] = predictedExpert{Expert: id, Prob: -1}
		if i < len(last) && last[i].Expert == id {
			pend[i].Prob = last[i].Prob
			pend[i].Score = last[i].Score
			pend[i].Cold = last[i].Cold
		}
	}
	p.pending[layer] = pend
}

// coldPrefetchEnabled is the explicit operator budget for
// no-evidence speculation: LIGHTLLAMA_PREFETCH_COLD=1 re-admits the
// same-id cold guess predict() otherwise suppresses. Default off: a
// near-random guess must not burn cold-link bandwidth ahead of
// demand. Evidence-based prediction needs no opt-in.
func coldPrefetchEnabled() bool {
	v := strings.TrimSpace(os.Getenv("LIGHTLLAMA_PREFETCH_COLD"))
	return v == "1" || strings.EqualFold(v, "true")
}

// predict ranks experts for layer given the current layer's routing
// (layer-1, same token). limit <= 0 means topK-sized: last set size,
// else current size, else 8. Speculative extras beyond the expected
// set size are dropped when their calibrated probability is below
// prefetchMinProb: rank alone must not spend CDN bytes. Cold
// (no-evidence) guesses are dropped entirely unless
// LIGHTLLAMA_PREFETCH_COLD=1 budgets them, and counted in
// predictorStats.ColdSuppressed.
func (p *expertPredictor) predict(layer int, current []ExpertChoice, limit int) []int {
	ranked := p.predictProbs(layer, current, limit)
	if len(ranked) == 0 {
		return nil
	}
	expectedK := p.expectedSetSize(layer, current)
	minProb := prefetchMinProb()
	out := make([]int, 0, len(ranked))
	coldOK := coldPrefetchEnabled()
	suppressed := 0
	for rank, pe := range ranked {
		if pe.Cold && !coldOK {
			suppressed++
			continue
		}
		if rank >= expectedK && minProb > 0 && pe.Prob >= 0 && pe.Prob < minProb {
			continue
		}
		out = append(out, pe.Expert)
	}
	if suppressed > 0 {
		p.mu.Lock()
		p.stats.ColdSuppressed += int64(suppressed)
		p.mu.Unlock()
	}
	return out
}

// seedFromTrace replays a LIGHTLLAMA_EXPERT_TRACE file (JSON lines
// {"layer":L,"experts":[...]}) into the predictor, oldest first, so
// the first tokens of a run start from the previous run's routing
// instead of cold. Bounded to the last maxRecords lines; malformed
// lines are skipped (a prior must never break startup). Returns
// records replayed.
func (p *expertPredictor) seedFromTrace(path string, maxRecords int) int {
	f, err := os.Open(path)
	if err != nil {
		return 0
	}
	defer f.Close()
	type rec struct {
		Layer   int   `json:"layer"`
		Experts []int `json:"experts"`
	}
	var recs []rec
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var r rec
		if json.Unmarshal([]byte(line), &r) == nil && r.Layer >= 0 && len(r.Experts) > 0 {
			recs = append(recs, r)
		}
	}
	if maxRecords > 0 && len(recs) > maxRecords {
		recs = recs[len(recs)-maxRecords:]
	}
	for _, r := range recs {
		choices := make([]ExpertChoice, len(r.Experts))
		for i, e := range r.Experts {
			choices[i] = ExpertChoice{Expert: e}
		}
		p.record(r.Layer, choices)
	}
	// Seeding must not leave pending predictions or a fake "previous
	// layer" for the first real token.
	p.mu.Lock()
	p.pending = map[int][]predictedExpert{}
	p.lastProbs = map[int][]predictedExpert{}
	p.hasLast = false
	p.mu.Unlock()
	return len(recs)
}
