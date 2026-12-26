package main

// Persistent-index wiring: the SSD model index (modelindex.go) as the
// principal source of tensor/expert/row byte ranges and of expert
// prediction for pull / run / serve / native decode.
//
// What the index owns once attached to a shardSet:
//   - fetch coordinates: shardSet.loadTensor / fetchTensorRaw /
//     fetchExpertSlice / expertSource / decodeFetchExperts and the
//     embed/LM-head/PLE row fetchers resolve start/length/shard from
//     index entries first (expert sub-entries for routed slices, row
//     geometry for row-addressable tensors). Transport is unchanged:
//     local GGUF first, then the budgeted SSD chunk cache / CDN Range
//     (fetchModelChunk), under the exact historical cache keys, so
//     prewarm/decode cache agreement is preserved.
//   - prediction: an online ML predictor (logistic SGD, below) plus
//     the index usage stats (index_usage.go: history / transitions /
//     coactivation / topic) and the index learned layer
//     (Prob/UseCount/coactivation per expert entry) rank the next
//     layer's experts; the in-session router-history predictor
//     (hybrid.go/predictor.go) is the fallback/complement, and its
//     cold-guess suppression is preserved when the index has no
//     evidence either.
//   - download decisions: predicted experts pass an expected-value
//     gate (decideIndexDownloads) priced with exact index byte costs
//     (minus slices already cached/local), measured CDN throughput
//     when known, and the per-call prefetch budget.
//   - retention: predicted-reuse probability promotes probable expert
//     slices in the RAM/SSD chunk cache and demotes/evicts improbable
//     prefetched-unused ones (fetch_cache.go applyRetention).
//   - learning + metrics persist across runs: usage sidecar
//     (index_usage.go), ML sidecar (this file) and the index learned
//     layer, all under home()/index/, saved throttled during decode
//     and flushed at the end of a generation.
//
// Lifecycle: attachModelIndex is called by pull (catalog.go, from the
// headers pull already mapped), by openNativeSession (decode.go:
// run/native-run/hello/serve/metrics/embeddings) and best-effort by
// the llama.cpp fallback (main.go runModel, only from an existing
// index or local files). It never touches the network: a valid saved
// index is loaded and validated against the mapped shard set; a
// missing/corrupt/stale one is rebuilt from that same shard set (no
// extra header fetch, no ETag probe) and saved best-effort. Any index
// failure degrades to the previous header-derived ranges/predictor —
// decode, pull and fallback never fail because of the index.
// LIGHTLLAMA_INDEX=0 disables the whole wiring.
//
// Honest limit: the index carries no metadata/tokenizer, so native
// decode still maps shard headers (local file or header cache/CDN)
// for architecture config and tokenizer. The index is the principal
// source for weight ranges and prediction, not a header replacement.
//
// One prediction route, two opt-ins (decision, 2026-12-26): there are
// three learned components in tree — this file's indexMLState,
// mlpredictor.go's mlPredictor and deepindex_learn.go's Hedge mixer —
// and exactly one route feeds prefetch: fetch_cache.go
// prefetchNextLayer -> predictNextExperts (blend) -> applyIndex-
// Retention -> evFilterExperts (the only EV gate). The opt-ins plug
// into that route, they never add a parallel one:
//   - LIGHTLLAMA_ML_PREDICTOR=1: mlPredictor REPLACES indexMLState as
//     the ML learner (observe instead of train, predict instead of
//     predictProbsML, same blend weight). Both are never trained on
//     the same routing. indexMLState then only carries the shared
//     metrics ledger (pending scoring / EV / retention counters).
//     A corrupt/foreign ml profile falls back to indexMLState.
//   - LIGHTLLAMA_DEEP_INDEX=1: the deep index is built lazily (first
//     generation/record/predict, never on pull) and fed counts only
//     (recordRoute per completed token route). Its dense transition/
//     coactivation/topic distributions join the blend as one bounded
//     evidence term. recordObservation (Hedge training) is NOT
//     called: that would be a second ML learner on the same data.
//   - The mlpredictor_plan.go adapters (predictBlended, observeBoth,
//     planDownloads, planRetention, applyToModelIndex, candidate/
//     resident builders) and the deep plan/EV/retention planners
//     (planPrefetchEV, retentionPlan, layerPlan, ...) are experimental
//     and disabled: the route above already blends, prices EV and
//     retains, and wiring a second EV/retention rule would double-
//     count bytes. See docs/ml-predictor.md and
//     docs/model-index-deep.md ("Integration decision").
// LIGHTLLAMA_INDEX=0 disables the whole wiring, opt-ins included.
// Token id is not threaded to this layer, so the ml token feature and
// the deep token/conversation features stay off in this route.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

func indexWiringEnabled() bool { return speedEnvEnabled("LIGHTLLAMA_INDEX") }

// indexWiring is the per-model index state attached to a shardSet.
// Safe for concurrent use (serve may generate concurrently; fetch
// lookups are read-only maps, learning/prediction serialise on mu).
type indexWiring struct {
	mu        sync.Mutex
	model     Model
	path      string // modelIndexPath(model)
	idx       *modelIndex
	built     bool   // true = (re)built at attach, false = loaded from SSD
	note      string // loaded|built|rebuilt: <reason>, for stderr diagnostics
	stats     *indexUseStats
	statsKey  string // indexUseStatsPath key (canonical spec)
	statsErr  error  // corrupt sidecar: stats nil, never overwritten
	ml        *indexMLState
	mlPath    string
	tensors   map[string]indexEntry         // tensor-level entries by name
	experts   map[indexExpertRef]indexEntry // expert sub-entries
	numExpert map[int]int                   // layer -> expert count (from index)
	dirty     int                           // records since last save
	lastSave  time.Time
	// Conversation context for prediction/learning. Topic is a coarse
	// label (never raw text); conv is a hash of system+first user
	// turn, stable across turns of one conversation.
	topic string
	conv  string
	// Token/layer tracking within a generation.
	tokenPos       int
	lastLayer      int
	prevLayerIDs   []int         // previous layer, same token
	prevTokenByLay map[int][]int // same layer, previous token
	pending        map[int][]indexPendingPred
	lastPredicted  map[int][]int
	// Opt-ins (see header): lazily initialised once by
	// ensureOptInsLocked on first generation/record/predict, so
	// pull and the offline fallback never allocate them.
	optInsTried bool
	mlAlt       *mlPredictor // LIGHTLLAMA_ML_PREDICTOR=1: replaces ml as learner
	mlNote      string       // why mlAlt is/isn't the learner, for diagnostics
	deep        *deepIndex   // LIGHTLLAMA_DEEP_INDEX=1: dense counts evidence
	deepPath    string       // deepIndexPathFor(model)
	deepNote    string       // build/load outcome, for diagnostics
	deepRoute   map[int][]int
	deepRoutes  int64 // completed token routes folded into deep
}

type indexExpertRef struct {
	name   string
	expert int
}

type indexPendingPred struct {
	expert int
	prob   float64
	bytes  int64
}

// attachModelIndex loads or builds the persistent index for set and
// attaches it as set.index. Returns nil (fallback: header-derived
// ranges/predictor, exactly the pre-index behaviour) when disabled
// or when no usable index can be built. Never fails the caller and
// never touches the network.
func attachModelIndex(set *shardSet) *indexWiring {
	if set == nil || !indexWiringEnabled() {
		return nil
	}
	if set.index != nil {
		return set.index
	}
	m := set.Model
	w := &indexWiring{
		model:          m,
		path:           modelIndexPath(m),
		statsKey:       indexStatsKeyFor(m),
		mlPath:         indexMLPath(m),
		lastLayer:      -1,
		prevTokenByLay: map[int][]int{},
		pending:        map[int][]indexPendingPred{},
		lastPredicted:  map[int][]int{},
	}
	var old *modelIndex
	if cached, err := loadModelIndex(m); err == nil {
		old = cached
		if verr := validateIndexAgainstSet(cached, set); verr == nil {
			w.idx = cached
			w.note = "loaded"
		} else {
			w.note = "rebuilt: " + verr.Error()
		}
	} else if os.IsNotExist(err) {
		w.note = "built: no saved index"
	} else {
		w.note = "rebuilt: " + err.Error()
	}
	if w.idx == nil {
		built := buildModelIndex(set, nil)
		if built == nil {
			return nil
		}
		if old != nil {
			mergeIndexLearned(built, old)
		}
		w.idx = built
		w.built = true
		if err := saveModelIndexAt(w.path, built); err != nil {
			// In-memory index still serves this run; the next run
			// simply rebuilds again.
			w.note += fmt.Sprintf(" (save failed: %v)", err)
		}
	}
	w.indexEntriesLocked()
	if stats, err := loadIndexUseStats(w.statsKey); err == nil {
		w.stats = stats
	} else {
		// Corrupt history is never silently discarded: prediction
		// falls back to ML/index/global and the file is left alone.
		w.statsErr = err
	}
	w.ml = loadIndexML(w.mlPath, w.statsKey)
	w.lastSave = time.Now()
	set.index = w
	return w
}

func indexStatsKeyFor(m Model) string {
	if spec := canonicalSpec(m); spec != "" {
		return spec
	}
	return m.Name
}

// summary is the one-line stderr diagnostic for attach.
func (w *indexWiring) summary() string {
	if w == nil {
		if !indexWiringEnabled() {
			return "index=disabled (LIGHTLLAMA_INDEX=0)"
		}
		return "index=unavailable (header-derived ranges/predictor)"
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	return fmt.Sprintf("index=%s entries=%d path=%s ml_records=%d %s",
		w.note, len(w.idx.Entries), w.path, w.ml.Records, w.routeStatusLocked())
}

// routeStatusLocked is the one-line opt-in state for stderr: which ML
// learner owns the route and whether the deep index is live. Before
// the lazy init it reports the configured opt-in as pending without
// allocating anything. Caller holds mu.
func (w *indexWiring) routeStatusLocked() string {
	ml := "ml_route=index"
	switch {
	case w.mlAlt != nil:
		ml = "ml_route=mlpredictor"
	case w.optInsTried && w.mlNote != "":
		ml = "ml_route=index(" + w.mlNote + ")"
	default:
		if _, ok := mlPredictorConfigFromEnv(w.statsKey, 0, 0); ok {
			ml = "ml_route=mlpredictor(opt-in,pending)"
		}
	}
	deep := "deep=off"
	switch {
	case w.deep != nil:
		deep = fmt.Sprintf("deep=on bytes=%d routes=%d", w.deep.Bytes(), w.deepRoutes)
	case w.optInsTried && w.deepNote != "":
		deep = "deep=off(" + w.deepNote + ")"
	default:
		if deepIndexConfigFromEnv().Enabled {
			deep = "deep=opt-in,pending"
		}
	}
	return ml + " " + deep
}

// ensureOptInsLocked initialises the two opt-ins exactly once.
// Caller holds mu. Failures degrade to the default route (indexML
// learner, no deep evidence) and are recorded in mlNote/deepNote;
// they never fail decode.
func (w *indexWiring) ensureOptInsLocked() {
	if w.optInsTried {
		return
	}
	w.optInsTried = true
	// mlpredictor: replacement learner, not an addition.
	maxExperts := 0
	for _, n := range w.numExpert {
		if n > maxExperts {
			maxExperts = n
		}
	}
	if cfg, ok := mlPredictorConfigFromEnv(w.statsKey, maxExperts, 0); ok {
		if alt, err := loadMLPredictor(cfg); err == nil {
			w.mlAlt = alt
			w.mlNote = "mlpredictor active; index ML not trained"
		} else {
			// Corrupt/foreign profile: keep the learner that has
			// history (indexML) instead of starting a fresh one.
			w.mlNote = fmt.Sprintf("mlpredictor profile rejected, index ML kept: %v", err)
		}
	}
	// Deep index: dense counts evidence, counts-only feeding.
	if cfg := deepIndexConfigFromEnv(); cfg.Enabled {
		w.deepPath = deepIndexPathFor(w.model)
		deep, rep := buildDeepIndex(w.idx, cfg)
		if deep == nil {
			w.deepNote = rep.Reason
		} else {
			w.deep = deep
			w.deepNote = fmt.Sprintf("built bytes=%d budget=%d", rep.Bytes, rep.BudgetBytes)
			if err := deep.loadDeepIndex(w.deepPath); err == nil {
				w.deepNote += ", state loaded"
			} else if !os.IsNotExist(err) {
				// Seeded-from-index counts remain; a stale deep
				// file is never trusted into wrong shapes.
				w.deepNote += fmt.Sprintf(", state load failed (seeded counts kept): %v", err)
			}
		}
	} else if cfg.Reason != "" && os.Getenv("LIGHTLLAMA_DEEP_INDEX") != "" {
		// Only surface the reason when the user actually set the
		// opt-in (invalid value / kill switch); the plain default
		// stays a clean deep=off.
		w.deepNote = cfg.Reason
	}
}

// choicesFromIDs wraps expert ids as uniform-weight choices (the ML
// vote features rescale to an average vote of 1).
func choicesFromIDs(ids []int) []ExpertChoice {
	if len(ids) == 0 {
		return nil
	}
	out := make([]ExpertChoice, len(ids))
	for i, id := range ids {
		out[i] = ExpertChoice{Expert: id}
	}
	return out
}

// mlContextFor builds the mlpredictor context from wiring state.
// TokenID is unknown at this layer (TokenKnown=false) and Prompt is
// not distinguished, so those two features stay off in this route.
func (w *indexWiring) mlContextFor(layer, topK int, prevLayer, prevToken []ExpertChoice) mlContext {
	return mlContext{
		Layer: layer, NumExperts: w.numExpert[layer], TopK: topK,
		TokenPos: int64(w.tokenPos), Topic: w.topic, Conversation: w.conv,
		PrevLayer: prevLayer, PrevToken: prevToken,
	}
}

// flushDeepRouteLocked folds the accumulated token route into the
// deep index (counts only: fire/transition/coactivation/topic) and
// clears it. Caller holds mu.
func (w *indexWiring) flushDeepRouteLocked() {
	if w.deep == nil || len(w.deepRoute) == 0 {
		w.deepRoute = nil
		return
	}
	w.deep.recordRoute(w.deepRoute, w.topic)
	w.deepRoute = nil
	w.deepRoutes++
	w.dirty++
}

// deepLayerEvidence reports whether the deep index has any counts
// (seeded, loaded or recorded) for a layer, so a prior-shaped deep
// distribution never defeats cold suppression.
func (w *indexWiring) deepLayerEvidence(layer int) bool {
	if w.deep == nil {
		return false
	}
	w.deep.mu.RLock()
	defer w.deep.mu.RUnlock()
	p, ok := w.deep.layerPos[layer]
	if !ok || w.deep.disabled {
		return false
	}
	l := w.deep.layers[p]
	if l.Routings > 0 {
		return true
	}
	for _, f := range l.Fire {
		if f > 0 {
			return true
		}
	}
	return false
}

// indexEntriesLocked (re)builds the lookup maps from w.idx. Called
// at attach; entries themselves never change geometry afterwards
// (only learned fields, under mu).
func (w *indexWiring) indexEntriesLocked() {
	w.tensors = map[string]indexEntry{}
	w.experts = map[indexExpertRef]indexEntry{}
	w.numExpert = map[int]int{}
	for _, e := range w.idx.Entries {
		if e.File != "" {
			w.tensors[e.Name] = e
			if e.Expert >= 0 && e.Class == tensorClassExpertRoute {
				// Per-expert-layout tensor: it is its own slice.
				w.experts[indexExpertRef{e.Name, e.Expert}] = e
				if e.Expert+1 > w.numExpert[e.Layer] {
					w.numExpert[e.Layer] = e.Expert + 1
				}
			}
			if e.Class == tensorClassExpertRoute && len(e.Dims) == 3 {
				if n := int(e.Dims[2]); n > w.numExpert[e.Layer] {
					w.numExpert[e.Layer] = n
				}
			}
			continue
		}
		if e.Expert >= 0 {
			w.experts[indexExpertRef{e.Name, e.Expert}] = e
			if e.Expert+1 > w.numExpert[e.Layer] {
				w.numExpert[e.Layer] = e.Expert + 1
			}
		}
	}
}

// validateIndexAgainstSet checks a loaded index really describes the
// mapped shard set: shard files/DataStarts, every tensor entry's
// shard/start/length/type/dims/file/URL/class, and every expert
// sub-entry's derived slice geometry. Learned fields and heat are
// ignored (heat may have been promoted). Any mismatch rebuilds.
func validateIndexAgainstSet(idx *modelIndex, set *shardSet) error {
	if idx == nil || set == nil {
		return fmt.Errorf("nil index or shard set")
	}
	if len(idx.Shards) != len(set.Files) {
		return fmt.Errorf("index has %d shards, model has %d", len(idx.Shards), len(set.Files))
	}
	for i, sh := range idx.Shards {
		if sh.File != set.Files[i] || sh.DataStart != set.Shards[i].DataStart ||
			sh.TensorCount != len(set.Shards[i].Tensors) ||
			sh.URL != hfURL(set.shardModel(i)) {
			return fmt.Errorf("shard %d mismatch (index %s@%d, model %s@%d)",
				i, sh.File, sh.DataStart, set.Files[i], set.Shards[i].DataStart)
		}
	}
	if arch := set.Merged.Metadata["general.architecture"]; arch != "" &&
		idx.Architecture != "" && idx.Architecture != arch {
		return fmt.Errorf("architecture mismatch (index %s, model %s)", idx.Architecture, arch)
	}
	tensorEntries := map[string]indexEntry{}
	for _, e := range idx.Entries {
		if e.File == "" {
			continue
		}
		if _, dup := tensorEntries[e.Name]; dup {
			return fmt.Errorf("duplicate tensor entry %s", e.Name)
		}
		tensorEntries[e.Name] = e
	}
	if len(tensorEntries) != len(set.Tensors) {
		return fmt.Errorf("index has %d tensor entries, model has %d tensors",
			len(tensorEntries), len(set.Tensors))
	}
	for _, st := range set.Tensors {
		e, ok := tensorEntries[st.Tensor.Name]
		if !ok {
			return fmt.Errorf("tensor %s missing from index", st.Tensor.Name)
		}
		class, layer, expertID := classifyAnalyzeTensor(st.Tensor.Name)
		if e.Shard != st.Shard || e.File != st.File ||
			e.URL != hfURL(set.shardModel(st.Shard)) ||
			e.Start != st.absOffset() ||
			e.Length != int64(tensorBytes(st.Tensor)) ||
			e.Type != st.Tensor.Type || e.Class != class ||
			e.Layer != layer || e.Expert != expertID ||
			!equalUint64s(e.Dims, st.Tensor.Dims) {
			return fmt.Errorf("tensor %s geometry mismatch (index shard=%d start=%d len=%d, model shard=%d start=%d len=%d)",
				st.Tensor.Name, e.Shard, e.Start, e.Length,
				st.Shard, st.absOffset(), tensorBytes(st.Tensor))
		}
		if rows, rb, ok := indexRowGeometry(st.Tensor, e.Length); ok {
			if e.Rows != rows || e.RowBytes != rb {
				return fmt.Errorf("tensor %s row geometry mismatch", st.Tensor.Name)
			}
		} else if e.RowBytes != 0 {
			return fmt.Errorf("tensor %s row geometry mismatch", st.Tensor.Name)
		}
	}
	seenSub := map[indexExpertRef]bool{}
	for _, e := range idx.Entries {
		if e.File != "" {
			continue
		}
		ref := indexExpertRef{e.Name, e.Expert}
		if seenSub[ref] {
			return fmt.Errorf("duplicate expert entry %s expert %d", e.Name, e.Expert)
		}
		seenSub[ref] = true
		parent, ok := tensorEntries[e.Name]
		if !ok || len(parent.Dims) != 3 || parent.Dims[2] == 0 ||
			e.Expert < 0 || int64(e.Expert) >= int64(parent.Dims[2]) ||
			parent.Length%int64(parent.Dims[2]) != 0 {
			return fmt.Errorf("expert entry %s expert %d has no valid parent", e.Name, e.Expert)
		}
		slice := parent.Length / int64(parent.Dims[2])
		if e.Shard != parent.Shard || e.Length != slice ||
			e.Start != parent.Start+int64(e.Expert)*slice ||
			e.Class != parent.Class || e.Layer != parent.Layer ||
			e.Part != parent.Part || !equalUint64s(e.Dims, parent.Dims[:2]) {
			return fmt.Errorf("expert entry %s expert %d geometry mismatch", e.Name, e.Expert)
		}
	}
	return nil
}

func equalUint64s(a, b []uint64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// mergeIndexLearned carries the learned layer (Prob/UseCount/
// LastUsed/Topic/coactivation) and shard probe data from an old
// index into a rebuilt one, only for entries whose byte geometry is
// unchanged — learned routing must never attach to different bytes.
func mergeIndexLearned(dst, src *modelIndex) {
	if dst == nil || src == nil {
		return
	}
	type key struct {
		name   string
		expert int
		part   string
	}
	old := map[key]indexEntry{}
	for _, e := range src.Entries {
		old[key{e.Name, e.Expert, e.Part}] = e
	}
	for i := range dst.Entries {
		e := &dst.Entries[i]
		if o, ok := old[key{e.Name, e.Expert, e.Part}]; ok &&
			o.Start == e.Start && o.Length == e.Length && o.Shard == e.Shard {
			e.Prob, e.UseCount = o.Prob, o.UseCount
			e.LastUsedUnix, e.Topic = o.LastUsedUnix, o.Topic
			e.Coactive = append([]int(nil), o.Coactive...)
			e.CoCounts = append([]int(nil), o.CoCounts...)
		}
	}
	for i := range dst.Shards {
		for _, o := range src.Shards {
			if o.File == dst.Shards[i].File && o.URL == dst.Shards[i].URL {
				dst.Shards[i].ETag = o.ETag
				dst.Shards[i].LastModified = o.LastModified
				dst.Shards[i].ContentLength = o.ContentLength
			}
		}
	}
}

// --- Fetch coordinates from the index -------------------------------------

// tensorEntry returns the index tensor entry + owning shard model.
func (s *shardSet) indexTensorEntry(name string) (indexEntry, Model, bool) {
	if s == nil || s.index == nil {
		return indexEntry{}, Model{}, false
	}
	e, ok := s.index.tensors[name]
	if !ok || e.Length <= 0 || e.Shard < 0 || e.Shard >= len(s.Files) {
		return indexEntry{}, Model{}, false
	}
	return e, s.shardModel(e.Shard), true
}

// indexFetchTensorRaw fetches a whole tensor by index coordinates.
// handled=false means no usable index entry: caller falls back to
// header-derived coordinates. Cache key is the historical tensor key.
func (s *shardSet) indexFetchTensorRaw(name string) (data []byte, hit, handled bool, err error) {
	e, sm, ok := s.indexTensorEntry(name)
	if !ok {
		return nil, false, false, nil
	}
	key := fmt.Sprintf("%s/%s:%s:%d:%d", sm.cacheID(), sm.File, name, e.Start, e.Length)
	data, hit, err = fetchModelChunk(sm, key, e.Start, e.Length)
	return data, hit, true, err
}

// expertSliceRange resolves one expert slice from the index:
// sub-entry first, then derivation from the tensor entry (expansion
// cap / per-expert layout). ok=false = fall back to header geometry.
func (s *shardSet) indexExpertSliceRange(name string, expert int) (sm Model, t TensorInfo, start, slice int64, ok bool) {
	if s == nil || s.index == nil || expert < 0 {
		return Model{}, TensorInfo{}, 0, 0, false
	}
	if e, found := s.index.experts[indexExpertRef{name, expert}]; found &&
		e.Length > 0 && e.Shard >= 0 && e.Shard < len(s.Files) {
		parent := s.index.tensors[name]
		t = TensorInfo{Name: name, Dims: append([]uint64(nil), parent.Dims...), Type: e.Type}
		return s.shardModel(e.Shard), t, e.Start, e.Length, true
	}
	e, sm2, found := s.indexTensorEntry(name)
	if !found {
		return Model{}, TensorInfo{}, 0, 0, false
	}
	if e.Expert == expert { // per-expert-layout tensor
		t = TensorInfo{Name: name, Dims: append([]uint64(nil), e.Dims...), Type: e.Type}
		return sm2, t, e.Start, e.Length, true
	}
	if len(e.Dims) != 3 || e.Dims[2] == 0 || int64(expert) >= int64(e.Dims[2]) ||
		e.Length%int64(e.Dims[2]) != 0 {
		return Model{}, TensorInfo{}, 0, 0, false
	}
	slice = e.Length / int64(e.Dims[2])
	t = TensorInfo{Name: name, Dims: append([]uint64(nil), e.Dims...), Type: e.Type}
	return sm2, t, e.Start + int64(expert)*slice, slice, true
}

// indexFetchExpertSlice fetches one expert slice by index
// coordinates under the historical expert cache key.
func (s *shardSet) indexFetchExpertSlice(name string, expert int) (data []byte, hit, handled bool, err error) {
	sm, t, start, slice, ok := s.indexExpertSliceRange(name, expert)
	if !ok {
		return nil, false, false, nil
	}
	key := expertCacheKey(sm, t, expert, start, slice)
	data, hit, err = fetchModelChunk(sm, key, start, slice)
	return data, hit, true, err
}

// indexRowGeometry returns row-fetch coordinates from the index when
// the entry's row width matches the caller's hidden size.
func (s *shardSet) indexRowGeometry(name string, hidden int) (sm Model, start, rowBytes int64, typ uint32, ok bool) {
	e, sm2, found := s.indexTensorEntry(name)
	if !found || e.RowBytes <= 0 || len(e.Dims) == 0 || int(e.Dims[0]) != hidden {
		return Model{}, 0, 0, 0, false
	}
	return sm2, e.Start, e.RowBytes, e.Type, true
}

// expertBytes is the exact index byte cost of one expert in a layer
// (gate+up+down slices), 0 when unknown.
func (w *indexWiring) expertBytes(layer, expert int) int64 {
	var total int64
	for _, part := range []string{"gate", "up", "down", "gate_up"} {
		name := fmt.Sprintf("blk.%d.ffn_%s_exps.weight", layer, part)
		if e, ok := w.experts[indexExpertRef{name, expert}]; ok {
			total += e.Length
		}
	}
	if total == 0 {
		// Per-expert / fused layouts: sum this expert's entries.
		for _, c := range w.idx.topExpertCandidates(layer, 0) {
			if c.Expert == expert {
				return c.Bytes
			}
		}
	}
	return total
}

// --- Conversation/topic context -------------------------------------------

// beginGeneration sets topic/conversation context and resets token
// tracking. Called by generateText (run/native) and generateServe.
func (w *indexWiring) beginGeneration(messages []ChatMessage) {
	if w == nil {
		return
	}
	topic, conv := deriveIndexContext(messages)
	w.mu.Lock()
	// Close the previous generation's deep route under its own
	// topic before the context changes, then build the opt-ins
	// (first generation only; pull never allocates them).
	w.flushDeepRouteLocked()
	w.topic, w.conv = topic, conv
	w.tokenPos, w.lastLayer = 0, -1
	w.prevLayerIDs = nil
	w.prevTokenByLay = map[int][]int{}
	w.ensureOptInsLocked()
	w.mu.Unlock()
}

// deriveIndexContext classifies a coarse topic from message text and
// hashes system+first-user into a conversation id. Raw text is never
// stored: only the topic label and the hash reach disk.
func deriveIndexContext(messages []ChatMessage) (topic, conv string) {
	var firstUser, system, all strings.Builder
	for _, msg := range messages {
		all.WriteString(strings.ToLower(msg.Content))
		all.WriteByte('\n')
		if msg.Role == "system" && system.Len() == 0 {
			system.WriteString(msg.Content)
		}
		if msg.Role == "user" && firstUser.Len() == 0 {
			firstUser.WriteString(msg.Content)
		}
	}
	if firstUser.Len() > 0 || system.Len() > 0 {
		sum := sha256.Sum256([]byte(system.String() + "\x00" + firstUser.String()))
		conv = hex.EncodeToString(sum[:8])
	}
	text := all.String()
	// Small ES/EN lexicon; first match wins, order = specificity.
	lexicon := []struct {
		topic string
		words []string
	}{
		{"codigo", []string{"función", "funcion", "código", "codigo", "python", "golang", "javascript", "bug", "compil", "function", "code", "programa"}},
		{"mates", []string{"ecuación", "ecuacion", "integral", "derivada", "probabilidad", "equation", "math", "álgebra", "algebra"}},
		{"legal", []string{"contrato", "ley ", "artículo", "articulo", "demanda", "contract", "legal", "abogado"}},
		{"salud", []string{"síntoma", "sintoma", "médico", "medico", "diagnóstico", "diagnostico", "health", "doctor"}},
		{"finanzas", []string{"inversión", "inversion", "bolsa", "hipoteca", "presupuesto", "investment", "stock", "budget"}},
		{"oposiciones", []string{"oposición", "oposicion", "examen", "temario", "funcionario", "gsi", "tai"}},
		{"traduccion", []string{"traduce", "traducción", "traduccion", "translate", "translation"}},
		{"escritura", []string{"redacta", "escribe un", "cuento", "poema", "write a", "story", "essay"}},
	}
	for _, entry := range lexicon {
		for _, word := range entry.words {
			if strings.Contains(text, word) {
				return entry.topic, conv
			}
		}
	}
	return "general", conv
}

func indexTokenPhase(tokenPos int) int {
	switch {
	case tokenPos <= 0:
		return 0
	case tokenPos < 8:
		return 1
	case tokenPos < 32:
		return 2
	case tokenPos < 128:
		return 3
	default:
		return 4
	}
}

// --- Online ML predictor ---------------------------------------------------
//
// Logistic regression trained online (SGD) on every actual routing:
// positives are the routed experts, negatives the rest of the layer's
// expert universe, class-weighted so topK positives are not drowned.
// Features per (layer, expert): bias, cross-layer transitions from
// the previous layer's routed experts, same-layer persistence from
// the previous token, topic, token-position phase and conversation.
// Weights persist in a sidecar JSON (pruned, capped conversations);
// a corrupt/wrong-model sidecar starts fresh and never breaks decode.

const indexMLVersion = 1

type indexMLMetrics struct {
	Predictions          int64   `json:"predictions"`
	Hits                 int64   `json:"hits"`
	Actual               int64   `json:"actual"`
	ProbSum              float64 `json:"prob_sum"`
	BrierSum             float64 `json:"brier_sum"`
	PrefetchBytes        int64   `json:"prefetch_bytes"`   // EV-accepted bytes scheduled
	WastedBytesEst       int64   `json:"wasted_bytes_est"` // predicted bytes that did not route
	SavedBytesEst        int64   `json:"saved_bytes_est"`  // predicted bytes that routed
	EVAccepted           int64   `json:"ev_accepted"`
	EVRejected           int64   `json:"ev_rejected"`
	RetentionPromoted    int64   `json:"retention_promoted"`
	RetentionDemoted     int64   `json:"retention_demoted"`
	RetentionEvicted     int64   `json:"retention_evicted"`
	RetentionEvictedByte int64   `json:"retention_evicted_bytes"`
}

func (m indexMLMetrics) Precision() float64 {
	if m.Predictions == 0 {
		return -1
	}
	return float64(m.Hits) / float64(m.Predictions)
}

func (m indexMLMetrics) Recall() float64 {
	if m.Actual == 0 {
		return -1
	}
	return float64(m.Hits) / float64(m.Actual)
}

func (m indexMLMetrics) Brier() float64 {
	if m.Predictions == 0 {
		return -1
	}
	return m.BrierSum / float64(m.Predictions)
}

func (m indexMLMetrics) String() string {
	return fmt.Sprintf("index_ml predict_hits=%d/%d precision=%.3f recall=%.3f brier=%.4f prefetch_bytes=%d wasted_bytes_est=%d saved_bytes_est=%d ev_accepted=%d ev_rejected=%d retention_promoted=%d retention_demoted=%d retention_evicted=%d retention_evicted_bytes=%d",
		m.Hits, m.Predictions, m.Precision(), m.Recall(), m.Brier(),
		m.PrefetchBytes, m.WastedBytesEst, m.SavedBytesEst,
		m.EVAccepted, m.EVRejected, m.RetentionPromoted,
		m.RetentionDemoted, m.RetentionEvicted, m.RetentionEvictedByte)
}

type indexMLConv struct {
	Weights  map[int]map[int]float64 `json:"weights,omitempty"` // layer -> expert -> w
	LastSeen int64                   `json:"last_seen"`
	Records  int64                   `json:"records"`
}

type indexMLState struct {
	Version  int                                `json:"v"`
	ModelKey string                             `json:"model_key"`
	SavedAt  int64                              `json:"saved_at_unix"`
	Records  int64                              `json:"records"`
	Bias     map[int]map[int]float64            `json:"bias,omitempty"`
	Trans    map[int]map[int]map[int]float64    `json:"trans,omitempty"` // fromLayer -> from -> to
	Persist  map[int]float64                    `json:"persist,omitempty"`
	Topic    map[string]map[int]map[int]float64 `json:"topic,omitempty"`
	Phase    map[int]map[int]map[int]float64    `json:"phase,omitempty"`
	Conv     map[string]*indexMLConv            `json:"conv,omitempty"`
	Metrics  indexMLMetrics                     `json:"metrics"`
}

func newIndexMLState(modelKey string) *indexMLState {
	return &indexMLState{
		Version: indexMLVersion, ModelKey: modelKey,
		Bias: map[int]map[int]float64{}, Trans: map[int]map[int]map[int]float64{},
		Persist: map[int]float64{}, Topic: map[string]map[int]map[int]float64{},
		Phase: map[int]map[int]map[int]float64{}, Conv: map[string]*indexMLConv{},
	}
}

func indexMLPath(m Model) string {
	sum := sha256.Sum256([]byte(modelIndexPath(m)))
	return filepath.Join(home(), "index", hex.EncodeToString(sum[:16])+".ml.json")
}

func loadIndexML(path, modelKey string) *indexMLState {
	data, err := os.ReadFile(path)
	if err != nil {
		return newIndexMLState(modelKey)
	}
	var st indexMLState
	if json.Unmarshal(data, &st) != nil || st.Version != indexMLVersion ||
		st.ModelKey != modelKey || !st.valid() {
		return newIndexMLState(modelKey) // fresh; never break decode
	}
	fresh := newIndexMLState(modelKey)
	if st.Bias == nil {
		st.Bias = fresh.Bias
	}
	if st.Trans == nil {
		st.Trans = fresh.Trans
	}
	if st.Persist == nil {
		st.Persist = fresh.Persist
	}
	if st.Topic == nil {
		st.Topic = fresh.Topic
	}
	if st.Phase == nil {
		st.Phase = fresh.Phase
	}
	if st.Conv == nil {
		st.Conv = fresh.Conv
	}
	return &st
}

// valid rejects poisoned persisted ML state: negative layer/expert
// ids, non-finite or absurd weights, negative metrics. Learned
// weights from online SGD are small (|w| well under 50); anything
// else did not come from training.
func (st *indexMLState) valid() bool {
	if st.Records < 0 || st.Records > 1_000_000_000 {
		return false
	}
	validWeight := func(v float64) bool {
		return !math.IsNaN(v) && !math.IsInf(v, 0) && math.Abs(v) <= 50
	}
	validLayerMap := func(m map[int]map[int]float64) bool {
		for layer, experts := range m {
			if layer < 0 {
				return false
			}
			for expert, v := range experts {
				if expert < 0 || !validWeight(v) {
					return false
				}
			}
		}
		return true
	}
	if !validLayerMap(st.Bias) {
		return false
	}
	for fromLayer, rows := range st.Trans {
		if fromLayer < 0 {
			return false
		}
		for from, tos := range rows {
			if from < 0 {
				return false
			}
			for to, v := range tos {
				if to < 0 || !validWeight(v) {
					return false
				}
			}
		}
	}
	for layer, v := range st.Persist {
		if layer < 0 || !validWeight(v) {
			return false
		}
	}
	for _, layers := range st.Topic {
		if !validLayerMap(layers) {
			return false
		}
	}
	for phase, layers := range st.Phase {
		if phase < 0 || phase > 16 || !validLayerMap(layers) {
			return false
		}
	}
	for _, c := range st.Conv {
		if c == nil || c.Records < 0 || (c.Weights != nil && !validLayerMap(c.Weights)) {
			return false
		}
	}
	m := st.Metrics
	return m.Predictions >= 0 && m.Hits >= 0 && m.Actual >= 0 &&
		m.PrefetchBytes >= 0 && m.WastedBytesEst >= 0 && m.SavedBytesEst >= 0 &&
		!math.IsNaN(m.ProbSum) && !math.IsNaN(m.BrierSum) &&
		m.ProbSum >= 0 && m.BrierSum >= 0
}

// save persists the ML state atomically (temp+rename, 0600: the
// model key may be a signed direct URL). Weights are pruned first so
// the sidecar cannot grow without bound.
func (st *indexMLState) save(path string) error {
	st.prune()
	st.SavedAt = time.Now().Unix()
	data, err := json.Marshal(st)
	if err != nil {
		return err
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".ml-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if err := tmp.Chmod(0o600); err != nil {
		tmp.Close()
		return err
	}
	if _, err := tmp.Write(append(data, '\n')); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmpName, path)
}

const (
	indexMLMaxConvs       = 64
	indexMLPruneEpsilon   = 0.005
	indexMLMaxTopicLabels = 64
)

func (st *indexMLState) prune() {
	pruneLayerMap := func(m map[int]map[int]float64) {
		for layer, experts := range m {
			for e, v := range experts {
				if math.Abs(v) < indexMLPruneEpsilon {
					delete(experts, e)
				}
			}
			if len(experts) == 0 {
				delete(m, layer)
			}
		}
	}
	pruneLayerMap(st.Bias)
	for fromLayer, rows := range st.Trans {
		for from, tos := range rows {
			for to, v := range tos {
				if math.Abs(v) < indexMLPruneEpsilon {
					delete(tos, to)
				}
			}
			if len(tos) == 0 {
				delete(rows, from)
			}
		}
		if len(rows) == 0 {
			delete(st.Trans, fromLayer)
		}
	}
	for topic, layers := range st.Topic {
		pruneLayerMap(layers)
		if len(layers) == 0 {
			delete(st.Topic, topic)
		}
	}
	for phase, layers := range st.Phase {
		pruneLayerMap(layers)
		if len(layers) == 0 {
			delete(st.Phase, phase)
		}
	}
	// Cap conversations by recency.
	if len(st.Conv) > indexMLMaxConvs {
		type kv struct {
			id   string
			seen int64
		}
		var convs []kv
		for id, c := range st.Conv {
			convs = append(convs, kv{id, c.LastSeen})
		}
		sort.Slice(convs, func(i, j int) bool { return convs[i].seen > convs[j].seen })
		for _, c := range convs[indexMLMaxConvs:] {
			delete(st.Conv, c.id)
		}
	}
	for _, c := range st.Conv {
		if c.Weights != nil {
			pruneLayerMap(c.Weights)
		}
	}
}

// nested weight helpers (nil-safe reads, allocating writes).
func mlGet(m map[int]map[int]float64, layer, expert int) float64 {
	if experts := m[layer]; experts != nil {
		return experts[expert]
	}
	return 0
}

func mlAdd(m map[int]map[int]float64, layer, expert int, delta float64) {
	experts := m[layer]
	if experts == nil {
		experts = map[int]float64{}
		m[layer] = experts
	}
	experts[expert] += delta
}

type indexMLContext struct {
	prevLayer []int // routed experts of layer-1, same token
	prevToken []int // routed experts of this layer, previous token
	topic     string
	conv      string
	phase     int
	topK      int
	numExpert int
	// transScores is the precomputed per-expert transition sum
	// (filled by prepareTrans once per layer, not per expert:
	// decode hot path).
	transScores map[int]float64
}

// prepareTrans folds the transition rows of prevLayer experts into
// one per-target-expert score map.
func (st *indexMLState) prepareTrans(layer int, ctx *indexMLContext) {
	if len(ctx.prevLayer) == 0 {
		return
	}
	rows := st.Trans[layer-1]
	if rows == nil {
		return
	}
	scale := 1 / math.Sqrt(float64(len(ctx.prevLayer)))
	ctx.transScores = map[int]float64{}
	for _, from := range ctx.prevLayer {
		for to, w := range rows[from] {
			ctx.transScores[to] += w * scale
		}
	}
}

// score is the ML logit for one expert. base is the routing prior
// log(topK/(numExpert-topK)) so an untrained model predicts the base
// rate instead of 0.5 for every expert.
func (st *indexMLState) score(layer, expert int, ctx indexMLContext) float64 {
	topK := ctx.topK
	if topK <= 0 {
		topK = 8
	}
	num := ctx.numExpert
	if num <= topK {
		num = topK * 16
	}
	s := math.Log(float64(topK) / float64(num-topK))
	s += mlGet(st.Bias, layer, expert)
	if ctx.transScores != nil {
		s += ctx.transScores[expert]
	} else if len(ctx.prevLayer) > 0 {
		if rows := st.Trans[layer-1]; rows != nil {
			var sum float64
			for _, from := range ctx.prevLayer {
				if tos := rows[from]; tos != nil {
					sum += tos[expert]
				}
			}
			s += sum / math.Sqrt(float64(len(ctx.prevLayer)))
		}
	}
	for _, prev := range ctx.prevToken {
		if prev == expert {
			s += st.Persist[layer]
			break
		}
	}
	if ctx.topic != "" {
		if layers := st.Topic[ctx.topic]; layers != nil {
			s += mlGet(layers, layer, expert)
		}
	}
	if layers := st.Phase[ctx.phase]; layers != nil {
		s += mlGet(layers, layer, expert)
	}
	if ctx.conv != "" {
		if c := st.Conv[ctx.conv]; c != nil && c.Weights != nil {
			s += mlGet(c.Weights, layer, expert)
		}
	}
	return s
}

func sigmoid(x float64) float64 {
	if x >= 0 {
		return 1 / (1 + math.Exp(-x))
	}
	e := math.Exp(x)
	return e / (1 + e)
}

// train folds one actual routing into the ML weights (online SGD).
func (st *indexMLState) train(layer int, actual []int, ctx indexMLContext) {
	if len(actual) == 0 || layer < 0 {
		return
	}
	num := ctx.numExpert
	if num <= 0 {
		for _, e := range actual {
			if e+1 > num {
				num = e + 1
			}
		}
	}
	st.prepareTrans(layer, &ctx)
	actualSet := map[int]bool{}
	for _, e := range actual {
		actualSet[e] = true
	}
	topK := len(actual)
	posWeight := 1.0
	if num > topK {
		posWeight = math.Min(float64(num-topK)/float64(topK), 20)
	}
	lr := 0.08 / math.Sqrt(1+float64(st.Records)/2000)
	const l2 = 1e-4
	prevTokenSet := map[int]bool{}
	for _, e := range ctx.prevToken {
		prevTokenSet[e] = true
	}
	transScale := 0.0
	if len(ctx.prevLayer) > 0 {
		transScale = 1 / math.Sqrt(float64(len(ctx.prevLayer)))
	}
	var conv *indexMLConv
	if ctx.conv != "" {
		conv = st.Conv[ctx.conv]
		if conv == nil {
			conv = &indexMLConv{Weights: map[int]map[int]float64{}}
			st.Conv[ctx.conv] = conv
		}
		conv.LastSeen = time.Now().Unix()
		conv.Records++
	}
	var topicLayers map[int]map[int]float64
	if ctx.topic != "" {
		topicLayers = st.Topic[ctx.topic]
		if topicLayers == nil && len(st.Topic) < indexMLMaxTopicLabels {
			topicLayers = map[int]map[int]float64{}
			st.Topic[ctx.topic] = topicLayers
		}
	}
	phaseLayers := st.Phase[ctx.phase]
	if phaseLayers == nil {
		phaseLayers = map[int]map[int]float64{}
		st.Phase[ctx.phase] = phaseLayers
	}
	for expert := 0; expert < num; expert++ {
		y := 0.0
		weight := 1.0
		if actualSet[expert] {
			y, weight = 1, posWeight
		}
		p := sigmoid(st.score(layer, expert, ctx))
		grad := (p - y) * weight
		step := -lr * grad
		mlAdd(st.Bias, layer, expert, step-lr*l2*mlGet(st.Bias, layer, expert))
		if transScale > 0 {
			rows := st.Trans[layer-1]
			if rows == nil {
				rows = map[int]map[int]float64{}
				st.Trans[layer-1] = rows
			}
			for _, from := range ctx.prevLayer {
				tos := rows[from]
				if tos == nil {
					tos = map[int]float64{}
					rows[from] = tos
				}
				tos[expert] += step*transScale - lr*l2*tos[expert]
			}
		}
		if prevTokenSet[expert] {
			st.Persist[layer] += step - lr*l2*st.Persist[layer]
		}
		if topicLayers != nil {
			mlAdd(topicLayers, layer, expert, step*0.7)
		}
		mlAdd(phaseLayers, layer, expert, step*0.5)
		if conv != nil {
			mlAdd(conv.Weights, layer, expert, step*0.7)
		}
	}
	st.Records++
}

// predictProbsML ranks the layer's experts by ML probability,
// calibrated so probabilities sum to topK (exactly topK will route).
func (st *indexMLState) predictProbsML(layer int, ctx indexMLContext) []predictedExpert {
	num := ctx.numExpert
	if num <= 0 {
		return nil
	}
	topK := ctx.topK
	if topK <= 0 {
		topK = 8
	}
	st.prepareTrans(layer, &ctx)
	out := make([]predictedExpert, 0, num)
	for expert := 0; expert < num; expert++ {
		s := st.score(layer, expert, ctx)
		out = append(out, predictedExpert{Expert: expert, Prob: sigmoid(s), Score: s})
	}
	calibrateIndexProbs(out, topK)
	sort.Slice(out, func(i, j int) bool {
		if out[i].Prob != out[j].Prob {
			return out[i].Prob > out[j].Prob
		}
		return out[i].Expert < out[j].Expert
	})
	return out
}

// calibrateIndexProbs scales probabilities to sum to topK, capping
// each at 0.99 (a few iterations redistribute the capped mass).
func calibrateIndexProbs(preds []predictedExpert, topK int) {
	if len(preds) == 0 || topK <= 0 {
		return
	}
	for iter := 0; iter < 8; iter++ {
		var sum float64
		for _, p := range preds {
			sum += p.Prob
		}
		if sum <= 0 || math.Abs(sum-float64(topK)) < 1e-6 {
			break
		}
		scale := float64(topK) / sum
		for i := range preds {
			preds[i].Prob = math.Min(preds[i].Prob*scale, 0.99)
		}
	}
}

// --- Record / predict / retention (wiring level) ---------------------------

// recordIndexChoices folds one actual routing into every persistent
// learner: usage stats (history/transitions/coactivation/topic),
// index learned layer, and the online ML model; it also scores the
// pending prediction for this layer (hits/Brier/wasted/saved bytes).
// Global in-session predictor recording stays with the caller
// (fetch_cache RecordChoices) so nothing double-counts there.
func (s *shardSet) recordIndexChoices(layer int, choices []ExpertChoice) {
	w := s.index
	if w == nil || len(choices) == 0 {
		return
	}
	ids, _ := dedupChoices(choices)
	if len(ids) == 0 {
		return
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	w.ensureOptInsLocked()
	// Token tracking: layer wrapping to 0 starts a new token.
	if layer == 0 && w.lastLayer > 0 {
		w.tokenPos++
	}
	// Deep counts are folded per completed token route so dense
	// transitions link consecutive layers; a repeated layer means
	// a new token started. The current token is never in the deep
	// counts when predictNextExperts prices it (prequential).
	if w.deep != nil {
		if _, repeat := w.deepRoute[layer]; repeat {
			w.flushDeepRouteLocked()
		}
		if w.deepRoute == nil {
			w.deepRoute = map[int][]int{}
		}
		w.deepRoute[layer] = append([]int(nil), ids...)
	}
	ctx := indexMLContext{
		prevLayer: append([]int(nil), w.prevLayerIDs...),
		prevToken: append([]int(nil), w.prevTokenByLay[layer]...),
		topic:     w.topic, conv: w.conv,
		phase: indexTokenPhase(w.tokenPos), topK: len(ids),
		numExpert: w.numExpert[layer],
	}
	if layer == 0 {
		ctx.prevLayer = nil
	}
	// Score pending prediction for this layer.
	if pend, ok := w.pending[layer]; ok {
		delete(w.pending, layer)
		actual := map[int]bool{}
		for _, id := range ids {
			actual[id] = true
		}
		m := &w.ml.Metrics
		m.Actual += int64(len(ids))
		for _, p := range pend {
			m.Predictions++
			m.ProbSum += p.prob
			y := 0.0
			if actual[p.expert] {
				y = 1
				m.Hits++
				m.SavedBytesEst += p.bytes
			} else {
				m.WastedBytesEst += p.bytes
			}
			m.BrierSum += (p.prob - y) * (p.prob - y)
		}
	}
	if w.stats != nil {
		w.stats.recordWithTopic(layer, ids, w.topic)
	}
	w.idx.recordExpertUse(layer, ids, w.topic, time.Now().Unix())
	// Exactly one ML learner trains on this routing: the opt-in
	// mlPredictor replaces indexMLState, it does not add to it.
	// (Usage stats / index learned layer / deep counts above are
	// evidence stores, not ML learners.)
	if w.mlAlt != nil {
		w.mlAlt.observe(w.mlContextFor(layer, len(ids),
			choicesFromIDs(ctx.prevLayer), choicesFromIDs(ctx.prevToken)), choices)
	} else {
		w.ml.train(layer, ids, ctx)
	}
	// Heat promotion from usage: probable experts become hot in the
	// persisted index (critical stays critical).
	if w.stats != nil {
		for i := range w.idx.Entries {
			e := &w.idx.Entries[i]
			if e.Layer == layer && e.Class == tensorClassExpertRoute && e.Expert >= 0 {
				e.Heat = w.stats.heatFor(layer, e.Expert, e.Heat, defaultIndexHeatThresholds)
			}
		}
	}
	w.prevTokenByLay[layer] = ids
	w.prevLayerIDs = ids
	w.lastLayer = layer
	w.dirty++
	w.maybeSaveLocked()
}

// recordChoices is the archModel record hook: global predictor +
// index learners.
func (s *shardSet) recordChoices(layer int, choices []ExpertChoice) {
	defaultExpertFetchCache().RecordChoices(layer, choices)
	s.recordIndexChoices(layer, choices)
}

// predictNextExperts is the single prediction route: it ranks
// layer+1 experts from the one ML learner (indexML, or the opt-in
// mlPredictor replacing it) + usage stats + index learned layer +
// opt-in deep dense counts, blended with the global predictor's
// ranked ids. Returns ranked experts with calibrated
// probabilities, or nil when there is no evidence anywhere (cold
// suppression: no speculative bytes on a guess). When only the
// global predictor has evidence its order is returned unchanged.
func (s *shardSet) predictNextExperts(layer int, choices []ExpertChoice, limit int, global []int) []predictedExpert {
	w := s.index
	if w == nil {
		return nil
	}
	target := layer + 1
	ids, _ := dedupChoices(choices)
	topK := len(ids)
	if topK <= 0 {
		topK = 8
	}
	if limit <= 0 {
		limit = topK
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	w.ensureOptInsLocked()
	num := w.numExpert[target]
	ctx := indexMLContext{
		prevLayer: ids, prevToken: append([]int(nil), w.prevTokenByLay[target]...),
		topic: w.topic, conv: w.conv, phase: indexTokenPhase(w.tokenPos),
		topK: topK, numExpert: num,
	}
	// ML evidence from whichever single learner owns the route.
	mlEvidence := w.ml.Records > 0 && num > 0
	if w.mlAlt != nil {
		mlEvidence = num > 0 && w.mlAlt.layerObservations(target) > 0
	}
	// Deep evidence: dense counts only, and only with real counts
	// behind them (seeded/loaded/recorded), never a bare prior.
	var deepPreds []deepPrediction
	if w.deepLayerEvidence(target) {
		deepPreds = w.deep.predictExperts(target, deepPredictContext{
			PrevExperts: ids, Topic: w.topic, TokenID: -1,
		}, 0)
	}
	deepEvidence := len(deepPreds) > 0
	statsEvidence := false
	var statsPreds []indexExpertPrediction
	if w.stats != nil {
		statsPreds = w.stats.predictNextLayer(layer, ids, w.topic, indexPredictOptions{
			NumExperts: num, TopK: topK,
		})
		statsEvidence = w.stats.layerRoutings(target) > 0 || len(statsPreds) > 0 &&
			(w.stats.count(target, statsPreds[0].Expert) > 0 || statsPreds[0].Transition > 0)
	}
	indexEvidence := false
	candidates := w.idx.topExpertCandidates(target, 0)
	for _, c := range candidates {
		if c.Prob > 0 || c.UseCount > 0 {
			indexEvidence = true
			break
		}
	}
	if !mlEvidence && !statsEvidence && !indexEvidence && !deepEvidence {
		if len(global) == 0 {
			return nil
		}
		out := make([]predictedExpert, 0, len(global))
		for _, id := range global {
			out = append(out, predictedExpert{Expert: id, Prob: -1})
		}
		return out
	}
	// Blend weights: default route unchanged. With deep evidence
	// the dense term is funded by trimming ML/stats/index, not by
	// inflating the total (calibration to topK happens below).
	mlW, statsW, indexProbW, indexUseW := 0.55, 0.25, 0.10, 0.05
	if deepEvidence {
		mlW, statsW, indexProbW, indexUseW = 0.50, 0.20, 0.07, 0.03
	}
	prob := map[int]float64{}
	if mlEvidence {
		if w.mlAlt != nil {
			mlCtx := w.mlContextFor(target, topK, choices,
				choicesFromIDs(ctx.prevToken))
			for _, p := range w.mlAlt.predict(mlCtx, 0) {
				if !p.Cold {
					prob[p.Expert] += mlW * p.Prob
				}
			}
		} else {
			for _, p := range w.ml.predictProbsML(target, ctx) {
				prob[p.Expert] += mlW * p.Prob
			}
		}
	}
	if statsEvidence {
		for _, p := range statsPreds {
			prob[p.Expert] += statsW * p.Prob
		}
	}
	if deepEvidence {
		// Deep probs are scaled by the layer's learned mean top-k;
		// renormalise to this call's topK so the term is comparable
		// to the ML term whatever the routing width.
		var sum float64
		for _, p := range deepPreds {
			sum += p.Prob
		}
		if sum > 0 {
			scale := 0.15 * float64(topK) / sum
			for _, p := range deepPreds {
				prob[p.Expert] += scale * p.Prob
			}
		}
	}
	if indexEvidence {
		var maxUse int64
		for _, c := range candidates {
			if c.UseCount > maxUse {
				maxUse = c.UseCount
			}
		}
		for _, c := range candidates {
			v := indexProbW * c.Prob
			if maxUse > 0 {
				v += indexUseW * float64(c.UseCount) / float64(maxUse)
			}
			prob[c.Expert] += v
		}
	}
	for rank, id := range global {
		prob[id] += 0.10 / float64(rank+1)
	}
	out := make([]predictedExpert, 0, len(prob))
	for expert, p := range prob {
		out = append(out, predictedExpert{Expert: expert, Prob: p})
	}
	calibrateIndexProbs(out, topK)
	sort.Slice(out, func(i, j int) bool {
		if out[i].Prob != out[j].Prob {
			return out[i].Prob > out[j].Prob
		}
		return out[i].Expert < out[j].Expert
	})
	if len(out) > limit {
		out = out[:limit]
	}
	// Persist predicted probabilities into the index learned layer
	// and remember the pending prediction for scoring/retention.
	pend := make([]indexPendingPred, 0, len(out))
	predictedIDs := make([]int, 0, len(out))
	for _, p := range out {
		w.idx.setExpertProb(target, p.Expert, p.Prob)
		pend = append(pend, indexPendingPred{expert: p.Expert, prob: p.Prob, bytes: w.expertBytes(target, p.Expert)})
		predictedIDs = append(predictedIDs, p.Expert)
	}
	w.pending[target] = pend
	w.lastPredicted[target] = predictedIDs
	w.dirty++
	return out
}

// evFilterExperts applies the expected-value download gate to ranked
// predictions: bytes are exact index costs minus slices already in
// the chunk cache or a local file (free to "download"), bandwidth is
// measured CDN throughput when known. Experts beyond topK also need
// the speculative probability floor. Returns accepted experts in
// ranked order; decisions are counted in ML metrics.
func (s *shardSet) evFilterExperts(layer int, preds []predictedExpert, topK int) []int {
	w := s.index
	if w == nil || len(preds) == 0 {
		ids := make([]int, 0, len(preds))
		for _, p := range preds {
			ids = append(ids, p.Expert)
		}
		return ids
	}
	cache := defaultExpertFetchCache()
	indexPreds := make([]indexExpertPrediction, 0, len(preds))
	for _, p := range preds {
		prob := p.Prob
		if prob < 0 {
			prob = 0.5 // global-only ranked: neutral, EV decides on bytes
		}
		indexPreds = append(indexPreds, indexExpertPrediction{
			Layer: layer, Expert: p.Expert, Prob: prob,
		})
	}
	sizeOf := func(l, expert int) int64 {
		var missing int64
		for _, part := range []string{"gate", "up", "down", "gate_up"} {
			name := fmt.Sprintf("blk.%d.ffn_%s_exps.weight", l, part)
			sm, t, start, slice, ok := s.indexExpertSliceRange(name, expert)
			if !ok {
				continue
			}
			if localRangeAvailable(sm, start, slice) {
				continue
			}
			key := expertCacheKey(sm, t, expert, start, slice)
			if cache.hasStored(key, slice) {
				continue
			}
			missing += slice
		}
		return missing
	}
	opts := indexEVOptions{BudgetBytes: prefetchCallBudgetBytes()}
	if bps := globalCDNThroughput.snapshot(); bps > 0 {
		opts.BandwidthBytesPerSec = float64(bps)
	}
	decisions := decideIndexDownloads(indexPreds, sizeOf, opts)
	minProb := prefetchMinProb()
	var accepted []int
	w.mu.Lock()
	defer w.mu.Unlock()
	for i, d := range decisions {
		// Already-cached/local experts cost nothing: always keep
		// them in the ranked set (retention promotes them).
		keep := d.Download || d.Bytes <= 0
		if keep && i >= topK && preds[i].Prob >= 0 && preds[i].Prob < minProb {
			keep = false
		}
		if keep {
			accepted = append(accepted, d.Expert)
			w.ml.Metrics.EVAccepted++
			w.ml.Metrics.PrefetchBytes += d.Bytes
		} else {
			w.ml.Metrics.EVRejected++
		}
	}
	return accepted
}

// applyIndexRetention promotes probable-reuse expert slices in the
// RAM/SSD cache and demotes/evicts improbable prefetched-unused
// ones, for the predicted layer. Sweep set: newly predicted experts
// plus the previous prediction for the layer (the ones whose reuse
// probability just collapsed).
func (s *shardSet) applyIndexRetention(layer int, preds []predictedExpert) {
	w := s.index
	if w == nil {
		return
	}
	cache := defaultExpertFetchCache()
	prob := map[int]float64{}
	for _, p := range preds {
		if p.Prob >= 0 {
			prob[p.Expert] = p.Prob
		} else {
			prob[p.Expert] = 0.5
		}
	}
	w.mu.Lock()
	prev := append([]int(nil), w.lastPredicted[layer]...)
	w.mu.Unlock()
	for _, expert := range prev {
		if _, ok := prob[expert]; !ok {
			prob[expert] = 0.01 // no longer predicted: improbable reuse
		}
	}
	var promoted, demoted, evicted, evictedBytes int64
	for expert, p := range prob {
		for _, part := range []string{"gate", "up", "down", "gate_up"} {
			name := fmt.Sprintf("blk.%d.ffn_%s_exps.weight", layer, part)
			sm, t, start, slice, ok := s.indexExpertSliceRange(name, expert)
			if !ok || localRangeAvailable(sm, start, slice) {
				continue
			}
			key := expertCacheKey(sm, t, expert, start, slice)
			action, bytes := cache.applyRetention(key, slice, p)
			switch action {
			case retentionPromoted:
				promoted++
			case retentionDemoted:
				demoted++
			case retentionEvicted:
				evicted++
				evictedBytes += bytes
			}
		}
	}
	if promoted+demoted+evicted > 0 {
		w.mu.Lock()
		w.ml.Metrics.RetentionPromoted += promoted
		w.ml.Metrics.RetentionDemoted += demoted
		w.ml.Metrics.RetentionEvicted += evicted
		w.ml.Metrics.RetentionEvictedByte += evictedBytes
		w.mu.Unlock()
	}
}

// metricsString is the persisted learning quality line for stderr.
func (w *indexWiring) metricsString() string {
	if w == nil {
		return ""
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	out := w.ml.Metrics.String() +
		fmt.Sprintf(" ml_records=%d topic=%s %s", w.ml.Records, w.topic, w.routeStatusLocked())
	if w.mlAlt != nil {
		out += " " + w.mlAlt.metricsSnapshot().String()
	}
	return out
}

// maybeSaveLocked throttles persistence during decode: every 128
// records or 30s, whichever first. Caller holds mu.
func (w *indexWiring) maybeSaveLocked() {
	if w.dirty >= 128 || time.Since(w.lastSave) > 30*time.Second {
		w.saveLocked()
	}
}

func (w *indexWiring) saveLocked() {
	if w.dirty == 0 {
		return
	}
	// Best-effort: a save failure keeps learning in memory and is
	// retried at the next throttle/flush; decode never fails on it.
	_ = saveModelIndexAt(w.path, w.idx)
	if w.stats != nil {
		_ = w.stats.save(w.statsKey)
	}
	_ = w.ml.save(w.mlPath)
	w.dirty = 0
	w.lastSave = time.Now()
}

// flush persists index learned layer + usage stats + ML state now
// (end of a generation / serve request). The deep state is saved
// here only, not on the throttled mid-decode save: its binary can be
// MiBs and a crash losing one generation of dense counts is cheap
// (the index learned layer reseeds it). The mlPredictor additionally
// self-persists on its own triggers; this flush forces it durable.
func (w *indexWiring) flush() {
	if w == nil {
		return
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	w.flushDeepRouteLocked()
	w.saveLocked()
	if w.deep != nil {
		_ = w.deep.saveDeepIndex(w.deepPath)
	}
	if w.mlAlt != nil {
		_ = w.mlAlt.flush()
	}
}

// ensureIndexBestEffort is the llama.cpp-fallback hook: use the
// saved index if present, else build it only from local shard files
// (zero network). Offline/local fallback behaviour is unchanged;
// llama.cpp itself does not consume ranges, but the index is ready
// for the next native run/serve and records that pull/run happened.
func ensureIndexBestEffort(m Model) {
	if !indexWiringEnabled() {
		return
	}
	if _, err := loadModelIndex(m); err == nil {
		return
	}
	models, err := shardModels(m)
	if err != nil {
		return
	}
	for _, sm := range models {
		if _, ok := localModelPath(sm); !ok {
			return // not fully local: never add network to fallback
		}
	}
	set, err := inspectShardModel(m) // local headers only (checked above)
	if err != nil {
		return
	}
	attachModelIndex(set)
}
