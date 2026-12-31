package main

// Index usage / coactivation tracking and fetch-plan coalescing
// (Santos' index idea), deliberately independent of the core model
// index types so it can be wired in without coupling:
//
//   - The router records, per layer, which experts actually fired
//     (record / recordAt). Counts say how often an expert is used;
//     Coactive says which other experts in the same layer fired
//     alongside it — the signal for prefetching likely companions
//     and for promoting entries in the index.
//   - Stats persist as a sidecar JSON file under home()/index/, one
//     per model, written atomically (temp + rename) so a crash or a
//     concurrent CLI/serve writer never leaves torn JSON.
//   - Heat promotion (heatFor / indexPromoteHeat): critical entries
//     stay critical; anything used often enough, or coactive often
//     enough, is hot; the rest is cold.
//   - predictNextLayer ranks the next layer's experts (top-N) from
//     history, cross-layer transitions, coactivation clusters and
//     topic/context, and decideIndexDownloads turns those
//     probabilities into a download / don't-download call per expert
//     by expected value (stall saved if it fires vs wasted bytes if
//     it does not).
//   - planIndexUsageFetches is a pure function: given the byte ranges an
//     index lookup wants, it coalesces nearby ranges on the same URL
//     into single Range requests, orders them critical > hot > cold,
//     applies a byte budget, and reports total/useful/waste bytes
//     and request counts. Executing the plan (HTTP, cache) is the
//     caller's job.
//
// Coordinator wiring (not done here): after each token call
// stats.recordRoute(route, topic) (or stats.record per layer);
// while layer L computes, rank L+1 with
// stats.predictNextLayer(L, chosen, topic, opts), decide downloads
// with decideIndexDownloads(preds, expertBytes, evOpts), turn the
// accepted experts' index entries into []indexWantedRange and fetch
// planIndexUsageFetches(...).Requests in order; set entry heat via
// stats.heatFor(layer, expert, entry.Heat, defaultIndexHeatThresholds);
// save stats periodically and on exit. (Type names carry the
// indexUsage prefix where modelindex.go/index_cli.go already own
// indexFetchRange/indexFetchPlan with shard-based shapes.)
//
// indexUseStats is not safe for concurrent use; the caller
// serialises record/save (e.g. the decode loop owns it).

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
	"time"
)

// Heat tiers are the stable strings from modelindex.go
// (indexHeatCritical / indexHeatHot / indexHeatCold), the same values
// stored in indexEntry.Heat, so promotion results wire straight into
// index entries. Fetch order is critical first, then hot, then cold;
// anything unrecognised ranks as cold.
func indexHeatRank(heat string) int {
	switch heat {
	case indexHeatCritical:
		return 2
	case indexHeatHot:
		return 1
	default:
		return 0
	}
}

func normalizeIndexHeat(heat string) string {
	switch strings.ToLower(strings.TrimSpace(heat)) {
	case indexHeatCritical:
		return indexHeatCritical
	case indexHeatHot:
		return indexHeatHot
	default:
		return indexHeatCold
	}
}

// indexUseStats accumulates expert usage. Counts is keyed by expert
// key (see indexExpertKey, "L<layer>.E<expert>"); Coactive[key] maps
// a companion expert id in the same layer to how often the two fired
// together (recorded in both directions, so lookup works from either
// side). LastUnix is the last recording time, seconds since epoch.
//
// The remaining maps feed the next-layer predictor and are optional
// in the JSON (older sidecars without them still load):
//   - LayerRoutings[layer]: routing decisions seen in that layer,
//     the denominator for history probabilities.
//   - Transitions[key]: expert id in the NEXT layer -> how often it
//     fired right after this expert (cross-layer coactivation).
//   - Topics[topic][key]: firings of an expert under a topic/context
//     label supplied by the caller (normalised by indexTopicKey; this
//     file does not classify text). TopicLayerRoutings[topic][layer]
//     is the matching denominator.
type indexUseStats struct {
	Counts             map[string]int64            `json:"counts"`
	Coactive           map[string]map[int]int64    `json:"coactive"`
	LastUnix           int64                       `json:"last_unix"`
	LayerRoutings      map[int]int64               `json:"layer_routings,omitempty"`
	Transitions        map[string]map[int]int64    `json:"transitions,omitempty"`
	Topics             map[string]map[string]int64 `json:"topics,omitempty"`
	TopicLayerRoutings map[string]map[int]int64    `json:"topic_layer_routings,omitempty"`
}

func newIndexUseStats() *indexUseStats {
	s := &indexUseStats{}
	s.ensure()
	return s
}

// ensure makes the zero value usable (maps allocated on first use).
func (s *indexUseStats) ensure() {
	if s.Counts == nil {
		s.Counts = map[string]int64{}
	}
	if s.Coactive == nil {
		s.Coactive = map[string]map[int]int64{}
	}
	if s.LayerRoutings == nil {
		s.LayerRoutings = map[int]int64{}
	}
	if s.Transitions == nil {
		s.Transitions = map[string]map[int]int64{}
	}
	if s.Topics == nil {
		s.Topics = map[string]map[string]int64{}
	}
	if s.TopicLayerRoutings == nil {
		s.TopicLayerRoutings = map[string]map[int]int64{}
	}
}

// indexExpertKey is the Counts/Coactive key for one expert. Layer is
// part of the key because expert ids repeat in every layer.
func indexExpertKey(layer, expert int) string {
	return "L" + strconv.Itoa(layer) + ".E" + strconv.Itoa(expert)
}

func parseIndexExpertKey(key string) (layer, expert int, ok bool) {
	if len(key) < 5 || key[0] != 'L' {
		return 0, 0, false
	}
	lstr, estr, found := strings.Cut(key[1:], ".E")
	if !found {
		return 0, 0, false
	}
	l, err := strconv.Atoi(lstr)
	if err != nil || strconv.Itoa(l) != lstr {
		return 0, 0, false
	}
	e, err := strconv.Atoi(estr)
	if err != nil || strconv.Itoa(e) != estr {
		return 0, 0, false
	}
	return l, e, true
}

// record notes one routing decision: the experts chosen in a layer.
// Duplicates in experts count once (an expert either fired or not),
// negative ids are ignored, and every ordered pair of distinct
// experts gains a coactivation.
func (s *indexUseStats) record(layer int, experts []int) {
	s.recordAt(layer, experts, time.Now())
}

func (s *indexUseStats) recordAt(layer int, experts []int, now time.Time) {
	s.recordWithTopicAt(layer, experts, "", now)
}

// recordWithTopic is record plus a topic/context label for this
// routing ("" = none). The label is the caller's classification of
// the conversation/prompt — e.g. "codigo", "legal", a project name —
// normalised by indexTopicKey so spelling variants share statistics.
func (s *indexUseStats) recordWithTopic(layer int, experts []int, topic string) {
	s.recordWithTopicAt(layer, experts, topic, time.Now())
}

func (s *indexUseStats) recordWithTopicAt(layer int, experts []int, topic string, now time.Time) {
	if uniq := s.recordLayer(layer, experts, topic); len(uniq) > 0 {
		s.touch(now)
	}
}

// recordRoute notes one token's full routing: route[layer] is the
// experts chosen in that layer. Besides per-layer counts/coactivation
// (and topic, if given) it records transitions between consecutive
// layers — the strongest signal for predicting the next layer's
// experts while the current layer is still computing. Empty layers
// break the transition chain (no guessing across the gap).
func (s *indexUseStats) recordRoute(route [][]int, topic string) {
	s.recordRouteAt(route, topic, time.Now())
}

func (s *indexUseStats) recordRouteAt(route [][]int, topic string, now time.Time) {
	var prev []int
	recorded := false
	for layer, experts := range route {
		uniq := s.recordLayer(layer, experts, topic)
		if len(uniq) > 0 {
			recorded = true
			if len(prev) > 0 {
				s.ensure()
				for _, a := range prev {
					key := indexExpertKey(layer-1, a)
					next := s.Transitions[key]
					if next == nil {
						next = map[int]int64{}
						s.Transitions[key] = next
					}
					for _, b := range uniq {
						next[b]++
					}
				}
			}
		}
		prev = uniq
	}
	if recorded {
		s.touch(now)
	}
}

func (s *indexUseStats) touch(now time.Time) {
	if unix := now.Unix(); unix > s.LastUnix {
		s.LastUnix = unix // never regress on out-of-order records / clock skew
	}
}

// recordLayer is the shared core: counts, coactivation pairs, layer
// routing total and topic counts for one layer. Returns the
// deduplicated valid experts (nil if nothing was recorded).
func (s *indexUseStats) recordLayer(layer int, experts []int, topic string) []int {
	if layer < 0 {
		return nil
	}
	seen := map[int]bool{}
	uniq := make([]int, 0, len(experts))
	for _, e := range experts {
		if e < 0 || seen[e] {
			continue
		}
		seen[e] = true
		uniq = append(uniq, e)
	}
	if len(uniq) == 0 {
		return nil
	}
	s.ensure()
	s.LayerRoutings[layer]++
	for _, e := range uniq {
		s.Counts[indexExpertKey(layer, e)]++
	}
	for _, a := range uniq {
		key := indexExpertKey(layer, a)
		peers := s.Coactive[key]
		if peers == nil {
			peers = map[int]int64{}
			s.Coactive[key] = peers
		}
		for _, b := range uniq {
			if b != a {
				peers[b]++
			}
		}
	}
	if topic = indexTopicKey(topic); topic != "" {
		counts := s.Topics[topic]
		if counts == nil {
			counts = map[string]int64{}
			s.Topics[topic] = counts
		}
		for _, e := range uniq {
			counts[indexExpertKey(layer, e)]++
		}
		routings := s.TopicLayerRoutings[topic]
		if routings == nil {
			routings = map[int]int64{}
			s.TopicLayerRoutings[topic] = routings
		}
		routings[layer]++
	}
	return uniq
}

// indexTopicKey normalises a topic/context label: trimmed, lower
// case, inner whitespace collapsed, capped at 64 runes. "" stays ""
// (no topic). Accents are kept — "código" and "codigo" are different
// labels unless the caller folds them first.
func indexTopicKey(topic string) string {
	topic = strings.Join(strings.Fields(strings.ToLower(topic)), " ")
	if r := []rune(topic); len(r) > 64 {
		topic = string(r[:64])
	}
	return topic
}

// count is how often the expert has fired (0 if never / no stats).
func (s *indexUseStats) count(layer, expert int) int64 {
	if s == nil {
		return 0
	}
	return s.Counts[indexExpertKey(layer, expert)]
}

// coactiveCount is how often experts a and b fired together in layer.
func (s *indexUseStats) coactiveCount(layer, a, b int) int64 {
	if s == nil {
		return 0
	}
	return s.Coactive[indexExpertKey(layer, a)][b]
}

// coactiveTotal sums all coactivations of an expert: a proxy for how
// embedded it is in the layer's usual routing sets.
func (s *indexUseStats) coactiveTotal(layer, expert int) int64 {
	if s == nil {
		return 0
	}
	return s.coactiveTotalKey(indexExpertKey(layer, expert))
}

func (s *indexUseStats) coactiveTotalKey(key string) int64 {
	if s == nil {
		return 0
	}
	var total int64
	for _, n := range s.Coactive[key] {
		total += n
	}
	return total
}

// indexCoactivePeer is one companion expert and its co-firing count.
type indexCoactivePeer struct {
	Expert int
	Count  int64
}

// topCoactive returns the expert's most frequent companions in its
// layer, count descending then expert id ascending. n <= 0 means all.
// This is the prefetch candidate list: when expert fires (or is
// predicted), these are the ones likely to fire with it.
func (s *indexUseStats) topCoactive(layer, expert, n int) []indexCoactivePeer {
	if s == nil {
		return nil
	}
	peers := s.Coactive[indexExpertKey(layer, expert)]
	out := make([]indexCoactivePeer, 0, len(peers))
	for e, c := range peers {
		out = append(out, indexCoactivePeer{Expert: e, Count: c})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Count != out[j].Count {
			return out[i].Count > out[j].Count
		}
		return out[i].Expert < out[j].Expert
	})
	if n > 0 && len(out) > n {
		out = out[:n]
	}
	return out
}

// indexHeatThresholds are the promotion bars. A field <= 0 falls back
// to the default for that field, so the zero value is usable.
type indexHeatThresholds struct {
	MinCount    int64 // firings at/above which an entry is hot
	MinCoactive int64 // total coactivations at/above which it is hot
}

// Starting defaults, to be tuned by the coordinator once real traces
// exist: 8 firings, or 32 coactivations (about 5 top-8 routings).
var defaultIndexHeatThresholds = indexHeatThresholds{MinCount: 8, MinCoactive: 32}

func (th indexHeatThresholds) normalized() indexHeatThresholds {
	if th.MinCount <= 0 {
		th.MinCount = defaultIndexHeatThresholds.MinCount
	}
	if th.MinCoactive <= 0 {
		th.MinCoactive = defaultIndexHeatThresholds.MinCoactive
	}
	return th
}

// indexPromoteHeat is the pure promotion rule: critical stays
// critical whatever the stats say; hot if either bar is met; cold
// otherwise (so a formerly hot entry with no recorded use cools).
// Counts are cumulative — there is no decay in this version.
func indexPromoteHeat(current string, count, coactiveTotal int64, th indexHeatThresholds) string {
	if normalizeIndexHeat(current) == indexHeatCritical {
		return indexHeatCritical
	}
	th = th.normalized()
	if count >= th.MinCount || coactiveTotal >= th.MinCoactive {
		return indexHeatHot
	}
	return indexHeatCold
}

// heatFor applies the promotion rule to one expert using these stats.
func (s *indexUseStats) heatFor(layer, expert int, current string, th indexHeatThresholds) string {
	return s.heatForKey(indexExpertKey(layer, expert), current, th)
}

// heatForKey is heatFor for any Counts key, so the coordinator can
// also promote non-expert index entries it counts under their own
// names.
func (s *indexUseStats) heatForKey(key string, current string, th indexHeatThresholds) string {
	if s == nil {
		return indexPromoteHeat(current, 0, 0, th)
	}
	return indexPromoteHeat(current, s.Counts[key], s.coactiveTotalKey(key), th)
}

// --- Persistence: sidecar JSON under home()/index/ ---

// indexUseStatsPath is the sidecar file for a model. The model name
// is sanitised for the filesystem and suffixed with a short hash of
// the original, so names that sanitise alike ("a/b" vs "a_b") still
// get distinct files. Empty model means "default".
func indexUseStatsPath(model string) string {
	if strings.TrimSpace(model) == "" {
		model = "default"
	}
	var b strings.Builder
	for _, r := range model {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9',
			r == '-', r == '_', r == '.':
			b.WriteRune(r)
		default:
			b.WriteByte('_')
		}
	}
	name := strings.Trim(b.String(), ".")
	if name == "" {
		name = "default"
	}
	sum := sha256.Sum256([]byte(model))
	name += "-" + hex.EncodeToString(sum[:4]) + ".usage.json"
	return filepath.Join(home(), "index", name)
}

// loadIndexUseStats reads a model's sidecar. A missing file is not an
// error: it yields fresh empty stats. A corrupt file is an error, so
// accumulated history is never silently discarded (fix or remove the
// file, then retry).
func loadIndexUseStats(model string) (*indexUseStats, error) {
	path := indexUseStatsPath(model)
	data, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return newIndexUseStats(), nil
	}
	if err != nil {
		return nil, fmt.Errorf("index usage: %w", err)
	}
	stats := newIndexUseStats()
	if err := json.Unmarshal(data, stats); err != nil {
		return nil, fmt.Errorf("index usage: %s is corrupt JSON; refusing to discard it (fix or remove it, then retry): %w", path, err)
	}
	stats.ensure()
	return stats, nil
}

// save persists the stats atomically: write a temp file in the same
// directory, fsync, rename over the sidecar. Readers therefore see
// either the old or the new file, never a torn one.
func (s *indexUseStats) save(model string) error {
	path := indexUseStatsPath(model)
	snapshot := newIndexUseStats()
	if s != nil {
		*snapshot = *s
	}
	snapshot.ensure()
	data, err := json.MarshalIndent(snapshot, "", "  ")
	if err != nil {
		return fmt.Errorf("index usage: %w", err)
	}
	// 0600: usage/topics are private, like the index. Graceful
	// on a full disk (cache_disk.go).
	if err := writeFileAtomicGraceful(path, data, 0o600, ".usage-*.tmp"); err != nil {
		return fmt.Errorf("index usage: %w", err)
	}
	return nil
}

// --- Next-layer predictor: history / transition / coactivation / topic ---

// indexPredictWeights blends the predictor components. If all fields
// are zero the defaults apply; otherwise a zero field disables that
// component. Defaults weight the freshest, most specific signals
// highest: what followed these exact experts last time (transition),
// then topic and coactivation cluster, then plain history.
type indexPredictWeights struct {
	History    float64
	Transition float64
	Coactive   float64
	Topic      float64
}

var defaultIndexPredictWeights = indexPredictWeights{
	History: 1, Transition: 3, Coactive: 2, Topic: 2,
}

func (w indexPredictWeights) normalized() indexPredictWeights {
	if w.History <= 0 && w.Transition <= 0 && w.Coactive <= 0 && w.Topic <= 0 {
		return defaultIndexPredictWeights
	}
	if w.History < 0 {
		w.History = 0
	}
	if w.Transition < 0 {
		w.Transition = 0
	}
	if w.Coactive < 0 {
		w.Coactive = 0
	}
	if w.Topic < 0 {
		w.Topic = 0
	}
	return w
}

type indexPredictOptions struct {
	TopN       int // return at most this many; <= 0 = all candidates
	NumExperts int // experts in the layer; <= 0 = only experts seen in stats
	TopK       int // experts expected to fire; > 0 calibrates probs to sum to TopK
	Weights    indexPredictWeights
}

// indexExpertPrediction is one ranked candidate. Prob is the
// estimated P(expert fires), calibrated when TopK was given. The
// component fields are the raw per-signal probabilities that were
// blended into Score, kept for logging/debugging why an expert
// ranked where it did. A component with no data behind it (no topic
// given, no transitions recorded yet, ...) is excluded from the
// blend rather than counted as zero.
type indexExpertPrediction struct {
	Layer      int
	Expert     int
	Prob       float64
	Score      float64
	History    float64
	Transition float64
	Coactive   float64
	Topic      float64
}

// predictNextLayer ranks the experts of layer currentLayer+1 given
// the experts chosen in currentLayer and the current topic/context.
// This is the prefetch question asked while the current layer is
// still computing: which experts will the router want next?
func (s *indexUseStats) predictNextLayer(currentLayer int, currentExperts []int, topic string, opts indexPredictOptions) []indexExpertPrediction {
	return s.predictLayer(currentLayer+1, currentExperts, topic, opts)
}

// predictLayer ranks experts of targetLayer given the previous
// layer's chosen experts (prevExperts, may be nil for history/topic
// only). Candidates are every expert seen in stats for the layer,
// plus the full 0..NumExperts-1 universe when NumExperts > 0 (unseen
// experts get a small smoothed prior instead of zero). Ranking is
// Score descending, expert id ascending on ties.
func (s *indexUseStats) predictLayer(targetLayer int, prevExperts []int, topic string, opts indexPredictOptions) []indexExpertPrediction {
	if targetLayer < 0 {
		return nil
	}
	if s == nil {
		s = newIndexUseStats()
	}
	weights := opts.Weights.normalized()
	topic = indexTopicKey(topic)

	// Parse only this layer; materialize numeric history once, including
	// coactivation peers, rather than formatting keys inside the nested loop.
	prefix := "L" + strconv.Itoa(targetLayer) + ".E"
	candidates := make(map[int]bool, max(0, opts.NumExperts))
	counts := make(map[int]int64, max(0, opts.NumExperts))
	topicCounts := make(map[int]int64)
	for key, count := range s.Counts {
		if strings.HasPrefix(key, prefix) {
			if _, e, ok := parseIndexExpertKey(key); ok {
				candidates[e] = true
				counts[e] = count
			}
		}
	}
	type transitionRow struct {
		counts map[int]int64
		n      int64
	}
	rows := make([]transitionRow, 0, len(prevExperts))
	for _, p := range prevExperts {
		key := indexExpertKey(targetLayer-1, p)
		row := s.Transitions[key]
		for e := range row {
			candidates[e] = true
		}
		if n := s.Counts[key]; len(row) > 0 && n != 0 {
			rows = append(rows, transitionRow{row, n})
		}
	}
	if topic != "" {
		for key, count := range s.Topics[topic] {
			if strings.HasPrefix(key, prefix) {
				if _, e, ok := parseIndexExpertKey(key); ok {
					candidates[e] = true
					topicCounts[e] = count
				}
			}
		}
	}
	for e := 0; e < opts.NumExperts; e++ {
		candidates[e] = true
	}
	if len(candidates) == 0 {
		return nil
	}

	routings := s.LayerRoutings[targetLayer]
	if routings <= 0 {
		routings = 0
		for _, count := range counts {
			if count > routings {
				routings = count
			}
		}
	}
	topicRoutings := int64(0)
	if topic != "" {
		topicRoutings = s.TopicLayerRoutings[topic][targetLayer]
	}
	// Laplace smoothing so unseen experts are unlikely, not impossible.
	universe := opts.NumExperts
	if universe < len(candidates) {
		universe = len(candidates)
	}
	const alpha = 0.5

	preds := make([]indexExpertPrediction, 0, len(candidates))
	for e := range candidates {
		key := indexExpertKey(targetLayer, e)
		count := counts[e]
		pred := indexExpertPrediction{Layer: targetLayer, Expert: e}
		pred.History = (float64(count) + alpha) / (float64(routings) + alpha*float64(universe))

		var weighted, weightSum float64
		add := func(w, v float64, available bool) {
			if available && w > 0 {
				weighted += w * v
				weightSum += w
			}
		}
		add(weights.History, pred.History, true)

		// Transition: average P(e next | p fired) over prev experts
		// that have any transition data.
		var transSum float64
		transN := len(rows)
		for _, row := range rows {
			transSum += float64(row.counts[e]) / float64(row.n)
		}
		if transN > 0 {
			pred.Transition = transSum / float64(transN)
		}
		add(weights.Transition, pred.Transition, transN > 0)

		// Coactivation cluster: experts that usually fire alongside
		// frequent experts get pulled up with them. Weighted average
		// of companions' history rates, weighted by how often each
		// companion co-fires with e.
		if count > 0 && len(s.Coactive[key]) > 0 {
			var num, den float64
			for peer, together := range s.Coactive[key] {
				share := float64(together) / float64(count)
				if share > 1 {
					share = 1
				}
				peerRate := float64(counts[peer]) / float64(maxInt64(routings, 1))
				num += share * peerRate
				den += share
			}
			if den > 0 {
				pred.Coactive = num / den
				add(weights.Coactive, pred.Coactive, true)
			}
		}

		if topicRoutings > 0 {
			pred.Topic = float64(topicCounts[e]) / float64(topicRoutings)
			add(weights.Topic, pred.Topic, true)
		}

		if weightSum > 0 {
			pred.Score = weighted / weightSum
		}
		pred.Prob = pred.Score
		if pred.Prob > 0.99 {
			pred.Prob = 0.99
		}
		preds = append(preds, pred)
	}

	// Calibrate: exactly TopK experts will fire, so probabilities
	// should sum to TopK (capping at 0.99 may leave the sum a little
	// under; ranking is unaffected).
	if opts.TopK > 0 {
		var sum float64
		for _, p := range preds {
			sum += p.Score
		}
		if sum > 0 {
			scale := float64(opts.TopK) / sum
			for i := range preds {
				preds[i].Prob = preds[i].Score * scale
				if preds[i].Prob > 0.99 {
					preds[i].Prob = 0.99
				}
			}
		} else if universe > 0 {
			for i := range preds {
				preds[i].Prob = float64(opts.TopK) / float64(universe)
			}
		}
	}

	sort.Slice(preds, func(i, j int) bool {
		if preds[i].Score != preds[j].Score {
			return preds[i].Score > preds[j].Score
		}
		return preds[i].Expert < preds[j].Expert
	})
	if opts.TopN > 0 && len(preds) > opts.TopN {
		preds = preds[:opts.TopN]
	}
	return preds
}

// layerRoutings is the history denominator for a layer. Sidecars
// written before LayerRoutings existed fall back to the layer's most
// frequent expert count, which keeps rates within [0,1].
func (s *indexUseStats) layerRoutings(layer int) int64 {
	if n := s.LayerRoutings[layer]; n > 0 {
		return n
	}
	var max int64
	prefix := "L" + strconv.Itoa(layer) + ".E"
	for key, count := range s.Counts {
		if !strings.HasPrefix(key, prefix) {
			continue
		}
		if l, _, ok := parseIndexExpertKey(key); ok && l == layer && count > max {
			max = count
		}
	}
	return max
}

func maxInt64(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}

// --- Download decision by expected value ---

// indexEVOptions prices a speculative expert download in seconds.
// Zero fields take the defaults noted; MinProb and BudgetBytes are
// hard gates on top of the EV rule.
type indexEVOptions struct {
	BandwidthBytesPerSec float64 // <= 0 = 10 MiB/s
	StallSeconds         float64 // on-demand fetch stall avoided if it fires; <= 0 = 2s
	DeadlineSeconds      float64 // time until the expert is needed; <= 0 = no deadline
	WasteWeight          float64 // cost weight of wasted bandwidth vs stall; <= 0 = 1
	MinProb              float64 // never download below this probability
	BudgetBytes          int64   // cap on accepted bytes; <= 0 = unlimited
}

func (o indexEVOptions) normalized() indexEVOptions {
	if o.BandwidthBytesPerSec <= 0 {
		o.BandwidthBytesPerSec = 10 << 20
	}
	if o.StallSeconds <= 0 {
		o.StallSeconds = 2
	}
	if o.WasteWeight <= 0 {
		o.WasteWeight = 1
	}
	return o
}

// indexDownloadDecision is the per-expert download / don't-download
// call with its arithmetic exposed. ExpectedValue is in seconds:
// Prob*ExpectedSaving - (1-Prob)*ExpectedCost, where ExpectedSaving
// is the stall avoided if the expert fires (scaled down when the
// download cannot finish before the deadline — the bytes that did
// arrive still shorten the on-demand fetch) and ExpectedCost is the
// wasted-bandwidth time if it does not.
type indexDownloadDecision struct {
	Layer          int
	Expert         int
	Prob           float64
	Bytes          int64
	Download       bool
	ExpectedValue  float64
	ExpectedSaving float64
	ExpectedCost   float64
	Reason         string
}

// decideIndexDownloads applies the EV rule to ranked predictions.
// sizeOf returns the bytes downloading an expert would cost (its
// index entries not already cached); <= 0 means nothing to fetch.
// Decisions come back in prediction order; the budget, when set, is
// allocated greedily by EV density (EV per byte) so small likely
// experts are not crowded out by one huge one.
func decideIndexDownloads(preds []indexExpertPrediction, sizeOf func(layer, expert int) int64, opts indexEVOptions) []indexDownloadDecision {
	opts = opts.normalized()
	decisions := make([]indexDownloadDecision, len(preds))
	for i, p := range preds {
		d := indexDownloadDecision{Layer: p.Layer, Expert: p.Expert, Prob: p.Prob}
		if sizeOf != nil {
			d.Bytes = sizeOf(p.Layer, p.Expert)
		}
		switch {
		case math.IsNaN(p.Prob) || p.Prob < 0 || p.Prob > 1:
			// Impossible probability (poisoned/contributed
			// learned layer): expected cost goes negative and
			// everything looks profitable. Never download.
			d.Reason = "invalid probability"
		case d.Bytes <= 0:
			d.Reason = "no bytes to fetch (cached or unknown size)"
		case p.Prob < opts.MinProb:
			d.Reason = "below min probability"
		default:
			transfer := float64(d.Bytes) / opts.BandwidthBytesPerSec
			saving := opts.StallSeconds
			if opts.DeadlineSeconds > 0 && transfer > opts.DeadlineSeconds {
				saving *= opts.DeadlineSeconds / transfer
			}
			d.ExpectedSaving = p.Prob * saving
			d.ExpectedCost = (1 - p.Prob) * transfer * opts.WasteWeight
			d.ExpectedValue = d.ExpectedSaving - d.ExpectedCost
			if d.ExpectedValue > 0 {
				d.Download = true
				d.Reason = "expected value > 0"
			} else {
				d.Reason = "expected value <= 0"
			}
		}
		decisions[i] = d
	}
	if opts.BudgetBytes > 0 {
		order := make([]int, 0, len(decisions))
		for i, d := range decisions {
			if d.Download {
				order = append(order, i)
			}
		}
		sort.Slice(order, func(a, b int) bool {
			da, db := decisions[order[a]], decisions[order[b]]
			densityA := da.ExpectedValue / float64(da.Bytes)
			densityB := db.ExpectedValue / float64(db.Bytes)
			if densityA != densityB {
				return densityA > densityB
			}
			return da.Prob > db.Prob
		})
		var spent int64
		for _, i := range order {
			if decisions[i].Bytes > opts.BudgetBytes-spent {
				decisions[i].Download = false
				decisions[i].Reason = "over budget"
				continue
			}
			spent += decisions[i].Bytes
		}
	}
	return decisions
}

// --- Fetch plan: coalescing, ordering, budget (pure) ---

// indexWantedRange is one wanted byte range of a remote file. Priority
// orders ranges within the same heat (higher first); Heat is the
// tier. Name identifies the index entry (kept through coalescing).
type indexWantedRange struct {
	URL      string
	Start    int64
	Length   int64
	Priority int
	Heat     string
	Name     string
}

type indexUsageFetchOptions struct {
	// GapThreshold merges same-URL ranges whose gap (bytes between
	// them; negative when overlapping) is <= this. Fetching the gap
	// wastes bytes but saves a request. Negative is treated as 0
	// (merge only overlapping/touching ranges).
	GapThreshold int64
	// BudgetBytes caps total fetched bytes, waste included.
	// <= 0 means unlimited.
	BudgetBytes int64
}

// indexUsageFetchRequest is one coalesced Range request. Names are the
// entries it covers (input order by start, deduplicated). Heat and
// Priority are the maxima of the covered ranges, so a cold range
// coalesced into a critical request is fetched at critical time;
// WasteBytes is the gap bytes fetched but not wanted.
type indexUsageFetchRequest struct {
	URL        string
	Start      int64
	Length     int64
	Priority   int
	Heat       string
	Names      []string
	WasteBytes int64
}

// indexUsageFetchPlan is the result of planIndexUsageFetches. Byte totals cover
// included requests only; what the budget (or validity) excluded is
// reported separately so the caller can see the cost of the cap.
type indexUsageFetchPlan struct {
	Requests        []indexUsageFetchRequest
	TotalBytes      int64 // bytes to fetch, waste included
	UsefulBytes     int64 // wanted bytes within TotalBytes
	WasteBytes      int64 // gap bytes fetched by coalescing
	RequestCount    int   // len(Requests)
	InputRanges     int   // ranges handed in
	DroppedRequests int   // coalesced requests excluded by the budget
	DroppedRanges   int   // input ranges in dropped requests, plus invalid ranges
	DroppedBytes    int64 // bytes of budget-dropped requests
}

// planIndexUsageFetches coalesces ranges and orders them for fetching.
// It is pure: no I/O, and the input slice is not modified.
//
// Invalid ranges (empty URL, negative start, non-positive length)
// are dropped and counted. Same-URL ranges merge when the gap
// between them is <= GapThreshold. Requests sort critical > hot >
// cold, then higher Priority, then lower Start (URL/name break ties
// deterministically). The budget is a hard cap applied greedily in
// that order: a request that does not fit is dropped and smaller
// later requests may still fill the remaining budget, so one huge
// range never blocks the whole plan — check Dropped* to see if
// anything important was left out.
func planIndexUsageFetches(ranges []indexWantedRange, opts indexUsageFetchOptions) indexUsageFetchPlan {
	plan := indexUsageFetchPlan{InputRanges: len(ranges)}
	gap := opts.GapThreshold
	if gap < 0 {
		gap = 0
	}

	byURL := map[string][]indexWantedRange{}
	var urls []string
	for _, r := range ranges {
		if r.URL == "" || r.Start < 0 || r.Length <= 0 {
			plan.DroppedRanges++
			continue
		}
		if _, ok := byURL[r.URL]; !ok {
			urls = append(urls, r.URL)
		}
		byURL[r.URL] = append(byURL[r.URL], r)
	}
	sort.Strings(urls)

	type merged struct {
		req    indexUsageFetchRequest
		ranges int // input ranges covered
	}
	var all []merged
	for _, url := range urls {
		rs := byURL[url]
		sort.Slice(rs, func(i, j int) bool {
			if rs[i].Start != rs[j].Start {
				return rs[i].Start < rs[j].Start
			}
			if indexHeatRank(rs[i].Heat) != indexHeatRank(rs[j].Heat) {
				return indexHeatRank(rs[i].Heat) > indexHeatRank(rs[j].Heat)
			}
			if rs[i].Priority != rs[j].Priority {
				return rs[i].Priority > rs[j].Priority
			}
			return rs[i].Name < rs[j].Name
		})
		var cur *merged
		var curEnd, usefulEnd, useful int64
		flush := func() {
			if cur == nil {
				return
			}
			cur.req.Length = curEnd - cur.req.Start
			cur.req.WasteBytes = cur.req.Length - useful
			all = append(all, *cur)
			cur = nil
		}
		for _, r := range rs {
			end := r.Start + r.Length
			if end < r.Start { // overflow: clamp
				end = math.MaxInt64
			}
			if cur == nil || r.Start-curEnd > gap {
				flush()
				cur = &merged{req: indexUsageFetchRequest{
					URL: url, Start: r.Start, Priority: r.Priority, Heat: normalizeIndexHeat(r.Heat),
				}}
				curEnd, usefulEnd, useful = end, end, r.Length
			} else {
				if end > curEnd {
					curEnd = end
				}
				// Union length: only the part past everything
				// useful so far adds wanted bytes.
				if end > usefulEnd {
					from := r.Start
					if from < usefulEnd {
						from = usefulEnd
					}
					useful += end - from
					usefulEnd = end
				}
				if indexHeatRank(r.Heat) > indexHeatRank(cur.req.Heat) {
					cur.req.Heat = normalizeIndexHeat(r.Heat)
				}
				if r.Priority > cur.req.Priority {
					cur.req.Priority = r.Priority
				}
			}
			cur.ranges++
			if r.Name != "" && !containsString(cur.req.Names, r.Name) {
				cur.req.Names = append(cur.req.Names, r.Name)
			}
		}
		flush()
	}

	sort.Slice(all, func(i, j int) bool {
		a, b := all[i].req, all[j].req
		if indexHeatRank(a.Heat) != indexHeatRank(b.Heat) {
			return indexHeatRank(a.Heat) > indexHeatRank(b.Heat)
		}
		if a.Priority != b.Priority {
			return a.Priority > b.Priority
		}
		if a.Start != b.Start {
			return a.Start < b.Start
		}
		if a.URL != b.URL {
			return a.URL < b.URL
		}
		return firstName(a.Names) < firstName(b.Names)
	})

	var spent int64
	for _, m := range all {
		if opts.BudgetBytes > 0 && m.req.Length > opts.BudgetBytes-spent {
			plan.DroppedRequests++
			plan.DroppedRanges += m.ranges
			plan.DroppedBytes += m.req.Length
			continue
		}
		spent += m.req.Length
		plan.Requests = append(plan.Requests, m.req)
		plan.TotalBytes += m.req.Length
		plan.WasteBytes += m.req.WasteBytes
	}
	plan.UsefulBytes = plan.TotalBytes - plan.WasteBytes
	plan.RequestCount = len(plan.Requests)
	return plan
}

func containsString(xs []string, want string) bool {
	for _, x := range xs {
		if x == want {
			return true
		}
	}
	return false
}

func firstName(names []string) string {
	if len(names) == 0 {
		return ""
	}
	return names[0]
}
