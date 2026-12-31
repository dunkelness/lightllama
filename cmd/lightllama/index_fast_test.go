package main

import (
	"fmt"
	"math"
	"sort"
	"testing"
)

func slowIndexKey(l, e int) string { return fmt.Sprintf("L%d.E%d", l, e) }
func slowParseIndexKey(key string) (l, e int, ok bool) {
	n, err := fmt.Sscanf(key, "L%d.E%d", &l, &e)
	return l, e, err == nil && n == 2 && slowIndexKey(l, e) == key
}
func (s *indexUseStats) predictLayerBefore(targetLayer int, prevExperts []int, topic string, opts indexPredictOptions) []indexExpertPrediction {
	if targetLayer < 0 {
		return nil
	}
	if s == nil {
		s = newIndexUseStats()
	}
	weights := opts.Weights.normalized()
	topic = indexTopicKey(topic)

	candidates := map[int]bool{}
	for key := range s.Counts {
		if l, e, ok := slowParseIndexKey(key); ok && l == targetLayer {
			candidates[e] = true
		}
	}
	for _, p := range prevExperts {
		for e := range s.Transitions[slowIndexKey(targetLayer-1, p)] {
			candidates[e] = true
		}
	}
	if topic != "" {
		for key := range s.Topics[topic] {
			if l, e, ok := slowParseIndexKey(key); ok && l == targetLayer {
				candidates[e] = true
			}
		}
	}
	for e := 0; e < opts.NumExperts; e++ {
		candidates[e] = true
	}
	if len(candidates) == 0 {
		return nil
	}

	routings := s.layerRoutings(targetLayer)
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
		key := slowIndexKey(targetLayer, e)
		count := s.Counts[key]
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
		transN := 0
		for _, p := range prevExperts {
			prevKey := slowIndexKey(targetLayer-1, p)
			if len(s.Transitions[prevKey]) == 0 || s.Counts[prevKey] == 0 {
				continue
			}
			transSum += float64(s.Transitions[prevKey][e]) / float64(s.Counts[prevKey])
			transN++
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
				peerRate := float64(s.Counts[slowIndexKey(targetLayer, peer)]) / float64(maxInt64(routings, 1))
				num += share * peerRate
				den += share
			}
			if den > 0 {
				pred.Coactive = num / den
				add(weights.Coactive, pred.Coactive, true)
			}
		}

		if topicRoutings > 0 {
			pred.Topic = float64(s.Topics[topic][key]) / float64(topicRoutings)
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

func denseIndexTestStats() *indexUseStats {
	s := newIndexUseStats()
	for l := 0; l < 40; l++ {
		s.LayerRoutings[l] = 1000
		for e := 0; e < 256; e++ {
			key := indexExpertKey(l, e)
			s.Counts[key] = int64(1 + (e*7+l)%200)
			row := make(map[int]int64)
			for i := 0; i < 32; i++ {
				row[(e+i*7+1)%256] = int64(i + 1)
			}
			s.Coactive[key] = row
			s.Transitions[key] = row
		}
	}
	s.Topics["code"] = map[string]int64{"L19.E8": 9, "L19.E270": 1}
	s.TopicLayerRoutings["code"] = map[int]int64{19: 20}
	return s
}
func TestIndexFastLayerPredictionParity(t *testing.T) {
	s := denseIndexTestStats()
	s.Counts["L019.E9"] = 99999
	s.Counts["L19.E-2"] = 1
	for _, n := range []int{0, 256} {
		opts := indexPredictOptions{NumExperts: n, TopK: 8}
		a := s.predictLayer(19, []int{1, 2, 3, 4, 5, 6, 7, 8}, "code", opts)
		b := s.predictLayerBefore(19, []int{1, 2, 3, 4, 5, 6, 7, 8}, "code", opts)
		if len(a) != len(b) {
			t.Fatal("candidate mismatch")
		}
		byID := map[int]indexExpertPrediction{}
		for _, p := range b {
			byID[p.Expert] = p
		}
		for _, p := range a {
			q, ok := byID[p.Expert]
			if !ok {
				t.Fatal("missing", p.Expert)
			}
			for _, d := range []float64{p.Score - q.Score, p.Prob - q.Prob, p.History - q.History, p.Coactive - q.Coactive, p.Topic - q.Topic, p.Transition - q.Transition} {
				if math.Abs(d) > 1e-12 {
					t.Fatalf("expert %d differs %g", p.Expert, d)
				}
			}
		}
	}
}
func BenchmarkIndexFastLayerPrediction(b *testing.B) {
	s := denseIndexTestStats()
	opts := indexPredictOptions{NumExperts: 256, TopK: 8}
	prev := []int{1, 2, 3, 4, 5, 6, 7, 8}
	b.Run("before", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			s.predictLayerBefore(19, prev, "code", opts)
		}
	})
	b.Run("after", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			s.predictLayer(19, prev, "code", opts)
		}
	})
}
