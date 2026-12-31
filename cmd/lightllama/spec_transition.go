package main

import "sync"

// A bounded, per-model draft table learns only from tokens that were
// emitted by the full target. A conflict decays confidence; two matching
// observations are needed before proposing. No sampling is replaced.
type specTransitionLearner struct {
	mu         sync.Mutex
	entries    map[[2]int]specTransition
	storeMu    sync.Mutex
	storePath  string
	storeVocab int
	dirty      uint64
}
type specTransition struct{ next, confidence int }

const specTransitionCapacity = 8192

func (l *specTransitionLearner) observe(a, b, c int) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.entries == nil {
		l.entries = make(map[[2]int]specTransition)
	}
	l.dirty++
	key := [2]int{a, b}
	e, ok := l.entries[key]
	if !ok {
		if len(l.entries) >= specTransitionCapacity {
			// Fixed memory; retain high-confidence patterns preferentially.
			scanned := 0
			for k, v := range l.entries {
				scanned++
				if v.confidence <= 1 {
					delete(l.entries, k)
					break
				}
				if scanned >= 16 {
					break
				}
			}
			if len(l.entries) >= specTransitionCapacity {
				for k := range l.entries {
					delete(l.entries, k)
					break
				}
			}
		}
		l.entries[key] = specTransition{c, 1}
	} else if e.next == c {
		e.confidence = min(8, e.confidence+1)
		l.entries[key] = e
	} else if e.confidence <= 1 {
		l.entries[key] = specTransition{c, 1}
	} else {
		e.confidence--
		l.entries[key] = e
	}
}
func (l *specTransitionLearner) draft(history []int, next, k int) []int {
	if len(history) == 0 || k < 2 {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	a, b := history[len(history)-1], next
	out := [4]int{next}
	n := 1
	for n < min(k, len(out)) {
		e, ok := l.entries[[2]int{a, b}]
		if !ok || e.confidence < 2 {
			break
		}
		out[n] = e.next
		n++
		a, b = b, e.next
	}
	if n < 2 {
		return nil
	}
	return out[:n]
}
