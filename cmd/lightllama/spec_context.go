package main

import (
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

// A longer exact token context can be useful after a single previous
// generation. Only emitted tokens are recorded (never the prompt).
// A draft is not a cached answer and every token uses the target sampler.
type specContextLearner struct {
	mu      sync.Mutex
	entries map[[4]int]specTransition
	storeMu sync.Mutex
	path    string
	vocab   int
	dirty   uint64
}

const specContextLimit = 8192

func (l *specContextLearner) observe(history []int, next int) {
	if len(history) < 4 {
		return
	}
	key := [4]int(history[len(history)-4:])
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.entries == nil {
		l.entries = make(map[[4]int]specTransition)
	}
	v, ok := l.entries[key]
	if !ok {
		if len(l.entries) >= specContextLimit {
			for k := range l.entries {
				delete(l.entries, k)
				break
			}
		}
		v = specTransition{next, 1}
	} else if v.next == next {
		v.confidence = min(8, v.confidence+1)
	} else if v.confidence <= 1 {
		v = specTransition{next, 0}
	} else {
		v.confidence--
	}
	l.entries[key] = v
	l.dirty++
}
func (l *specContextLearner) draft(history []int, next, k int) []int {
	if len(history) < 3 || k < 2 {
		return nil
	}
	key := [4]int{history[len(history)-3], history[len(history)-2], history[len(history)-1], next}
	l.mu.Lock()
	defer l.mu.Unlock()
	out := [4]int{next}
	n := 1
	weak := false
	for n < min(k, len(out)) {
		v, ok := l.entries[key]
		if !ok || v.confidence < 1 {
			break
		}
		if v.confidence == 1 {
			weak = true
		}
		out[n] = v.next
		n++
		key = [4]int{key[1], key[2], key[3], v.next}
	}
	// Single observations need a longer chain to amortize verification.
	if n < 2 || (weak && n < 3) {
		return nil
	}
	return out[:n]
}
func specContextPath(m Model, vocab, hidden, layers int) string {
	return fmt.Sprintf("%s.context-draft-v1-%d-%d-%d.bin", strings.TrimSuffix(indexMLPath(m), ".ml.json"), vocab, hidden, layers)
}
func (l *specContextLearner) attach(path string, vocab int) {
	l.storeMu.Lock()
	defer l.storeMu.Unlock()
	l.path, l.vocab = path, vocab
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	const limit = 12 + 24*specContextLimit
	data, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil || len(data) > limit {
		return
	}
	l.load(data, vocab)
}
func (l *specContextLearner) load(data []byte, vocab int) bool {
	if len(data) < 12 || string(data[:4]) != "LLC1" || vocab <= 0 || uint64(binary.LittleEndian.Uint32(data[4:])) != uint64(vocab) {
		return false
	}
	n := uint64(binary.LittleEndian.Uint32(data[8:]))
	if n > specContextLimit || uint64(len(data)) != 12+n*24 {
		return false
	}
	entries := make(map[[4]int]specTransition, int(n))
	for i := 12; i < len(data); i += 24 {
		var vals [6]int
		for j := 0; j < 6; j++ {
			v := binary.LittleEndian.Uint32(data[i+4*j:])
			if j < 5 && uint64(v) >= uint64(vocab) || j == 5 && v > 8 {
				return false
			}
			vals[j] = int(v)
		}
		key := [4]int(vals[:4])
		if _, ok := entries[key]; ok {
			return false
		}
		entries[key] = specTransition{vals[4], vals[5]}
	}
	l.mu.Lock()
	l.entries, l.dirty = entries, 0
	l.mu.Unlock()
	return true
}
func (l *specContextLearner) flush() {
	l.storeMu.Lock()
	defer l.storeMu.Unlock()
	if l.path == "" || l.vocab <= 0 {
		return
	}
	l.mu.Lock()
	if l.dirty == 0 {
		l.mu.Unlock()
		return
	}
	dirty := l.dirty
	data := make([]byte, 12, 12+24*len(l.entries))
	copy(data, "LLC1")
	binary.LittleEndian.PutUint32(data[4:], uint32(l.vocab))
	n := uint32(0)
	for k, v := range l.entries {
		vals := [6]int{k[0], k[1], k[2], k[3], v.next, v.confidence}
		valid := true
		for j, x := range vals {
			if x < 0 || (j < 5 && x >= l.vocab) || (j == 5 && x > 8) {
				valid = false
				break
			}
		}
		if !valid {
			continue
		}
		var row [24]byte
		for j, x := range vals {
			binary.LittleEndian.PutUint32(row[j*4:], uint32(x))
		}
		data = append(data, row[:]...)
		n++
	}
	binary.LittleEndian.PutUint32(data[8:], n)
	l.mu.Unlock()
	if os.MkdirAll(filepath.Dir(l.path), 0700) != nil {
		return
	}
	if writeFileAtomicGraceful(l.path, data, 0600, ".context-draft-*.tmp") != nil {
		return
	}
	l.mu.Lock()
	l.dirty -= dirty
	l.mu.Unlock()
}
