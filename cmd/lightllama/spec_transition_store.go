package main

import (
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

const specTransitionHeader = 12
const specTransitionRecord = 16

func specTransitionStorePath(m Model, vocab, hidden, layers int) string {
	return fmt.Sprintf("%s.transitions-v1-%d-%d-%d.bin", strings.TrimSuffix(indexMLPath(m), ".ml.json"), vocab, hidden, layers)
}
func (l *specTransitionLearner) attachStore(path string, vocab int) {
	l.storeMu.Lock()
	defer l.storeMu.Unlock()
	l.storePath, l.storeVocab = path, vocab
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	const limit = specTransitionHeader + specTransitionRecord*specTransitionCapacity
	b, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err == nil && len(b) <= limit {
		l.loadStore(b, vocab)
	}
}
func (l *specTransitionLearner) loadStore(b []byte, vocab int) bool {
	if len(b) < specTransitionHeader || string(b[:4]) != "LLT1" || vocab <= 0 || uint64(binary.LittleEndian.Uint32(b[4:8])) != uint64(vocab) {
		return false
	}
	n := uint64(binary.LittleEndian.Uint32(b[8:12]))
	if n > specTransitionCapacity || uint64(len(b)) != specTransitionHeader+n*specTransitionRecord {
		return false
	}
	entries := make(map[[2]int]specTransition, int(n))
	for i := specTransitionHeader; i < len(b); i += specTransitionRecord {
		a, bid, c, conf := binary.LittleEndian.Uint32(b[i:]), binary.LittleEndian.Uint32(b[i+4:]), binary.LittleEndian.Uint32(b[i+8:]), binary.LittleEndian.Uint32(b[i+12:])
		if uint64(a) >= uint64(vocab) || uint64(bid) >= uint64(vocab) || uint64(c) >= uint64(vocab) || conf < 1 || conf > 8 {
			return false
		}
		key := [2]int{int(a), int(bid)}
		if _, ok := entries[key]; ok {
			return false
		}
		entries[key] = specTransition{int(c), int(conf)}
	}
	l.mu.Lock()
	l.entries, l.dirty = entries, 0
	l.mu.Unlock()
	return true
}
func (l *specTransitionLearner) flushStore() {
	l.storeMu.Lock()
	defer l.storeMu.Unlock()
	if l.storePath == "" || l.storeVocab <= 0 {
		return
	}
	l.mu.Lock()
	if l.dirty == 0 {
		l.mu.Unlock()
		return
	}
	dirty := l.dirty
	data := make([]byte, specTransitionHeader, specTransitionHeader+len(l.entries)*specTransitionRecord)
	copy(data, "LLT1")
	binary.LittleEndian.PutUint32(data[4:], uint32(l.storeVocab))
	count := uint32(0)
	for k, v := range l.entries {
		if k[0] < 0 || k[0] >= l.storeVocab || k[1] < 0 || k[1] >= l.storeVocab || v.next < 0 || v.next >= l.storeVocab || v.confidence < 1 || v.confidence > 8 {
			continue
		}
		var row [specTransitionRecord]byte
		for i, val := range []int{k[0], k[1], v.next, v.confidence} {
			binary.LittleEndian.PutUint32(row[i*4:], uint32(val))
		}
		data = append(data, row[:]...)
		count++
	}
	binary.LittleEndian.PutUint32(data[8:], count)
	l.mu.Unlock()
	if err := os.MkdirAll(filepath.Dir(l.storePath), 0700); err != nil {
		return
	}
	if err := writeFileAtomicGraceful(l.storePath, data, 0600, ".transitions-*.tmp"); err != nil {
		return
	}
	l.mu.Lock()
	l.dirty -= dirty
	l.mu.Unlock()
}
