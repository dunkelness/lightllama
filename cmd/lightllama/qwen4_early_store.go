package main

// Bounded local persistence for the optional draft-only predictor. The
// target model still verifies every token. Token IDs and vote counts are
// private workload-derived data; the cache is owner-readable only.
import (
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

const earlyDraftHeader = 12
const earlyDraftRecord = 12

func earlyDraftStorePath(m Model, exit, vocab, hidden, layers int) string {
	return fmt.Sprintf("%s.early-v1-%d-%d-%d-%d.bin", strings.TrimSuffix(indexMLPath(m), ".ml.json"), exit, vocab, hidden, layers)
}

func (l *earlyDraftLearner) attachStore(path string, vocab int) {
	l.storeMu.Lock()
	defer l.storeMu.Unlock()
	l.storePath, l.storeVocab = path, vocab
	f, err := os.Open(path)
	if err != nil { return }
	defer f.Close()
	const limit = earlyDraftHeader + earlyDraftRecord*earlyDraftLimit
	b, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil || len(b) > limit { return }
	l.loadStore(b, vocab)
}

func (l *earlyDraftLearner) loadStore(b []byte, vocab int) bool {
	if len(b) < earlyDraftHeader || string(b[:4]) != "LLE1" || vocab <= 0 ||
		uint64(binary.LittleEndian.Uint32(b[4:8])) != uint64(vocab) { return false }
	n := uint64(binary.LittleEndian.Uint32(b[8:12]))
	if n > earlyDraftLimit || uint64(len(b)) != earlyDraftHeader+n*earlyDraftRecord { return false }
	votes := make(map[earlyDraftKey]earlyDraftVote, int(n))
	for i := earlyDraftHeader; i < len(b); i += earlyDraftRecord {
		token := uint64(binary.LittleEndian.Uint32(b[i:i+4]))
		candidate := uint64(binary.LittleEndian.Uint32(b[i+4:i+8]))
		band, bits, total, margin := int(b[i+8]), b[i+9], int(b[i+10]), int(b[i+11])
		if token >= uint64(vocab) || candidate >= uint64(vocab) || band >= 3 || total == 0 || margin > total { return false }
		k := earlyDraftKey{int(token),band,bits}
		if _, exists := votes[k]; exists { return false }
		votes[k] = earlyDraftVote{int(candidate),total,margin}
	}
	l.mu.Lock()
	l.votes, l.dirty = votes, 0
	l.rebuildEligibleLocked()
	l.mu.Unlock()
	return true
}

func (l *earlyDraftLearner) flushStore() {
	l.storeMu.Lock()
	defer l.storeMu.Unlock()
	if l.storePath == "" || l.storeVocab <= 0 { return }
	l.mu.Lock()
	if l.dirty == 0 { l.mu.Unlock(); return }
	dirty := l.dirty
	data := make([]byte, earlyDraftHeader, earlyDraftHeader+earlyDraftRecord*len(l.votes))
	copy(data, "LLE1")
	binary.LittleEndian.PutUint32(data[4:8], uint32(l.storeVocab))
	count := uint32(0)
	for k,v := range l.votes {
		if k.token < 0 || k.token >= l.storeVocab || v.candidate < 0 || v.candidate >= l.storeVocab || k.band < 0 || k.band >= 3 || v.total <= 0 || v.total > 255 || v.margin < 0 || v.margin > v.total { continue }
		var row [earlyDraftRecord]byte
		binary.LittleEndian.PutUint32(row[:4], uint32(k.token))
		binary.LittleEndian.PutUint32(row[4:8], uint32(v.candidate))
		row[8], row[9], row[10], row[11] = byte(k.band), k.bits, byte(v.total), byte(v.margin)
		data = append(data, row[:]...)
		count++
	}
	binary.LittleEndian.PutUint32(data[8:12], count)
	l.mu.Unlock()
	if err := os.MkdirAll(filepath.Dir(l.storePath),0700); err != nil { return }
	if err := writeFileAtomicGraceful(l.storePath,data,0600,".early-*.tmp"); err != nil { return }
	l.mu.Lock()
	l.dirty -= dirty
	l.mu.Unlock()
}
