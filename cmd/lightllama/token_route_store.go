package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync/atomic"
)

const tokenRouteStoreLimit = 4 << 20

var tokenRouteStoreLoaded, tokenRouteStoreSaved atomic.Int64

// Include the indexed shard identity (when available), not just an alias.
// A mutable CDN revision can change its ETag or size.
func tokenRouteStorePath(s *shardSet, cfg qwen4Config) string {
	h := sha256.New()
	fmt.Fprintf(h, "%s/%d/%d/%d/%d", filepath.Base(modelIndexPath(s.Model)), cfg.Vocab, cfg.ExpertCount, cfg.Layers, cfg.ExpertTopK)
	if s.index != nil && s.index.idx != nil {
		for _, sh := range s.index.idx.Shards {
			fmt.Fprintf(h, "\x00%s\x00%s\x00%s\x00%d", sh.File, sh.ETag, sh.LastModified, sh.ContentLength)
		}
	}
	return filepath.Join(home(), "index", hex.EncodeToString(h.Sum(nil)[:16])+".token-routes-v1.json")
}

type tokenRouteDiskRecord struct {
	Token, Prev  int
	Seen         uint8
	Last, Stable [tokenRouteLayers][]int
}
type tokenRouteDisk struct {
	Version, Vocab, Experts, Layers, TopK int
	Records                               []tokenRouteDiskRecord
}

func (p *tokenRouteHints) attachStore(path string, vocab, experts, layers, topK int) {
	if !tokenRouteHintEnabled() || !speedEnvEnabled("LIGHTLLAMA_TOKEN_ROUTE_PERSIST") {
		return
	}
	p.storeMu.Lock()
	defer p.storeMu.Unlock()
	p.storePath, p.storeVocab, p.storeExperts, p.storeLayers, p.storeTopK = path, vocab, experts, layers, topK
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, tokenRouteStoreLimit+1))
	if err != nil || len(data) > tokenRouteStoreLimit {
		return
	}
	if n, ok := p.loadTokenRouteStore(data); ok {
		tokenRouteStoreLoaded.Add(int64(n))
	}
}
func (p *tokenRouteHints) loadTokenRouteStore(data []byte) (int, bool) {
	var d tokenRouteDisk
	if len(data) > tokenRouteStoreLimit || json.Unmarshal(data, &d) != nil || d.Version != 1 || d.Vocab != p.storeVocab || d.Experts != p.storeExperts || d.Layers != p.storeLayers || d.TopK != p.storeTopK || len(d.Records) > 2*tokenRouteSlots || d.Vocab <= 0 || d.Experts <= 0 || d.Layers <= 0 || d.TopK <= 0 {
		return 0, false
	}
	var slots, backoff [tokenRouteSlots]tokenRouteEntry
	for _, r := range d.Records {
		if r.Token < 0 || r.Token >= d.Vocab || r.Prev < -2 || r.Prev >= d.Vocab || r.Seen < 1 || r.Seen > 2 {
			return 0, false
		}
		k := tokenRouteKey{r.Token, r.Prev}
		e := &slots[k.slot()]
		if r.Prev == -2 {
			e = &backoff[k.slot()]
		}
		if e.seen != 0 {
			return 0, false
		}
		for l := 0; l < tokenRouteLayers; l++ {
			if len(r.Last[l]) > d.TopK || len(r.Stable[l]) > d.TopK || (l >= d.Layers && (len(r.Last[l]) > 0 || len(r.Stable[l]) > 0)) {
				return 0, false
			}
			for _, ids := range [][]int{r.Last[l], r.Stable[l]} {
				for j, id := range ids {
					if id < 0 || id >= d.Experts {
						return 0, false
					}
					for _, old := range ids[:j] {
						if old == id {
							return 0, false
						}
					}
				}
			}
			for _, id := range r.Stable[l] {
				found := false
				for _, last := range r.Last[l] {
					if id == last {
						found = true
						break
					}
				}
				if !found || r.Seen < 2 {
					return 0, false
				}
			}
		}
		*e = tokenRouteEntry{key: k, seen: r.Seen, last: r.Last, stable: r.Stable}
	}
	p.mu.Lock()
	p.slots, p.backoff, p.dirty = slots, backoff, 0
	p.mu.Unlock()
	return len(d.Records), true
}
func (p *tokenRouteHints) flushStore() {
	p.storeMu.Lock()
	defer p.storeMu.Unlock()
	if p.storePath == "" || !speedEnvEnabled("LIGHTLLAMA_TOKEN_ROUTE_PERSIST") {
		return
	}
	p.mu.Lock()
	if p.dirty == 0 {
		p.mu.Unlock()
		return
	}
	dirty := p.dirty
	d := tokenRouteDisk{Version: 1, Vocab: p.storeVocab, Experts: p.storeExperts, Layers: p.storeLayers, TopK: p.storeTopK}
	for _, table := range []*[tokenRouteSlots]tokenRouteEntry{&p.slots, &p.backoff} {
		for i := range table {
			e := &table[i]
			if e.seen > 0 {
				d.Records = append(d.Records, tokenRouteDiskRecord{Token: e.key.token, Prev: e.key.prev, Seen: e.seen, Last: e.last, Stable: e.stable})
			}
		}
	}
	data, err := json.Marshal(d)
	p.mu.Unlock()
	if err != nil || len(data) > tokenRouteStoreLimit {
		return
	}
	if err = os.MkdirAll(filepath.Dir(p.storePath), 0700); err != nil {
		return
	}
	if err = writeFileAtomicGraceful(p.storePath, data, 0600, ".token-routes-*.tmp"); err != nil {
		return
	}
	p.mu.Lock()
	p.dirty = max(0, p.dirty-dirty)
	p.mu.Unlock()
	tokenRouteStoreSaved.Add(int64(len(d.Records)))
}
