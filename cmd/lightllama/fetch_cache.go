package main

// Economical expert fetch cache: budgeted LRU over the SSD chunk cache,
// singleflight dedup, admission-controlled prefetch and byte/hit metrics.
//
// Why: cacheChunkSized (loader.go) is unbounded (a 35B MoE decode can fill
// the disk with cold experts), has no eviction order, fetches the same slice
// N times when demand and prefetch overlap, and prefetchExperts dequantizes
// what it warms. This cache fixes the economics without changing the wire
// format: same directory (home()/cache/chunks) and same sha256(key)+".bin"
// file names, so chunks already on SSD are reused, then governed by budget.
//
// Policy, cheapest first:
//   - RAM tier (budget from defaultRAMCaches, speed.go) holds demanded
//     slices hot; prefetched slices are admitted flagged, at no
//     eviction cost to demanded data (they only evict other flagged
//     entries, and are evicted first), so a correct prediction is a
//     RAM hit instead of an SSD re-read of bytes that were just in
//     RAM. A demand hit promotes and clears the flag.
//   - SSD LRU with a hard byte budget. Demand hits promote; prefetch hits
//     do not (a prediction must not look hot before it is used).
//   - Prefetch admission: a prefetch may only evict other unused prefetches,
//     never a demanded slice, and is skipped *before* any CDN traffic when
//     it cannot fit that way. Wasted prefetches are accounted in bytes.
//   - Singleflight: concurrent demand/prefetch of one key = one CDN fetch;
//     waiters are counted as deduped, not as hits or misses.
//   - Oversize slices (> budget) are served but never stored.
//
// Returned slices may be shared between waiters and the RAM tier: treat
// them as read-only (dequant does). One cache instance per directory.
//
// Wiring (fase5): cacheChunkSized (loader.go) delegates here, so every
// caller — shard.go, shard_arch.go, architecture.go, qwen4exp.go,
// deepseek41.go, glimmer.go via the arch path — gets singleflight dedup,
// the SSD LRU budget, the optional RAM tier and metrics without touching
// those files. archModel, qwen4exp and deepseek41 all have routing hooks:
// archModel uses PrefetchNextLayer, qwen4exp records routes in afterMoE
// and warms its expert/index predictors, and deepseek41's onRoute hook
// calls shardSet.prefetchNextLayer. Their architecture-specific RAM
// caches also prefetch deterministic tensors. Keep these paths explicit:
// they are not all the same cache or prediction route.

import (
	"container/list"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/dunkelness/lightllama/internal/gpu"
)

const (
	// 32 GiB SSD: the per-token working set (trunk + routed experts) of
	// the 21-35B IQ MoE aliases is several GiB and a chat prefill routes
	// a different expert set per position, so the old 8 GiB default
	// would evict still-hot slices between tokens and destroy the
	// persistent hot cache this exists to keep. LRU order (demand hits
	// promote) means eviction still takes cold experts before trunk.
	// Override with LIGHTLLAMA_CACHE_BUDGET_MB (negative = unlimited
	// apart from the disk reserve). This is a cap, not an
	// entitlement: the effective budget also folds in free disk
	// and the reserve (cache_disk.go), so a nearly full volume
	// shrinks the cache instead of being filled by it.
	defaultFetchCacheBudgetBytes = 32 << 30
	// 8 concurrent slice prefetches (was 4): a layer prediction is
	// 24+ slices and warming must finish inside one layer's compute
	// to be a hit; the CDN priority gate still bounds wire
	// concurrency and reserves slots for demand, and
	// PrefetchInflightBytes bounds queued bytes.
	defaultPrefetchConcurrent = 8
	defaultFetchCacheTouch    = time.Hour
	maxHistoryExpertsPerLayer = 64
)

type fetchCacheConfig struct {
	Dir string // default home()/cache/chunks (shared with cacheChunkSized)
	// BudgetBytes is the hard SSD budget. 0 = env/default, <0 = unlimited.
	// budgetExplicit distinguishes a computed effective budget of
	// exactly 0 (full disk: store nothing, evict to the reserve)
	// from "unset".
	BudgetBytes    int64
	budgetExplicit bool
	// MemBudgetBytes enables the RAM tier when > 0. Default 0 (off).
	MemBudgetBytes int64
	// MaxPrefetchConcurrent bounds async prefetch fetches. 0 = default 8.
	MaxPrefetchConcurrent int
	// PrefetchInflightBytes caps queued+fetching prefetch bytes (the
	// network budget: prefetch is discretionary traffic). 0 = default
	// 256 MiB, <0 = unlimited. Demand is never refused by it.
	PrefetchInflightBytes int64
	// TouchInterval throttles mtime refresh on demand hits so LRU order
	// survives restarts without a write syscall per hit. 0 = 1h, <0 = never.
	TouchInterval time.Duration
	// FetchRange pulls one CDN slice; nil = the scheduled CDN path
	// (fetchRangeParallelURLPriority, loader.go: parallel subranges,
	// demand/prefetch priority, redirect cache). Injectable for tests;
	// an injected func receives no priority signal.
	FetchRange func(rawURL string, start, length int64) ([]byte, error)
}

// fetchCacheMetrics is a point-in-time snapshot. CDNBytes is the ground
// truth for cost: bytes actually pulled from the network (leader fetches
// only; hits, deduped waiters and skipped prefetches cost 0).
type fetchCacheMetrics struct {
	Hits                 int64 `json:"hits"`      // demand served from RAM/SSD
	MemHits              int64 `json:"mem_hits"`  // subset of Hits served from RAM
	SSDHits              int64 `json:"ssd_hits"`  // subset of Hits served from the SSD chunk cache
	Misses               int64 `json:"misses"`    // demand leader fetches
	Deduped              int64 `json:"deduped"`   // waiters on an in-flight fetch
	HitBytes             int64 `json:"hit_bytes"` // demand bytes served from cache
	ServedBytes          int64 `json:"served_bytes"`
	CDNBytes             int64 `json:"cdn_bytes"` // bytes fetched from CDN (demand+prefetch)
	Errors               int64 `json:"errors"`
	Evictions            int64 `json:"evictions"`
	EvictedBytes         int64 `json:"evicted_bytes"`
	Bypassed             int64 `json:"bypassed"` // served but not stored (oversize/full of pinned)
	BypassedBytes        int64 `json:"bypassed_bytes"`
	StoreErrors          int64 `json:"store_errors"`
	PrefetchFetches      int64 `json:"prefetch_fetches"`
	PrefetchBytes        int64 `json:"prefetch_bytes"`   // CDN bytes spent prefetching
	PrefetchHits         int64 `json:"prefetch_hits"`    // already cached, zero IO
	PrefetchSkipped      int64 `json:"prefetch_skipped"` // admission refused, zero CDN
	PrefetchSkippedBytes int64 `json:"prefetch_skipped_bytes"`
	PrefetchUsed         int64 `json:"prefetch_used"` // prefetched, then demanded
	PrefetchUsedBytes    int64 `json:"prefetch_used_bytes"`
	PrefetchWasted       int64 `json:"prefetch_wasted"` // evicted before any demand
	PrefetchWastedBytes  int64 `json:"prefetch_wasted_bytes"`
	MemEvictions         int64 `json:"mem_evictions"`
	LocalHits            int64 `json:"local_hits"` // demand served from a local GGUF/.part (hybrid.go)
	LocalBytes           int64 `json:"local_bytes"`
	PrefetchLocalSkipped int64 `json:"prefetch_local_skipped"` // already in local model file: zero CDN/disk
	PrefetchLocalBytes   int64 `json:"prefetch_local_bytes"`
	PrefetchRAMAdmitted  int64 `json:"prefetch_ram_admitted"` // prefetched slices kept in RAM tier
	PrefetchRAMBytes     int64 `json:"prefetch_ram_bytes"`
	AsyncStores          int64 `json:"async_stores"`   // SSD writes moved off the demand path
	StorePending         int64 `json:"store_pending"`  // async writes in flight (snapshot)
	PredictHits          int64 `json:"predict_hits"`   // predicted experts that actually routed
	PredictTotal         int64 `json:"predict_total"`  // predicted experts scored
	PredictActual        int64 `json:"predict_actual"` // routed experts in scored layers
	// Index-predictor retention (index_wiring.go applyRetention):
	// probable-reuse slices promoted, improbable ones demoted to
	// the cold end or evicted (prefetched-unused only).
	RetentionPromoted     int64 `json:"retention_promoted"`
	RetentionDemoted      int64 `json:"retention_demoted"`
	RetentionEvicted      int64 `json:"retention_evicted"`
	RetentionEvictedBytes int64 `json:"retention_evicted_bytes"`
	PrefetchInflight      int64 `json:"prefetch_inflight_bytes"`
	// Wire-level CDN counters (loader.go cdnFetchMetrics), filled
	// on snapshot: requests actually issued, redirect hops avoided,
	// priority-gate wait, measured per-request throughput.
	CDNRequests              int64 `json:"cdn_requests"`
	CDNRedirectResolves      int64 `json:"cdn_redirect_resolves"`
	CDNRedirectCacheHits     int64 `json:"cdn_redirect_cache_hits"`
	CDNRedirectInvalidations int64 `json:"cdn_redirect_invalidations"`
	CDNMirrorFallbacks       int64 `json:"cdn_mirror_fallbacks"`
	CDNHeaderCacheHits       int64 `json:"cdn_header_cache_hits"`
	CDNGateWaitDemandMs      int64 `json:"cdn_gate_wait_demand_ms"`
	CDNGateWaitPrefetchMs    int64 `json:"cdn_gate_wait_prefetch_ms"`
	CDNThroughputBps         int64 `json:"cdn_throughput_bps"`
	Entries                  int   `json:"entries"`
	StoredBytes              int64 `json:"stored_bytes"`
	BudgetBytes              int64 `json:"budget_bytes"`
	MemEntries               int   `json:"mem_entries"`
	MemStoredBytes           int64 `json:"mem_stored_bytes"`
	MemBudgetBytes           int64 `json:"mem_budget_bytes"`
}

// HitRate is the share of demand requests that cost no CDN fetch of their
// own (cache hits + deduped waiters) over all demand requests.
func (m fetchCacheMetrics) HitRate() float64 {
	total := m.Hits + m.Misses + m.Deduped
	if total == 0 {
		return 0
	}
	return float64(m.Hits+m.Deduped) / float64(total)
}

func (m fetchCacheMetrics) String() string {
	return fmt.Sprintf("fetch_cache entries=%d stored=%d budget=%d mem_entries=%d mem_stored=%d hits=%d mem_hits=%d misses=%d deduped=%d hit_rate=%.3f hit_bytes=%d served_bytes=%d cdn_bytes=%d evictions=%d evicted_bytes=%d bypassed=%d prefetch_fetches=%d prefetch_bytes=%d prefetch_hits=%d prefetch_skipped=%d prefetch_used=%d prefetch_used_bytes=%d prefetch_wasted=%d prefetch_wasted_bytes=%d local_hits=%d local_bytes=%d prefetch_local_skipped=%d prefetch_ram_admitted=%d prefetch_ram_bytes=%d predict_hits=%d/%d errors=%d cdn_requests=%d cdn_redirect_resolves=%d cdn_redirect_cache_hits=%d cdn_header_cache_hits=%d cdn_gate_wait_demand_ms=%d cdn_gate_wait_prefetch_ms=%d cdn_throughput_bps=%d retention_promoted=%d retention_demoted=%d retention_evicted=%d retention_evicted_bytes=%d",
		m.Entries, m.StoredBytes, m.BudgetBytes, m.MemEntries, m.MemStoredBytes,
		m.Hits, m.MemHits, m.Misses, m.Deduped, m.HitRate(), m.HitBytes,
		m.ServedBytes, m.CDNBytes, m.Evictions, m.EvictedBytes, m.Bypassed,
		m.PrefetchFetches, m.PrefetchBytes, m.PrefetchHits, m.PrefetchSkipped,
		m.PrefetchUsed, m.PrefetchUsedBytes, m.PrefetchWasted,
		m.PrefetchWastedBytes, m.LocalHits, m.LocalBytes,
		m.PrefetchLocalSkipped, m.PrefetchRAMAdmitted, m.PrefetchRAMBytes,
		m.PredictHits, m.PredictTotal, m.Errors,
		m.CDNRequests, m.CDNRedirectResolves, m.CDNRedirectCacheHits,
		m.CDNHeaderCacheHits, m.CDNGateWaitDemandMs, m.CDNGateWaitPrefetchMs,
		m.CDNThroughputBps, m.RetentionPromoted, m.RetentionDemoted,
		m.RetentionEvicted, m.RetentionEvictedBytes)
}

type fetchCacheEntry struct {
	key        string
	path       string
	size       int64
	prefetched bool // admitted by prefetch, not yet proven
	used       bool // demanded at least once since admission
	ready      bool // file fully written (false while leader stores it)
	// storeDone closes when the chunk write settles (nil for
	// scanned legacy entries, which are born ready). A demand
	// that finds the entry pending with no RAM copy waits on it
	// instead of refetching bytes already fetched once.
	storeDone chan struct{}
	pins      int // readers in flight; eviction skips pinned entries
	mtime     time.Time
	elem      *list.Element
	specElem  *list.Element // same ordering as lru, only prefetched-unused
}

type fetchMemEntry struct {
 sharedPage *sharedPage
	key        string
	data       []byte
	prefetched bool // admitted by prefetch, not yet demanded: evict first
	ramOnlyPrefetch bool // no SSD copy was admitted
	elem       *list.Element
	prefetchElem *list.Element // same ordering as memLRU, only speculative entries
	gpuShadowElem *list.Element // durable host copy while GPU had verified weights
}

type fetchCall struct {
	done     chan struct{}
	data     []byte
	err      error
	prefetch bool
	local    bool // leader served from a local GGUF/.part, not the CDN
}

type expertFetchCache struct {
	cfg fetchCacheConfig

	mu        sync.Mutex
	scanned   bool
	lru       *list.List // front = coldest, back = hottest; *fetchCacheEntry
	specLRU   *list.List // prefetched-unused only, mirroring lru order
	index     map[string]*fetchCacheEntry
	stored    int64
	memLRU    *list.List // *fetchMemEntry
	memSpecLRU *list.List // speculative-only LRU; O(1) victim selection
	memGPUShadow *list.List // eligible only for demand eviction
	memIndex  map[string]*fetchMemEntry
	memStored int64
	// memPrefetched is retained as an exact accounting invariant;
	// memSpecLRU supplies O(1) victims even when it is nonzero.
	memPrefetched int
	inflight      map[string]*fetchCall
	diskReads map[*fetchCacheEntry]*sharedDiskRead
	readChunk func(string) ([]byte, error) // test seam; nil uses os.ReadFile
	// unusedPrefetchBytes is the evictable-by-prefetch total
	// (prefetched, unused, ready, unpinned), maintained on every
	// entry transition so admission is O(1) instead of an LRU scan
	// per prefetch (24+ per token against thousands of entries).
	unusedPrefetchBytes int64
	// prefetchQueued dedups PrefetchAsync while a slice waits for a
	// pool slot: without it, repeated next-layer predictions queue
	// duplicate goroutines that each wake, lock and find a hit.
	prefetchQueued map[string]bool
	// prefetchInflight is queued+fetching prefetch bytes, reserved in
	// PrefetchAsync against cfg.PrefetchInflightBytes.
	prefetchInflight int64
	metrics          fetchCacheMetrics // counters only; sizes filled on snapshot
	// Expert-only demand observations for the planner. PLE/embedding misses
	// must not mark the expert working set cold.
	expertDemandHits, expertDemandMisses int64
	predictor        *expertPredictor  // ranked router-history prediction (hybrid.go)

	sem        chan struct{}
	prefetchWG sync.WaitGroup
	// Async SSD store pool: a cold miss whose bytes are retained
	// in the RAM tier returns without waiting for the chunk write
	// (the write overlaps compute; demand hits RAM meanwhile).
	// Bounded: a full pool stores inline (backpressure), and a
	// slice not retained in RAM always stores inline, so no
	// demand can ever miss bytes that only exist in a queue.
	// LIGHTLLAMA_ASYNC_STORE=0 disables. FlushStores waits.
	asyncStore bool
	storeSem   chan struct{}
	storeWG    sync.WaitGroup
	storeChunk func(dir, path string, data []byte) error // injectable for tests
}

func newExpertFetchCache(cfg fetchCacheConfig) *expertFetchCache {
	if cfg.Dir == "" {
		cfg.Dir = filepath.Join(home(), "cache", "chunks")
	}
	if cfg.BudgetBytes == 0 && !cfg.budgetExplicit {
		cfg.BudgetBytes = defaultFetchCacheBudgetBytes
	}
	if cfg.MaxPrefetchConcurrent <= 0 {
		cfg.MaxPrefetchConcurrent = defaultPrefetchConcurrent
	}
	if cfg.PrefetchInflightBytes == 0 {
		cfg.PrefetchInflightBytes = defaultPrefetchInflightBytes
	}
	if cfg.TouchInterval == 0 {
		cfg.TouchInterval = defaultFetchCacheTouch
	}
	// cfg.FetchRange stays nil when not injected: hybridRangeFetch
	// then uses the scheduled CDN path, which needs to know whether
	// a slice is demand or speculative prefetch — a plain
	// func(url,start,length) cannot carry that signal.
	return &expertFetchCache{
		cfg:            cfg,
		lru:            list.New(),
		specLRU:        list.New(),
		index:          map[string]*fetchCacheEntry{},
		memLRU:         list.New(),
		memSpecLRU:     list.New(),
		memGPUShadow:   list.New(),
		memIndex:       map[string]*fetchMemEntry{},
		inflight:       map[string]*fetchCall{},
		prefetchQueued: map[string]bool{},
		predictor:      newExpertPredictor(),
		sem:            make(chan struct{}, cfg.MaxPrefetchConcurrent),
		asyncStore:     speedEnvEnabled("LIGHTLLAMA_ASYNC_STORE"),
		storeSem:       make(chan struct{}, 4),
		storeChunk:     writeChunkAtomic,
	}
}

func fetchCachePath(dir, key string) string {
	sum := sha256.Sum256([]byte(key))
	return filepath.Join(dir, hex.EncodeToString(sum[:])+".bin")
}

// ensureScannedLocked indexes pre-existing chunk files once, oldest mtime
// coldest, then enforces the budget. Legacy chunks count as used: they were
// demanded by the old cache, so prefetch may not evict them.
func (c *expertFetchCache) ensureScannedLocked() {
	if c.scanned {
		return
	}
	c.scanned = true
	_ = os.MkdirAll(c.cfg.Dir, 0o755)
	des, err := os.ReadDir(c.cfg.Dir)
	if err != nil {
		return
	}
	type found struct {
		path  string
		size  int64
		mtime time.Time
	}
	var files []found
	for _, de := range des {
		if de.IsDir() || !strings.HasSuffix(de.Name(), ".bin") {
			continue
		}
		if fi, err := de.Info(); err == nil && fi.Mode().IsRegular() {
			files = append(files, found{filepath.Join(c.cfg.Dir, de.Name()), fi.Size(), fi.ModTime()})
		}
	}
	sort.Slice(files, func(i, j int) bool {
		if !files[i].mtime.Equal(files[j].mtime) {
			return files[i].mtime.Before(files[j].mtime)
		}
		return files[i].path < files[j].path
	})
	for _, f := range files {
		// Key is unknown for legacy files (name is its hash); index by path
		// hash so a later demand for the real key finds it via path lookup.
		key := "\x00path:" + f.path
		e := &fetchCacheEntry{key: key, path: f.path, size: f.size, used: true, ready: true, mtime: f.mtime}
		e.elem = c.lru.PushBack(e)
		c.index[key] = e
		c.stored += f.size
	}
	c.evictLocked(0, false)
}

// lookupLocked finds an entry by key, adopting a legacy path-indexed entry
// (same file) under its real key on first demand.
func (c *expertFetchCache) lookupLocked(key string) *fetchCacheEntry {
	if e, ok := c.index[key]; ok {
		return e
	}
	path := fetchCachePath(c.cfg.Dir, key)
	if e, ok := c.index["\x00path:"+path]; ok {
		delete(c.index, e.key)
		e.key = key
		c.index[key] = e
		return e
	}
	return nil
}

// prefetchContrib is e's contribution to unusedPrefetchBytes.
func prefetchContrib(e *fetchCacheEntry) int64 {
	if e.prefetched && !e.used && e.ready && e.pins == 0 {
		return e.size
	}
	return 0
}

// adjustPrefetchContribLocked reconciles the counter after a mutation
// of e (pin/unpin, markUsed) given its contribution before.
func (c *expertFetchCache) adjustPrefetchContribLocked(e *fetchCacheEntry, before int64) {
	c.unusedPrefetchBytes += prefetchContrib(e) - before
}

func (c *expertFetchCache) removeEntryLocked(e *fetchCacheEntry, deleteFile bool) {
	// Never keep a GPU-shadow eviction hint once its durable backup is lost.
	if me:=c.memIndex[e.key]; me!=nil { c.memClearGPUShadowLocked(me) }
	c.unusedPrefetchBytes -= prefetchContrib(e)
	if cur, ok := c.index[e.key]; ok && cur == e {
		delete(c.index, e.key)
	}
	if e.elem != nil {
		c.lru.Remove(e.elem)
		e.elem = nil
	}
	if e.specElem != nil {
		c.specLRU.Remove(e.specElem)
		e.specElem = nil
	}
	c.stored -= e.size
	if deleteFile {
		_ = os.Remove(e.path) // under lock: no rename race with a refetch
	}
}

// Retention actions returned by applyRetention.
const (
	retentionNone     = ""
	retentionPromoted = "promoted"
	retentionDemoted  = "demoted"
	retentionEvicted  = "evicted"
)

// applyRetention prices one cached slice by predicted reuse
// probability (index ML predictor, index_wiring.go):
//   - probable reuse (>= 0.35): promote to the hot end of both the
//     SSD and RAM LRU, so budget eviction takes colder slices first;
//   - improbable reuse (< 0.12): demote to the cold end (next
//     eviction victim), and below 0.03 evict outright — but only
//     prefetched-and-never-demanded SSD slices and RAM copies.
//     Demanded data is never deleted on a prediction: it is demoted
//     and the normal budget LRU decides. Pinned/in-flight entries
//     are untouched.
//
// Returns the action taken and bytes evicted (SSD+RAM).
func (c *expertFetchCache) applyRetention(key string, want int64, reuseProb float64) (string, int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.ensureScannedLocked()
	action := retentionNone
	var evictedBytes int64
	if me, ok := c.memIndex[key]; ok && (want <= 0 || int64(len(me.data)) == want) {
		switch {
		case reuseProb >= 0.35:
			if me.gpuShadowElem==nil {c.memMoveLocked(me,true)}
			action = retentionPromoted
		case reuseProb < 0.03:
			if !me.prefetched {
				// Demand already proved this data useful. Prediction
				// can change rank, but cannot create a miss by itself.
				// Especially important if RAM holds the only copy.
				c.memMoveLocked(me,false)
				action = retentionDemoted
				break
			}
			c.memRemoveLocked(me)
			c.metrics.MemEvictions++
			evictedBytes += int64(len(me.data))
			action = retentionEvicted
		case reuseProb < 0.12:
			c.memMoveLocked(me,false)
			action = retentionDemoted
		}
	}
	if e := c.lookupLocked(key); e != nil && e.ready && e.pins == 0 &&
		(want <= 0 || e.size == want) {
		switch {
		case reuseProb >= 0.35:
			if e.elem != nil {
				c.lru.MoveToBack(e.elem)
			}
			if e.specElem != nil {
				c.specLRU.MoveToBack(e.specElem)
			}
			action = retentionPromoted
		case reuseProb < 0.03 && e.prefetched && !e.used:
			c.metrics.Evictions++
			c.metrics.EvictedBytes += e.size
			c.metrics.PrefetchWasted++
			c.metrics.PrefetchWastedBytes += e.size
			evictedBytes += e.size
			c.removeEntryLocked(e, true)
			action = retentionEvicted
		case reuseProb < 0.12:
			if e.elem != nil {
				c.lru.MoveToFront(e.elem)
			}
			if e.specElem != nil {
				c.specLRU.MoveToFront(e.specElem)
			}
			if action == retentionNone {
				action = retentionDemoted
			}
		}
	}
	switch action {
	case retentionPromoted:
		c.metrics.RetentionPromoted++
	case retentionDemoted:
		c.metrics.RetentionDemoted++
	case retentionEvicted:
		c.metrics.RetentionEvicted++
		c.metrics.RetentionEvictedBytes += evictedBytes
	}
	return action, evictedBytes
}

// victimLocked picks the coldest evictable entry. Unused prefetches go
// first (they are unproven); when prefetchOnly is set they are the only
// candidates, so prefetch can never evict demanded data. specLRU mirrors
// lru order among prefetched-unused entries (insertion, retention moves
// and demand promotion all maintain it, as memSpecLRU does for RAM), so
// the speculative victim is found without scanning thousands of demanded
// chunks that sit cold in front of hot-end prefetches on every eviction
// under the cache lock. The victim chosen is exactly the one the full
// LRU scan chose; if the exact unused-prefetch counter says such an
// entry exists but specLRU yields none (a construction path bypassed
// maintenance), the original full scan rescues the choice.
func (c *expertFetchCache) victimLocked(prefetchOnly bool) *fetchCacheEntry {
	for el := c.specLRU.Front(); el != nil; el = el.Next() {
		if e := el.Value.(*fetchCacheEntry); e.ready && e.pins == 0 && !e.used {
			return e
		}
	}
	if c.unusedPrefetchBytes > 0 {
		for el := c.lru.Front(); el != nil; el = el.Next() {
			if e := el.Value.(*fetchCacheEntry); e.ready && e.pins == 0 && e.prefetched && !e.used {
				return e
			}
		}
	}
	if prefetchOnly {
		return nil
	}
	for el := c.lru.Front(); el != nil; el = el.Next() {
		if e := el.Value.(*fetchCacheEntry); e.ready && e.pins == 0 {
			return e
		}
	}
	return nil
}

// evictLocked frees room for incoming bytes (0 = just enforce budget).
// Returns false when the budget cannot be met (everything pinned).
func (c *expertFetchCache) evictLocked(incoming int64, prefetchOnly bool) bool {
	if c.cfg.BudgetBytes < 0 {
		return true
	}
	for c.stored+incoming > c.cfg.BudgetBytes {
		v := c.victimLocked(prefetchOnly)
		if v == nil {
			return false
		}
		c.metrics.Evictions++
		c.metrics.EvictedBytes += v.size
		if v.prefetched && !v.used {
			c.metrics.PrefetchWasted++
			c.metrics.PrefetchWastedBytes += v.size
		}
		c.removeEntryLocked(v, true)
		// A RAM copy of an evicted slice is still valid data; keep it.
	}
	return true
}

// prefetchFitsLocked reports whether a prefetch of want bytes can be stored
// by evicting only unused prefetches. Checked before fetching so a refused
// prefetch costs zero CDN bytes.
func (c *expertFetchCache) prefetchFitsLocked(want int64) bool {
	if c.cfg.BudgetBytes < 0 {
		return true
	}
	if want > c.cfg.BudgetBytes {
		return false
	}
	return c.stored-c.unusedPrefetchBytes+want <= c.cfg.BudgetBytes
}

// A full SSD must not veto an expert prefetch if there is genuinely
// free RAM. Never evict proven or speculative RAM solely to admit a
// RAM-only download. The existing prefetch pool bounds transient bytes.
func (c *expertFetchCache) ramOnlyPrefetchFitsLocked(key string, want int64) bool {
	return strings.Contains(key, ":expert") &&
		speedEnvEnabled("LIGHTLLAMA_CDN_RAM_ONLY_PREFETCH") &&
		want > 0 && nativeResources.level.Load() == 0 &&
		want <= c.cfg.MemBudgetBytes-c.memStored
}

func (c *expertFetchCache) prefetchCanFitLocked(key string, want int64) bool {
	return c.prefetchFitsLocked(want) || c.ramOnlyPrefetchFitsLocked(key, want)
}

// memRemoveLocked drops one RAM entry, keeping counters exact.
func (c *expertFetchCache) memRemoveLocked(e *fetchMemEntry) {
	c.memClearGPUShadowLocked(e)
	if e.prefetchElem!=nil {c.memSpecLRU.Remove(e.prefetchElem);e.prefetchElem=nil}
	c.memLRU.Remove(e.elem)
	delete(c.memIndex, e.key)
	c.memStored -= int64(len(e.data))
 sharedExpertPages.hostDrop(e.sharedPage)
 e.sharedPage=nil
	if e.prefetched {
		c.memPrefetched--
		if e.ramOnlyPrefetch {
			c.metrics.PrefetchWasted++
			c.metrics.PrefetchWastedBytes += int64(len(e.data))
			cdnRAMOnlyWastedBytes.Add(int64(len(e.data)))
		}
	}
}

// memClearPrefetchedLocked marks a RAM entry demanded/proven.
func (c *expertFetchCache) memClearPrefetchedLocked(e *fetchMemEntry) {
	c.memClearGPUShadowLocked(e) // CPU demand makes this host copy useful again
	if e.prefetched {
		if e.prefetchElem!=nil {c.memSpecLRU.Remove(e.prefetchElem);e.prefetchElem=nil}
		e.prefetched = false
		c.memPrefetched--
		if e.ramOnlyPrefetch {
			c.metrics.PrefetchUsed++
			c.metrics.PrefetchUsedBytes += int64(len(e.data))
			cdnRAMOnlyUsedBytes.Add(int64(len(e.data)))
		}
	}
}

// memMoveLocked maintains the filtered LRU in exactly the same order as
// the full RAM cache. An isolated speculative entry must not make every
// unrelated demand eviction scan thousands of demanded chunks.
func (c *expertFetchCache) memMoveLocked(e *fetchMemEntry, hot bool) {
	if hot {
		c.memLRU.MoveToBack(e.elem)
		if e.prefetchElem!=nil {c.memSpecLRU.MoveToBack(e.prefetchElem)}
	} else {
		c.memLRU.MoveToFront(e.elem)
		if e.prefetchElem!=nil {c.memSpecLRU.MoveToFront(e.prefetchElem)}
	}
}

var gpuShadowHints, gpuShadowEvictedBytes, prefetchDeadlineClamps atomic.Int64

func (c *expertFetchCache) memClearGPUShadowLocked(e *fetchMemEntry) {
	if e.gpuShadowElem!=nil {
		c.memGPUShadow.Remove(e.gpuShadowElem)
		e.gpuShadowElem=nil
	}
}

// A verified GPU-resident expert is a good candidate to relinquish
// duplicated host cache bytes, but ONLY if a durable disk fallback exists.
// This is an eviction priority, not an immediate removal, pin or GPU
// lifetime promise. If Metal evicts the weights next, exact demand falls
// through the normal host/SSD/CDN path. Never mark RAM-only entries.
func (c *expertFetchCache) markGPUBacked(key string,want int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	me:=c.memIndex[key]
	if me==nil || me.prefetched || me.gpuShadowElem!=nil || int64(len(me.data))!=want {return}
 // A no-copy resident has no redundant physical host allocation to evict.
 if gpu.SharedWeightsEnabled() {
  if data:=sharedExpertPages.lookup(c,key,want);len(data)>0 && &data[0]==&me.data[0] {return}
 }
	e:=c.lookupLocked(key)
	if e==nil || !e.ready || e.size!=want {return}
	me.gpuShadowElem=c.memGPUShadow.PushBack(me)
	gpuShadowHints.Add(1)
}

// Demand evicts unused speculative entries, then verified duplicate
// GPU-backed RAM copies with durable SSD backups, then plain LRU. A
// speculative admission can NEVER evict a demanded RAM entry.
func (c *expertFetchCache) memVictimLocked(prefetchOnly bool) *fetchMemEntry {
	if el:=c.memSpecLRU.Front();el!=nil {return el.Value.(*fetchMemEntry)}
	if prefetchOnly {return nil}
	for el:=c.memGPUShadow.Front();el!=nil;el=c.memGPUShadow.Front() {
		me:=el.Value.(*fetchMemEntry)
		e:=c.lookupLocked(me.key)
		if e!=nil && e.ready && e.size==int64(len(me.data)) {
			// Cache index tracks internal removals; stat also rejects
			// a backup deleted/truncated externally since our hint.
			if info,err:=os.Stat(e.path);err==nil && info.Size()==e.size {
				return me
			}
		}
		c.memClearGPUShadowLocked(me)
	}
	if front:=c.memLRU.Front();front!=nil {return front.Value.(*fetchMemEntry)}
	return nil
}

func (c *expertFetchCache) memEvictLocked(e *fetchMemEntry) {
	if e.gpuShadowElem!=nil {gpuShadowEvictedBytes.Add(int64(len(e.data)))}
	c.memRemoveLocked(e)
	c.metrics.MemEvictions++
}

// memAdmitLocked admits a demanded slice to the RAM tier (hot end,
// flag cleared: demand proves it). Reports whether the slice is
// RAM-resident afterwards (the async-store gate in get).
func (c *expertFetchCache) memAdmitLocked(key string, data []byte) bool {
	if c.cfg.MemBudgetBytes <= 0 || int64(len(data)) > c.cfg.MemBudgetBytes {
		return false
	}
	if e, ok := c.memIndex[key]; ok {
		c.memClearPrefetchedLocked(e)
		c.memLRU.MoveToBack(e.elem)
		return true
	}
	for c.memStored+int64(len(data)) > c.cfg.MemBudgetBytes {
		v := c.memVictimLocked(false)
		if v == nil {
			return false
		}
		c.memEvictLocked(v)
	}
	e := &fetchMemEntry{key: key, data: data}
	e.elem = c.memLRU.PushBack(e)
	c.memIndex[key] = e
	c.memStored += int64(len(data))
 if gpu.SharedWeightsEnabled() && strings.Contains(key,":expert") && len(data)>=128<<10 {e.sharedPage=sharedExpertPages.hostAdd(c,key,data)}
	return true
}

// memAdmitPrefetchLocked keeps a just-fetched prefetched slice in
// RAM, flagged: the bytes are already here, so dropping them only
// to re-read the SSD chunk on demand is pure latency. It may evict
// only other flagged entries; demanded RAM data is never displaced
// by a prediction. No promotion of an existing entry. Reports
// whether the slice is RAM-resident afterwards.
func (c *expertFetchCache) memAdmitPrefetchLocked(key string, data []byte) bool {
	if c.cfg.MemBudgetBytes <= 0 || int64(len(data)) > c.cfg.MemBudgetBytes {
		return false
	}
	if _, ok := c.memIndex[key]; ok {
		return true
	}
	for c.memStored+int64(len(data)) > c.cfg.MemBudgetBytes {
		v := c.memVictimLocked(true)
		if v == nil {
			return false // RAM full of demanded data: SSD copy suffices
		}
		c.memEvictLocked(v)
	}
	e := &fetchMemEntry{key: key, data: data, prefetched: true}
	e.elem = c.memLRU.PushBack(e)
	c.memIndex[key] = e
	c.memStored += int64(len(data))
 if gpu.SharedWeightsEnabled() && strings.Contains(key,":expert") && len(data)>=128<<10 {e.sharedPage=sharedExpertPages.hostAdd(c,key,data)}
	c.memPrefetched++
	e.prefetchElem=c.memSpecLRU.PushBack(e)
	c.metrics.PrefetchRAMAdmitted++
	c.metrics.PrefetchRAMBytes += int64(len(data))
	return true
}

// markUsedLocked records a demand on an entry: promote, and credit the
// prefetch that brought it in exactly once.
func (c *expertFetchCache) markUsedLocked(e *fetchCacheEntry) {
	before := prefetchContrib(e)
	if e.prefetched && !e.used {
		c.metrics.PrefetchUsed++
		c.metrics.PrefetchUsedBytes += e.size
	}
	e.used = true
	c.adjustPrefetchContribLocked(e, before)
	if e.specElem != nil {
		c.specLRU.Remove(e.specElem)
		e.specElem = nil
	}
	if e.elem != nil {
		c.lru.MoveToBack(e.elem)
	}
}

// Get serves key from RAM/SSD or fetches and stores it. Drop-in for
// cacheChunkSized: hit reports cache service, want>0 validates slice size
// (a wrong-size cached file is deleted and refetched, never served).
func (c *expertFetchCache) Get(key string, want int64, fetch func() ([]byte, error)) ([]byte, bool, error) {
	return c.get(key, want, func() ([]byte, bool, error) {
		data, err := fetch()
		return data, false, err
	}, false)
}

// GetSourced is Get for hybrid sources: fetch reports whether the
// bytes came from a local model file (hybrid.go). Local bytes are
// served as a hit, counted as local_hits/local_bytes (never CDN),
// and NOT stored in the chunk cache — the model file already is the
// SSD copy, storing would duplicate disk for zero benefit.
func (c *expertFetchCache) GetSourced(key string, want int64, fetch func() ([]byte, bool, error)) ([]byte, bool, error) {
	return c.get(key, want, fetch, false)
}

// Has reports whether key is stored at exactly want bytes (want<=0: any
// size), without reading the slice into RAM — the resume check for
// offline prewarming, where Get on a hit would pull every already-warm
// matrix back through memory just to prove it exists. The SSD file is
// stat-verified, so an externally deleted/truncated chunk is a miss
// (and its stale index entry is dropped), never a false hit. With
// promote, a hit gets demand semantics (LRU promotion + prefetch-used
// credit): prewarmed trunk is demanded data, not a prediction. Without
// promote it is a pure read-only probe (dry-run / offline verify).
func (c *expertFetchCache) Has(key string, want int64, promote bool) bool {
	return c.has(key,want,promote,true)
}

// HasPersisted verifies a durable SSD chunk, not merely RAM residency.
// Offline prewarm must not report a RAM-only slice as usable after restart.
func (c *expertFetchCache) HasPersisted(key string, want int64, promote bool) bool {
	return c.has(key,want,promote,false)
}

func (c *expertFetchCache) has(key string, want int64, promote, allowRAM bool) bool {
	c.mu.Lock()
	c.ensureScannedLocked()
	if e, ok := c.memIndex[key]; allowRAM && ok && (want <= 0 || int64(len(e.data)) == want) {
		if promote {
			c.memClearPrefetchedLocked(e)
			c.memLRU.MoveToBack(e.elem)
			if se := c.lookupLocked(key); se != nil {
				c.markUsedLocked(se)
			}
		}
		c.mu.Unlock()
		return true
	}
	if allowRAM && gpu.SharedWeightsEnabled() && sharedExpertPages.lookup(c,key,want)!=nil {
  if promote {if se:=c.lookupLocked(key);se!=nil{c.markUsedLocked(se)}}
  c.mu.Unlock();return true
 }
 e := c.lookupLocked(key)
	if e == nil || !e.ready || (want > 0 && e.size != want) {
		c.mu.Unlock()
		return false
	}
	// Stat outside the lock (prewarm resume stats every plan item;
	// holding mu across syscalls stalls concurrent demand). The pin
	// keeps eviction from removing the entry mid-stat.
	before := prefetchContrib(e)
	e.pins++
	c.adjustPrefetchContribLocked(e, before)
	path, size := e.path, e.size
	c.mu.Unlock()
	fi, err := os.Stat(path)
	c.mu.Lock()
	defer c.mu.Unlock()
	before = prefetchContrib(e)
	e.pins--
	c.adjustPrefetchContribLocked(e, before)
	if err != nil || !fi.Mode().IsRegular() || fi.Size() != size {
		if cur := c.lookupLocked(key); cur == e {
			c.removeEntryLocked(e, false) // file gone/shrunk outside the cache
		}
		return false
	}
	if promote {
		c.markUsedLocked(e)
	}
	return true
}

// hasStored is Has without the stat verification, for EV pricing on
// the decode hot path (index_wiring.go): a stale entry only makes
// the EV gate slightly optimistic, demand fetch still validates.
func (c *expertFetchCache) hasStored(key string, want int64) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.ensureScannedLocked()
	if e, ok := c.memIndex[key]; ok && (want <= 0 || int64(len(e.data)) == want) {
		return true
	}
 if gpu.SharedWeightsEnabled() && sharedExpertPages.lookup(c,key,want)!=nil{return true}
	e := c.lookupLocked(key)
	return e != nil && e.ready && (want <= 0 || e.size == want)
}

// readResidentOnly is a speculative RAM-stage read, not a demand.
 // Never call a fetch closure or issue CDN I/O; a missing/invalid copy
 // simply lets the true router's demand path handle it later.
// sharedDiskRead deduplicates reads of the same immutable SSD entry,
 // independently of the CDN singleflight. Entries remain pinned until each
 // waiter has its bytes. Caller holds c.mu; it is held again on return.
type sharedDiskRead struct {
 done chan struct{}
 data []byte
 err error
}
func (c *expertFetchCache) readDiskLocked(e *fetchCacheEntry,demand bool)([]byte,error) {
 before:=prefetchContrib(e)
 e.pins++
 c.adjustPrefetchContribLocked(e,before)
 call:=c.diskReads[e]
 owner:=call==nil
 if owner {
  call=&sharedDiskRead{done:make(chan struct{})}
  if c.diskReads==nil {c.diskReads=make(map[*fetchCacheEntry]*sharedDiskRead)}
  c.diskReads[e]=call
 }
 reader:=c.readChunk
 if reader==nil {reader=os.ReadFile}
 path,size,key:=e.path,e.size,e.key
 c.mu.Unlock()
 endWait:=func(ioCategory){}
 if demand {endWait=ioWaitBegin()}
 if owner {
  act:=beginChunkActivity(key,size,!demand,"ssd")
  data,err:=reader(path)
  if err==nil && strings.Contains(key,":expert") && nativeResources.level.Load()==0 {data=gpu.PrepareSharedWeightBytes(data)}
  finishChunkActivity(act,"ssd",err)
  endWait(ioSSD)
  c.mu.Lock()
  call.data,call.err=data,err
  delete(c.diskReads,e)
  close(call.done)
 }else{
  <-call.done
  endWait(ioSSD)
  c.mu.Lock()
  if call.err==nil && int64(len(call.data))==size {ssdReadJoined.Add(1);ssdReadBytesAvoided.Add(size)}
 }
 before=prefetchContrib(e)
 e.pins--
 if c.lookupLocked(key)==e {c.adjustPrefetchContribLocked(e,before)}
 return call.data,call.err
}

func (c *expertFetchCache) readResidentOnly(key string, want int64) ([]byte,bool) {
	c.mu.Lock()
	c.ensureScannedLocked()
	if me := c.memIndex[key]; me != nil && (want<=0 || int64(len(me.data))==want) {
		data:=me.data
		c.mu.Unlock()
		return data,true
	}
 if gpu.SharedWeightsEnabled() {
  if data:=sharedExpertPages.lookup(c,key,want);data!=nil {c.mu.Unlock();sharedExpertHits.Add(1);sharedExpertHitBytes.Add(int64(len(data)));return data,true}
 }
	e:=c.lookupLocked(key)
	if e==nil || !e.ready || (want>0 && e.size!=want) {
		c.mu.Unlock()
		return nil,false
	}
	data,err:=c.readDiskLocked(e,false)
	valid:=err==nil && int64(len(data))==e.size && c.lookupLocked(key)==e
	// Stage and later demand can share the immutable byte slice. The
	// speculative admission policy cannot evict demanded RAM.
	if valid && nativeResources.level.Load()==0 && speedEnvEnabled("LIGHTLLAMA_SHARED_SSD_STAGE_RAM") {
		c.memAdmitPrefetchLocked(key,data)
	}
	c.mu.Unlock()
	if !valid {return nil,false}
	return data,true
}

// Prefetch warms key without demand semantics: no promotion, RAM
// admission flagged evict-first, no eviction of demanded data, and
// no CDN traffic at all when
// admission would not fit. Returns true when the slice is cached afterwards
// (already present or stored), false when admission refused it.
func (c *expertFetchCache) Prefetch(key string, want int64, fetch func() ([]byte, error)) (bool, error) {
	return c.prefetchSourced(key, want, func() ([]byte, bool, error) {
		data, err := fetch()
		return data, false, err
	})
}

// prefetchSourced is Prefetch for hybrid sources. A locally served
// slice counts as available (true) without entering the chunk cache.
func (c *expertFetchCache) prefetchSourced(key string, want int64, fetch func() ([]byte, bool, error)) (bool, error) {
	_, hit, err := c.get(key, want, fetch, true)
	if err != nil {
		return false, err
	}
	if hit {
		return true, nil // already cached, or present in the local model file
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.ensureScannedLocked()
	e := c.lookupLocked(key)
	// Ready, or async store still landing (RAM-retained meanwhile):
	// either way the slice is cached for the coming demand.
	_, ram := c.memIndex[key]
	return e != nil || ram, nil
}

// PrefetchAsync schedules Prefetch on the bounded prefetch pool. Pair with
// FlushPrefetch; never call FlushPrefetch from inside a fetch function.
func (c *expertFetchCache) PrefetchAsync(key string, want int64, fetch func() ([]byte, error)) {
	c.prefetchAsyncSourced(key, want, func() ([]byte, bool, error) {
		data, err := fetch()
		return data, false, err
	})
}

// prefetchAsyncSourced is PrefetchAsync for hybrid sources, with the
// network budget: queued+fetching prefetch bytes are reserved against
// cfg.PrefetchInflightBytes before queueing, so a burst of predictions
// cannot queue unbounded CDN traffic (or goroutines) behind the pool.
// A single slice larger than the budget still prefetches when nothing
// else is in flight (else it could never warm).
func (c *expertFetchCache) prefetchAsyncSourced(key string, want int64, fetch func() ([]byte, bool, error)) {
	// Admission/dedup pre-check before queueing: a slice already
	// cached, in flight, queued, or refused by the budget must not
	// occupy a pool slot (or a goroutine) just to rediscover that.
	// Metrics keep the same meaning as the get() path would report.
	c.mu.Lock()
	c.ensureScannedLocked()
	if _, ok := c.memIndex[key]; ok {
		c.metrics.PrefetchHits++
		c.mu.Unlock()
		return
	}
	if _, ok := c.inflight[key]; ok || c.prefetchQueued[key] {
		c.metrics.PrefetchHits++ // in flight/queued: will be cached
		c.mu.Unlock()
		return
	}
	if e := c.lookupLocked(key); e != nil && e.ready && (want <= 0 || e.size == want) {
		c.metrics.PrefetchHits++
		c.mu.Unlock()
		return
	}
	if want > 0 && (!c.prefetchCanFitLocked(key, want) ||
		(!c.prefetchFitsLocked(want) && want > c.cfg.MemBudgetBytes-c.memStored-c.prefetchInflight)) {
		c.metrics.PrefetchSkipped++
		c.metrics.PrefetchSkippedBytes += want
		c.mu.Unlock()
		return
	}
	if want > 0 && c.cfg.PrefetchInflightBytes > 0 && c.prefetchInflight > 0 &&
		c.prefetchInflight+want > c.cfg.PrefetchInflightBytes {
		c.metrics.PrefetchSkipped++
		c.metrics.PrefetchSkippedBytes += want
		c.mu.Unlock()
		return
	}
	c.prefetchQueued[key] = true
	if want > 0 {
		c.prefetchInflight += want
	}
	c.mu.Unlock()
	c.prefetchWG.Add(1)
	go func() {
		defer c.prefetchWG.Done()
		defer func() {
			if want > 0 {
				c.mu.Lock()
				c.prefetchInflight -= want
				c.mu.Unlock()
			}
		}()
		c.sem <- struct{}{}
		c.mu.Lock()
		delete(c.prefetchQueued, key) // inflight dedup takes over in get
		c.mu.Unlock()
		defer func() { <-c.sem }()
		_, _ = c.prefetchSourced(key, want, fetch)
	}()
}

// FlushPrefetch waits for scheduled prefetches and returns a metrics snapshot.
func (c *expertFetchCache) FlushPrefetch() fetchCacheMetrics {
	c.prefetchWG.Wait()
	c.FlushStores() // warmed means on SSD, not just fetched
	return c.Metrics()
}

// get is the shared demand/prefetch path. fetch reports local=true
// when the bytes came from a local model file (hybrid.go): no CDN
// accounting, no chunk-cache store (no duplicate disk).
func (c *expertFetchCache) get(key string, want int64, fetch func() ([]byte, bool, error), prefetch bool) ([]byte, bool, error) {
	expertDemand := !prefetch && strings.Contains(key, ":expert")
	retriedPrefetch := false
	if fetch == nil {
		return nil, false, fmt.Errorf("fetch cache %s: nil fetch function", key)
	}
	for {
		c.mu.Lock()
		c.ensureScannedLocked()

		// RAM tier. Prefetch presence here is a hit with zero IO and
		// no promotion; a demand hit promotes and clears the
		// prefetched flag (proven data, evicted last).
		if e, ok := c.memIndex[key]; ok {
			if want <= 0 || int64(len(e.data)) == want {
				data := e.data
				if prefetch {
					c.metrics.PrefetchHits++
					c.mu.Unlock()
					return nil, true, nil
				}
				if expertDemand && e.prefetched { expertPrefetchReadyRAM.Add(1) }
				c.memClearPrefetchedLocked(e)
				c.memLRU.MoveToBack(e.elem)
				if se := c.lookupLocked(key); se != nil {
					c.markUsedLocked(se)
				}
				c.metrics.Hits++
				if expertDemand { c.expertDemandHits++; expertPlannerHits.Add(1) }
				c.metrics.MemHits++
				c.metrics.HitBytes += int64(len(data))
				c.metrics.ServedBytes += int64(len(data))
				c.mu.Unlock()
				return data, true, nil
			}
			// Wrong size in RAM: drop it and fall through to SSD/CDN.
			c.memRemoveLocked(e)
		}

  // Metal can still own the exact host pages after fetch-cache eviction.
  if gpu.SharedWeightsEnabled() {
   if data:=sharedExpertPages.lookup(c,key,want);data!=nil {
    if prefetch {c.metrics.PrefetchHits++;c.mu.Unlock();return nil,true,nil}
    c.memAdmitLocked(key,data)
    if se:=c.lookupLocked(key);se!=nil{c.markUsedLocked(se)}
    c.metrics.Hits++;c.metrics.MemHits++
    c.metrics.HitBytes+=int64(len(data));c.metrics.ServedBytes+=int64(len(data))
    if expertDemand {c.expertDemandHits++;expertPlannerHits.Add(1)}
    sharedExpertHits.Add(1);sharedExpertHitBytes.Add(int64(len(data)))
    c.mu.Unlock();return data,true,nil
   }
  }
		// Join an in-flight fetch (demand or prefetch) instead of paying
		// for a second CDN pull of the same slice.
		if call, ok := c.inflight[key]; ok {
			c.mu.Unlock()
			endWait := func(ioCategory) {}
			if !prefetch {
				endWait = ioWaitBegin()
			}
			var prefetchWait time.Time
			if expertDemand && call.prefetch { prefetchWait = time.Now() }
			<-call.done
			if !prefetchWait.IsZero() {
				expertPrefetchLateJoins.Add(1)
				expertPrefetchLateNS.Add(int64(time.Since(prefetchWait)))
			}
			if call.local {
				endWait(ioLocal)
			} else {
				endWait(ioNetwork)
			}
			if call.err != nil {
				// Failed speculation must not turn a valid exact demand
				// into a model error. Retry once using the demand closure.
				if !prefetch && call.prefetch && !retriedPrefetch {
					retriedPrefetch = true
					continue
				}
				return nil, false, call.err
			}
			c.mu.Lock()
			if prefetch {
				c.metrics.PrefetchHits++
				c.mu.Unlock()
				return nil, true, nil
			}
			c.metrics.Deduped++
			c.metrics.ServedBytes += int64(len(call.data))
			if call.local {
				c.metrics.LocalHits++
				c.metrics.LocalBytes += int64(len(call.data))
			}
			if e := c.lookupLocked(key); e != nil {
				c.markUsedLocked(e)
			}
			c.memAdmitLocked(key, call.data)
			c.mu.Unlock()
			return call.data, call.local, nil
		}

		// Async store pending and no RAM copy (evicted meanwhile):
		// wait for the write instead of paying a second CDN pull.
		if e := c.lookupLocked(key); e != nil && !e.ready && e.storeDone != nil {
			if prefetch {
				c.metrics.PrefetchHits++ // already fetched, store landing
				c.mu.Unlock()
				return nil, true, nil
			}
			done := e.storeDone
			c.mu.Unlock()
			<-done
			continue
		}

		// SSD hit.
		if e := c.lookupLocked(key); e != nil && e.ready {
			if want > 0 && e.size != want {
				c.removeEntryLocked(e, true) // corrupt/truncated: self-heal
				c.mu.Unlock()
				continue
			}
			if prefetch {
				c.metrics.PrefetchHits++ // presence check only: zero IO
				c.mu.Unlock()
				return nil, true, nil
			}
			path, size, mtime := e.path, e.size, e.mtime
			data, err := c.readDiskLocked(e,true)
			if c.lookupLocked(key)!=e {c.mu.Unlock();continue}
			if err != nil || (want > 0 && int64(len(data)) != want) || int64(len(data)) != size {
				if cur := c.lookupLocked(key); cur == e {
					c.removeEntryLocked(e, true)
				}
				c.mu.Unlock()
				continue // refetch via CDN below
			}
			if expertDemand && e.prefetched && !e.used { expertPrefetchReadySSD.Add(1) }
			c.markUsedLocked(e)
			c.memAdmitLocked(key, data)
			c.metrics.Hits++
			if expertDemand { c.expertDemandHits++; expertPlannerHits.Add(1) }
			c.metrics.SSDHits++
			c.metrics.HitBytes += int64(len(data))
			c.metrics.ServedBytes += int64(len(data))
			touch := c.cfg.TouchInterval >= 0 && time.Since(mtime) > c.cfg.TouchInterval
			if touch {
				e.mtime = time.Now()
			}
			c.mu.Unlock()
			if touch {
				now := time.Now()
				_ = os.Chtimes(path, now, now)
			}
			return data, true, nil
		}

		// Miss. Prefetch admission is decided now, before CDN traffic.
		if prefetch && want > 0 && !c.prefetchCanFitLocked(key, want) {
			c.metrics.PrefetchSkipped++
			c.metrics.PrefetchSkippedBytes += want
			c.mu.Unlock()
			return nil, false, nil
		}
		call := &fetchCall{done: make(chan struct{}), prefetch: prefetch}
		c.inflight[key] = call
		c.mu.Unlock()
		// Shared activity (activity.go): this chunk is what top /
		// the status line name while it is fetched. Source is
		// "fetch" until the bytes land, then cdn vs local is real.
		chunkAct := beginChunkActivity(key, want, prefetch, "fetch")

		endFetchWait := func(ioCategory) {}
		if !prefetch {
			endFetchWait = ioWaitBegin()
		}
		data, local, err := fetch()
		if local {
			endFetchWait(ioLocal)
		} else {
			endFetchWait(ioNetwork)
		}
		if err == nil && want > 0 && int64(len(data)) != want {
			err = fmt.Errorf("chunk %s: fetched %d bytes, want %d", key, len(data), want)
		}
		if err==nil && strings.Contains(key,":expert") && nativeResources.level.Load()==0 {data=gpu.PrepareSharedWeightBytes(data)}
		// Disk budget: never store into the free-space reserve. The
		// slice is still served; it just is not persisted (and a
		// prefetch that cannot persist is counted skipped, since
		// warming RAM nobody asked for is pure waste). Unknown free
		// space keeps the old store-always path; a measured zero
		// (full disk) bypasses, it is not "unknown".
		diskOK := true
		if err == nil && !local {
			if reserve := diskReserveBytesFor(c.cfg.Dir); reserve > 0 {
				if free, known := diskFreeBytesKnown(c.cfg.Dir); known && free < reserve+int64(len(data)) {
					diskOK = false
				}
			}
		}

		// Reserve budget and insert a pinned placeholder before writing, so
		// concurrent readers join this call instead of reading a partial file.
		var entry *fetchCacheEntry
		retained := false // bytes kept in RAM tier (async-store gate)
		c.mu.Lock()
		if err != nil {
			c.metrics.Errors++
		} else {
			size := int64(len(data))
			if local {
				// Local model file: zero CDN, zero duplicate disk.
				if prefetch {
					c.metrics.PrefetchLocalSkipped++
					c.metrics.PrefetchLocalBytes += size
				} else {
					c.metrics.LocalHits++
					c.metrics.LocalBytes += size
					c.metrics.Hits++
					if expertDemand { c.expertDemandHits++; expertPlannerHits.Add(1) }
					c.metrics.HitBytes += size
					c.metrics.ServedBytes += size
				}
			} else {
				c.metrics.CDNBytes += size
				if prefetch {
					c.metrics.PrefetchFetches++
					c.metrics.PrefetchBytes += size
				} else {
					c.metrics.Misses++
					if expertDemand { c.expertDemandMisses++; expertPlannerMisses.Add(1) }
					recordCDNMissClass(key,size)
					c.metrics.ServedBytes += size
				}
			}
			diskAdmitted := !local && diskOK && (c.cfg.BudgetBytes < 0 || size <= c.cfg.BudgetBytes) && c.evictLocked(size, prefetch)
			switch {
			case local:
				// Already on SSD in the model file; do not copy.
			case !diskAdmitted:
				if !prefetch {
					c.metrics.Bypassed++
					c.metrics.BypassedBytes += size
				}
			default:
				entry = &fetchCacheEntry{
					key: key, path: fetchCachePath(c.cfg.Dir, key), size: size,
					prefetched: prefetch, used: !prefetch, pins: 1, mtime: time.Now(),
					storeDone: make(chan struct{}),
				}
				entry.elem = c.lru.PushBack(entry)
				if entry.prefetched && !entry.used {
					entry.specElem = c.specLRU.PushBack(entry)
				}
				c.index[key] = entry
				c.stored += size
			}
			if !prefetch {
				retained = c.memAdmitLocked(key, data)
			} else if entry != nil || local {
				// Keep the just-fetched bytes in RAM (flagged, evict-first).
				retained = c.memAdmitPrefetchLocked(key, data)
			} else if c.ramOnlyPrefetchFitsLocked(key, size) {
				retained = c.memAdmitPrefetchLocked(key, data)
				if retained {
					c.memIndex[key].ramOnlyPrefetch = true
					cdnRAMOnlyAdmittedBytes.Add(size)
				}
			}
			if prefetch && !local && entry == nil && !retained {
				c.metrics.PrefetchSkipped++
				c.metrics.PrefetchSkippedBytes += size
				// Wire transfer completed but neither tier accepted it.
				c.metrics.PrefetchWasted++
				c.metrics.PrefetchWastedBytes += size
			}
		}
		c.mu.Unlock()

		inlineStore := entry != nil && !c.storeAsync(entry, data, retained)
		// In-flight consumers need the validated bytes, not a disk
		// commit. If a retained slice falls back to inline persistence,
		// publish it before writing; async persistence already returns
		// immediately. The pinned placeholder covers RAM eviction.
		published := inlineStore && retained && err == nil
		if published {
			c.mu.Lock()
			delete(c.inflight, key)
			call.data, call.err, call.local = data, err, local
			close(call.done)
			c.mu.Unlock()
		}
		if inlineStore {
			endStoreWait := func(ioCategory) {}
			if !prefetch {
				endStoreWait = ioWaitBegin()
			}
			werr := c.storeChunk(c.cfg.Dir, entry.path, data)
			endStoreWait(ioSSD)
			c.finishStore(entry, werr)
		}

		if !published {
			c.mu.Lock()
			delete(c.inflight, key)
			call.data, call.err, call.local = data, err, local
			close(call.done)
			c.mu.Unlock()
		}
		chunkSource := "cdn"
		if local {
			chunkSource = "local"
		}
		finishChunkActivity(chunkAct, chunkSource, err)

		if err != nil {
			return nil, false, err
		}
		if prefetch {
			// hit=true only for local: available without chunk cache.
			return nil, local, nil
		}
		return data, local, nil
	}
}

// finishStore settles a chunk write: ready+unpin on success,
// drop the placeholder on failure (a later demand refetches).
func (c *expertFetchCache) finishStore(entry *fetchCacheEntry, werr error) {
	if entry.storeDone != nil {
		defer close(entry.storeDone)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if werr != nil {
		c.metrics.StoreErrors++
		c.removeEntryLocked(entry, true)
		return
	}
	entry.ready = true
	entry.pins--
	c.unusedPrefetchBytes += prefetchContrib(entry)
}

// storeAsync queues the SSD write off the demand path when the
// bytes are RAM-retained and a pool slot is free. Returns false
// when the caller must store inline.
// asyncStoreMinBytes: below this the write is cheaper than the
// goroutine/queue bookkeeping (norms, biases, router vectors).
const asyncStoreMinBytes = 256 << 10

func (c *expertFetchCache) storeAsync(entry *fetchCacheEntry, data []byte, retained bool) bool {
	if !c.asyncStore || !retained {
		return false
	}
	small := int64(len(data)) < asyncStoreMinBytes
	if small && !(len(data) >= 1024 && speedEnvEnabled("LIGHTLLAMA_CDN_ASYNC_SMALL_STORE") &&
		(strings.Contains(entry.key, ":expert") || strings.Contains(entry.key, "per_layer_token_embd"))) {
		return false
	}
	select {
	case c.storeSem <- struct{}{}:
	default:
		return false // pool full: backpressure, store inline
	}
	c.mu.Lock()
	c.metrics.AsyncStores++
	if small { cdnAsyncSmallStores.Add(1) }
	c.mu.Unlock()
	c.storeWG.Add(1)
	go func() {
		defer c.storeWG.Done()
		defer func() { <-c.storeSem }()
		chunkAct := beginChunkActivity(entry.key, entry.size, entry.prefetched, "ssd-write")
		werr := c.storeChunk(c.cfg.Dir, entry.path, data)
		finishChunkActivity(chunkAct, "ssd-write", werr)
		c.finishStore(entry, werr)
	}()
	return true
}

// FlushStores waits for queued async chunk writes. Prewarm calls
// it before verifying completeness, so its final Has/verify pass
// judges SSD presence, not a still-landing write.
func (c *expertFetchCache) FlushStores() {
	c.storeWG.Wait()
}

// storePendingKey reports an async chunk write still in flight for
// key (entry inserted, file not yet ready).
func (c *expertFetchCache) storePendingKey(key string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	e := c.lookupLocked(key)
	return e != nil && !e.ready
}

func writeChunkAtomic(dir, path string, data []byte) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".chunk-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	_, werr := tmp.Write(data)
	cerr := tmp.Close()
	if werr != nil || cerr != nil {
		_ = os.Remove(tmpName)
		if werr != nil {
			return werr
		}
		return cerr
	}
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return nil
}

// Metrics returns a snapshot, indexing the SSD directory on first use.
func (c *expertFetchCache) Metrics() fetchCacheMetrics {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.ensureScannedLocked()
	m := c.metrics
	m.StoredBytes = c.stored
	m.BudgetBytes = c.cfg.BudgetBytes
	m.MemStoredBytes = c.memStored
	m.MemBudgetBytes = c.cfg.MemBudgetBytes
	m.MemEntries = len(c.memIndex)
	m.PrefetchInflight = c.prefetchInflight
	m.StorePending = int64(len(c.storeSem))
	cdn := cdnFetchMetricsSnapshot()
	m.CDNRequests = cdn.Requests
	m.CDNRedirectResolves = cdn.RedirectResolves
	m.CDNRedirectCacheHits = cdn.RedirectCacheHits
	m.CDNRedirectInvalidations = cdn.RedirectInvalidations
	m.CDNMirrorFallbacks = cdn.MirrorFallbacks
	m.CDNHeaderCacheHits = cdn.HeaderCacheHits
	m.CDNGateWaitDemandMs = cdn.GateWaitDemandMs
	m.CDNGateWaitPrefetchMs = cdn.GateWaitPrefetchMs
	m.CDNThroughputBps = cdn.ThroughputBps
	for _, e := range c.index {
		if e.ready {
			m.Entries++
		}
	}
	return m
}

// Resize changes the SSD budget and evicts immediately when shrinking.
func (c *expertFetchCache) Resize(budgetBytes int64) fetchCacheMetrics {
	c.mu.Lock()
	c.ensureScannedLocked()
	c.cfg.BudgetBytes = budgetBytes
	c.cfg.budgetExplicit = true
	c.evictLocked(0, false)
	c.mu.Unlock()
	return c.Metrics()
}

// ResizeMem changes RAM-tier budget and evicts coldest entries
// immediately when shrinking (adaptive controller, hardware_integration.go).
func (c *expertFetchCache) ResizeMem(budgetBytes int64) fetchCacheMetrics {
	if budgetBytes < 0 {
		budgetBytes = 0
	}
	c.mu.Lock()
	c.cfg.MemBudgetBytes = budgetBytes
	for c.memStored > budgetBytes {
		v := c.memVictimLocked(false)
		if v == nil {
			break
		}
		c.memEvictLocked(v)
	}
	c.mu.Unlock()
	return c.Metrics()
}

// evictOldestBytes frees at least need bytes of coldest ready,
// unpinned chunks (unused prefetches first, then LRU order),
// keeping this instance's accounting exact. Used by `cache prune`
// and by index-save reclaim on a full disk (cache_disk.go).
// Returns bytes actually freed and files removed; pinned entries
// are never touched, so it may free less than need.
func (c *expertFetchCache) evictOldestBytes(need int64) (freed int64, removed int) {
	if need <= 0 {
		return 0, 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.ensureScannedLocked()
	for freed < need {
		v := c.victimLocked(false)
		if v == nil {
			break
		}
		c.metrics.Evictions++
		c.metrics.EvictedBytes += v.size
		if v.prefetched && !v.used {
			c.metrics.PrefetchWasted++
			c.metrics.PrefetchWastedBytes += v.size
		}
		freed += v.size
		removed++
		c.removeEntryLocked(v, true)
	}
	return freed, removed
}

// --- Expert slices and next-layer prefetch --------------------------------

// expertSliceGeometry validates one expert slice and returns its CDN range.
func expertSliceGeometry(info *GGUFInfo, t TensorInfo, expert int) (start, slice int64, err error) {
	if len(t.Dims) < 3 {
		return 0, 0, fmt.Errorf("not expert tensor %s dims %v", t.Name, t.Dims)
	}
	experts := int64(t.Dims[2])
	if experts <= 0 || int64(expert) < 0 || int64(expert) >= experts {
		return 0, 0, fmt.Errorf("%s: expert %d out of range [0,%d)", t.Name, expert, experts)
	}
	total := int64(tensorBytes(t))
	if total <= 0 {
		return 0, 0, fmt.Errorf("%s: unknown GGUF tensor type %d, cannot size expert slice", t.Name, t.Type)
	}
	if total%experts != 0 {
		return 0, 0, fmt.Errorf("%s: %d bytes not divisible by %d experts", t.Name, total, experts)
	}
	slice = total / experts
	return info.DataStart + int64(t.Offset) + int64(expert)*slice, slice, nil
}

// hybridRangeFetch is the sourced fetch for one model range: local
// GGUF/.part first (hybrid.go), CDN only for ranges the local file
// does not cover. prefetch tags speculative slices so the CDN
// priority gate (loader.go) admits them behind demand; an injected
// cfg.FetchRange (tests) bypasses scheduling entirely.
func (c *expertFetchCache) hybridRangeFetch(m Model, start, length int64, prefetch bool) func() ([]byte, bool, error) {
	return func() ([]byte, bool, error) {
		if data, ok := localModelRange(m, start, length); ok {
			return data, true, nil
		}
		if c.cfg.FetchRange != nil {
			data, err := c.cfg.FetchRange(hfURL(m), start, length)
			return data, false, err
		}
		data, err := fetchRangeParallelURLPriority(hfURL(m), start, length, prefetch)
		return data, false, err
	}
}

// FetchExpertSlice is fetchExpertSlice through the budgeted cache.
func (c *expertFetchCache) FetchExpertSlice(m Model, info *GGUFInfo, t TensorInfo, expert int) ([]byte, bool, error) {
	start, slice, err := expertSliceGeometry(info, t, expert)
	if err != nil {
		return nil, false, err
	}
	key := expertCacheKey(m, t, expert, start, slice)
	return c.GetSourced(key, slice, c.hybridRangeFetch(m, start, slice, false))
}

func expertTensorsForLayer(info *GGUFInfo, layer int) []TensorInfo {
	var out []TensorInfo
	for _, t := range info.Tensors {
		if match := expertRe.FindStringSubmatch(t.Name); match != nil && match[1] == strconv.Itoa(layer) {
			out = append(out, t)
		}
	}
	return out
}

// FetchLayerExperts raw-fetches gate/up/down for the routed experts of one
// layer in parallel through the cache (decodeFetchExperts, but budgeted
// and deduped against any prefetch already in flight).
func (c *expertFetchCache) FetchLayerExperts(m Model, info *GGUFInfo, layer int, choices []ExpertChoice) (fetchStats, error) {
	var stats fetchStats
	tensors := expertTensorsForLayer(info, layer)
	if len(tensors) == 0 {
		return stats, fmt.Errorf("no expert tensors for layer %d in mapped GGUF", layer)
	}
	type job struct {
		t      TensorInfo
		expert int
	}
	// Dedupe routed experts (a repeat must not double-fetch or
	// double-count) and issue in ascending expert order: slices
	// of one tensor are contiguous by expert, so adjacent routed
	// experts issue adjacent ranges together.
	seen := map[int]bool{}
	var experts []int
	for _, ch := range choices {
		if !seen[ch.Expert] {
			seen[ch.Expert] = true
			experts = append(experts, ch.Expert)
		}
	}
	sort.Ints(experts)
	var jobs []job
	for _, t := range tensors {
		for _, expert := range experts {
			jobs = append(jobs, job{t, expert})
		}
	}
	per := make([]fetchStats, len(jobs))
	errs := make([]error, len(jobs))
	// Bound concurrent slice fetches: top-k x gate/up/down is ~24
	// slices, each held whole in RAM while fetching; the CDN side
	// is already bounded by rangeFetchSem, this bounds goroutines
	// and transient RAM. Cache hits still overlap 8-wide.
	sem := make(chan struct{}, 8)
	var wg sync.WaitGroup
	for i, j := range jobs {
		sem <- struct{}{}
		wg.Add(1)
		go func(i int, j job) {
			defer wg.Done()
			defer func() { <-sem }()
			data, hit, err := c.FetchExpertSlice(m, info, j.t, j.expert)
			per[i].Bytes = int64(len(data))
			per[i].Slices = 1
			if hit {
				per[i].CacheHits = 1
			} else if err == nil {
				per[i].CacheMisses = 1
			}
			if err != nil {
				errs[i] = fmt.Errorf("%s expert %d: %w", j.t.Name, j.expert, err)
			}
		}(i, j)
	}
	wg.Wait()
	for i := range jobs {
		stats.add(per[i])
		if errs[i] != nil {
			return stats, errs[i]
		}
	}
	return stats, nil
}

// RecordChoices folds a layer's actual routing into the predictor
// (hybrid.go: last/prev sets, weight-aware EMA, cross-layer
// co-occurrence) and scores the pending prediction for that layer
// into predict_hits/predict_total, so prediction quality is measured
// on every real run.
func (c *expertFetchCache) RecordChoices(layer int, choices []ExpertChoice) {
	// Chat /stats expert accounting (chat_stats.go); no-op unless a
	// chat turn installed a tracker. Untruncated choices: unique /
	// routed must reflect the real route, not the predictor cap.
	noteRoutedExperts(layer, choices)
	if len(choices) > maxHistoryExpertsPerLayer {
		choices = choices[:maxHistoryExpertsPerLayer]
	}
	hits, predicted, actual, scored := c.predictor.record(layer, choices)
	if scored {
		c.mu.Lock()
		c.metrics.PredictHits += int64(hits)
		c.metrics.PredictTotal += int64(predicted)
		c.metrics.PredictActual += int64(actual)
		c.mu.Unlock()
	}
}

// PredictExperts predicts a layer's experts, ranked most-likely
// first, topK-sized. See expertPredictor.predict (hybrid.go).
func (c *expertFetchCache) PredictExperts(layer int, current []ExpertChoice) []int {
	return c.predictor.predict(layer, current, 0)
}

// predictExpertsRanked is PredictExperts with an explicit limit
// (topK + speculation extras for prefetch).
func (c *expertFetchCache) predictExpertsRanked(layer int, current []ExpertChoice, limit int) []int {
	return c.predictor.predict(layer, current, limit)
}

// PrefetchLayer schedules async warming of gate/up/down slices for the
// given experts of one layer, in the order given (ranked: most likely
// expert first, all its matrices before the next expert, so budget
// truncation drops whole speculative experts, not one matrix of
// each). Returns slices scheduled (0 when the layer has no expert
// tensors, e.g. past the last layer). Raw slices only: no dequant, no
// RAM admission, admission-controlled against the disk budget, the
// in-flight network budget, and the optional per-call budget
// (LIGHTLLAMA_PREFETCH_BUDGET_MB). Slices already in a local model
// file are skipped outright: demand will read them from SSD.
func (c *expertFetchCache) PrefetchLayer(m Model, info *GGUFInfo, layer int, experts []int) int {
	tensors := expertTensorsForLayer(info, layer)
	budget := prefetchCallBudgetBytes()
	var spent int64
	scheduled := 0
	for _, expert := range experts {
		for _, t := range tensors {
			start, slice, err := expertSliceGeometry(info, t, expert)
			if err != nil {
				continue
			}
			if localRangeAvailable(m, start, slice) {
				c.mu.Lock()
				c.metrics.PrefetchLocalSkipped++
				c.metrics.PrefetchLocalBytes += slice
				c.mu.Unlock()
				continue
			}
			if budget >= 0 && spent > 0 && spent+slice > budget {
				c.mu.Lock()
				c.metrics.PrefetchSkipped++
				c.metrics.PrefetchSkippedBytes += slice
				c.mu.Unlock()
				continue
			}
			spent += slice
			key := expertCacheKey(m, t, expert, start, slice)
			c.prefetchAsyncSourced(key, slice, c.hybridRangeFetch(m, start, slice, true))
			scheduled++
		}
	}
	return scheduled
}

// PrefetchNextLayer records this layer's routing and warms the
// predicted experts of layer+1 while the current layer computes.
// Prediction is ranked (hybrid.go) and includes
// LIGHTLLAMA_PREFETCH_EXTRA speculative experts beyond topK,
// scheduled last. Returns the predicted experts and slices scheduled.
func (c *expertFetchCache) PrefetchNextLayer(m Model, info *GGUFInfo, layer int, choices []ExpertChoice) ([]int, int) {
	c.RecordChoices(layer, choices)
	limit := len(choices) + prefetchExtraExperts()
	predicted := c.predictExpertsRanked(layer+1, choices, limit)
	if !prefetchEnabled() {
		return predicted, 0
	}
	c.predictor.notePrediction(layer+1, predicted)
	return predicted, c.PrefetchLayer(m, info, layer+1, predicted)
}

// --- Shard-aware next-layer prefetch ----------------------------------------

// prefetchNextLayer is PrefetchNextLayer for a split model: gate/up/down
// of layer+1 may live in different shards, so each slice is keyed and
// ranged against its owning shard exactly as shardSet.fetchExpertSlice
// does — a prefetched slice is therefore a demand hit, never a duplicate
// under a merged-view key. Returns slices scheduled.
func (s *shardSet) prefetchNextLayer(layer int, choices []ExpertChoice) int {
	return s.prefetchNextLayerPlan(layer,choices,nil)
}

// One plan owns both speculative CDN requests and local RAM staging.
// The optional consumer may read only RAM/SSD/local bytes for these IDs.
var expertQuietWarmPlans atomic.Int64

func (s *shardSet) prefetchNextLayerPlan(layer int, choices []ExpertChoice, stage func(int,[]int),decode ...bool) int {
	started:=time.Now(); defer func(){expertPlanCalls.Add(1);expertPlanNS.Add(int64(time.Since(started)))}()
	c := defaultExpertFetchCache()
	recordStart:=time.Now()
	c.RecordChoices(layer, choices)
	// Persistent index learners record every routing even when
	// prefetch is off: learning is cheap, speculative bytes are
	// the gated part. This is the single prediction route (see
	// index_wiring.go header): one ML learner (index ML, or the
	// opt-in mlPredictor replacing it), usage/learned/deep-count
	// evidence, one EV gate, one retention pass. The
	// mlpredictor_plan/deep plan EV+retention adapters are
	// experimental and deliberately not called here.
	s.recordIndexChoices(layer, choices)
	expertPlanRecordNS.Add(int64(time.Since(recordStart)))
	if !prefetchEnabled() {
		return 0
	}
	predictStart:=time.Now()
	fast:=false
	if len(decode)>0 && decode[0] && s.index!=nil && speedEnvEnabled("LIGHTLLAMA_METAL_WARM_PLAN") {
		if d:=activeGPUDispatcher.Load();d!=nil && d.moeSupported() {
			c.mu.Lock();hits,misses:=c.expertDemandHits,c.expertDemandMisses;c.mu.Unlock()
			fast=s.index.fastWarmPlan(layer,hits,misses)
		}
	}
	extra := prefetchExtraExperts()
	// Learn whether lower-ranked guesses pay off. A weak marginal
	// rank gets no extra speculative CDN work; never change true topK.
	if !fast && speedEnvEnabled("LIGHTLLAMA_ADAPTIVE_PREDICTION") {
		ps := c.predictor.statsSnapshot()
		for extra>0 {
			rank:=len(choices)+extra-1
			if rank>=len(ps.RankTotal) || ps.RankTotal[rank]<32 || float64(ps.RankHits[rank])/float64(ps.RankTotal[rank])>=0.25 { break }
			extra--
		}
		if nativeResources.level.Load()>0 { extra=0 }
	}
 if fast && s.index.quietWarmPlan(layer) {
  // Cheap warm-cache mode: preserve every training observation and
  // periodically probe the normal ranker. Actual demand never waits
  // for optional staging or downloads to be scheduled.
  expertPlanFast.Add(1)
  expertQuietWarmPlans.Add(1)
  expertPlanPredictNS.Add(int64(time.Since(predictStart)))
  return 0
 }
	if fast {extra=0;expertPlanFast.Add(1)}
	limit := len(choices) + extra
	global := c.predictExpertsRanked(layer+1, choices, limit)
	predicted := global
	if s.index != nil && !fast {
		// Index is the principal predictor: the one ML learner +
		// usage stats + learned layer (+ opt-in deep dense counts),
		// blended with the global ranking, then EV-gated on exact
		// index byte costs and retention-priced.
		if preds := s.predictNextExperts(layer, choices, limit, global); preds != nil {
			s.applyIndexRetention(layer+1, preds)
			predicted = s.evFilterExperts(layer+1, preds, len(choices))
		} else {
			predicted = nil // no evidence anywhere: cold suppression
		}
	}
	c.predictor.notePrediction(layer+1, predicted)
	expertPlanPredictNS.Add(int64(time.Since(predictStart)))
	scheduleStart:=time.Now()
	defer func(){expertPlanScheduleNS.Add(int64(time.Since(scheduleStart)))}()
	if len(decode)>0 && decode[0] {predicted=s.filterResidentExpertForecast(layer+1,predicted)}
	if stage!=nil && len(predicted)>0 {
		stageIDs:=predicted
		if fast {stageIDs=stageIDs[:min(2,len(stageIDs))]}
		stage(layer+1,stageIDs)
	}
	budget:=prefetchCallBudgetBytes()
	// Record routing and stage local weights first. If real demand is
	// already queued on the CDN gate, do not add more speculative
	// network work, even on a cold/non-Metal route. The next layer
	// re-evaluates congestion; exact router/demand are unchanged.
	if fast || speedEnvEnabled("LIGHTLLAMA_ADAPTIVE_PREDICTION") {
		_,waiting:=globalCDNGate.Load().load()
		if waiting>0 {return 0}
	}
	if fast {
		if budget<0 || budget>2<<20 {budget=2<<20}
	}
	scheduled,_:=s.schedulePredictedExperts(layer+1,predicted,budget)
	return scheduled
}

// Keep the GPU lock out of the SSD/RAM cache critical section: the
// existing residency filter returns a snapshot, then we label only the
// experts skipped by that snapshot. All keys use the exact tensor geometry
// and namespace used by normal demand (including split/fused tensor files).
func (s *shardSet) filterResidentExpertForecast(layer int, ids []int) []int {
	out:=filterGPUResidentPredictions(s.gpuNamespace.Load(),layer,ids)
	if len(out)==len(ids) || !speedEnvEnabled("LIGHTLLAMA_CACHE_COORDINATION") {return out}
	c:=defaultExpertFetchCache()
	for _,id:=range ids {
		keep:=false
		for _,next:=range out {if next==id {keep=true;break}}
		if keep {continue}
		for _,part:=range []string{"gate","up","down","gate_up"} {
			name:=fmt.Sprintf("blk.%d.ffn_%s_exps.weight",layer,part)
			sm,t,start,size,ok:=s.indexExpertSliceRange(name,id)
			if !ok {
				st,found:=s.tensor(name)
				if !found {continue}
				sm,t=s.shardModel(st.Shard),st.Tensor
				var err error
				start,size,err=expertSliceGeometry(s.Shards[st.Shard],t,id)
				if err!=nil {continue}
			}
			c.markGPUBacked(expertCacheKey(sm,t,id,start,size),size)
		}
	}
	return out
}

// Same geometry, cache deduplication and demand-priority pool for every
// prediction horizon. The caller budgets speculative bytes across targets.
func (s *shardSet) schedulePredictedExperts(target int,predicted []int,budget int64)(int,int64) {
	c:=defaultExpertFetchCache()
	// Ranked experts outer, matrices inner (see PrefetchLayer):
	// budget truncation drops whole speculative experts first, and
	// slices already in a local shard file are skipped.
	type sliceRef struct {
		sm    Model
		t     TensorInfo
		shard int
	}
	parts := map[string]sliceRef{}
	for _, part := range []string{"gate", "up", "down"} {
		name := fmt.Sprintf("blk.%d.ffn_%s_exps.weight", target, part)
		st, ok := s.tensor(name)
		if !ok {
			continue // dense layer or past the last layer
		}
		// Geometry depends on the expert; resolved per expert below
		// against the owning shard's header.
		parts[part] = sliceRef{sm: s.shardModel(st.Shard), t: st.Tensor, shard: st.Shard}
	}
	local:=make(localRangeSnapshot)
	var spent int64
	scheduled := 0
	type missingSlice struct { ref sliceRef; key string; start,size int64 }
	for _, expert := range predicted {
		var missing []missingSlice
		var cost int64
		for _, part := range []string{"gate","up","down"} {
			ref,ok:=parts[part]
			if !ok { continue }
			start,slice,err:=expertSliceGeometry(s.Shards[ref.shard],ref.t,expert)
			if ism,it,istart,islice,iok:=s.indexExpertSliceRange(fmt.Sprintf("blk.%d.ffn_%s_exps.weight",target,part),expert);iok {
				ref.sm,ref.t,start,slice,err=ism,it,istart,islice,nil
			}
			if err!=nil { continue }
			key:=expertCacheKey(ref.sm,ref.t,expert,start,slice)
			if c.hasStored(key,slice) {continue} // known cached, no filesystem scan
			if local.available(ref.sm,start,slice) {
				c.mu.Lock()
				c.metrics.PrefetchLocalSkipped++
				c.metrics.PrefetchLocalBytes+=slice
				c.mu.Unlock()
				continue
			}
			c.mu.Lock(); pending:=c.prefetchQueued[key] || c.inflight[key]!=nil; c.mu.Unlock()
			if pending { continue }
			missing=append(missing,missingSlice{ref,key,start,slice})
			cost+=slice
		}
		// Commit the whole missing expert to this call's budget or
		// skip it: no arbitrary half-expert due to the byte ceiling.
		if budget>=0 && cost>budget-spent {
			c.mu.Lock()
			c.metrics.PrefetchSkipped+=int64(len(missing))
			c.metrics.PrefetchSkippedBytes+=cost
			c.mu.Unlock()
			continue
		}
		spent+=cost
		for _, part:=range missing {
			c.prefetchAsyncSourced(part.key,part.size,c.hybridRangeFetch(part.ref.sm,part.start,part.size,true))
			scheduled++
		}
	}
	return scheduled,spent
}

func (s *shardSet) prefetchLookahead(plans []lookaheadForecast, stage func(int,[]int),remaining int64,decode bool) int64 {
	if len(plans)==0 || nativeResources.level.Load()!=0 || !prefetchEnabled() {return 0}
	// Keep shadow learning/quality measurements, but skip far staging on
	// warm fast-plan layers; next-layer demand remains authoritative.
	if decode && s.index != nil && speedEnvEnabled("LIGHTLLAMA_METAL_WARM_PLAN") &&
		s.index.skipWarmFarPlan(plans[0].target-plans[0].distance) {
		expertFarWarmSkipped.Add(1)
		return 0
	}
	budget:=min(int64(24<<20),remaining)
	if b:=prefetchCallBudgetBytes();b>=0 {budget=min(budget,b/4)}
	initial:=budget
	for _,p:=range plans {
		if nativeResources.level.Load()!=0 {break}
		ids:=p.ids
		if decode {ids=s.filterResidentExpertForecast(p.target,ids)}
		if len(ids)==0 {continue}
		if stage!=nil {stage(p.target,ids)}
		// Far speculation must not compete with queued real demand.
		_,waiting:=globalCDNGate.Load().load()
		if waiting>0 || budget<=0 {continue}
		planBudget:=budget
		if speedEnvEnabled("LIGHTLLAMA_PREFETCH_TIME_BUDGET") && p.deadlineNS>0 {
			inflight,_:=globalCDNGate.Load().load()
			planBudget=deadlinePrefetchBytes(budget,p.deadlineNS-time.Now().UnixNano(),globalCDNThroughput.snapshot(),inflight)
			if planBudget<budget {prefetchDeadlineClamps.Add(1)}
		}
		if planBudget<=0 {continue}
		n,spent:=s.schedulePredictedExperts(p.target,ids,planBudget)
		budget-=spent
		lookaheadScheduled[p.distance].Add(int64(n))
	}
	return initial-budget
}

// --- Process-wide default ---------------------------------------------------

// One cache per chunk directory, not one per process: LIGHTLLAMA_HOME can
// change between calls in tests, and two directories must never share an
// index (entries are keyed by file path under their own dir). In
// production home() is fixed, so this is still a single shared cache.
var (
	defaultFetchCachesMu sync.Mutex
	defaultFetchCaches   = map[string]*expertFetchCache{}
)

func fetchCacheEnvMB(name string, fallback int64) int64 {
	if v := strings.TrimSpace(os.Getenv(name)); v != "" {
		if n, err := strconv.ParseInt(v, 10, 64); err == nil {
			return n << 20
		}
	}
	return fallback
}

// existingDefaultFetchCache returns the shared cache for dir only
// if this process already built one; prune/reclaim use it to keep
// accounting exact without forcing a scan (and its budget
// eviction) as a side effect of an unrelated save.
func existingDefaultFetchCache(dir string) *expertFetchCache {
	defaultFetchCachesMu.Lock()
	defer defaultFetchCachesMu.Unlock()
	return defaultFetchCaches[dir]
}

// defaultExpertFetchCache returns the shared cache for the current
// home()/cache/chunks, building it from the environment on first use:
// LIGHTLLAMA_CACHE_BUDGET_MB (SSD cap, default 32768; negative =
// unlimited apart from the disk reserve). The enforced budget is
// the effective one: cap folded with stored bytes, free disk and
// LIGHTLLAMA_DISK_RESERVE_MB (cache_disk.go), so scan-time eviction
// restores the reserve on a nearly full volume instead of the
// cache keeping a 32 GiB entitlement it cannot honour.
// LIGHTLLAMA_EXPERT_RAM_CACHE_MB (RAM tier; default RAM-adaptive —
// 2048 MiB on 16 GB Apple Silicon so the lm-head + hot slices stay
// resident, 0 elsewhere; set it at or above the per-token working
// set or LRU thrashes uselessly, 0/-1 = off),
// LIGHTLLAMA_PREFETCH_CONCURRENT (default 8),
// LIGHTLLAMA_PREFETCH_INFLIGHT_MB (network budget for queued+fetching
// prefetch, default 256; <=0 = unlimited),
// LIGHTLLAMA_EXPERT_TRACE_PRIOR (seed the expert predictor from a
// previous run's router trace; hybrid.go).
func defaultExpertFetchCache() *expertFetchCache {
	dir := filepath.Join(home(), "cache", "chunks")
	defaultFetchCachesMu.Lock()
	defer defaultFetchCachesMu.Unlock()
	if c, ok := defaultFetchCaches[dir]; ok {
		return c
	}
	stored, _ := chunkBytesOnDisk(dir)
	free, freeKnown := diskFreeBytesKnown(dir)
	cfg := fetchCacheConfig{
		Dir: dir,
		BudgetBytes: effectiveCacheBudgetBytes(configuredCacheBudgetBytes(),
			stored, free, freeKnown, diskReserveBytesFor(dir)),
		budgetExplicit:        true,
		MemBudgetBytes:        fetchCacheEnvMB("LIGHTLLAMA_EXPERT_RAM_CACHE_MB", defaultRAMCaches().FetchMB<<20),
		PrefetchInflightBytes: hybridEnvMB("LIGHTLLAMA_PREFETCH_INFLIGHT_MB", defaultPrefetchInflightBytes),
	}
	if v := strings.TrimSpace(os.Getenv("LIGHTLLAMA_PREFETCH_CONCURRENT")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			cfg.MaxPrefetchConcurrent = n
		}
	}
	c := newExpertFetchCache(cfg)
	if prior := strings.TrimSpace(os.Getenv("LIGHTLLAMA_EXPERT_TRACE_PRIOR")); prior != "" {
		c.predictor.seedFromTrace(prior, 20000)
	}
	defaultFetchCaches[dir] = c
	startAdaptiveRAMCache(c)
	return c
}

// cachedChunkBudgeted is the drop-in replacement for cacheChunkSized.
func cachedChunkBudgeted(key string, want int64, fetch func() ([]byte, error)) ([]byte, bool, error) {
	return defaultExpertFetchCache().Get(key, want, fetch)
}

// recordLocalDemand counts a demand served straight from a local
// model file outside the chunk cache (fetchModelChunk, local_gguf.go),
// so local_bytes is the whole local-served total, not just the
// sourced-cache subset.
func (c *expertFetchCache) recordLocalDemand(n int64) {
	c.mu.Lock()
	c.metrics.LocalHits++
	c.metrics.LocalBytes += n
	c.metrics.Hits++
	c.metrics.HitBytes += n
	c.metrics.ServedBytes += n
	c.mu.Unlock()
}

// cachedChunkModelRange is cacheChunkSized for a model file range,
// hybrid-sourced: local GGUF/.part first, CDN only for missing ranges,
// local bytes never duplicated into the chunk cache (hybrid.go).
func cachedChunkModelRange(key string, m Model, start, length int64) ([]byte, bool, error) {
	c := defaultExpertFetchCache()
	return c.GetSourced(key, length, func() ([]byte, bool, error) {
		return fetchModelRangeSourced(m, start, length)
	})
}

func expertFetchCacheMetrics() fetchCacheMetrics {
	return defaultExpertFetchCache().Metrics()
}

// Token-first hints exist before layer zero. Limit each speculative request
// independently of the layer-lookahead planner; actual cache keys and
// demand-priority fetch scheduler are shared. Never fetch the full tensor.
func (s *shardSet) prefetchTokenRouteHints(hints [tokenRouteLayers][]int) int64 {
 if !prefetchEnabled()||nativeResources.level.Load()!=0{return 0}
 budget:=int64(2<<20)
 if b:=prefetchCallBudgetBytes();b>=0{budget=min(budget,b/4)}
 initial:=budget
 for l:=2;l<len(hints)&&budget>0;l++ {
  if nativeResources.level.Load()!=0 {break}
  inflight,waiting:=globalCDNGate.Load().load()
  if waiting>0 || inflight>0 {break}
  if len(hints[l])==0 {continue}
  ids:=s.filterResidentExpertForecast(l,hints[l])
  if len(ids)==0 {continue}
  _,spent:=s.schedulePredictedExperts(l,ids,budget)
  budget-=spent
 }
 return initial-budget
}
