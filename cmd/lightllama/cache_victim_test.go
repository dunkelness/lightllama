package main

import (
	"fmt"
	"testing"
)

// victimLocked semantics must not change with the no-unused-prefetch
// fast path: coldest ready unpinned wins for demand, unused
// prefetches win over colder demanded data, prefetchOnly never
// takes demanded data, pinned/not-ready are skipped.
func TestVictimLockedSemantics(t *testing.T) {
	c := testFetchCache(t, 1<<30, 0)
	add := func(key string, prefetched, used, ready bool, pins int) *fetchCacheEntry {
		e := &fetchCacheEntry{key: key, size: 100, prefetched: prefetched,
			used: used, ready: ready, pins: pins}
		e.elem = c.lru.PushBack(e)
		c.index[key] = e
		c.stored += e.size
		c.unusedPrefetchBytes += prefetchContrib(e)
		return e
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	pinned := add("pinned", false, true, true, 1)
	notReady := add("notready", false, true, false, 0)
	cold := add("cold", false, true, true, 0)
	_ = pinned
	_ = notReady
	if v := c.victimLocked(false); v != cold {
		t.Fatalf("demand victim=%v want cold (skip pinned/not-ready)", v.key)
	}
	if v := c.victimLocked(true); v != nil {
		t.Fatalf("prefetchOnly victim=%v want nil", v.key)
	}
	// An unused prefetch anywhere beats colder demanded data.
	pre := add("pre", true, false, true, 0)
	if v := c.victimLocked(false); v != pre {
		t.Fatalf("demand victim=%v want unused prefetch", v.key)
	}
	if v := c.victimLocked(true); v != pre {
		t.Fatalf("prefetchOnly victim=%v want unused prefetch", v.key)
	}
	// Pinning it removes it from the evictable set (counter exact).
	before := prefetchContrib(pre)
	pre.pins++
	c.adjustPrefetchContribLocked(pre, before)
	if v := c.victimLocked(false); v != cold {
		t.Fatalf("demand victim=%v want cold after pinning prefetch", v.key)
	}
	if v := c.victimLocked(true); v != nil {
		t.Fatalf("prefetchOnly victim=%v want nil after pinning", v.key)
	}
}

// Demand eviction with many resident chunks and no unused
// prefetches: victim choice must be O(cold prefix), not O(n) per
// eviction under the lock.
func BenchmarkVictimLockedManyEntries(b *testing.B) {
	c := newExpertFetchCache(fetchCacheConfig{
		Dir: b.TempDir(), BudgetBytes: 1 << 40, TouchInterval: -1})
	const n = 8192
	c.mu.Lock()
	for i := 0; i < n; i++ {
		e := &fetchCacheEntry{key: fmt.Sprint(i), size: 100, used: true, ready: true}
		e.elem = c.lru.PushBack(e)
		c.index[e.key] = e
		c.stored += e.size
	}
	c.mu.Unlock()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		c.mu.Lock()
		v := c.victimLocked(false)
		c.mu.Unlock()
		if v == nil {
			b.Fatal("no victim")
		}
	}
}
