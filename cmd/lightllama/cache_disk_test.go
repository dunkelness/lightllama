package main

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
)

const giB = 1 << 30

func TestEffectiveCacheBudget(t *testing.T) {
	cases := []struct {
		name       string
		configured int64
		stored     int64
		free       int64
		known      bool
		reserve    int64
		want       int64
	}{
		// The Mac report: 22.7 GB cached, 32 GiB budget, disk full.
		// Effective shrinks by the reserve deficit only — it does
		// not keep 32 GiB of entitlement, nor nuke the cache.
		{"mac full disk", 32 * giB, 227 * giB / 10, 0, true, 1 * giB, 217 * giB / 10},
		{"plenty free", 32 * giB, 22 * giB, 500 * giB, true, 1 * giB, 32 * giB},
		{"growth capped by free", 32 * giB, 0, 10 * giB, true, 1 * giB, 9 * giB},
		{"configured small wins", 2 * giB, 0, 500 * giB, true, 1 * giB, 2 * giB},
		{"unlimited still respects reserve", -1, 22 * giB, 0, true, 1 * giB, 21 * giB},
		{"unlimited plenty free", -1, 0, 500 * giB, true, 1 * giB, 499 * giB},
		{"unknown free keeps cap", 32 * giB, 22 * giB, 0, false, 1 * giB, 32 * giB},
		{"unknown free keeps unlimited", -1, 22 * giB, 0, false, 1 * giB, -1},
		{"allowance floors at zero", 32 * giB, 0, 0, true, 1 * giB, 0},
		{"reserve disabled", 32 * giB, 0, 10 * giB, true, -1, 10 * giB},
	}
	for _, tc := range cases {
		if got := effectiveCacheBudgetBytes(tc.configured, tc.stored, tc.free, tc.known, tc.reserve); got != tc.want {
			t.Errorf("%s: effective=%d want %d", tc.name, got, tc.want)
		}
	}
}

func TestDefaultReserveScalesWithVolume(t *testing.T) {
	if got := defaultReserveForTotal(256 * giB); got != giB {
		t.Errorf("256GiB volume reserve=%d want 1GiB", got)
	}
	if got := defaultReserveForTotal(512 << 20); got != (512<<20)/20 {
		t.Errorf("512MiB tmpfs reserve=%d want 5%% of total", got)
	}
	if got := defaultReserveForTotal(0); got != 64<<20 {
		t.Errorf("unknown total reserve=%d want 64MiB fallback", got)
	}
}

// A computed effective budget of exactly 0 must not be read as
// "unset" by the constructor (which would restore 32 GiB).
func TestExplicitZeroBudgetSticks(t *testing.T) {
	c := newExpertFetchCache(fetchCacheConfig{Dir: t.TempDir(), BudgetBytes: 0, budgetExplicit: true, TouchInterval: -1})
	if got := c.Metrics().BudgetBytes; got != 0 {
		t.Fatalf("budget=%d want 0", got)
	}
	c2 := newExpertFetchCache(fetchCacheConfig{Dir: t.TempDir(), TouchInterval: -1})
	if got := c2.Metrics().BudgetBytes; got != defaultFetchCacheBudgetBytes {
		t.Fatalf("unset budget=%d want default %d", got, defaultFetchCacheBudgetBytes)
	}
}

// End to end: reserve larger than free+stored => effective 0 and
// scan-time eviction empties the chunk cache, restoring headroom.
func TestDefaultCacheEvictsToReserveOnFullDisk(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)
	t.Setenv("LIGHTLLAMA_DISK_RESERVE_MB", "100000000") // ~100 TiB: always over
	chunkDir := filepath.Join(homeDir, "cache", "chunks")
	if err := os.MkdirAll(chunkDir, 0o755); err != nil {
		t.Fatal(err)
	}
	chunk := filepath.Join(chunkDir, strings.Repeat("a", 64)+".bin")
	if err := os.WriteFile(chunk, make([]byte, 1000), 0o644); err != nil {
		t.Fatal(err)
	}
	m := defaultExpertFetchCache().Metrics()
	if m.BudgetBytes != 0 || m.StoredBytes != 0 {
		t.Fatalf("metrics budget=%d stored=%d want 0/0", m.BudgetBytes, m.StoredBytes)
	}
	if _, err := os.Stat(chunk); !os.IsNotExist(err) {
		t.Fatalf("chunk should have been evicted, stat err=%v", err)
	}
}

func writeChunk(t *testing.T, dir, hexChar string, size int, mtime time.Time) string {
	t.Helper()
	p := filepath.Join(dir, strings.Repeat(hexChar, 64)+".bin")
	// Sparse: logical size counts for budgets/prune, but the test
	// must not actually consume tens of MiB of a small tmpfs.
	f, err := os.Create(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(int64(size)); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(p, mtime, mtime); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestCachePruneDryRunByDefaultAndSafeApply(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)
	chunkDir := filepath.Join(homeDir, "cache", "chunks")
	otherDir := filepath.Join(homeDir, "cache", "prewarm")
	for _, d := range []string{chunkDir, otherDir, filepath.Join(homeDir, "index")} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	now := time.Now()
	old := writeChunk(t, chunkDir, "a", 300, now.Add(-3*time.Hour))
	mid := writeChunk(t, chunkDir, "b", 300, now.Add(-2*time.Hour))
	newest := writeChunk(t, chunkDir, "c", 300, now.Add(-time.Hour))
	// Foreign file, other cache data, index: never touched.
	foreign := filepath.Join(chunkDir, "keep-me.txt")
	other := filepath.Join(otherDir, "manifest.json")
	index := filepath.Join(homeDir, "index", "idx.json")
	for _, p := range []string{foreign, other, index} {
		if err := os.WriteFile(p, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// Symlink with a chunk-shaped name pointing outside: skipped.
	outside := filepath.Join(homeDir, "outside.bin")
	if err := os.WriteFile(outside, make([]byte, 500), 0o644); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(chunkDir, strings.Repeat("d", 64)+".bin")
	if err := os.Symlink(outside, link); err != nil {
		t.Logf("symlink unsupported here: %v", err)
	}
	// Stale temp pruned, fresh temp (possible in-flight store) kept.
	staleTemp := filepath.Join(chunkDir, ".chunk-stale")
	freshTemp := filepath.Join(chunkDir, ".chunk-fresh")
	for _, p := range []string{staleTemp, freshTemp} {
		if err := os.WriteFile(p, make([]byte, 10), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	_ = os.Chtimes(staleTemp, now.Add(-2*time.Hour), now.Add(-2*time.Hour))

	// Dry-run is the default: plan printed, nothing deleted.
	var out bytes.Buffer
	if err := runCacheCommand([]string{"prune", "--target", "300B"}, &out); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "dry-run") {
		t.Fatalf("expected dry-run plan, got:\n%s", out.String())
	}
	for _, p := range []string{old, mid, newest, staleTemp} {
		if _, err := os.Stat(p); err != nil {
			t.Fatalf("dry-run deleted %s", p)
		}
	}

	// Apply: oldest first until 300 B of chunks remain.
	out.Reset()
	if err := runCacheCommand([]string{"prune", "--target", "300B", "--yes"}, &out); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{old, mid, staleTemp} {
		if _, err := os.Stat(p); !os.IsNotExist(err) {
			t.Fatalf("%s should be pruned (err=%v)\n%s", p, err, out.String())
		}
	}
	for _, p := range []string{newest, foreign, other, index, outside, freshTemp} {
		if _, err := os.Stat(p); err != nil {
			t.Fatalf("%s must survive prune: %v", p, err)
		}
	}
	if _, err := os.Lstat(link); err != nil {
		t.Fatalf("symlink must survive prune: %v", err)
	}

	// clean is also dry-run by default, then empties chunks with --yes.
	out.Reset()
	if err := runCacheCommand([]string{"clean"}, &out); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(newest); err != nil {
		t.Fatal("clean without --yes deleted a chunk")
	}
	out.Reset()
	if err := runCacheCommand([]string{"clean", "--yes"}, &out); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(newest); !os.IsNotExist(err) {
		t.Fatal("clean --yes should empty the chunk cache")
	}
	for _, p := range []string{foreign, other, index, outside} {
		if _, err := os.Stat(p); err != nil {
			t.Fatalf("%s must survive clean: %v", p, err)
		}
	}
}

func TestCacheCommandRejectsBadArgs(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	var out bytes.Buffer
	for _, args := range [][]string{
		{"bogus"},
		{"prune", "--nope"},
		{"prune", "--target"},
		{"prune", "--target", "junk", "--yes"},
		{"prune", "--target", "1GB", "--free", "1GB", "--yes"},
		{"prune", "--all", "--target", "1GB", "--yes"},
	} {
		if err := runCacheCommand(args, &out); err == nil {
			t.Errorf("args %v: expected error", args)
		}
	}
	if err := runCacheCommand([]string{"prune", "--help"}, &out); err != nil {
		t.Errorf("prune --help: %v", err)
	}
	if !strings.Contains(out.String(), "SAFE BY DEFAULT") {
		t.Errorf("help should state safe default:\n%s", out.String())
	}
}

func TestCacheDiskWarnings(t *testing.T) {
	full := cacheDiskStatus{ChunkBytes: 227 * giB / 10, FreeBytes: 0, FreeKnown: true,
		ReserveBytes: giB, ConfiguredBudget: 32 * giB, EffectiveBudget: 217 * giB / 10}
	joined := strings.Join(full.warnings(), "\n")
	for _, want := range []string{"WARNING disk critically low", "cache prune --free 5GB --yes", "over effective budget"} {
		if !strings.Contains(joined, want) {
			t.Errorf("warnings missing %q:\n%s", want, joined)
		}
	}
	healthy := cacheDiskStatus{ChunkBytes: 2 * giB, FreeBytes: 100 * giB, FreeKnown: true,
		ReserveBytes: giB, ConfiguredBudget: 32 * giB, EffectiveBudget: 32 * giB}
	if w := healthy.warnings(); len(w) != 0 {
		t.Errorf("healthy disk warned: %v", w)
	}
	unknown := cacheDiskStatus{FreeKnown: false, ConfiguredBudget: 32 * giB, EffectiveBudget: 32 * giB}
	if joined := strings.Join(unknown.warnings(), "\n"); !strings.Contains(joined, "could not be measured") {
		t.Errorf("unknown free should warn:\n%s", joined)
	}
}

func TestDoctorWarnsOnLowDisk(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	t.Setenv("LIGHTLLAMA_DISK_RESERVE_MB", "100000000") // reserve >> free
	out := doctor()
	for _, want := range []string{"cache_disk:", "effective_budget=", "WARNING disk critically low", "cache prune"} {
		if !strings.Contains(out, want) {
			t.Errorf("doctor missing %q:\n%s", want, out)
		}
	}
}

// Index save on a full disk: oldest chunks are reclaimed (capped
// at the save's need), newest survive, save succeeds.
func TestIndexSaveReclaimsOldestChunks(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)
	chunkDir := filepath.Join(homeDir, "cache", "chunks")
	if err := os.MkdirAll(chunkDir, 0o755); err != nil {
		t.Fatal(err)
	}
	now := time.Now()
	// Each chunk is bigger than the whole reclaim need, so exactly
	// the oldest must go and the rest must stay (cap honoured).
	big := int(indexSaveHeadroomBytes) + 1024
	old := writeChunk(t, chunkDir, "a", big, now.Add(-2*time.Hour))
	newest := writeChunk(t, chunkDir, "b", big, now.Add(-time.Hour))

	idxPath := filepath.Join(homeDir, "index", "idx.json")
	full := func(string) (int64, bool) { return 0, true }
	if err := writeFileAtomicGracefulFree(idxPath, []byte("{}\n"), 0o600, ".index-*.tmp", full); err != nil {
		t.Fatalf("graceful save failed: %v", err)
	}
	if data, err := os.ReadFile(idxPath); err != nil || string(data) != "{}\n" {
		t.Fatalf("index content %q err=%v", data, err)
	}
	if _, err := os.Stat(old); !os.IsNotExist(err) {
		t.Fatal("oldest chunk should have been reclaimed")
	}
	if _, err := os.Stat(newest); err != nil {
		t.Fatal("reclaim must be capped: newest chunk deleted too")
	}

	// Opt-out: LIGHTLLAMA_CACHE_RECLAIM=0 deletes nothing.
	t.Setenv("LIGHTLLAMA_CACHE_RECLAIM", "0")
	idx2 := filepath.Join(homeDir, "index", "idx2.json")
	if err := writeFileAtomicGracefulFree(idx2, []byte("{}\n"), 0o600, ".index-*.tmp", full); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(newest); err != nil {
		t.Fatal("reclaim opt-out ignored")
	}

	// A save outside home() never deletes this cache.
	t.Setenv("LIGHTLLAMA_CACHE_RECLAIM", "")
	outside := filepath.Join(t.TempDir(), "idx.json")
	if err := writeFileAtomicGracefulFree(outside, []byte("{}\n"), 0o600, ".index-*.tmp", full); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(newest); err != nil {
		t.Fatal("save outside home reclaimed chunks")
	}
}

func TestNoSpaceErrorIsActionable(t *testing.T) {
	err := error(syscall.ENOSPC)
	if !isNoSpace(err) {
		t.Fatal("ENOSPC not detected")
	}
	wrapped := errors.New("x")
	if isNoSpace(wrapped) {
		t.Fatal("non-ENOSPC misdetected")
	}
}

// A failed save keeps dirty state for a throttled retry instead of
// silently dropping learned state; once the path works it persists.
func TestIndexSaveFailureKeepsDirtyForRetry(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)
	blocker := filepath.Join(homeDir, "blocker")
	if err := os.WriteFile(blocker, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	w := &indexWiring{
		path:  filepath.Join(blocker, "idx.json"), // parent is a file: save fails
		idx:   &modelIndex{},
		dirty: 5,
	}
	w.saveLocked()
	if w.dirty != 5 || w.saveErr == nil {
		t.Fatalf("dirty=%d saveErr=%v, want dirty kept with error", w.dirty, w.saveErr)
	}
	if !w.saveRetry.After(time.Now()) {
		t.Fatal("retry should be throttled into the future")
	}
	lastSave := w.lastSave
	w.maybeSaveLocked() // throttled: must not retry immediately
	if !w.lastSave.Equal(lastSave) {
		t.Fatal("maybeSaveLocked retried despite throttle")
	}
	w.path = filepath.Join(homeDir, "index", "idx.json")
	w.saveLocked()
	if w.dirty != 0 || w.saveErr != nil {
		t.Fatalf("after fix dirty=%d saveErr=%v, want persisted", w.dirty, w.saveErr)
	}
	if _, err := os.Stat(w.path); err != nil {
		t.Fatalf("index not written: %v", err)
	}
}

func TestEvictOldestBytes(t *testing.T) {
	c := testFetchCache(t, 1<<20, 0)
	var calls atomic.Int64
	for _, k := range []string{"a", "b", "c"} {
		mustGet(t, c, k, 100, &calls)
	}
	freed, removed := c.evictOldestBytes(150)
	if freed != 200 || removed != 2 {
		t.Fatalf("freed=%d removed=%d want 200/2", freed, removed)
	}
	if m := c.Metrics(); m.StoredBytes != 100 || m.Entries != 1 {
		t.Fatalf("metrics=%+v", m)
	}
	if !mustGet(t, c, "c", 100, &calls) {
		t.Fatal("newest chunk should survive evictOldestBytes")
	}
}
