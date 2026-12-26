package main

// Disk-aware SSD chunk-cache budget, safe cleanup and graceful
// index persistence.
//
// The old budget was a flat 32 GiB with only a 64 MiB free-space
// reserve: on a nearly full Mac the cache legitimately grew to
// 22.7 GB, the volume hit zero free bytes, and then even the small
// model-index save failed with ENOSPC. The configured budget is now
// a *cap*, never an entitlement:
//
//	effective = min(configured,
//	                chunkBytesOnDisk + freeBytes - reserveBytes)
//
// clamped at zero. The chunkBytes term matters: if the disk is
// already below the reserve, the effective budget shrinks below
// what is stored by exactly the deficit, so scan-time LRU eviction
// restores the reserve instead of nuking the whole cache (or, as
// before, keeping 32 GiB of entitlement on a full disk). A negative
// configured budget (LIGHTLLAMA_CACHE_BUDGET_MB<0, "unlimited")
// still respects the reserve. When free space cannot be measured
// the configured cap stands alone.
//
// Cleanup is explicit and safe by default: `cache prune` (and
// `cache clean`, target zero) only print a plan unless --yes is
// given. They touch nothing but regular, non-symlink chunk files
// (64-hex ".bin") and stale ".chunk-*" temp files inside
// home()/cache/chunks, oldest first — never models, indexes, the
// registry or other cache subdirectories.
//
// Index saves are graceful on a full disk: before writing, and
// again after an ENOSPC, the oldest disposable chunks are
// reclaimed (capped at what the save needs plus a small headroom)
// and the atomic temp+rename is retried. A save that still fails
// reports the prune command instead of a bare "no space left".

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	// indexSaveHeadroomBytes is free space an index save tries to
	// leave behind after reclaiming chunks: enough that the save
	// itself never takes the volume to exactly zero.
	indexSaveHeadroomBytes = 16 << 20
	// staleChunkTempAge: ".chunk-*" temps younger than this may
	// belong to a running process and are never pruned.
	staleChunkTempAge = time.Hour
	// lowDiskWarnBytes: doctor warns below this even when the
	// reserve itself is intact.
	lowDiskWarnBytes = 5 << 30
)

// diskFreeBytesKnown reports free bytes on the volume holding path
// (nearest existing ancestor; no directories are created as a side
// effect). known=false means the platform could not measure it —
// distinct from a measured zero on a full disk.
func diskFreeBytesKnown(path string) (int64, bool) {
	free, _, known := diskSpaceKnown(path)
	return free, known
}

// diskSpaceKnown is diskFreeBytesKnown plus total volume size.
func diskSpaceKnown(path string) (free, total int64, known bool) {
	if path == "" {
		path = "."
	}
	for {
		if free, total, ok := diskSpaceAt(path); ok {
			return free, total, true
		}
		parent := filepath.Dir(path)
		if parent == path {
			return 0, 0, false
		}
		path = parent
	}
}

// defaultReserveForTotal scales the default reserve to the volume:
// 1 GiB on a real disk, 5% of total on small/tmpfs volumes (a
// flat 1 GiB would disable caching entirely on a 512 MiB tmpfs),
// 64 MiB when total size is unknown.
func defaultReserveForTotal(total int64) int64 {
	if total <= 0 {
		return 64 << 20
	}
	if r := total / 20; r < defaultDiskReserveBytes {
		return r
	}
	return defaultDiskReserveBytes
}

// diskReserveBytesFor is the reserve honoured for the volume
// holding path: LIGHTLLAMA_DISK_RESERVE_MB when set (<=0 disables),
// else the volume-scaled default.
func diskReserveBytesFor(path string) int64 {
	if v := strings.TrimSpace(os.Getenv("LIGHTLLAMA_DISK_RESERVE_MB")); v != "" {
		if _, err := strconv.ParseInt(v, 10, 64); err == nil {
			return diskReserveBytes()
		}
	}
	_, total, known := diskSpaceKnown(path)
	if !known {
		return defaultReserveForTotal(0)
	}
	return defaultReserveForTotal(total)
}

// diskFreeBytes is the legacy wrapper: 0 means full *or* unknown.
func diskFreeBytes(path string) int64 {
	free, _ := diskFreeBytesKnown(path)
	return free
}

// configuredCacheBudgetBytes is the operator cap from
// LIGHTLLAMA_CACHE_BUDGET_MB (default 32 GiB, negative = unlimited
// apart from the disk reserve).
func configuredCacheBudgetBytes() int64 {
	return fetchCacheEnvMB("LIGHTLLAMA_CACHE_BUDGET_MB", defaultFetchCacheBudgetBytes)
}

// effectiveCacheBudgetBytes folds the configured cap, what is
// already stored, free disk and the reserve into the budget the
// LRU actually enforces. Pure function; see the file header.
func effectiveCacheBudgetBytes(configured, stored, free int64, freeKnown bool, reserve int64) int64 {
	if reserve < 0 {
		reserve = 0
	}
	if !freeKnown {
		return configured // may be <0 (unlimited): nothing to fold in
	}
	allowance := stored + free - reserve
	if allowance < 0 {
		allowance = 0
	}
	if configured < 0 {
		return allowance
	}
	if allowance < configured {
		return allowance
	}
	return configured
}

type chunkFile struct {
	path  string
	size  int64
	mtime time.Time
	temp  bool // stale ".chunk-*" temp, not a ".bin" chunk
}

// isChunkFileName reports whether name is a chunk file this code
// may evict/prune: sha256 hex + ".bin", exactly what
// fetchCachePath writes. Anything else in the directory is foreign
// and untouchable.
func isChunkFileName(name string) bool {
	if len(name) != 64+len(".bin") || !strings.HasSuffix(name, ".bin") {
		return false
	}
	for _, r := range name[:64] {
		if !(r >= '0' && r <= '9' || r >= 'a' && r <= 'f') {
			return false
		}
	}
	return true
}

// scanChunkFiles lists prunable files in dir, oldest first.
// Symlinks and non-regular files are skipped, never followed.
func scanChunkFiles(dir string, now time.Time) []chunkFile {
	des, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var out []chunkFile
	for _, de := range des {
		name := de.Name()
		isChunk := isChunkFileName(name)
		isTemp := strings.HasPrefix(name, ".chunk-")
		if !isChunk && !isTemp {
			continue
		}
		fi, err := os.Lstat(filepath.Join(dir, name))
		if err != nil || !fi.Mode().IsRegular() {
			continue
		}
		if isTemp && now.Sub(fi.ModTime()) < staleChunkTempAge {
			continue // may be an in-flight store
		}
		out = append(out, chunkFile{path: filepath.Join(dir, name),
			size: fi.Size(), mtime: fi.ModTime(), temp: isTemp})
	}
	sort.Slice(out, func(i, j int) bool {
		if !out[i].mtime.Equal(out[j].mtime) {
			return out[i].mtime.Before(out[j].mtime)
		}
		return out[i].path < out[j].path
	})
	return out
}

func chunkBytesOnDisk(dir string) (bytes int64, files int) {
	for _, f := range scanChunkFiles(dir, time.Now()) {
		if !f.temp {
			bytes += f.size
			files++
		}
	}
	return bytes, files
}

// cacheDiskStatus is the one snapshot doctor / `cache` / analyze
// share, so every surface reports the same budget arithmetic.
type cacheDiskStatus struct {
	CacheDir         string
	ChunkDir         string
	CacheBytes       int64 // everything under home()/cache
	CacheFiles       int
	ChunkBytes       int64 // home()/cache/chunks "*.bin" only
	ChunkFiles       int
	OtherCacheBytes  int64 // CacheBytes - ChunkBytes (prewarm manifests, …)
	FreeBytes        int64
	FreeKnown        bool
	ReserveBytes     int64
	ConfiguredBudget int64 // <0 = unlimited apart from reserve
	EffectiveBudget  int64 // <0 only when unlimited and free unknown
}

func cacheDiskStatusFor(homeDir string) cacheDiskStatus {
	st := cacheDiskStatus{
		CacheDir:         filepath.Join(homeDir, "cache"),
		ChunkDir:         filepath.Join(homeDir, "cache", "chunks"),
		ReserveBytes:     diskReserveBytesFor(homeDir),
		ConfiguredBudget: configuredCacheBudgetBytes(),
	}
	_ = filepath.Walk(st.CacheDir, func(_ string, info os.FileInfo, err error) error {
		if err == nil && info.Mode().IsRegular() {
			st.CacheFiles++
			st.CacheBytes += info.Size()
		}
		return nil
	})
	st.ChunkBytes, st.ChunkFiles = chunkBytesOnDisk(st.ChunkDir)
	st.OtherCacheBytes = st.CacheBytes - st.ChunkBytes
	if st.OtherCacheBytes < 0 {
		st.OtherCacheBytes = 0
	}
	st.FreeBytes, st.FreeKnown = diskFreeBytesKnown(homeDir)
	st.EffectiveBudget = effectiveCacheBudgetBytes(st.ConfiguredBudget,
		st.ChunkBytes, st.FreeBytes, st.FreeKnown, st.ReserveBytes)
	return st
}

func cacheDiskStatusNow() cacheDiskStatus { return cacheDiskStatusFor(home()) }

// warnings renders the doctor/cache disk warnings: empty when the
// volume is healthy. Every warning names the safe next command.
func (st cacheDiskStatus) warnings() []string {
	var out []string
	if st.FreeKnown && st.ReserveBytes > 0 && st.FreeBytes < st.ReserveBytes {
		out = append(out, fmt.Sprintf(
			"WARNING disk critically low: %s free, below the %s reserve (LIGHTLLAMA_DISK_RESERVE_MB); chunk stores are bypassed and index saves reclaim oldest chunks — free space with: lightllama cache prune --free 5GB --yes (omit --yes for a dry-run plan)",
			formatBytes(st.FreeBytes), formatBytes(st.ReserveBytes)))
	} else if st.FreeKnown && st.FreeBytes < lowDiskWarnBytes {
		out = append(out, fmt.Sprintf(
			"WARNING disk low: %s free; the chunk cache will stop growing at the %s reserve — consider: lightllama cache prune --free 5GB (dry-run; add --yes to apply)",
			formatBytes(st.FreeBytes), formatBytes(max64(st.ReserveBytes, 0))))
	}
	if st.EffectiveBudget >= 0 && st.ChunkBytes > st.EffectiveBudget {
		out = append(out, fmt.Sprintf(
			"WARNING chunk cache over effective budget: %s stored, effective budget %s (configured %s, free %s, reserve %s); oldest chunks are evicted on next cache scan, or now with: lightllama cache prune --yes (omit --yes for a dry-run plan)",
			formatBytes(st.ChunkBytes), formatBytes(st.EffectiveBudget),
			budgetLabel(st.ConfiguredBudget), freeLabel(st), formatBytes(max64(st.ReserveBytes, 0))))
	}
	if !st.FreeKnown {
		out = append(out, "WARNING disk free space could not be measured on this platform; the configured cache budget applies without a free-disk cap")
	}
	return out
}

func budgetLabel(n int64) string {
	if n < 0 {
		return "unlimited"
	}
	return formatBytes(n)
}

func freeLabel(st cacheDiskStatus) string {
	if !st.FreeKnown {
		return "unknown"
	}
	return formatBytes(st.FreeBytes)
}

// cacheStats keeps its historical prefix (scripts may grep it) and
// appends the disk-aware budget arithmetic.
func cacheStats() string { return cacheStatsFrom(cacheDiskStatusNow()) }

func cacheStatsFrom(st cacheDiskStatus) string {
	return fmt.Sprintf("cache files=%d bytes=%d dir=%s chunk_files=%d chunk_bytes=%d other_cache_bytes=%d disk_free_bytes=%d disk_free_known=%v reserve_bytes=%d configured_budget_bytes=%d effective_budget_bytes=%d",
		st.CacheFiles, st.CacheBytes, st.CacheDir, st.ChunkFiles, st.ChunkBytes,
		st.OtherCacheBytes, st.FreeBytes, st.FreeKnown, st.ReserveBytes,
		st.ConfiguredBudget, st.EffectiveBudget)
}

// --- Safe cleanup: cache prune / cache clean -----------------------------

type cachePrunePlan struct {
	ChunkDir     string
	ChunkBytes   int64
	TargetBytes  int64 // chunk bytes to keep
	Files        []chunkFile
	BytesToFree  int64 // chunk + stale-temp bytes the plan removes
	TempBytes    int64
	FreeBefore   int64
	FreeKnown    bool
	ReserveBytes int64
}

// planCachePrune selects oldest chunk files until the kept chunk
// bytes fit target, plus every stale temp file. Pure selection:
// deletes nothing.
func planCachePrune(st cacheDiskStatus, target int64, now time.Time) cachePrunePlan {
	if target < 0 {
		target = 0
	}
	p := cachePrunePlan{ChunkDir: st.ChunkDir, ChunkBytes: st.ChunkBytes,
		TargetBytes: target, FreeBefore: st.FreeBytes, FreeKnown: st.FreeKnown,
		ReserveBytes: st.ReserveBytes}
	kept := st.ChunkBytes
	for _, f := range scanChunkFiles(st.ChunkDir, now) {
		if f.temp {
			p.Files = append(p.Files, f)
			p.TempBytes += f.size
			p.BytesToFree += f.size
			continue
		}
		if kept <= target {
			continue
		}
		p.Files = append(p.Files, f)
		kept -= f.size
		p.BytesToFree += f.size
	}
	return p
}

// applyCachePrune deletes exactly the planned files, re-checking
// each is still a regular non-symlink file directly inside the
// chunk dir. Returns bytes actually freed; a file that vanished
// meanwhile (concurrent eviction) is not an error.
func applyCachePrune(p cachePrunePlan) (freed int64, removed int, err error) {
	for _, f := range p.Files {
		if filepath.Dir(f.path) != p.ChunkDir {
			continue
		}
		fi, lerr := os.Lstat(f.path)
		if lerr != nil {
			continue
		}
		if !fi.Mode().IsRegular() {
			continue
		}
		if rerr := os.Remove(f.path); rerr != nil {
			if os.IsNotExist(rerr) {
				continue
			}
			return freed, removed, fmt.Errorf("cache prune: remove %s: %w", f.path, rerr)
		}
		freed += fi.Size()
		removed++
	}
	return freed, removed, nil
}

const cacheUsage = `usage:
  lightllama cache                         cache + disk-budget status
  lightllama cache prune [--dry-run] [--yes] [--target <size> | --free <size> | --all]
  lightllama cache clean [--dry-run] [--yes]   (prune --all)

prune/clean are SAFE BY DEFAULT: without --yes they only print a
dry-run plan and delete nothing. They remove only oldest chunk
files (and stale temp files) under ~/.lightllama/cache/chunks —
never models, indexes or other cache data. Default prune target
is the effective budget (configured cap folded with free disk and
the reserve); --target caps kept chunks, --free frees until that
much disk is available, --all/clean empties the chunk cache.
Sizes accept B/KB/MB/GB and KiB/MiB/GiB (e.g. 5GB, 512MiB).`

// runCacheCommand implements `cache`, `cache prune`, `cache clean`.
func runCacheCommand(args []string, out io.Writer) error {
	if len(args) == 0 {
		st := cacheDiskStatusNow()
		fmt.Fprintln(out, cacheStats())
		for _, w := range st.warnings() {
			fmt.Fprintln(out, w)
		}
		fmt.Fprintln(out, "cleanup: lightllama cache prune (dry-run plan; add --yes to apply)")
		return nil
	}
	sub := args[0]
	if sub == "--help" || sub == "-h" || sub == "help" {
		fmt.Fprintln(out, cacheUsage)
		return nil
	}
	if sub != "prune" && sub != "clean" {
		return fmt.Errorf("unknown cache subcommand %q\n%s", sub, cacheUsage)
	}
	yes := false
	var targetArg, freeArg string
	all := sub == "clean"
	rest := args[1:]
	for i := 0; i < len(rest); i++ {
		a := rest[i]
		switch {
		case a == "--yes" || a == "-y":
			yes = true
		case a == "--dry-run":
			yes = false
		case a == "--all":
			all = true
		case a == "--target" || a == "--free":
			if i+1 >= len(rest) {
				return fmt.Errorf("cache %s: %s needs a size\n%s", sub, a, cacheUsage)
			}
			i++
			if a == "--target" {
				targetArg = rest[i]
			} else {
				freeArg = rest[i]
			}
		case strings.HasPrefix(a, "--target="):
			targetArg = strings.TrimPrefix(a, "--target=")
		case strings.HasPrefix(a, "--free="):
			freeArg = strings.TrimPrefix(a, "--free=")
		case a == "--help" || a == "-h":
			fmt.Fprintln(out, cacheUsage)
			return nil
		default:
			return fmt.Errorf("cache %s: unknown argument %q\n%s", sub, a, cacheUsage)
		}
	}
	if (targetArg != "" && freeArg != "") || (all && (targetArg != "" || freeArg != "")) {
		return fmt.Errorf("cache %s: pass only one of --target, --free, --all\n%s", sub, cacheUsage)
	}

	st := cacheDiskStatusNow()
	target := st.EffectiveBudget
	if target < 0 {
		target = st.ChunkBytes // unlimited + unknown free: nothing to prune to
	}
	switch {
	case all:
		target = 0
	case targetArg != "":
		n, err := parseByteSize(targetArg)
		if err != nil || n < 0 {
			return fmt.Errorf("cache %s: bad --target %q", sub, targetArg)
		}
		target = n
	case freeArg != "":
		want, err := parseByteSize(freeArg)
		if err != nil || want < 0 {
			return fmt.Errorf("cache %s: bad --free %q", sub, freeArg)
		}
		if !st.FreeKnown {
			return fmt.Errorf("cache %s: cannot measure free disk space here; use --target instead", sub)
		}
		deficit := want - st.FreeBytes
		if deficit < 0 {
			deficit = 0
		}
		target = st.ChunkBytes - deficit
		if target < 0 {
			target = 0
		}
	}

	plan := planCachePrune(st, target, time.Now())
	mode := "dry-run (nothing deleted; add --yes to apply)"
	if yes {
		mode = "applying"
	}
	fmt.Fprintf(out, "cache %s: %s\n", sub, mode)
	fmt.Fprintf(out, "chunk_dir=%s chunk_bytes=%d (%s) chunk_files=%d other_cache_bytes=%d (untouched)\n",
		st.ChunkDir, st.ChunkBytes, formatBytes(st.ChunkBytes), st.ChunkFiles, st.OtherCacheBytes)
	fmt.Fprintf(out, "disk_free=%s reserve=%s configured_budget=%s effective_budget=%s target_keep=%s\n",
		freeLabel(st), formatBytes(max64(st.ReserveBytes, 0)),
		budgetLabel(st.ConfiguredBudget), budgetLabel(st.EffectiveBudget), formatBytes(target))
	fmt.Fprintf(out, "plan: remove %d files, free %s (stale temps %s), keep %s of chunks\n",
		len(plan.Files), formatBytes(plan.BytesToFree), formatBytes(plan.TempBytes),
		formatBytes(max64(st.ChunkBytes-(plan.BytesToFree-plan.TempBytes), 0)))
	if plan.BytesToFree == 0 {
		fmt.Fprintln(out, "nothing to prune: chunk cache already fits the target")
		return nil
	}
	if !yes {
		return nil
	}
	// If this process already holds the shared cache for the dir
	// (serve), evict through it so its accounting stays exact;
	// the standalone CLI has no instance and deletes directly.
	var freed int64
	var removed int
	if c := existingDefaultFetchCache(st.ChunkDir); c != nil {
		freed, removed = c.evictOldestBytes(plan.BytesToFree)
		// Stale temps are not in the LRU index; remove them too.
		tempPlan := plan
		tempPlan.Files = nil
		for _, f := range plan.Files {
			if f.temp {
				tempPlan.Files = append(tempPlan.Files, f)
			}
		}
		tf, tr, terr := applyCachePrune(tempPlan)
		freed += tf
		removed += tr
		if terr != nil {
			return terr
		}
	} else {
		var err error
		freed, removed, err = applyCachePrune(plan)
		if err != nil {
			return err
		}
	}
	after := cacheDiskStatusNow()
	fmt.Fprintf(out, "removed %d files, freed %s; chunk_bytes now %s, disk_free now %s\n",
		removed, formatBytes(freed), formatBytes(after.ChunkBytes), freeLabel(after))
	return nil
}

// --- Graceful atomic writes (index saves on a full disk) -----------------

// reclaimChunkBytes frees up to need bytes of oldest chunks in
// chunkDir. Through the shared cache instance when this process
// holds one (exact accounting), else directly on disk. Capped at
// need: an index save must never turn into a cache purge.
func reclaimChunkBytes(chunkDir string, need int64) int64 {
	if need <= 0 || os.Getenv("LIGHTLLAMA_CACHE_RECLAIM") == "0" {
		return 0
	}
	if c := existingDefaultFetchCache(chunkDir); c != nil {
		freed, _ := c.evictOldestBytes(need)
		return freed
	}
	var freed int64
	for _, f := range scanChunkFiles(chunkDir, time.Now()) {
		if freed >= need {
			break
		}
		fi, err := os.Lstat(f.path)
		if err != nil || !fi.Mode().IsRegular() {
			continue
		}
		if os.Remove(f.path) == nil {
			freed += fi.Size()
		}
	}
	return freed
}

func isNoSpace(err error) bool {
	return errors.Is(err, syscall.ENOSPC)
}

// writeFileAtomicGraceful writes data to path via temp+rename
// (0600-style perm as given). On a nearly full disk it first
// reclaims oldest disposable chunks — only when path lives under
// home(), so a save elsewhere never deletes this cache — and
// retries once after an ENOSPC. The final error, if any, names
// the safe cleanup command and still wraps the OS error.
func writeFileAtomicGraceful(path string, data []byte, perm os.FileMode, tempPattern string) error {
	return writeFileAtomicGracefulFree(path, data, perm, tempPattern, diskFreeBytesKnown)
}

// writeFileAtomicGracefulFree is writeFileAtomicGraceful with an
// injectable free-space probe (tests simulate a full disk without
// filling one).
func writeFileAtomicGracefulFree(path string, data []byte, perm os.FileMode, tempPattern string, freeFn func(string) (int64, bool)) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	chunkDir := filepath.Join(home(), "cache", "chunks")
	underHome := pathWithin(home(), path)
	reclaimFor := func() {
		if !underHome {
			return
		}
		free, known := freeFn(dir)
		if !known {
			return
		}
		need := int64(len(data)) + indexSaveHeadroomBytes - free
		if need > 0 {
			reclaimChunkBytes(chunkDir, need)
		}
	}
	reclaimFor()
	err := writeFileAtomicOnce(dir, path, data, perm, tempPattern)
	if err != nil && isNoSpace(err) && underHome {
		// Free estimate was stale or another writer raced us:
		// reclaim a full save's worth and retry exactly once.
		reclaimChunkBytes(chunkDir, int64(len(data))+indexSaveHeadroomBytes)
		err = writeFileAtomicOnce(dir, path, data, perm, tempPattern)
	}
	if err != nil && isNoSpace(err) {
		return fmt.Errorf("%w (disk full saving %s; free space safely with: lightllama cache prune --free 5GB --yes — omit --yes for a dry-run plan)", err, path)
	}
	return err
}

func writeFileAtomicOnce(dir, path string, data []byte, perm os.FileMode, tempPattern string) error {
	tmp, err := os.CreateTemp(dir, tempPattern)
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName) // no-op once renamed
	if err := tmp.Chmod(perm); err != nil {
		tmp.Close()
		return err
	}
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmpName, path)
}

func pathWithin(root, path string) bool {
	rel, err := filepath.Rel(root, path)
	if err != nil {
		return false
	}
	return rel == "." || (rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)))
}
