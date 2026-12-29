package main

// Local GGUF reuse: when the model's file is already on disk (the
// llama.cpp fallback download in ~/.lightllama/models, a symlinked
// models dir in an isolated LIGHTLLAMA_HOME, or a direct local path),
// the native engine must read weights from that file instead of
// re-fetching every tensor from the CDN through the chunk cache.
// Before this, inspectModel + every tensor/row/expert fetch went to
// the CDN unconditionally: a cold-cache native-run of the 0.4 GB
// qwen2.5:0.5b pulled the whole model as ~400 Range chunks before the
// first token (minutes on a slow CDN), even with the identical GGUF
// sitting in models/. Local reads also skip the SSD chunk cache: no
// duplicate chunk copies of weights that already exist as a file.
//
// Candidate locations, most specific first:
//  1. models/<fallbackModelDir>/<base> — where runModel downloads
//     split/generic models (repo-identity directory).
//  2. models/<File> — File may carry a subdirectory (UD-IQ1_S/...).
//  3. models/<base> — legacy flat layout (qwen2.5:0.5b lives here).
//  4. <File> itself when it is an absolute path or an existing
//     relative .gguf path (local-file model specs).
// A candidate counts only if it is a regular file (symlinks followed)
// starting with the GGUF magic; a truncated/corrupt leftover falls
// through to the next candidate and finally to the CDN, never to
// silently wrong weights. Identity beyond the name is not checked:
// the flat layout already had that property in runModel/tokenizer,
// and the repo-specific directory is tried first.

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// localModelPath returns the on-disk GGUF for m, if one exists.
func localModelPath(m Model) (string, bool) {
	if m.File == "" {
		return "", false
	}
	base := filepath.Base(m.File)
	candidates := []string{
		filepath.Join(home(), "models", fallbackModelDir(m), base),
		filepath.Join(home(), "models", filepath.FromSlash(m.File)),
		filepath.Join(home(), "models", base),
	}
	if filepath.IsAbs(m.File) || strings.HasSuffix(strings.ToLower(m.File), ".gguf") {
		candidates = append(candidates, m.File)
	}
	seen := map[string]bool{}
	for _, path := range candidates {
		if seen[path] {
			continue
		}
		seen[path] = true
		if isGGUFFile(path) {
			return path, true
		}
	}
	return "", false
}

// A remote streamed model can issue tens of thousands of range reads.
 // An absent complete local GGUF does not need a fresh directory scan
 // for every one. Cache only negative resolutions for a short interval;
 // successful/local-file lookups retain their original validation.
var localGGUFMisses struct {
 sync.Mutex
 until map[[3]string]time.Time
}
const localGGUFMissTTL=100*time.Millisecond
var localGGUFMissHits,localGGUFMissProbes atomic.Int64

func localModelPathDemand(m Model) (string,bool) {
 if m.Repo=="" || filepath.IsAbs(m.File) || !speedEnvEnabled("LIGHTLLAMA_LOCAL_MISS_CACHE") {return localModelPath(m)}
 key:=[3]string{home(),m.cacheID(),m.File}
 now:=time.Now()
 localGGUFMisses.Lock()
 until:=localGGUFMisses.until[key]
 localGGUFMisses.Unlock()
 if now.Before(until) {localGGUFMissHits.Add(1);return "",false}
 localGGUFMissProbes.Add(1)
 path,ok:=localModelPath(m)
 if !ok {
  localGGUFMisses.Lock()
  if len(localGGUFMisses.until)>=128 {localGGUFMisses.until=nil}
  if localGGUFMisses.until==nil {localGGUFMisses.until=make(map[[3]string]time.Time)}
  localGGUFMisses.until[key]=now.Add(localGGUFMissTTL)
  localGGUFMisses.Unlock()
 }
 return path,ok
}

// isGGUFFile reports whether path is a regular file (symlink target
// included) whose first four bytes are the GGUF magic.
func isGGUFFile(path string) bool {
	st, err := os.Stat(path)
	if err != nil || !st.Mode().IsRegular() || st.Size() <= 4 {
		return false
	}
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	var magic [4]byte
	if _, err := io.ReadFull(f, magic[:]); err != nil {
		return false
	}
	return string(magic[:]) == "GGUF"
}

// localGGUFHandles caches one open handle per local model file:
// ReadAt is concurrency-safe, and the lm-head/embed row fetchers hit
// the file per token, so open-per-chunk would be pure syscall churn.
// Handles live for the process (a handful of models); the OS reclaims
// them at exit, like the mmap a llama.cpp-style loader would hold.
var localGGUFHandles sync.Map // path -> *os.File

func localGGUFHandle(path string) (*os.File, error) {
	if v, ok := localGGUFHandles.Load(path); ok {
		return v.(*os.File), nil
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	actual, loaded := localGGUFHandles.LoadOrStore(path, f)
	if loaded {
		_ = f.Close()
		return actual.(*os.File), nil
	}
	return f, nil
}

// readLocalModelRange reads [start, start+length) from m's local GGUF.
// ok=false means no local file (caller uses CDN/cache). A short read
// at EOF returns the truncated slice with no error, mirroring the
// CDN path's proven-EOF contract (fetchRangeInto); exact-length
// callers validate via cacheChunkSized-style want checks or tensor
// geometry, and header parsing treats it as a truncated file.
func readLocalModelRange(m Model, start, length int64) (data []byte, ok bool, err error) {
	path, found := localModelPathDemand(m)
	if !found {
		return nil, false, nil
	}
	if start < 0 || length < 0 {
		return nil, true, fmt.Errorf("local GGUF %s: range start=%d length=%d", path, start, length)
	}
	f, err := localGGUFHandle(path)
	if err != nil {
		return nil, true, fmt.Errorf("local GGUF %s: %w", path, err)
	}
	buf := make([]byte, length)
	n, rerr := f.ReadAt(buf, start)
	if rerr != nil && rerr != io.EOF {
		return nil, true, fmt.Errorf("local GGUF %s read at %d: %w", path, start, rerr)
	}
	return buf[:n], true, nil
}

// fetchModelChunk is cacheChunkSized for a model file range, except a
// local GGUF short-circuits both the SSD chunk cache and the CDN:
// the bytes are read in place (hit=true, zero network, zero chunk
// copies). Every tensor/expert/row fetcher routes through here so
// local reuse cannot be wired for layers but missed for the head.
func fetchModelChunk(m Model, key string, start, length int64) ([]byte, bool, error) {
	if data, ok, err := readLocalModelRange(m, start, length); ok {
		if err == nil && int64(len(data)) != length {
			err = fmt.Errorf("local GGUF for %s (%s): %d bytes at %d, want %d (truncated local file?)",
				m.Name, m.File, len(data), start, length)
		}
		if err == nil {
			if c := existingDefaultFetchCache(filepath.Join(home(), "cache", "chunks")); c != nil {
				c.recordLocalDemand(int64(len(data)))
			}
		}
		return data, true, err
	}
	// No complete local file: hybrid path (hybrid.go) — a .part prefix
	// or $LIGHTLLAMA_LOCAL_MODELS copy serves what it covers, the CDN
	// only the missing ranges, and local bytes are never duplicated
	// into the chunk cache.
	return cachedChunkModelRange(key, m, start, length)
}
