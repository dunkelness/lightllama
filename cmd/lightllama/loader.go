package main

// Weight loading and expert fetch: local file or CDN HTTP Range, SSD cache,
// dequant dispatch, and decode-time expert admission.

import (
	"fmt"
	"os"
	"strconv"
	"sync"
	"sync/atomic"
)

// Parallel subrange fetch for large tensors. A dense giant's FFN tensor
// is ~34 MB (Glimmer gate/up/down) and was pulled over ONE HTTP Range
// connection while the CPU sat at ~9%: CDN per-connection throughput,
// not aggregate bandwidth, is the first-token bottleneck on a cold
// cache (measured ~2-3 MB/s aggregate for the whole layer pipeline).
// Splitting a large fetch into adaptive 1-4 MiB subranges over several
// connections is the hf_transfer shape. A global semaphore inside
// fetchRangeInto bounds total concurrent Range requests across layer
// fetch + next-layer prefetch + expert fetch, so parallelism cannot
// turn into a connection flood (HF 429s are retried by fetchRange,
// but not provoked on purpose).
// LIGHTLLAMA_RANGE_PARALLEL sets subrange workers per fetch (default
// 8, 1 = old single-connection behaviour).

// rangeFetchSem bounds total concurrent CDN Range requests across
// every caller (layer fetch, expert fetch, prefetch, prewarm). It is
// acquired inside fetchRangeInto per attempt, so single-range
// fetches are bounded too — previously only parallel subranges held
// a slot and a burst of expert slices could flood the CDN.
// LIGHTLLAMA_RANGE_CONCURRENT overrides (default 16, clamp 1..64).
var rangeFetchSem = make(chan struct{}, rangeConcurrent())

func rangeConcurrent() int {
	if v := os.Getenv("LIGHTLLAMA_RANGE_CONCURRENT"); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			if n < 1 {
				n = 1
			}
			if n > 64 {
				n = 64
			}
			return n
		}
	}
	return 16
}

func rangeParallelWorkers() int {
	if v := os.Getenv("LIGHTLLAMA_RANGE_PARALLEL"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 1 && n <= 32 {
			return n
		}
	}
	return 8
}

const (
	rangeFetchMinChunk = 1 << 20 // below this, one connection is fine
	rangeFetchMaxChunk = 4 << 20
)

// rangeChunkSize picks a subrange size for one fetch: aim for
// ~2 subranges per worker (load balance against a slow connection
// without a request storm), clamped to [1MiB, 4MiB]. The old fixed
// 4MiB meant a 5MiB expert slice ran as 4+1MiB on 2 connections
// with a long tail, and an 8MiB tensor never used more than 2 of
// the 8 workers.
func rangeChunkSize(length int64, workers int) int64 {
	chunk := (length + int64(workers*2) - 1) / int64(workers*2)
	if chunk < rangeFetchMinChunk {
		chunk = rangeFetchMinChunk
	}
	if chunk > rangeFetchMaxChunk {
		chunk = rangeFetchMaxChunk
	}
	return chunk
}

// fetchRangeParallel fetches [start, start+length) via fetch,
// splitting into subranges fetched concurrently and assembled in
// order. Small fetches and workers<=1 keep the single-call path.
// A subrange error fails the whole fetch and stops scheduling
// further subranges, so a dead CDN is not charged for the remaining
// chunks. The one exception is a short subrange read with no error:
// fetchRangeInto only returns one for a proven EOF (Content-Range
// ending at the file's last byte), so the assembled result is
// truncated at EOF exactly like the single-call path — rejecting it
// broke DeepSeek-V4.1-Flash shard 1/5, a 5,782,365-byte header-only
// file whose second 4MiB header Range ends mid-subrange. Callers
// that need an exact length (tensor/expert loads) enforce it via
// cacheChunkSized, so an EOF-short result never passes as weights.
func fetchRangeParallel(fetch func(start, length int64) ([]byte, error), start, length int64) ([]byte, error) {
	return fetchRangeParallelInto(func(s int64, buf []byte) (int, error) {
		data, err := fetch(s, int64(len(buf)))
		if err != nil {
			return 0, err
		}
		return copy(buf, data), nil
	}, start, length)
}

// fetchRangeParallelInto is fetchRangeParallel writing each subrange
// directly into its slice of the output buffer: no per-subrange
// allocation, no assembly copy (a 34MiB tensor previously allocated
// and copied every byte twice).
func fetchRangeParallelInto(fetchInto func(start int64, buf []byte) (int, error), start, length int64) ([]byte, error) {
	workers := rangeParallelWorkers()
	if workers <= 1 || length <= rangeFetchMinChunk {
		buf := make([]byte, length)
		n, err := fetchInto(start, buf)
		if err != nil {
			return nil, err
		}
		return buf[:n], nil
	}
	chunk := rangeChunkSize(length, workers)
	nChunks := int((length + chunk - 1) / chunk)
	if workers > nChunks {
		workers = nChunks
	}
	out := make([]byte, length)
	errs := make([]error, nChunks)
	gots := make([]int64, nChunks)
	for i := range gots {
		gots[i] = -1 // not fetched (scheduling stopped)
	}
	var next atomic.Int64
	var failed atomic.Bool
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for !failed.Load() {
				i := int(next.Add(1) - 1)
				if i >= nChunks {
					return
				}
				off := int64(i) * chunk
				n := chunk
				if off+n > length {
					n = length - off
				}
				got, err := fetchInto(start+off, out[off:off+n])
				if err == nil && (got < 0 || int64(got) > n) {
					err = fmt.Errorf("subrange %d: %d bytes, want at most %d", i, got, n)
				}
				gots[i] = int64(got)
				if err != nil {
					errs[i] = err
					failed.Store(true)
					return
				}
				if int64(got) < n {
					// Proven EOF (see fetchRangeParallel): nothing
					// beyond this subrange exists; stop scheduling.
					failed.Store(true)
					return
				}
			}
		}()
	}
	wg.Wait()
	// A short subrange proves EOF at off+got; take the earliest.
	// Subranges are grabbed in order, so every subrange before the
	// EOF one was already fetched; subranges at/after EOF may have
	// errored (416 past end of file) or never run — both are moot.
	eof := length
	for i := 0; i < nChunks; i++ {
		off := int64(i) * chunk
		n := chunk
		if off+n > length {
			n = length - off
		}
		if errs[i] == nil && gots[i] >= 0 && gots[i] < n && off+gots[i] < eof {
			eof = off + gots[i]
		}
	}
	for i := 0; i < nChunks; i++ {
		off := int64(i) * chunk
		if off >= eof {
			continue
		}
		n := chunk
		if off+n > length {
			n = length - off
		}
		if errs[i] != nil {
			return nil, errs[i]
		}
		if gots[i] < 0 || (off+gots[i] < eof && gots[i] != n) {
			return nil, fmt.Errorf("subrange %d: %d bytes, want %d", i, gots[i], n)
		}
	}
	return out[:eof], nil
}

// fetchRangeParallelURL is fetchRangeParallelInto against a raw URL
// (the fetch cache's default FetchRange).
func fetchRangeParallelURL(url string, start, length int64) ([]byte, error) {
	return fetchRangeParallelInto(func(s int64, buf []byte) (int, error) {
		return fetchRangeInto(url, s, buf)
	}, start, length)
}

// fetchModelRangeSourced is the hybrid range source (hybrid.go): a
// local GGUF/.part covering the range serves it from SSD
// (local=true, zero network); only missing ranges go to the CDN by
// parallel subranges. A complete-but-truncated local file does not
// cover the range, so this falls through to the CDN — demand tensor
// loads still error on that via fetchModelChunk (local_gguf.go),
// header/prewarm ranges get the missing bytes instead of short ones.
func fetchModelRangeSourced(m Model, start, length int64) ([]byte, bool, error) {
	if data, ok := localModelRange(m, start, length); ok {
		return data, true, nil
	}
	url := hfURL(m)
	data, err := fetchRangeParallelInto(func(s int64, buf []byte) (int, error) {
		return fetchRangeInto(url, s, buf)
	}, start, length)
	return data, false, err
}

// fetchModelRange is fetchModelRangeSourced without the source flag.
func fetchModelRange(m Model, start, length int64) ([]byte, error) {
	data, _, err := fetchModelRangeSourced(m, start, length)
	return data, err
}

func tensorElements(t TensorInfo) uint64 {
	n := uint64(1)
	for _, d := range t.Dims {
		n *= d
	}
	return n
}

// tensorBytes returns the on-disk size from the ggml type geometry in
// dequant.go, or 0 for an unknown type. Callers must treat 0 as an error,
// never as a fetch length. Correct IQ geometry is what makes expert slice
// offsets right: an IQ1_S expert slice is elems/256*50 bytes, not elems.
func tensorBytes(t TensorInfo) uint64 {
	info, ok := ggmlTypes[t.Type]
	if !ok {
		return 0
	}
	return tensorElements(t) / uint64(info.blockElems) * uint64(info.blockBytes)
}

// dequantTensor converts raw tensor bytes to float32 via the exact
// dequantizers. Prefer quantMatrix (qmatvec.go) when only a matvec is
// needed: this allocates rows*cols float32, which is exactly the OOM
// shape for large layers. Unknown/non-block-multiple tensors fail via
// validateDequant instead of returning fabricated weights.
func dequantTensor(t TensorInfo, data []byte) ([]float32, error) {
	if err := validateDequant(t); err != nil {
		return nil, err
	}
	info := ggmlTypes[t.Type]
	var out []float32
	if fn, ok := scalarDequantizer(t.Type); ok {
		out = fn(data)
	} else if fn, ok := blockDequantizerInto(t.Type); ok {
		// One preallocated output, blocks decoded in place: no per-block
		// slice allocation. Callers that only need a matvec should use
		// quantMatrix instead and skip this tensor-sized buffer entirely.
		out = make([]float32, 0, tensorElements(t))
		scratch := make([]float32, info.blockElems)
		for i := 0; i+info.blockBytes <= len(data); i += info.blockBytes {
			fn(data[i:i+info.blockBytes], scratch)
			out = append(out, scratch...)
		}
	} else {
		return nil, fmt.Errorf("tensor %s: %s marked exact but has no dequantizer", t.Name, info.name)
	}
	if want := tensorElements(t); uint64(len(out)) != want {
		return nil, fmt.Errorf("%s: dequantized %d values from %d bytes, want %d (truncated fetch?)", t.Name, len(out), len(data), want)
	}
	return out, nil
}

func cacheChunk(key string, fetch func() ([]byte, error)) ([]byte, bool, error) {
	return cacheChunkSized(key, 0, fetch)
}

// cacheChunkSized serves a chunk from the SSD cache or fetches and stores
// it. When want > 0, a cached or fetched chunk of the wrong length is
// rejected (a truncated earlier write must not poison later decodes), and
// writes are atomic via temp file + rename so parallel expert fetches and
// crashes cannot leave half a slice behind.
//
// Fase5: this delegates to the budgeted expert fetch cache
// (fetch_cache.go) — same directory and sha256(key)+".bin" names, so
// chunks cached by earlier runs are reused, but now with singleflight
// dedup (demand joining an in-flight prefetch pays no second CDN pull),
// an SSD LRU budget, an optional RAM tier and hit/CDN metrics. Every
// caller in the tree (shard, architecture, qwen4exp, deepseek41,
// glimmer) goes through here, so this one delegation wires them all.
// Returned slices may be shared with concurrent waiters: read-only.
func cacheChunkSized(key string, want int64, fetch func() ([]byte, error)) ([]byte, bool, error) {
	return cachedChunkBudgeted(key, want, fetch)
}

// fetchTensorRawRemote pulls a tensor's raw GGML bytes (CDN Range / SSD
// cache) without dequantizing: the quantized-resident path. The cache
// key matches the dequantized load, so both share cached chunks.
func fetchTensorRawRemote(m Model, info *GGUFInfo, t TensorInfo) ([]byte, bool, error) {
	length := int64(tensorBytes(t))
	if length <= 0 {
		return nil, false, fmt.Errorf("%s: unknown GGUF tensor type %d, cannot size fetch", t.Name, t.Type)
	}
	start := info.DataStart + int64(t.Offset)
	key := fmt.Sprintf("%s/%s:%s:%d:%d", m.cacheID(), m.File, t.Name, start, length)
	return fetchModelChunk(m, key, start, length)
}

func loadTensorRemote(m Model, info *GGUFInfo, t TensorInfo) ([]float32, bool, error) {
	data, hit, err := fetchTensorRawRemote(m, info, t)
	if err != nil {
		return nil, hit, err
	}
	vals, err := dequantTensor(t, data)
	return vals, hit, err
}

func expertCacheKey(m Model, t TensorInfo, expert int, start, slice int64) string {
	return fmt.Sprintf("%s/%s:%s:expert%d:%d:%d", m.cacheID(), m.File, t.Name, expert, start, slice)
}

// fetchExpertSlice pulls one expert's contiguous slice of an expert tensor
// from CDN (HTTP Range) or the SSD cache. Bounds and slice alignment are
// validated before any network traffic.
func fetchExpertSlice(m Model, info *GGUFInfo, t TensorInfo, expert int) ([]byte, bool, error) {
	if len(t.Dims) < 3 {
		return nil, false, fmt.Errorf("not expert tensor %s dims %v", t.Name, t.Dims)
	}
	experts := int64(t.Dims[2])
	if experts <= 0 || int64(expert) < 0 || int64(expert) >= experts {
		return nil, false, fmt.Errorf("%s: expert %d out of range [0,%d)", t.Name, expert, experts)
	}
	total := int64(tensorBytes(t))
	if total <= 0 {
		return nil, false, fmt.Errorf("%s: unknown GGUF tensor type %d, cannot size expert slice", t.Name, t.Type)
	}
	if total%experts != 0 {
		return nil, false, fmt.Errorf("%s: %d bytes not divisible by %d experts", t.Name, total, experts)
	}
	slice := total / experts
	start := info.DataStart + int64(t.Offset) + int64(expert)*slice
	key := expertCacheKey(m, t, expert, start, slice)
	return fetchModelChunk(m, key, start, slice)
}

// decodeFetchExperts raw-fetches (no dequant) the gate/up/down slices for
// the router's choices at one layer, in parallel. This is the cache-warming
// half of decode; moeForward + cdnExpertSource is fetch+compute.
func decodeFetchExperts(m Model, info *GGUFInfo, layer int, choices []ExpertChoice) (fetchStats, error) {
	var stats fetchStats
	type job struct {
		t      TensorInfo
		expert int
	}
	// Dedupe routed experts: a repeated choice must not double-fetch or
	// double-count stats (singleflight would dedup the CDN pull anyway).
	seen := map[int]bool{}
	var experts []int
	for _, c := range choices {
		if !seen[c.Expert] {
			seen[c.Expert] = true
			experts = append(experts, c.Expert)
		}
	}
	var jobs []job
	for _, t := range info.Tensors {
		match := expertRe.FindStringSubmatch(t.Name)
		if match == nil || fmt.Sprint(layer) != match[1] {
			continue
		}
		for _, expert := range experts {
			jobs = append(jobs, job{t, expert})
		}
	}
	if len(jobs) == 0 {
		return stats, fmt.Errorf("no expert tensors for layer %d in mapped GGUF", layer)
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
			data, hit, err := fetchExpertSlice(m, info, j.t, j.expert)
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
