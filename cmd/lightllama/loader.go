package main

// Weight loading and expert fetch: local file or CDN HTTP Range, SSD cache,
// dequant dispatch, and decode-time expert admission.

import (
	"fmt"
	"os"
	"strconv"
	"sync"
)

// Parallel subrange fetch for large tensors. A dense giant's FFN tensor
// is ~34 MB (Glimmer gate/up/down) and was pulled over ONE HTTP Range
// connection while the CPU sat at ~9%: CDN per-connection throughput,
// not aggregate bandwidth, is the first-token bottleneck on a cold
// cache (measured ~2-3 MB/s aggregate for the whole layer pipeline).
// Splitting a large fetch into 4 MiB subranges over several connections
// is the hf_transfer shape. A global semaphore bounds total concurrent
// subrange requests across layer fetch + next-layer prefetch + expert
// fetch, so parallelism cannot turn into a connection flood (HF 429s
// are retried by fetchRange, but not provoked on purpose).
// LIGHTLLAMA_RANGE_PARALLEL sets subrange workers per fetch (default
// 8, 1 = old single-connection behaviour).

var rangeFetchSem = make(chan struct{}, 16)

func rangeParallelWorkers() int {
	if v := os.Getenv("LIGHTLLAMA_RANGE_PARALLEL"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 1 && n <= 32 {
			return n
		}
	}
	return 8
}

const rangeFetchChunk = 4 << 20 // 4 MiB subranges

// fetchRangeParallel fetches [start, start+length) via fetch, splitting
// into chunk-sized subranges fetched concurrently (bounded by workers
// and the global semaphore) and assembled in order. Small fetches and
// workers<=1 keep the single-call path. Any subrange error or short
// read fails the whole fetch: partial tensor bytes are never returned.
func fetchRangeParallel(fetch func(start, length int64) ([]byte, error), start, length int64) ([]byte, error) {
	workers := rangeParallelWorkers()
	if workers <= 1 || length <= rangeFetchChunk {
		return fetch(start, length)
	}
	nChunks := int((length + rangeFetchChunk - 1) / rangeFetchChunk)
	if workers > nChunks {
		workers = nChunks
	}
	out := make([]byte, length)
	errs := make([]error, nChunks)
	jobs := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				off := int64(i) * rangeFetchChunk
				n := int64(rangeFetchChunk)
				if off+n > length {
					n = length - off
				}
				rangeFetchSem <- struct{}{}
				data, err := fetch(start+off, n)
				<-rangeFetchSem
				if err == nil && int64(len(data)) != n {
					err = fmt.Errorf("subrange %d: %d bytes, want %d", i, len(data), n)
				}
				if err != nil {
					errs[i] = err
					continue
				}
				copy(out[off:off+n], data)
			}
		}()
	}
	for i := 0; i < nChunks; i++ {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// fetchModelRange is fetchRangeParallel against the model's CDN URL.
func fetchModelRange(m Model, start, length int64) ([]byte, error) {
	url := hfURL(m)
	return fetchRangeParallel(func(s, n int64) ([]byte, error) {
		return fetchRange(url, s, n)
	}, start, length)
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
	return cacheChunkSized(key, length, func() ([]byte, error) {
		return fetchModelRange(m, start, length)
	})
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
	return cacheChunkSized(key, slice, func() ([]byte, error) {
		return fetchModelRange(m, start, slice)
	})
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
	var wg sync.WaitGroup
	for i, j := range jobs {
		wg.Add(1)
		go func(i int, j job) {
			defer wg.Done()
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
