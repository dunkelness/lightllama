package main

// Weight loading and expert fetch: local file or CDN HTTP Range, SSD cache,
// dequant dispatch, and decode-time expert admission.

import (
	"fmt"
	"math"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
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

// --- CDN fetch scheduling: priority, redirect cache, adaptivity ------
//
// Audit of the cold path this fixes (fetchRangeInto, main.go, is the
// wire primitive and is unchanged): every subrange request went to
// the HF /resolve/ URL and paid a 302 redirect hop (extra RTT, extra
// host, rate-limit surface) before reaching the CDN; demand and
// speculative prefetch subranges queued FIFO on rangeFetchSem, so a
// burst of next-layer prefetch could occupy every slot while the
// current layer's routed experts waited; subrange size ignored both
// measured per-connection throughput and how many fetches were
// already saturating the semaphore (24 slices x 2 subranges = 48
// requests where 24 would do); and there were no request/latency
// metrics to see any of it. The pieces below sit in front of
// fetchRangeInto on the URL path only — generic fetchRangeParallel
// (tests, local sources) keeps its exact old behaviour. Each piece
// has a kill switch: LIGHTLLAMA_RANGE_PRIORITY=0,
// LIGHTLLAMA_RANGE_REDIRECT_CACHE=0, LIGHTLLAMA_RANGE_ADAPTIVE=0,
// LIGHTLLAMA_HEADER_CACHE=0. Bytes are never transformed: same
// ranges, same buffers, same proven-EOF contract.

// cdnFetchMetrics counts the wire-level events the chunk cache
// cannot see (it counts slices/bytes; this counts requests).
type cdnFetchMetrics struct {
	Requests              int64 `json:"cdn_requests"`
	RequestBytes          int64 `json:"cdn_request_bytes"`
	RedirectResolves      int64 `json:"cdn_redirect_resolves"`
	RedirectCacheHits     int64 `json:"cdn_redirect_cache_hits"`
	RedirectInvalidations int64 `json:"cdn_redirect_invalidations"`
	RedirectProbeErrors   int64 `json:"cdn_redirect_probe_errors"`
	MirrorFallbacks       int64 `json:"cdn_mirror_fallbacks"`
	HeaderCacheHits       int64 `json:"cdn_header_cache_hits"`
	GateWaitDemandMs      int64 `json:"cdn_gate_wait_demand_ms"`
	GateWaitPrefetchMs    int64 `json:"cdn_gate_wait_prefetch_ms"`
	ThroughputBps         int64 `json:"cdn_throughput_bps"` // EWMA per request
}

var cdnCounters struct {
	requests, requestBytes, resolves, redirectHits, invalidations atomic.Int64
	probeErrors, mirrorFallbacks, headerHits                      atomic.Int64
	gateWaitDemandNs, gateWaitPrefetchNs                          atomic.Int64
}

func cdnFetchMetricsSnapshot() cdnFetchMetrics {
	return cdnFetchMetrics{
		Requests:              cdnCounters.requests.Load(),
		RequestBytes:          cdnCounters.requestBytes.Load(),
		RedirectResolves:      cdnCounters.resolves.Load(),
		RedirectCacheHits:     cdnCounters.redirectHits.Load(),
		RedirectInvalidations: cdnCounters.invalidations.Load(),
		RedirectProbeErrors:   cdnCounters.probeErrors.Load(),
		MirrorFallbacks:       cdnCounters.mirrorFallbacks.Load(),
		HeaderCacheHits:       cdnCounters.headerHits.Load(),
		GateWaitDemandMs:      cdnCounters.gateWaitDemandNs.Load() / int64(time.Millisecond),
		GateWaitPrefetchMs:    cdnCounters.gateWaitPrefetchNs.Load() / int64(time.Millisecond),
		ThroughputBps:         globalCDNThroughput.snapshot(),
	}
}

// cdnGate is the priority scheduler in front of rangeFetchSem.
// Capacity matches the semaphore, so admitted subranges never queue
// FIFO behind speculative work inside fetchRangeInto: the queue
// lives here, where demand jumps it. Rules:
//   - demand admits whenever a slot is free, ahead of any queued
//     prefetch (queued prefetch never steals a freed slot while
//     demand is waiting);
//   - prefetch admits freely while no demand is in flight (warming
//     during compute uses the whole pipe), but while demand runs it
//     may only fill up to capacity-reserve (reserve = capacity/4
//     slots stay instantly available for the next demand burst),
//     with a floor of capacity/8 concurrent prefetches so warming
//     never starves outright during a long demand stream;
//   - prefetch admission is FIFO by ticket, preserving the ranked
//     order PrefetchLayer scheduled in (most likely expert first).
//
// Trunk layer-prefetch and lm-head/embed demand enter as demand
// (their callers do not tag them speculative); the split that
// matters for first token — routed-expert/trunk demand versus
// predicted-expert prefetch — is exact.
type cdnGate struct {
	mu         sync.Mutex
	cond       *sync.Cond
	capacity   int // hard semaphore ceiling; immutable
	limit      int // adaptive concurrency, under mu
	good       int
	lastCut    time.Time
	inDemand   int
	inPrefetch int
	waitDemand int
	nextTicket int64
	headTicket int64
	reserveIdle bool // optional strict demand lane, immutable once published
}

func newCDNGate(capacity int) *cdnGate {
	if capacity < 1 {
		capacity = 1
	}
	g := &cdnGate{capacity: capacity, limit: capacity}
	g.cond = sync.NewCond(&g.mu)
	return g
}

func (g *cdnGate) acquire(prefetch bool) time.Duration {
	start := time.Now()
	g.mu.Lock()
	defer g.mu.Unlock()
	if !prefetch {
		g.waitDemand++
		for g.inDemand+g.inPrefetch >= g.limit {
			g.cond.Wait()
		}
		g.waitDemand--
		g.inDemand++
		wait := time.Since(start)
		cdnCounters.gateWaitDemandNs.Add(int64(wait))
		return wait
	}
	ticket := g.nextTicket
	g.nextTicket++
	for {
		reserve := max(1, g.limit/4)
		floor := max(1, g.limit/8)
		total := g.inDemand + g.inPrefetch
		if ticket == g.headTicket && total < g.limit && g.waitDemand == 0 &&
			((g.inDemand == 0 && !g.reserveIdle) || total < g.limit-reserve || g.inPrefetch < floor) {
			break
		}
		g.cond.Wait()
	}
	g.headTicket++
	g.inPrefetch++
	g.cond.Broadcast() // next prefetch ticket may also fit
	wait := time.Since(start)
	cdnCounters.gateWaitPrefetchNs.Add(int64(wait))
	return wait
}

func (g *cdnGate) release(prefetch bool) {
	g.mu.Lock()
	if prefetch {
		g.inPrefetch--
	} else {
		g.inDemand--
	}
	g.cond.Broadcast()
	g.mu.Unlock()
}

func (g *cdnGate) load() (inFlight, waitingDemand int) {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.inDemand + g.inPrefetch, g.waitDemand
}

// observeResult is additive-increase/multiplicative-decrease. Only
// congestion-like failures cut concurrency; invalid ranges/not-found
// cannot poison the scheduler. Existing requests are never cancelled.
func (g *cdnGate) observeResult(err error, now time.Time) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if err != nil {
		msg := strings.ToLower(err.Error())
		congested := strings.Contains(msg, "status=429") ||
			strings.Contains(msg, "status=503") || strings.Contains(msg, "status=502") ||
			strings.Contains(msg, "timeout") || strings.Contains(msg, "deadline exceeded")
		if congested {
			g.good = 0
			// A burst of concurrently failing requests counts as one cut.
			if g.lastCut.IsZero() || now.Sub(g.lastCut) >= 2*time.Second {
				g.limit = max(1, g.limit/2)
				g.lastCut = now
				g.cond.Broadcast()
			}
		}
		return
	}
	g.good++
	if g.good >= 16 && g.limit < g.capacity && now.Sub(g.lastCut) >= 2*time.Second {
		g.limit++
		g.good = 0
		g.cond.Broadcast()
	} else if g.good >= 16 {
		g.good = 16
	}
}

func (g *cdnGate) activeLimit() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.limit
}

// Prefetch belongs behind current demand. Once we have throughput
// data, budget about two seconds of aggregate wire traffic, bounded
// to avoid a long queue of speculative requests.
func adaptivePrefetchBudget(bps int64, limit, waiting int, pressure int32) int64 {
	if bps <= 0 && waiting == 0 && pressure == 0 {
		return -1 // preserve cold-start behavior until measured
	}
	if waiting > 0 || pressure >= 2 {
		return 8 << 20
	}
	if bps <= 0 {
		return 16 << 20
	}
	budget := bps * int64(max(1, limit)) * 2
	budget = min64(64<<20, max64(8<<20, budget))
	if pressure == 1 {
		budget /= 2
	}
	return budget
}

var globalCDNGate atomic.Pointer[cdnGate]

// cdnRedirectCache memoizes the final URL behind a redirecting
// resolve URL (HF /resolve/ -> signed CDN URL), singleflight per
// URL, so hundreds of subrange requests pay one redirect hop per
// TTL instead of one each — and stop hammering the resolve host,
// whose 429s the retry loop would otherwise eat. A 403/410 from a
// cached final URL (signed-URL expiry) invalidates and re-resolves
// once. Probe failure caches "no redirect" briefly and falls back
// to the old per-request behaviour; it never fails a fetch.
type cdnRedirectEntry struct {
	final   string
	expires time.Time
}

type cdnRedirectCall struct {
	done  chan struct{}
	final string
}

type cdnRedirectCache struct {
	mu       sync.Mutex
	entries  map[string]cdnRedirectEntry
	inflight map[string]*cdnRedirectCall
	probe    func(raw string) (final string, ttl time.Duration, err error)
}

func newCDNRedirectCache() *cdnRedirectCache {
	return &cdnRedirectCache{
		entries:  map[string]cdnRedirectEntry{},
		inflight: map[string]*cdnRedirectCall{},
		probe:    cdnProbeRedirect,
	}
}

func (c *cdnRedirectCache) resolve(raw string) string {
	now := time.Now()
	c.mu.Lock()
	if e, ok := c.entries[raw]; ok && now.Before(e.expires) {
		c.mu.Unlock()
		cdnCounters.redirectHits.Add(1)
		return e.final
	}
	if call, ok := c.inflight[raw]; ok {
		c.mu.Unlock()
		<-call.done
		cdnCounters.redirectHits.Add(1)
		return call.final
	}
	call := &cdnRedirectCall{done: make(chan struct{}), final: raw}
	c.inflight[raw] = call
	c.mu.Unlock()

	final, ttl, err := c.probe(raw)
	cdnCounters.resolves.Add(1)
	if err != nil {
		cdnCounters.probeErrors.Add(1)
		final, ttl = raw, 30*time.Second // negative cache: old behaviour, no probe storm
	}
	if ttl > 0 {
		if cap := redirectTTLSeconds(); cap > 0 && ttl > cap {
			ttl = cap
		}
		c.mu.Lock()
		c.entries[raw] = cdnRedirectEntry{final: final, expires: time.Now().Add(ttl)}
		c.mu.Unlock()
	}
	call.final = final
	c.mu.Lock()
	delete(c.inflight, raw)
	c.mu.Unlock()
	close(call.done)
	return final
}

func (c *cdnRedirectCache) invalidate(raw string) {
	c.mu.Lock()
	delete(c.entries, raw)
	c.mu.Unlock()
	cdnCounters.invalidations.Add(1)
}

var globalCDNRedirects atomic.Pointer[cdnRedirectCache]

func init() {
	gate := newCDNGate(cap(rangeFetchSem))
	// A/B option: keep demand slots free even between layer requests.
	// Default retains the old full-link warm-up behavior.
	gate.reserveIdle = os.Getenv("LIGHTLLAMA_CDN_STRICT_RESERVE") == "1"
	globalCDNGate.Store(gate)
	globalCDNRedirects.Store(newCDNRedirectCache())
}

func redirectTTLSeconds() time.Duration {
	if v := strings.TrimSpace(os.Getenv("LIGHTLLAMA_RANGE_REDIRECT_TTL_SEC")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return time.Duration(n) * time.Second
		}
	}
	return 0
}

// shouldProbeRedirect limits probing to URLs that actually
// redirect in practice — HF resolve URLs and mirrors preserving
// their /resolve/ path. A direct CDN URL would pay one extra
// request and a serial RTT before its first slice for a memo that
// only says "no redirect". LIGHTLLAMA_RANGE_REDIRECT_CACHE=all
// probes every URL.
func shouldProbeRedirect(raw string) bool {
	if strings.EqualFold(strings.TrimSpace(os.Getenv("LIGHTLLAMA_RANGE_REDIRECT_CACHE")), "all") {
		return true
	}
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	host := strings.ToLower(u.Hostname())
	return host == "huggingface.co" || strings.HasSuffix(host, ".huggingface.co") ||
		host == "hf.co" || strings.Contains(u.Path, "/resolve/")
}

// cdnProbeRedirect issues one Range bytes=0-0 request without
// following redirects — exactly the shape of a real subrange fetch,
// so the Location it learns is the one real fetches would get. The
// probe holds a rangeFetchSem slot like any other CDN request.
func cdnProbeRedirect(raw string) (string, time.Duration, error) {
	req, err := http.NewRequest("GET", raw, nil)
	if err != nil {
		return raw, 0, err
	}
	req.Header.Set("User-Agent", "LightLlama/"+buildVersion())
	req.Header.Set("Range", "bytes=0-0")
	client := *cdnClient
	client.Timeout = 20 * time.Second
	client.CheckRedirect = func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}
	rangeFetchSem <- struct{}{}
	resp, err := client.Do(req)
	<-rangeFetchSem
	if err != nil {
		return raw, 0, err
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusMovedPermanently, http.StatusFound, http.StatusSeeOther,
		http.StatusTemporaryRedirect, http.StatusPermanentRedirect:
		loc := resp.Header.Get("Location")
		if loc == "" {
			return raw, 30 * time.Second, nil
		}
		base, err := url.Parse(raw)
		if err != nil {
			return raw, 0, err
		}
		final, err := base.Parse(loc)
		if err != nil || (final.Scheme != "http" && final.Scheme != "https") || final.Host == "" {
			return raw, 30 * time.Second, nil
		}
		return final.String(), redirectExpiryTTL(final), nil
	case http.StatusPartialContent:
		// The probe asked for bytes=0-0; a 206 claiming any other
		// span proves this endpoint does not serve ranges as asked,
		// so its "no redirect" answer must not be memoized.
		if start, end, _, ok := parseContentRange(resp.Header.Get("Content-Range")); !ok || start != 0 || end != 0 {
			return raw, 0, fmt.Errorf("redirect probe: Content-Range %q does not cover bytes=0-0", resp.Header.Get("Content-Range"))
		}
		return raw, 10 * time.Minute, nil // no redirect: memoize that too
	case http.StatusOK:
		return raw, 10 * time.Minute, nil // no redirect (Range ignored): memoize that too
	default:
		return raw, 0, fmt.Errorf("redirect probe status=%s", resp.Status)
	}
}

// redirectExpiryTTL caps the memo at 10 minutes, or at a signed
// URL's own expiry (epoch-seconds query param) minus a minute.
func redirectExpiryTTL(final *url.URL) time.Duration {
	ttl := 10 * time.Minute
	for k, vs := range final.Query() {
		if !strings.Contains(strings.ToLower(k), "expir") || len(vs) == 0 {
			continue
		}
		if epoch, err := strconv.ParseInt(vs[0], 10, 64); err == nil {
			if d := time.Until(time.Unix(epoch, 0)) - time.Minute; d < ttl {
				ttl = d
			}
		}
	}
	if ttl < 0 {
		return 0 // already expired on paper: use once, do not memoize
	}
	return ttl
}

// cdnThroughput is the EWMA of per-request CDN throughput, the
// signal subrange sizing adapts to. Samples are whole subrange
// fetches (redirect hop included when uncached, retries included),
// so it measures what a request actually costs, not link speed.
type cdnThroughput struct {
	mu      sync.Mutex
	bps     float64
	samples int64
}

var globalCDNThroughput cdnThroughput

func (t *cdnThroughput) record(n int64, d time.Duration) {
	if n < 256<<10 || d <= 0 {
		return
	}
	sample := float64(n) / d.Seconds()
	if sample < 16<<10 || sample > 4<<30 {
		return // sanity: clock/loopback artefacts must not size chunks
	}
	t.mu.Lock()
	if t.samples == 0 {
		t.bps = sample
	} else {
		t.bps += 0.25 * (sample - t.bps)
	}
	t.samples++
	t.mu.Unlock()
}

func (t *cdnThroughput) snapshot() int64 {
	t.mu.Lock()
	defer t.mu.Unlock()
	return int64(t.bps)
}

func (t *cdnThroughput) reset() {
	t.mu.Lock()
	t.bps, t.samples = 0, 0
	t.mu.Unlock()
}

const (
	rangeAdaptiveMinChunk = 512 << 10
	rangeAdaptiveMaxChunk = 8 << 20
	// Target subrange duration: long enough that a redirect/RTT
	// hop is a small tax, short enough that a straggler connection
	// or a priority change drains in well under a second.
	rangeAdaptiveTargetMs = 400
)

// adaptiveRangeChunkSize sizes subranges from measured throughput
// and current gate load, where rangeChunkSize only saw length:
//   - throughput known: aim for ~400ms per subrange, clamped
//     [512KiB, 8MiB] (fast CDN = fewer, larger requests; slow CDN
//     = smaller chunks, better load balance and faster drain when
//     demand preempts prefetch);
//   - gate saturated (a whole layer of slices already in flight):
//     at most 1 subrange per slice up to 8MiB — parallelism across
//     slices already fills the pipe, splitting each slice only
//     doubles request count and queue depth. Half-saturated: 2.
//   - idle gate: keep enough subranges to use the workers (a lone
//     trunk tensor must still split), but never force sub-MiB
//     chunks on a small slice just to fill workers.
func adaptiveRangeChunkSize(length int64, workers int, bps int64, inFlight, capacity int) int64 {
	if length <= 0 {
		return rangeFetchMinChunk
	}
	chunk := rangeChunkSize(length, workers)
	if bps > 0 {
		chunk = bps * rangeAdaptiveTargetMs / 1000
		if chunk < rangeAdaptiveMinChunk {
			chunk = rangeAdaptiveMinChunk
		}
		if chunk > rangeAdaptiveMaxChunk {
			chunk = rangeAdaptiveMaxChunk
		}
	}
	var minChunks int64
	switch {
	case capacity > 0 && inFlight >= capacity:
		minChunks = 1
	case capacity > 0 && inFlight >= capacity/2:
		minChunks = 2
	default:
		minChunks = int64(workers)
		if bps > 0 && minChunks > 4 {
			minChunks = 4 // fast pipe: 4 fat subranges beat 8 thin ones
		}
		if bySize := (length + (1 << 20) - 1) / (1 << 20); bySize < minChunks {
			minChunks = bySize
		}
		if minChunks < 1 {
			minChunks = 1
		}
	}
	perChunk := (length + minChunks - 1) / minChunks
	if chunk > perChunk {
		chunk = perChunk
	}
	if capacity > 0 && inFlight >= capacity/2 {
		// Saturated: enforce the per-slice request budget even
		// when measured throughput would pick smaller chunks.
		if floor := perChunk; floor > chunk {
			chunk = floor
			if chunk > rangeAdaptiveMaxChunk {
				chunk = rangeAdaptiveMaxChunk
			}
		}
	}
	if chunk < 1 {
		chunk = 1
	}
	if chunk > length {
		chunk = length
	}
	return chunk
}

// cdnMirrorURLs is the multi-source striping hook, opt-in only:
// LIGHTLLAMA_RANGE_MIRRORS="https://mirror-a,https://mirror-b"
// adds scheme+host substitutes for the primary URL (path/query
// preserved); subranges stripe round-robin across the ring and a
// failed subrange retries once on the next source. This bypasses
// a per-host concurrency/throughput cap when one exists. It is
// never on by default: a mirror is a different trust domain for
// unverified bytes, so the user must name it explicitly.
func cdnMirrorURLs(raw string) []string {
	env := strings.TrimSpace(os.Getenv("LIGHTLLAMA_RANGE_MIRRORS"))
	if env == "" {
		return []string{raw}
	}
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" {
		return []string{raw}
	}
	urls := []string{raw}
	seen := map[string]bool{raw: true}
	for _, m := range strings.Split(env, ",") {
		m = strings.TrimSpace(m)
		if m == "" {
			continue
		}
		mu, err := url.Parse(m)
		if err != nil || mu.Host == "" {
			continue
		}
		v := *u
		if mu.Scheme != "" {
			v.Scheme = mu.Scheme
		}
		v.Host = mu.Host
		if p := strings.TrimSuffix(mu.Path, "/"); p != "" {
			v.Path = p + u.Path
			v.RawPath = ""
		}
		if s := v.String(); !seen[s] {
			seen[s] = true
			urls = append(urls, s)
		}
	}
	return urls
}

var cdnFetchCounter atomic.Int64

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
	return fetchRangeParallelIntoChunk(fetchInto, start, length, 0)
}

// fetchRangeParallelIntoChunk is fetchRangeParallelInto with an
// explicit subrange size (chunkOverride > 0, the adaptive CDN
// path). workers<=1 still means one connection, exactly as before.
func fetchRangeParallelIntoChunk(fetchInto func(start int64, buf []byte) (int, error), start, length, chunkOverride int64) ([]byte, error) {
	if start < 0 || length <= 0 || start > math.MaxInt64-length {
		return nil, fmt.Errorf("CDN range fetch: invalid span start=%d length=%d", start, length)
	}
	workers := rangeParallelWorkers()
	chunk := chunkOverride
	if chunk <= 0 {
		chunk = rangeChunkSize(length, workers)
	}
	if workers <= 1 || length <= chunk || (chunkOverride <= 0 && length <= rangeFetchMinChunk) {
		buf := make([]byte, length)
		n, err := fetchInto(start, buf)
		if err != nil {
			return nil, err
		}
		return buf[:n], nil
	}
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
		// EOF exactly on a subrange boundary leaves no short
		// subrange to prove it: the first past-EOF subrange gets
		// 416 instead. A correct Range server answers 416 iff
		// start >= file size, so 416 after every earlier subrange
		// came back full proves EOF at this offset. (Splitting a
		// header step whose file ends on a 1MiB boundary used to
		// fail outright where the single-range fetch succeeded.)
		if errs[i] != nil && strings.Contains(errs[i].Error(), "status=416") && off < eof {
			full := true
			for j := 0; j < i; j++ {
				jn := chunk
				if int64(j)*chunk+jn > length {
					jn = length - int64(j)*chunk
				}
				if errs[j] != nil || gots[j] != jn {
					full = false
					break
				}
			}
			if full {
				eof = off
			}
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

// fetchRangeParallelURL is demand-priority CDN fetch against a raw
// URL (the fetch cache's default FetchRange shape).
func fetchRangeParallelURL(url string, start, length int64) ([]byte, error) {
	return fetchRangeParallelURLPriority(url, start, length, false)
}

// fetchRangeParallelURLPriority is the scheduled CDN path: redirect
// target memoized, subranges admitted through the priority gate
// (prefetch=true yields to demand), subrange size adapted to
// measured throughput and gate load, optional mirror striping.
// With every kill switch off it reduces to the old behaviour:
// rangeChunkSize subranges straight into fetchRangeInto.
func fetchRangeParallelURLPriority(rawURL string, start, length int64, prefetch bool) ([]byte, error) {
	if start < 0 || length <= 0 || start > math.MaxInt64-length {
		return nil, fmt.Errorf("CDN range fetch: length %d at %d", length, start)
	}
	urls := cdnMirrorURLs(rawURL)
	// Rotate the stripe ring per fetch so many single-range slices
	// also spread across sources, not just subranges of one fetch.
	offset := int(cdnFetchCounter.Add(1) - 1)
	workers := rangeParallelWorkers()
	var chunk int64
	stripeChunk := rangeChunkSize(length, workers)
	if speedEnvEnabled("LIGHTLLAMA_RANGE_ADAPTIVE") {
		gate := globalCDNGate.Load()
		inFlight, _ := gate.load()
		chunk = adaptiveRangeChunkSize(length, workers,
			globalCDNThroughput.snapshot(), inFlight, gate.activeLimit())
		stripeChunk = chunk
	}
	return fetchRangeParallelIntoChunk(func(s int64, buf []byte) (int, error) {
		idx := 0
		if stripeChunk > 0 {
			idx = int((s - start) / stripeChunk)
		}
		ring := offset + idx
		primary := urls[ring%len(urls)]
		n, err := cdnFetchOnce(primary, s, buf, prefetch)
		if err == nil || len(urls) < 2 || strings.Contains(err.Error(), "status=416") {
			return n, err
		}
		// Mirror fallback: one retry on the next source. A 416
		// (past EOF) is source-independent and never retried.
		alt := urls[(ring+1)%len(urls)]
		if alt == primary {
			return n, err
		}
		cdnCounters.mirrorFallbacks.Add(1)
		if n2, err2 := cdnFetchOnce(alt, s, buf, prefetch); err2 == nil {
			return n2, nil
		}
		return 0, err
	}, start, length, chunk)
}

// cdnFetchOnce fetches one subrange: memoized redirect target,
// priority-gate admission, throughput/metrics recording, and one
// re-resolve retry when a cached signed URL has expired (403/410).
func cdnFetchOnce(raw string, start int64, buf []byte, prefetch bool) (int, error) {
	final := raw
	redirects := globalCDNRedirects.Load()
	if speedEnvEnabled("LIGHTLLAMA_RANGE_REDIRECT_CACHE") && shouldProbeRedirect(raw) {
		final = redirects.resolve(raw)
	}
	var gate *cdnGate
	if speedEnvEnabled("LIGHTLLAMA_RANGE_PRIORITY") {
		gate = globalCDNGate.Load()
		gate.acquire(prefetch)
		defer gate.release(prefetch)
	}
	attempt := func(target string) (int, error) {
		t0 := time.Now()
		n, err := fetchRangeInto(target, start, buf)
		cdnCounters.requests.Add(1)
		if n > 0 {
			cdnCounters.requestBytes.Add(int64(n))
		}
		if err == nil {
			globalCDNThroughput.record(int64(n), time.Since(t0))
		}
		if gate != nil && speedEnvEnabled("LIGHTLLAMA_RANGE_ADAPTIVE") {
			gate.observeResult(err, time.Now())
		}
		return n, err
	}
	n, err := attempt(final)
	if err != nil && final != raw &&
		(strings.Contains(err.Error(), "status=403") || strings.Contains(err.Error(), "status=410")) {
		redirects.invalidate(raw)
		if fresh := redirects.resolve(raw); fresh != final {
			return attempt(fresh)
		}
	}
	return n, err
}

// isHeaderRange reports the GGUF header step shape inspectModel
// (engine.go) fetches: 4MiB steps from offset 0, headers measured
// at 5.8-13.1MB for the giant aliases. Those steps were refetched
// from the CDN on every inspect (16-22MB before the first weight
// byte, per shard, per run) while every weight slice behind them
// was SSD-cached.
func isHeaderRange(start, length int64) bool {
	return speedEnvEnabled("LIGHTLLAMA_HEADER_CACHE") &&
		start >= 0 && start < 64<<20 && length == 4<<20 && start%(4<<20) == 0
}

// fetchModelRangeSourced is the hybrid range source (hybrid.go): a
// local GGUF/.part covering the range serves it from SSD
// (local=true, zero network); only missing ranges go to the CDN by
// parallel subranges. A complete-but-truncated local file does not
// cover the range, so this falls through to the CDN — demand tensor
// loads still error on that via fetchModelChunk (local_gguf.go),
// header/prewarm ranges get the missing bytes instead of short ones.
// Header-shaped ranges go through the budgeted chunk cache (same
// LRU/budget/eviction as weight slices, keyed by model identity +
// offset), so a repeat inspect costs zero CDN bytes. want=0 in
// the cache Get: an EOF-short final header step (DeepSeek shard
// 1/5) is stored and replayed at its true short length, which is
// exactly the EOF signal inspectHeader relies on.
func fetchModelRangeSourced(m Model, start, length int64) ([]byte, bool, error) {
	if data, ok := localModelRange(m, start, length); ok {
		return data, true, nil
	}
	if isHeaderRange(start, length) {
		key := fmt.Sprintf("%s/%s:header:%d:%d", m.cacheID(), m.File, start, length)
		data, hit, err := defaultExpertFetchCache().GetSourced(key, 0,
			func() ([]byte, bool, error) {
				data, err := fetchRangeParallelURL(hfURL(m), start, length)
				return data, false, err
			})
		if hit {
			cdnCounters.headerHits.Add(1)
		}
		return data, false, err
	}
	data, err := fetchRangeParallelURL(hfURL(m), start, length)
	return data, false, err
}

// fetchModelRange is fetchModelRangeSourced without the source flag.
func fetchModelRange(m Model, start, length int64) ([]byte, error) {
	data, _, err := fetchModelRangeSourced(m, start, length)
	return data, err
}

// tensorElements is the checked element count: 0 for a zero dim or
// when the product overflows uint64. A hostile/corrupt header must
// yield an unsizeable tensor, never a wrapped small count that later
// offsets and fetch lengths are computed from.
func tensorElements(t TensorInfo) uint64 {
	n := uint64(1)
	for _, d := range t.Dims {
		if d == 0 || n > math.MaxUint64/d {
			return 0
		}
		n *= d
	}
	return n
}

// tensorBytes returns the on-disk size from the ggml type geometry in
// dequant.go, or 0 when the tensor cannot be sized exactly: unknown
// type, zero/overflowing element count, an element count that is not
// a whole number of ggml blocks (block alignment — a partial block
// has no defined on-disk size, and truncating the division would
// fetch a short slice and shift every following expert offset), or a
// byte size that does not fit int64 (every caller casts to int64 for
// fetch lengths and offsets, so a larger size would wrap negative).
// Callers must treat 0 as an error, never as a fetch length. Correct
// IQ geometry is what makes expert slice offsets right: an IQ1_S
// expert slice is elems/256*50 bytes, not elems.
func tensorBytes(t TensorInfo) uint64 {
	info, ok := ggmlTypes[t.Type]
	if !ok || info.blockElems <= 0 || info.blockBytes <= 0 {
		return 0
	}
	elems := tensorElements(t)
	if elems == 0 || elems%uint64(info.blockElems) != 0 {
		return 0
	}
	blocks := elems / uint64(info.blockElems)
	if blocks > math.MaxInt64/uint64(info.blockBytes) {
		return 0
	}
	return blocks * uint64(info.blockBytes)
}

// tensorAbsStart is DataStart+t.Offset with overflow checks: a
// header claiming an offset past int64 must fail here, not wrap to a
// negative (or small positive) fetch start.
func tensorAbsStart(info *GGUFInfo, t TensorInfo) (int64, error) {
	if info == nil || info.DataStart < 0 || t.Offset > uint64(math.MaxInt64-info.DataStart) {
		return 0, fmt.Errorf("%s: tensor offset %d with data start %d overflows int64", t.Name, t.Offset, dataStartOf(info))
	}
	return info.DataStart + int64(t.Offset), nil
}

func dataStartOf(info *GGUFInfo) int64 {
	if info == nil {
		return -1
	}
	return info.DataStart
}

// dequantTensor converts raw tensor bytes to float32 via the exact
// dequantizers. Prefer quantMatrix (qmatvec.go) when only a matvec is
// needed: this allocates rows*cols float32, which is exactly the OOM
// shape for large layers. Unknown/non-block-multiple tensors fail via
// validateDequant instead of returning fabricated weights.
func dequantTensor(t TensorInfo, data []byte) ([]float32, error) {
	if tensorBytes(t) == 0 {
		return nil, fmt.Errorf("tensor %s: dims %v type %d cannot be sized exactly (unknown type, block misalignment or overflow)", t.Name, t.Dims, t.Type)
	}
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
	start, err := tensorAbsStart(info, t)
	if err != nil {
		return nil, false, err
	}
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
	base, err := tensorAbsStart(info, t)
	if err != nil {
		return nil, false, err
	}
	if int64(expert) > 0 && slice > (math.MaxInt64-base)/int64(expert) {
		return nil, false, fmt.Errorf("%s: expert %d slice start overflows int64", t.Name, expert)
	}
	start := base + int64(expert)*slice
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
	// Ascending expert order: slices of one tensor are contiguous
	// by expert, so adjacent routed experts issue adjacent ranges
	// together (CDN edge locality; coalescing-friendly order).
	sort.Ints(experts)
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
