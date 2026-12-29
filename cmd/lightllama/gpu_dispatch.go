package main

// Engine GPU dispatch (Metal-first, opt-in).
//
// Policy, deliberately conservative until the M1 hardware gate in
// docs/metal-m1.md passes:
//   - Dispatch happens only on an explicit
//     LIGHTLLAMA_BACKEND=metal|cuda|vulkan request. auto/cpu/mlx
//     keep the CPU SIMD engine exactly as before.
//   - Only single-vector quantized matvec (decode) is dispatched,
//     only for kernel-covered types (F32/Q8_0/Q4_K/Q6_K/IQ1_S/IQ3_S on Metal), only at or
//     above LIGHTLLAMA_GPU_MIN_ELEMS (default 262144) so launch
//     overhead cannot eat small projections, and only through
//     resident device buffers (weights uploaded once, LRU-evicted
//     under LIGHTLLAMA_GPU_BUDGET_MB, estimated host+device footprint,
//     default 1/32 RAM capped at 512 MiB). Prefill matmat,
//     attention, norms etc. stay on CPU for now.
//   - Every non-dispatched matvec is counted by reason; any GPU
//     error disables dispatch for the process, logs once to stderr,
//     and that call (and all later ones) runs on CPU. The CPU result
//     is always recomputed in full on fallback, so a partial GPU
//     write can never leak into the output.
//   - Numeric contract differs from CPU: kernels accumulate float32
//     with a tree reduction, CPU uses float64 dotAcc grouping.
//     Results agree within tolerance, not bit-identically; token
//     identity on a real model is part of the M1 gate, which is why
//     auto does not dispatch yet.
//
// Resident cache identity: entries are keyed by the weight slice's
// data pointer + length + type + shape, and the entry pins the Go
// slice, so the address cannot be recycled by a different allocation
// while cached. Engine weight bytes are treated as immutable after
// newQuantMatrix; mutating them in place would stale the device copy
// (no engine path does this).

import (
	"context"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/dunkelness/lightllama/internal/gpu"
)

const (
	gpuDefaultMinElems  = 262144
	gpuDefaultBudgetMiB = 512
)

type gpuCacheKey struct {
	ptr        uintptr
	length     int
	typ        uint32
	rows, cols int
}

type gpuCacheEntry struct {
	key     gpuCacheKey
	data    []byte // pinned: prevents address reuse while cached
	mat     gpu.ResidentMatrix
	bytes   int64
	refs    int
	lastUse uint64
}

type gpuDispatcher struct {
	backend  gpu.Backend
	resident gpu.ResidentBackend
	note     string
	minElems int64
	budget   int64 // estimated host pin + device weight footprint
	baseBudget int64
	adaptiveBudget bool

	mu       sync.Mutex
	cache    map[gpuCacheKey]*gpuCacheEntry
	bytes    int64
	seq      uint64
	disabled atomic.Bool

	dispatched          atomic.Int64
	cacheHits           atomic.Int64
	uploads             atomic.Int64
	evictions           atomic.Int64
	fallbackUnsupported atomic.Int64
	fallbackSmall       atomic.Int64
	fallbackBudget      atomic.Int64
	fallbackError       atomic.Int64
}

func newGPUDispatcher(b gpu.Backend, note string, minElems, budget int64) (*gpuDispatcher, error) {
	rb, ok := b.(gpu.ResidentBackend)
	if !ok || !rb.ResidentSupported() {
		return nil, fmt.Errorf("%s backend has no resident-buffer path; executing on CPU SIMD", b.Kind())
	}
	if minElems <= 0 {
		minElems = gpuDefaultMinElems
	}
	if budget <= 0 {
		budget = gpuDefaultBudgetMiB << 20
	}
	return &gpuDispatcher{backend: b, resident: rb, note: note,
		minElems: minElems, budget: budget, baseBudget: budget,
		cache: map[gpuCacheKey]*gpuCacheEntry{}}, nil
}

func (d *gpuDispatcher) disable(err error) {
	if d.disabled.Swap(true) {
		return
	}
	fmt.Fprintf(os.Stderr,
		"lightllama: GPU dispatch (%s) disabled after error, falling back to CPU SIMD: %v\n",
		d.backend.Kind(), err)
}

// acquire returns a resident matrix for q with a held reference;
// release must be called after the launch. ok=false means run on CPU.
func (d *gpuDispatcher) acquire(q *quantMatrix) (*gpuCacheEntry, bool) {
	if len(q.data) == 0 {
		return nil, false
	}
	key := gpuCacheKey{ptr: uintptr(unsafe.Pointer(&q.data[0])),
		length: len(q.data), typ: q.typ, rows: q.rows, cols: q.cols}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.disabled.Load() {
		return nil, false
	}
	d.seq++
	if e, ok := d.cache[key]; ok {
		e.refs++
		e.lastUse = d.seq
		d.cacheHits.Add(1)
		return e, true
	}
	charge := 2 * int64(len(q.data)) // retained Go slice + Metal buffer
	if charge > d.budget {
		d.fallbackBudget.Add(1)
		return nil, false
	}
	// Evict least-recently-used unreferenced entries until it fits.
	for d.bytes+charge > d.budget {
		if !d.evictOneLocked() {
			d.fallbackBudget.Add(1)
			return nil, false
		}
	}
	mat, err := d.resident.UploadMatVecQ(q.typ, q.data, q.rows, q.cols)
	if err != nil {
		d.fallbackError.Add(1)
		d.disable(err)
		d.trimLocked(0)
		return nil, false
	}
	e := &gpuCacheEntry{key: key, data: q.data, mat: mat,
		bytes: charge, refs: 1, lastUse: d.seq}
	d.cache[key] = e
	d.bytes += e.bytes
	d.uploads.Add(1)
	return e, true
}

func (d *gpuDispatcher) evictOneLocked() bool {
	var victim *gpuCacheEntry
	for _, e := range d.cache {
		if e.refs == 0 && (victim == nil || e.lastUse < victim.lastUse) {
			victim = e
		}
	}
	if victim == nil {
		return false
	}
	delete(d.cache, victim.key)
	d.bytes -= victim.bytes
	d.evictions.Add(1)
	_ = victim.mat.Close()
	return true
}

func (d *gpuDispatcher) trimLocked(target int64) {
	for d.bytes > target && d.evictOneLocked() {
	}
}

func (d *gpuDispatcher) resizeBudget(target int64) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.budget = max64(0, target)
	d.trimLocked(d.budget)
}

func (d *gpuDispatcher) release(e *gpuCacheEntry) {
	d.mu.Lock()
	e.refs--
	target := d.budget
	if d.disabled.Load() {
		target = 0
	}
	d.trimLocked(target)
	d.mu.Unlock()
}

// tryMatVec runs q@x on the GPU into out; false means the caller must
// compute on CPU (out may hold a partial GPU write on error).
func (d *gpuDispatcher) tryMatVec(q *quantMatrix, x, out []float32) bool {
	if d.disabled.Load() {
		return false
	}
	if !gpu.MatVecSupportedTypeFor(d.backend.Kind(), q.typ) {
		d.fallbackUnsupported.Add(1)
		return false
	}
	if int64(q.rows)*int64(q.cols) < d.minElems {
		d.fallbackSmall.Add(1)
		return false
	}
	e, ok := d.acquire(q)
	if !ok {
		return false
	}
	err := e.mat.MatVecQ(context.Background(), x, out)
	d.release(e)
	if err != nil {
		d.fallbackError.Add(1)
		d.disable(err)
		d.resizeBudget(0)
		return false
	}
	d.dispatched.Add(1)
	return true
}

func (d *gpuDispatcher) statsLine() string {
	d.mu.Lock()
	entries, bytes, budget := len(d.cache), d.bytes, d.budget
	d.mu.Unlock()
	return fmt.Sprintf("%s dispatched=%d cache_hits=%d uploads=%d evictions=%d resident=%d entries/%dMiB estimated_host+device budget=%dMiB min_elems=%d fallback[unsupported=%d small=%d budget=%d error=%d] disabled=%v",
		d.backend.Kind(), d.dispatched.Load(), d.cacheHits.Load(),
		d.uploads.Load(), d.evictions.Load(), entries, bytes>>20,
		budget>>20, d.minElems, d.fallbackUnsupported.Load(),
		d.fallbackSmall.Load(), d.fallbackBudget.Load(),
		d.fallbackError.Load(), d.disabled.Load())
}

// --- process-wide dispatcher (env-driven, lazy) --------------------

var (
	gpuDispatchOnce sync.Once
	gpuDispatch     *gpuDispatcher
	activeGPUDispatcher atomic.Pointer[gpuDispatcher]
	gpuDispatchNote string
)

// gpuDefaultBudgetMiBForHost limits the resident Metal cache to a small
// share of physical RAM. Apple Silicon uses unified memory: every resident
// MTLBuffer competes with the Go heap, architecture caches, KV/state and
// macOS itself. The previous fixed 2 GiB default could reserve too much on
// 8-16 GiB machines before the IQ kernels needed by Qwen4 are even covered.
// Explicit LIGHTLLAMA_GPU_BUDGET_MB remains an operator override.
func gpuDefaultBudgetMiBForHost(memBytes int64) int64 {
	if memBytes <= 0 {
		return 256
	}
	mb := (memBytes / (32 << 20)) // 1/32 of physical RAM, expressed in MiB.
	if mb < 128 {
		return 128
	}
	if mb > gpuDefaultBudgetMiB {
		return gpuDefaultBudgetMiB
	}
	return mb
}

func gpuEnvInt64(name string, def int64) int64 {
	if v := strings.TrimSpace(os.Getenv(name)); v != "" {
		if n, err := strconv.ParseInt(v, 10, 64); err == nil && n > 0 {
			return n
		}
	}
	return def
}

// gpuDispatcherFor initialises dispatch from LIGHTLLAMA_BACKEND on
// first use. Only an explicit metal|cuda|vulkan request can enable
// it; anything else returns nil with the reason in gpuDispatchNote.
func gpuDispatcherFor() *gpuDispatcher {
	gpuDispatchOnce.Do(func() {
		req := strings.ToLower(strings.TrimSpace(os.Getenv("LIGHTLLAMA_BACKEND")))
		if req == "" || req == "auto" {
			gpuDispatchNote = "auto: CPU SIMD (Metal is explicit until end-to-end token and speed validation)"
			return
		}
		switch req {
		case "metal", "cuda", "vulkan":
		default:
			gpuDispatchNote = req + " requested: native engine on CPU SIMD"
			return
		}
		detected := map[gpu.Kind]bool{}
		for _, dev := range detectGPUs(realGPUProbe()) {
			if dev.Detected {
				detected[gpu.Kind(dev.Kind)] = true
			}
		}
		b, note, err := gpu.Select(req, detected)
		if err != nil {
			gpuDispatchNote = err.Error() + "; executing on CPU SIMD"
			return
		}
		if b.Kind() == gpu.KindCPU {
			gpuDispatchNote = note
			return
		}
		d, err := newGPUDispatcher(b, note,
			gpuEnvInt64("LIGHTLLAMA_GPU_MIN_ELEMS", gpuDefaultMinElems),
			gpuEnvInt64("LIGHTLLAMA_GPU_BUDGET_MB", gpuDefaultBudgetMiBForHost(func() int64 { mem, _ := hostProfile(); return mem }()))<<20)
		if err != nil {
			_ = b.Close()
			gpuDispatchNote = err.Error()
			return
		}
		d.adaptiveBudget = automaticResourceBudget("LIGHTLLAMA_GPU_BUDGET_MB")
		if d.adaptiveBudget {
			d.resizeBudget(resourceScaledBudget(d.baseBudget, nativeResources.level.Load()))
		}
		gpuDispatch = d
		activeGPUDispatcher.Store(d)
		startResourceCoordinator()
		gpuDispatchNote = note + "; opt-in resident matvec dispatch enabled (unsupported/small/prefill on CPU SIMD, counted)"
	})
	return gpuDispatch
}

// gpuTryMatVec is the qmatvec hook; false = compute on CPU.
func gpuTryMatVec(q *quantMatrix, x, out []float32) bool {
	d := gpuDispatcherFor()
	if d == nil {
		return false
	}
	return d.tryMatVec(q, x, out)
}

// gpuDispatchStatus is the doctor fragment. It only initialises the
// dispatcher when a GPU backend was explicitly requested, so plain
// `doctor` on CPU/auto never probes a GPU driver.
func gpuDispatchStatus() string {
	req := strings.ToLower(strings.TrimSpace(os.Getenv("LIGHTLLAMA_BACKEND")))

	if req != "metal" && req != "cuda" && req != "vulkan" {
		if req == "" || req == "auto" {
			return "off (auto: CPU SIMD until end-to-end validation)"
		}
		return "off (" + req + ": CPU SIMD)"
	}
	if d := gpuDispatcherFor(); d != nil {
		return d.statsLine()
	}
	return "off (" + gpuDispatchNote + ")"
}

// gpuStatsOnExit prints dispatch counters to stderr when
// LIGHTLLAMA_GPU_STATS=1 (M1 protocol uses it to prove dispatched>0
// and read fallback reasons; an inactive dispatcher is explicit).
func gpuStatsOnExit() {
	if os.Getenv("LIGHTLLAMA_GPU_STATS") != "1" {
		return
	}
	if d := activeGPUDispatcher.Load(); d != nil {
		fmt.Fprintf(os.Stderr, "gpu-dispatch: %s\n", d.statsLine())
		return
	}
	fmt.Fprintf(os.Stderr, "gpu-dispatch: not active (requested=%q; no dispatch counters)\n", os.Getenv("LIGHTLLAMA_BACKEND"))
}

// --- gpu-selftest ---------------------------------------------------
//
// Executable hardware gate: runs every kernel op (plus resident
// upload/reuse/close) against the CPU reference on deterministic
// pseudo-random data and reports max error + timing. On a machine
// without the requested GPU it fails loudly instead of passing on
// CPU; with cpu/auto and no GPU it passes as reference-only and says
// no GPU execution was proven. See docs/metal-m1.md for the protocol.

func runGPUSelfTest(w io.Writer, requested string) error {
	req := strings.ToLower(strings.TrimSpace(requested))
	if req == "" {
		req = strings.ToLower(strings.TrimSpace(os.Getenv("LIGHTLLAMA_BACKEND")))
	}
	if req == "" {
		req = "auto"
	}
	detected := map[gpu.Kind]bool{}
	for _, dev := range detectGPUs(realGPUProbe()) {
		if dev.Detected {
			detected[gpu.Kind(dev.Kind)] = true
		}
	}
	b, note, err := gpu.Select(req, detected)
	if err != nil {
		return err
	}
	defer b.Close()
	fmt.Fprintf(w, "gpu-selftest requested=%s backend=%s %s note=%s\n",
		req, b.Kind(), gpu.SourcesSummary(), note)
	if (req == "metal" || req == "cuda" || req == "vulkan") && b.Kind() == gpu.KindCPU {
		fmt.Fprintf(w, "gpu-selftest: FAIL (%s requested but not executing on GPU: %s)\n", req, note)
		return fmt.Errorf("gpu-selftest: %s not available: %s", req, note)
	}
	ref := gpu.NewReference()
	ctx := context.Background()
	rng := uint32(0x5EED1234)
	next := func() byte {
		rng = rng*1664525 + 1013904223
		return byte(rng >> 24)
	}
	randX := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(int(next())-128) / 64
		}
		return x
	}
	// Random GGML blocks with fixed small f16 scales (below).
	randWeights := func(typ uint32, rows, cols int) []byte {
		info := ggmlTypes[typ]
		wts := make([]byte, rows*(cols/info.blockElems)*info.blockBytes)
		for i := range wts {
			wts[i] = next()
		}
		// Fixed small f16 scales (0x2c00=0.0625, 0x2800=0.03125) so
		// magnitudes are model-like and the tolerance below is tight
		// enough to catch a wrong kernel, not just a crash.
		for blk := 0; blk < len(wts); blk += info.blockBytes {
			switch typ {
			case gpu.TypeQ8_0, gpu.TypeIQ1_S, gpu.TypeIQ3_S:
				wts[blk], wts[blk+1] = 0x00, 0x2c
			case gpu.TypeQ4_K:
				wts[blk], wts[blk+1] = 0x00, 0x2c
				wts[blk+2], wts[blk+3] = 0x00, 0x28
			case gpu.TypeQ6_K:
				wts[blk+208], wts[blk+209] = 0x00, 0x2c
			}
		}
		return wts
	}
	check := func(name string, got, want []float32) error {
		var maxErr, maxWant float64
		for i := range want {
			if e := math.Abs(float64(got[i] - want[i])); math.IsNaN(e) || math.IsInf(e, 0) || e > maxErr {
				maxErr = e
			}
			if v := math.Abs(float64(want[i])); v > maxWant {
				maxWant = v
			}
		}
		tol := 1e-3 * math.Max(1, maxWant)
		status := "ok"
		if maxErr > tol || math.IsNaN(maxErr) {
			status = "MISMATCH"
		}
		fmt.Fprintf(w, "  %-28s max_err=%.3g tol=%.3g %s\n", name, maxErr, tol, status)
		if status != "ok" {
			return fmt.Errorf("gpu-selftest: %s max_err %g > tol %g", name, maxErr, tol)
		}
		return nil
	}

	cases := []struct {
		typ        uint32
		rows, cols int
	}{
		{gpu.TypeF32, 37, 130},
		{gpu.TypeQ8_0, 33, 64},
		{gpu.TypeQ4_K, 17, 512},
		{gpu.TypeQ6_K, 17, 512},
		{gpu.TypeQ4_K, 512, 2048},
		{gpu.TypeIQ1_S, 19, 512},
		{gpu.TypeIQ3_S, 19, 512},
	}
	for _, tc := range cases {
		if !gpu.MatVecSupportedTypeFor(b.Kind(), tc.typ) {
			continue
		}
		wts := randWeights(tc.typ, tc.rows, tc.cols)
		if tc.typ == gpu.TypeF32 {
			wts = gpu.PackF32LE(randX(tc.rows * tc.cols))
		}
		x := randX(tc.cols)
		got := make([]float32, tc.rows)
		want := make([]float32, tc.rows)
		name := fmt.Sprintf("matvec %s %dx%d", ggmlTypes[tc.typ].name, tc.rows, tc.cols)
		if err := b.MatVecQ(ctx, tc.typ, wts, tc.rows, tc.cols, x, got); err != nil {
			return fmt.Errorf("gpu-selftest: %s: %w", name, err)
		}
		if err := ref.MatVecQ(ctx, tc.typ, wts, tc.rows, tc.cols, x, want); err != nil {
			return err
		}
		if err := check(name, got, want); err != nil {
			return err
		}
		// Resident path: upload once, run twice, close, reuse must error.
		if rb, ok := b.(gpu.ResidentBackend); ok && rb.ResidentSupported() {
			mat, err := rb.UploadMatVecQ(tc.typ, wts, tc.rows, tc.cols)
			if err != nil {
				return fmt.Errorf("gpu-selftest: resident %s upload: %w", name, err)
			}
			for run := 0; run < 2; run++ {
				got2 := make([]float32, tc.rows)
				if err := mat.MatVecQ(ctx, x, got2); err != nil {
					mat.Close()
					return fmt.Errorf("gpu-selftest: resident %s run %d: %w", name, run, err)
				}
				if err := check(fmt.Sprintf("resident %s #%d", ggmlTypes[tc.typ].name, run), got2, want); err != nil {
					mat.Close()
					return err
				}
			}
			if err := mat.Close(); err != nil {
				return fmt.Errorf("gpu-selftest: resident %s close: %w", name, err)
			}
			if err := mat.MatVecQ(ctx, x, got); err == nil {
				return fmt.Errorf("gpu-selftest: resident %s ran after Close", name)
			}
		}
	}

	// Elementwise ops, sizes not multiple of the 256-thread group.
	x := randX(1000)
	wt := randX(1000)
	got, want := make([]float32, 1000), make([]float32, 1000)
	if err := b.RMSNorm(ctx, x, wt, 1e-5, got); err != nil {
		return fmt.Errorf("gpu-selftest: rmsnorm: %w", err)
	}
	_ = ref.RMSNorm(ctx, x, wt, 1e-5, want)
	if err := check("rmsnorm n=1000", got, want); err != nil {
		return err
	}
	if err := b.Softmax(ctx, x, 0.125, got); err != nil {
		return fmt.Errorf("gpu-selftest: softmax: %w", err)
	}
	_ = ref.Softmax(ctx, x, 0.125, want)
	if err := check("softmax n=1000", got, want); err != nil {
		return err
	}
	gate, up := randX(10007), randX(10007)
	got, want = make([]float32, 10007), make([]float32, 10007)
	if err := b.SiLUMul(ctx, gate, up, got); err != nil {
		return fmt.Errorf("gpu-selftest: silu_mul: %w", err)
	}
	_ = ref.SiLUMul(ctx, gate, up, want)
	if err := check("silu_mul n=10007", got, want); err != nil {
		return err
	}

	// Timing: resident Q4_K 2048x2048, backend vs CPU reference.
	// Meaningful only when backend is a real GPU; on CPU both sides
	// are the reference and the line says so via backend=cpu above.
	if rb, ok := b.(gpu.ResidentBackend); ok && rb.ResidentSupported() {
		wts := randWeights(gpu.TypeQ4_K, 2048, 2048)
		x := randX(2048)
		out := make([]float32, 2048)
		mat, err := rb.UploadMatVecQ(gpu.TypeQ4_K, wts, 2048, 2048)
		if err != nil {
			return fmt.Errorf("gpu-selftest: timing upload: %w", err)
		}
		defer mat.Close()
		const iters = 20
		start := time.Now()
		for i := 0; i < iters; i++ {
			if err := mat.MatVecQ(ctx, x, out); err != nil {
				return fmt.Errorf("gpu-selftest: timing run: %w", err)
			}
		}
		gpuMs := float64(time.Since(start).Microseconds()) / 1000 / iters
		start = time.Now()
		for i := 0; i < iters; i++ {
			_ = ref.MatVecQ(ctx, gpu.TypeQ4_K, wts, 2048, 2048, x, out)
		}
		cpuMs := float64(time.Since(start).Microseconds()) / 1000 / iters
		fmt.Fprintf(w, "  timing resident Q4_K 2048x2048: %s=%.3f ms/iter cpu-reference=%.3f ms/iter (n=%d, sync launch; not model tokens/s)\n",
			b.Kind(), gpuMs, cpuMs, iters)
	}

	if b.Kind() == gpu.KindCPU {
		fmt.Fprintln(w, "gpu-selftest: PASS (CPU reference only; NO GPU execution proven)")
	} else {
		fmt.Fprintf(w, "gpu-selftest: PASS (%s ops matched CPU reference within tolerance; engine token-identity gate still required, docs/metal-m1.md)\n", b.Kind())
	}
	return nil
}
