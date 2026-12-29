package main

import (
	"bytes"
	"context"
	"errors"
	"math"
	"runtime"
	"strings"
	"testing"

	"github.com/dunkelness/lightllama/internal/gpu"
)

// fakeResidentBackend wraps the CPU reference with counters and
// injectable failures, so dispatcher policy (cache, budget, fallback,
// disable-on-error) is testable without GPU hardware. It reports
// KindMetal to prove routing keys off the backend, not the host OS;
// no test here claims GPU execution.
type fakeResidentBackend struct {
	*gpu.Reference
	uploads  int
	runs     int
	closes   int
	failRun  bool
	failUpld bool
}

func (f *fakeResidentBackend) Kind() gpu.Kind { return gpu.KindMetal }

func (f *fakeResidentBackend) UploadMatVecQ(typ uint32, w []byte, rows, cols int) (gpu.ResidentMatrix, error) {
	if f.failUpld {
		return nil, errors.New("injected upload failure")
	}
	f.uploads++
	mat, err := f.Reference.UploadMatVecQ(typ, w, rows, cols)
	if err != nil {
		return nil, err
	}
	return &fakeResident{parent: f, inner: mat}, nil
}

type fakeResident struct {
	parent *fakeResidentBackend
	inner  gpu.ResidentMatrix
}

func (m *fakeResident) Bytes() int { return m.inner.Bytes() }
func (m *fakeResident) MatVecQ(ctx context.Context, x, out []float32) error {
	m.parent.runs++
	if m.parent.failRun {
		out[0] = 9999 // partial write: caller must recompute on CPU
		return errors.New("injected launch failure")
	}
	return m.inner.MatVecQ(ctx, x, out)
}
func (m *fakeResident) Close() error {
	m.parent.closes++
	return m.inner.Close()
}

func testQ4KMatrix(t *testing.T, rows, cols int, seed uint32) (*quantMatrix, []float32) {
	t.Helper()
	info := ggmlTypes[gpu.TypeQ4_K]
	data := make([]byte, rows*(cols/info.blockElems)*info.blockBytes)
	rng := seed
	for i := range data {
		rng = rng*1664525 + 1013904223
		data[i] = byte(rng >> 24)
	}
	for blk := 0; blk < len(data); blk += info.blockBytes {
		data[blk], data[blk+1] = 0x00, 0x2c   // d=0.0625
		data[blk+2], data[blk+3] = 0x00, 0x28 // dmin=0.03125
	}
	q, err := newQuantMatrix(gpu.TypeQ4_K, data, rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	x := make([]float32, cols)
	for i := range x {
		rng = rng*1664525 + 1013904223
		x[i] = float32(int(byte(rng>>24))-128) / 64
	}
	return q, x
}

func closeEnough(t *testing.T, got, want []float32) {
	t.Helper()
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-3*math.Max(1, math.Abs(float64(want[i]))) {
			t.Fatalf("out[%d]=%v want %v", i, got[i], want[i])
		}
	}
}

func TestGPUDispatchCacheHitAndFallbacks(t *testing.T) {
	fake := &fakeResidentBackend{Reference: gpu.NewReference()}
	d, err := newGPUDispatcher(fake, "test", 1, 1<<30)
	if err != nil {
		t.Fatal(err)
	}
	q, x := testQ4KMatrix(t, 64, 512, 7)
	want, err := q.matvec(x) // global dispatcher: auto -> CPU
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, q.rows)
	if !d.tryMatVec(q, x, out) {
		t.Fatal("first dispatch fell back")
	}
	closeEnough(t, out, want)
	out2 := make([]float32, q.rows)
	if !d.tryMatVec(q, x, out2) {
		t.Fatal("second dispatch fell back")
	}
	closeEnough(t, out2, want)
	if fake.uploads != 1 || d.cacheHits.Load() != 1 || d.dispatched.Load() != 2 {
		t.Fatalf("uploads=%d hits=%d dispatched=%d, want 1/1/2",
			fake.uploads, d.cacheHits.Load(), d.dispatched.Load())
	}

	// Unsupported type (Q5_K=13) falls back, counted.
	info := ggmlTypes[13]
	q5, err := newQuantMatrix(13, make([]byte, 8*(512/info.blockElems)*info.blockBytes), 8, 512)
	if err != nil {
		t.Fatal(err)
	}
	if d.tryMatVec(q5, x, make([]float32, 8)) || d.fallbackUnsupported.Load() != 1 {
		t.Fatal("Q5_K not counted as unsupported fallback")
	}
	// Small shape under minElems falls back, counted.
	d2, _ := newGPUDispatcher(fake, "test", 1<<40, 1<<30)
	if d2.tryMatVec(q, x, out) || d2.fallbackSmall.Load() != 1 {
		t.Fatal("small shape not counted as small fallback")
	}
	if line := d.statsLine(); !strings.Contains(line, "dispatched=2") ||
		!strings.Contains(line, "fallback[unsupported=1") {
		t.Fatalf("stats line: %s", line)
	}
}

func TestGPUDispatchBudgetEviction(t *testing.T) {
	fake := &fakeResidentBackend{Reference: gpu.NewReference()}
	q1, x := testQ4KMatrix(t, 64, 512, 11)
	q2, _ := testQ4KMatrix(t, 64, 512, 22)
	// Budget fits exactly one of the two same-size matrices.
	d, err := newGPUDispatcher(fake, "test", 1, 2*int64(len(q1.data)))
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, 64)
	for i, q := range []*quantMatrix{q1, q2, q1} {
		if !d.tryMatVec(q, x, out) {
			t.Fatalf("dispatch %d fell back", i)
		}
		want, _ := q.matvec(x)
		closeEnough(t, out, want)
	}
	if fake.uploads != 3 || d.evictions.Load() != 2 || fake.closes != 2 {
		t.Fatalf("uploads=%d evictions=%d closes=%d, want 3/2/2",
			fake.uploads, d.evictions.Load(), fake.closes)
	}
	// A matrix larger than the whole budget falls back, counted.
	dSmall, _ := newGPUDispatcher(fake, "test", 1, 16)
	if dSmall.tryMatVec(q1, x, out) || dSmall.fallbackBudget.Load() != 1 {
		t.Fatal("oversize matrix not counted as budget fallback")
	}
}

func TestGPUDispatchErrorDisablesAndFallsBack(t *testing.T) {
	fake := &fakeResidentBackend{Reference: gpu.NewReference(), failRun: true}
	d, _ := newGPUDispatcher(fake, "test", 1, 1<<30)
	q, x := testQ4KMatrix(t, 64, 512, 33)
	out := make([]float32, q.rows)
	if d.tryMatVec(q, x, out) {
		t.Fatal("failing launch reported as dispatched")
	}
	if !d.disabled.Load() || d.fallbackError.Load() != 1 {
		t.Fatalf("disabled=%v errors=%d", d.disabled.Load(), d.fallbackError.Load())
	}
	runs := fake.runs
	if d.tryMatVec(q, x, out) || fake.runs != runs {
		t.Fatal("disabled dispatcher launched again")
	}
	// Upload failure also disables.
	fake2 := &fakeResidentBackend{Reference: gpu.NewReference(), failUpld: true}
	d2, _ := newGPUDispatcher(fake2, "test", 1, 1<<30)
	if d2.tryMatVec(q, x, out) || !d2.disabled.Load() {
		t.Fatal("upload failure did not disable dispatch")
	}
	// Non-resident backend is refused at construction.
	if _, err := newGPUDispatcher(&nonResidentBackend{}, "test", 1, 1); err == nil {
		t.Fatal("non-resident backend accepted")
	}
}

type nonResidentBackend struct{ gpu.Reference }

func (nonResidentBackend) ResidentSupported() bool { return false }
func (nonResidentBackend) UploadMatVecQ(uint32, []byte, int, int) (gpu.ResidentMatrix, error) {
	return nil, gpu.ErrUnsupported
}

func TestGPUSelfTestCPUAndExplicitMetal(t *testing.T) {
	var buf bytes.Buffer
	if err := runGPUSelfTest(&buf, "cpu"); err != nil {
		t.Fatalf("cpu selftest: %v\n%s", err, buf.String())
	}
	if !strings.Contains(buf.String(), "PASS (CPU reference only; NO GPU execution proven)") {
		t.Fatalf("cpu selftest output:\n%s", buf.String())
	}
	// Explicit metal must fail loudly where it cannot execute (this
	// VM / default build). On a darwin metal build it should pass on
	// hardware instead, so only assert the failure off-darwin.
	if runtime.GOOS != "darwin" {
		buf.Reset()
		if err := runGPUSelfTest(&buf, "metal"); err == nil {
			t.Fatalf("metal selftest passed without GPU:\n%s", buf.String())
		}
		if !strings.Contains(buf.String(), "FAIL") {
			t.Fatalf("metal selftest output:\n%s", buf.String())
		}
	}
	if err := runGPUSelfTest(&buf, "tpu"); err == nil {
		t.Fatal("unknown backend accepted")
	}
}

func TestGPUUnifiedBudgetShrink(t *testing.T) {
	fake := &fakeResidentBackend{Reference: gpu.NewReference()}
	q, _ := testQ4KMatrix(t, 64, 512, 81)
	cost := 2 * int64(len(q.data))
	d, _ := newGPUDispatcher(fake, "test", 1, cost)
	e, ok := d.acquire(q)
	if !ok || d.bytes != cost {
		t.Fatal("host plus device charge not applied")
	}
	d.resizeBudget(cost/2)
	if fake.closes != 0 {
		t.Fatal("in-use GPU matrix evicted")
	}
	d.release(e)
	if fake.closes != 1 || d.bytes != 0 {
		t.Fatal("released matrix not evicted after pressure shrink")
	}
}

func TestGPUDefaultBudgetForHost(t *testing.T) {
	for _, tc := range []struct{ mem, want int64 }{
		{0, 256}, {2<<30, 128}, {8<<30, 256}, {16<<30, 512}, {32<<30, 512},
	} {
		if got := gpuDefaultBudgetMiBForHost(tc.mem); got != tc.want {
			t.Fatalf("memory=%d: budget=%d, want %d", tc.mem, got, tc.want)
		}
	}
}
