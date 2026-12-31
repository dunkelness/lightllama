package main

import (
	"bytes"
	"context"
	"errors"
	"math"
	"runtime"
	"strings"
	"sync/atomic"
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

	// Unsupported type (Q2_K=10) falls back, counted.
	info := ggmlTypes[10]
	q5, err := newQuantMatrix(10, make([]byte, 8*(512/info.blockElems)*info.blockBytes), 8, 512)
	if err != nil {
		t.Fatal(err)
	}
	if d.tryMatVec(q5, x, make([]float32, 8)) || d.fallbackUnsupported.Load() != 1 {
		t.Fatal("Q2_K not counted as unsupported fallback")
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

func TestGPUApple16PerformanceEnvelope(t *testing.T) {
	const mem = int64(16 << 30)
	def := ramCacheDefaultsMB("darwin", "arm64", mem)
	budget := gpuAutoBudgetMiB("darwin", "arm64", mem)
	if def.TrunkMB != 1536 || def.ExpertMB != 2048 || def.FetchMB != 4096 || budget != 4096 {
		t.Fatalf("profile=%+v gpu=%d", def, budget)
	}
	if (def.TrunkMB+def.ExpertMB+def.FetchMB+budget)<<20 > nativeCacheEnvelopeBytes("darwin", "arm64", mem) {
		t.Fatal("automatic budgets exceed shared memory envelope")
	}
	if gpuAutoBudgetMiB("darwin", "arm64", 8<<30) != 256 || gpuAutoBudgetMiB("linux", "amd64", mem) != 512 {
		t.Fatal("other host profiles changed")
	}
}

func TestGPUProtectedTrunkAdmissionAndLRU(t *testing.T) {
	fake := &fakeResidentBackend{Reference: gpu.NewReference()}
	trunk, x := testQ4KMatrix(t, 64, 512, 1)
	expert, _ := testQ4KMatrix(t, 64, 512, 2)
	expert.gpuTransient = true
	cost := 2 * int64(len(trunk.data))
	d, _ := newGPUDispatcher(fake, "test", 1, cost)
	out := make([]float32, trunk.rows)
	if !d.tryMatVec(trunk, x, out) {
		t.Fatal("trunk not dispatched")
	}
	if d.tryMatVec(expert, x, out) || d.fallbackAdmission.Load() != 1 || d.evictions.Load() != 0 {
		t.Fatal("expert evicted protected trunk")
	}
	if !d.tryMatVec(trunk, x, out) || fake.uploads != 1 {
		t.Fatal("trunk cache hit lost")
	}
	d.resizeBudget(0)
	if d.hotBytes != 0 || d.bytes != 0 || fake.closes != 1 {
		t.Fatal("pressure could not evict protected trunk")
	}
}

type fakeGroupedBackend struct {
	*fakeResidentBackend
	inter int
	failGroup bool
}

func (f *fakeGroupedBackend) GroupedSupported() bool { return true }
func (f *fakeGroupedBackend) MatVecBatchQ(ctx context.Context, mats []gpu.ResidentMatrix, x, out []float32) error {
	if f.failGroup {
		out[0] = 123456
		return errors.New("batch failed")
	}
	rows := len(out)/len(mats)
	for i, m := range mats {
		if err := m.MatVecQ(ctx, x, out[i*rows:(i+1)*rows]); err != nil {
			return err
		}
	}
	return nil
}
func (f *fakeGroupedBackend) FusedFFNQ(ctx context.Context, gate, up, down gpu.ResidentMatrix, x, out []float32) error {
	if f.failGroup {
		out[0] = 123456
		return errors.New("ffn failed")
	}
	g, u, mid := make([]float32, f.inter), make([]float32, f.inter), make([]float32, f.inter)
	if err := gate.MatVecQ(ctx, x, g); err != nil {
		return err
	}
	if err := up.MatVecQ(ctx, x, u); err != nil {
		return err
	}
	if err := f.Reference.SiLUMul(ctx, g, u, mid); err != nil {
		return err
	}
	return down.MatVecQ(ctx, mid, out)
}

func TestGPUGroupedCommandsAndFailure(t *testing.T) {
	t.Setenv("LIGHTLLAMA_METAL_FUSION", "1")
	fake := &fakeGroupedBackend{fakeResidentBackend: &fakeResidentBackend{Reference: gpu.NewReference()}, inter: 256}
	d, err := newGPUDispatcher(fake, "test", 1, 16<<20)
	if err != nil {
		t.Fatal(err)
	}
	g, x := testQ4KMatrix(t, 256, 512, 11)
	u, _ := testQ4KMatrix(t, 256, 512, 12)
	down, _ := testQ4KMatrix(t, 512, 256, 13)
	batch := make([]float32, 512)
	if !d.tryBatch([]*quantMatrix{g,u}, x, batch) {
		t.Fatal("batch fallback")
	}
	want := make([]float32, 512)
	if err := fake.Reference.MatVecQ(context.Background(), g.typ, g.data, g.rows, g.cols, x, want[:256]); err != nil {
		t.Fatal(err)
	}
	if err := fake.Reference.MatVecQ(context.Background(), u.typ, u.data, u.rows, u.cols, x, want[256:]); err != nil {
		t.Fatal(err)
	}
	closeEnough(t, batch, want)
	out := make([]float32, 512)
	if !d.tryFFN(g,u,down,x,out) || d.commands.Load() != 2 || d.dispatched.Load() != 5 || fake.uploads != 3 {
		t.Fatalf("group counts: %s", d.statsLine())
	}
	mid := make([]float32, 256)
	_ = fake.Reference.SiLUMul(context.Background(), want[:256], want[256:], mid)
	_ = fake.Reference.MatVecQ(context.Background(), down.typ, down.data, down.rows, down.cols, mid, want)
	closeEnough(t, out, want)
	fake.failGroup = true
	if d.tryBatch([]*quantMatrix{g,u}, x, batch) || !d.disabled.Load() || d.bytes != 0 {
		t.Fatal("partially written batch was accepted or not released")
	}
}

func (f *fakeGroupedBackend) MoESupported() bool { return true }
func (f *fakeGroupedBackend) MoEFFNQ(ctx context.Context, mats []gpu.ResidentMatrix, x, out []float32) error {
	for i := 0; i < len(mats)/3; i++ {
		if err := f.FusedFFNQ(ctx, mats[3*i], mats[3*i+1], mats[3*i+2], x, out[i*len(x):(i+1)*len(x)]); err != nil { return err }
	}
	return nil
}

func TestGPUMoEBatchAndFallback(t *testing.T) {
	t.Setenv("LIGHTLLAMA_METAL_FUSION", "1")
	t.Setenv("LIGHTLLAMA_METAL_MOE_BATCH", "1")
	fake := &fakeGroupedBackend{fakeResidentBackend: &fakeResidentBackend{Reference: gpu.NewReference()}, inter: 256}
	d, err := newGPUDispatcher(fake, "test", 1, 16<<20)
	if err != nil { t.Fatal(err) }
	ws := make([]expertFFNWeights, 2)
	var x []float32
	for i := range ws {
		g, input := testQ4KMatrix(t, 256, 512, uint32(11+i))
		x = input
		u, _ := testQ4KMatrix(t, 256, 512, uint32(21+i))
		down, _ := testQ4KMatrix(t, 512, 256, uint32(31+i))
		ws[i] = expertFFNWeights{Hidden: 512, Inter: 256,
			QGate: &weightMatrix{q:g, rows:256, cols:512},
			QUp: &weightMatrix{q:u, rows:256, cols:512},
			QDown: &weightMatrix{q:down, rows:512, cols:256}}
	}
	got, ok := d.tryMoE(ws, x)
	if !ok || d.commands.Load() != 1 || d.dispatched.Load() != 6 || d.moeExperts.Load() != 2 {
		t.Fatalf("group failed: %s", d.statsLine())
	}
	for i, w := range ws {
		g,u,mid := make([]float32,256),make([]float32,256),make([]float32,256)
		w.QGate.q.matvecCPUInto(x,g,1)
		w.QUp.q.matvecCPUInto(x,u,1)
		_ = fake.Reference.SiLUMul(context.Background(),g,u,mid)
		want := make([]float32,512)
		w.QDown.q.matvecCPUInto(mid,want,1)
		closeEnough(t,got[i],want)
	}
	fake.failGroup = true
	if got, ok := d.tryMoE(ws,x); ok || got != nil || !d.disabled.Load() || d.bytes != 0 {
		t.Fatal("partial output accepted or resident buffers leaked")
	}
}

func TestGPUFrequentExpertTier(t *testing.T) {
	t.Setenv("LIGHTLLAMA_METAL_HOT_EXPERTS", "1")
	fake := &fakeResidentBackend{Reference: gpu.NewReference()}
	hot,x := testQ4KMatrix(t,64,512,1)
	hot.gpuTransient = true
	cost := 2*int64(len(hot.data))
	d,_ := newGPUDispatcher(fake,"test",1,4*cost)
	out := make([]float32,64)
	if !d.tryMatVec(hot,x,out) || !d.tryMatVec(hot,x,out) || d.frequentBytes != cost {
		t.Fatal("second actual use did not promote")
	}
	for i:=0;i<8;i++ {
		cold,_ := testQ4KMatrix(t,64,512,uint32(i+11))
		cold.gpuTransient = true
		if !d.tryMatVec(cold,x,out) { t.Fatal("cold expert not dispatched") }
	}
	before := fake.uploads
	if !d.tryMatVec(hot,x,out) || fake.uploads != before { t.Fatal("hot expert lost to one-hit scan") }
	d.resizeBudget(0)
	if d.frequentBytes != 0 || d.bytes != 0 { t.Fatal("pressure failed to release hot expert") }
}

func TestGPULargeCacheReservesExpertShare(t *testing.T) {
	t.Setenv("LIGHTLLAMA_METAL_EXPERT_RESERVE","1")
	fake := &fakeResidentBackend{Reference:gpu.NewReference()}
	d,_ := newGPUDispatcher(fake,"test",1,4<<30)
	if cap := d.trunkCapLocked(); cap != 3<<30 { t.Fatalf("trunk cap=%d",cap) }
	q,x := testQ4KMatrix(t,64,512,1)
	if !d.tryMatVec(q,x,make([]float32,64)) {t.Fatal("trunk dispatch")}
	// Represent an already full trunk with a synthetic charge on its
	// sole entry; no real giant allocation is needed.
	d.mu.Lock()
	for _,e:=range d.cache { e.bytes=3<<30 }
	d.bytes,d.hotBytes=3<<30,3<<30
	d.mu.Unlock()
	q2,_:=testQ4KMatrix(t,64,512,2)
	if !d.tryMatVec(q2,x,make([]float32,64)) || d.hotBytes>d.trunkCapLocked() {t.Fatal("trunk exceeded its share")}
	t.Setenv("LIGHTLLAMA_METAL_EXPERT_RESERVE","0")
	if d.trunkCapLocked()!=d.budget {t.Fatal("reserve disable ignored")}
}

func TestGPUStableExpertReuseAcrossAllocations(t *testing.T) {
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1")
 fake:=&fakeResidentBackend{Reference:gpu.NewReference()}
 d,_:=newGPUDispatcher(fake,"test",1,1<<30)
 q,x:=testQ4KMatrix(t,64,512,771)
 q.gpuTransient=true
 q.gpuIdentity=gpuWeightIdentity{namespace:1,layer:4,expert:7,part:0}
 q2,err:=newQuantMatrix(q.typ,append([]byte(nil),q.data...),q.rows,q.cols)
 if err!=nil {t.Fatal(err)}
 q2.gpuIdentity,q2.gpuTransient=q.gpuIdentity,true
 out:=make([]float32,q.rows)
 if !d.tryMatVec(q,x,out) || !d.tryMatVec(q2,x,out) {t.Fatal("GPU dispatch failed")}
 want,_:=q2.matvec(x);closeEnough(t,out,want)
 if fake.uploads!=1 || d.bytes!=int64(len(q.data)) {t.Fatalf("uploads=%d charge=%d",fake.uploads,d.bytes)}
 for _,entry:=range d.cache {if entry.data!=nil {t.Fatal("stable key unnecessarily pinned CPU data")}}
 q3,_:=testQ4KMatrix(t,64,512,772)
 q3.gpuIdentity=gpuWeightIdentity{namespace:2,layer:4,expert:7,part:0}
 q3.gpuTransient=true
 if !d.tryMatVec(q3,x,out) || fake.uploads!=2 {t.Fatal("different model namespace reused weights")}
 want,_=q3.matvec(x);closeEnough(t,out,want)
}

func TestGPUResidentHeadSkipsHostFetch(t *testing.T) {
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1")
 fake:=&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()}}
 d,_:=newGPUDispatcher(fake,"test",1,1<<30)
 q,x:=testQ4KMatrix(t,32,512,919)
 ranges:=lmHeadChunkRanges(32,16)
 var reads atomic.Int64
 fetch:=func(start,count int)([]byte,error) {
  reads.Add(1)
  rowBytes:=len(q.data)/q.rows
  return append([]byte(nil),q.data[start*rowBytes:(start+count)*rowBytes]...),nil
 }
 run:=func(ns uint64) []float32 {
  out,err:=groupedLMHeadQuantized(d,x,make([]float32,32),ranges,q.typ,q.cols,int64(len(q.data)/2),2,fetch,ns)
  if err!=nil {t.Fatal(err)}
  return out
 }
 a:=run(100)
 if reads.Load()!=2 {t.Fatalf("first reads=%d",reads.Load())}
 b:=run(100);closeEnough(t,b,a)
 if reads.Load()!=2 || d.residentHeadHits.Load()!=2 {t.Fatalf("cached reads=%d head hits=%d",reads.Load(),d.residentHeadHits.Load())}
 run(101)
 if reads.Load()!=4 {t.Fatal("different model head reused old data")}
}

func TestGPUResidentExpertsSkipHostLoadAndFallback(t *testing.T) {
 t.Setenv("LIGHTLLAMA_METAL_FUSION","1")
 t.Setenv("LIGHTLLAMA_METAL_MOE_BATCH","1")
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1")
 fake:=&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()},inter:256}
 d,_:=newGPUDispatcher(fake,"test",1,16<<20)
 ws:=make([]expertFFNWeights,2)
 var x []float32
 for i:=range ws {
  g,input:=testQ4KMatrix(t,256,512,uint32(11+i));x=input
  u,_:=testQ4KMatrix(t,256,512,uint32(21+i))
  down,_:=testQ4KMatrix(t,512,256,uint32(31+i))
  for part,q:=range []*quantMatrix{g,u,down} {q.gpuTransient=true;q.gpuIdentity=gpuWeightIdentity{8,2,i,part}}
  ws[i]=expertFFNWeights{Hidden:512,Inter:256,QGate:&weightMatrix{q:g,rows:256,cols:512},QUp:&weightMatrix{q:u,rows:256,cols:512},QDown:&weightMatrix{q:down,rows:512,cols:256}}
 }
 one,ok:=d.tryMoE(ws[:1],x)
 if !ok {t.Fatal("new singleton MoE failed")}
 pinned:=d.reserveResidentExperts(8,2,[]int{0},512)
 if len(pinned)!=1 {t.Fatal("singleton did not earn resident verification")}
 singleOut,ok:=d.runPinnedExperts(pinned,x);if !ok {t.Fatal("singleton resident reuse failed")};closeEnough(t,singleOut[0],one[0])
 pinned=d.reserveResidentExperts(8,2,[]int{0},512)
 joined,consumed,ok:=d.tryJoinedMoE(pinned,ws[1:],x)
 if !ok || !consumed || len(joined)!=2{t.Fatal("joined cold and resident expert failed")}
 closeEnough(t,joined[0],one[0])
 d.residentExpertHits.Store(0) // subsequent assertions measure the group only
 want,ok:=d.tryMoE(ws,x)
 if !ok {t.Fatal("normal group failed")}
 closeEnough(t,joined[1],want[1])
 old:=activeGPUDispatcher.Swap(d)
 needed:=filterGPUResidentPredictions(8,2,[]int{0,99,1})
 activeGPUDispatcher.Store(old)
 if len(needed)!=1 || needed[0]!=99 {t.Fatalf("GPU-resident prediction filter: %v",needed)}
 var reads atomic.Int64
 src:=func(layer,id int)(expertFFNWeights,fetchStats,error){reads.Add(1);return ws[id],fetchStats{},nil}
 _,got,errs:=moeReadyExpertBatches(d,x,2,[]int{0,1},src,8)
 if reads.Load()!=0 || d.residentExpertHits.Load()!=2 {t.Fatalf("reads=%d cached=%d",reads.Load(),d.residentExpertHits.Load())}
 for i,e:=range errs {if e!=nil {t.Fatal(e)};closeEnough(t,got[i],want[i])}
 // A lone verified GPU expert must not fall through to the host source.
 _,single,singleErrs:=moeReadyExpertBatches(d,x,2,[]int{1},src,8)
 if singleErrs[0]!=nil || reads.Load()!=0 || d.residentExpertHits.Load()!=3 {
  t.Fatalf("singleton resident reads=%d hits=%d errs=%v",reads.Load(),d.residentExpertHits.Load(),singleErrs)
 }
 closeEnough(t,single[0],want[1])
 fake.failGroup=true
 _,got,errs=moeReadyExpertBatches(d,x,2,[]int{0,1},src,8)
 if reads.Load()!=2 {t.Fatalf("failed resident command did not fetch both experts: %d",reads.Load())}
 for i,e:=range errs {if e!=nil {t.Fatal(e)};closeEnough(t,got[i],want[i])}
}

func TestGPUHeadWideResidentBatch(t *testing.T) {
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1")
 t.Setenv("LIGHTLLAMA_METAL_HEAD_WIDE","1")
 fake:=&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()}}
 d,_:=newGPUDispatcher(fake,"test",1,16<<20)
 q,x:=testQ4KMatrix(t,512,512,919)
 ranges:=lmHeadChunkRanges(512,16)
 var reads atomic.Int64
 fetch:=func(start,count int)([]byte,error) {
  reads.Add(1);rb:=len(q.data)/q.rows
  return append([]byte(nil),q.data[start*rb:(start+count)*rb]...),nil
 }
 run:=func() []float32 {
  out,err:=groupedLMHeadQuantized(d,x,make([]float32,512),ranges,q.typ,q.cols,int64(len(q.data)/32),4,fetch,919)
  if err!=nil {t.Fatal(err)};return out
 }
 a:=run();before:=d.commands.Load()
 b:=run();closeEnough(t,a,b)
 if reads.Load()!=32 || d.commands.Load()-before!=1 {t.Fatalf("wide head: reads=%d commands=%d",reads.Load(),d.commands.Load()-before)}
}

type fakeMultiBackend struct { *fakeResidentBackend; batches int }
func (f *fakeMultiBackend) MatVecMultiQ(ctx context.Context,m gpu.ResidentMatrix,x,out []float32,positions int) error {
 f.batches++
 inWidth,outWidth:=len(x)/positions,len(out)/positions
 for i:=0;i<positions;i++ {if err:=m.MatVecQ(ctx,x[i*inWidth:(i+1)*inWidth],out[i*outWidth:(i+1)*outWidth]);err!=nil {return err}}
 return nil
}
func TestGPUPrefillMultiResidentPositions(t *testing.T) {
 t.Setenv("LIGHTLLAMA_METAL_PREFILL_MULTI","1")
 t.Setenv("LIGHTLLAMA_METAL_PREFILL_POSITIONS","4")
 fake:=&fakeMultiBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()}}
 d,_:=newGPUDispatcher(fake,"multi",1,16<<20)
 q,x:=testQ4KMatrix(t,64,512,919)
 xs:=make([][]float32,9)
 for i:=range xs {xs[i]=append([]float32(nil),x...);xs[i][i]+=float32(i+1)}
 got,ok:=d.tryMulti(q,xs)
 if !ok {t.Fatal("multi-vector refused")}
 for i,v:=range xs {want:=make([]float32,q.rows);q.matvecCPUInto(v,want,1);closeEnough(t,got[i],want)}
 if fake.batches!=2 || fake.uploads!=1 || d.commands.Load()!=3 || d.multiPositions.Load()!=8 {
  t.Fatalf("batches=%d uploads=%d commands=%d positions=%d",fake.batches,fake.uploads,d.commands.Load(),d.multiPositions.Load())
 }
}

func TestGPUAdaptiveFrequentExpertCap(t *testing.T) {
 t.Setenv("LIGHTLLAMA_METAL_ADAPTIVE_HOT","1")
 fake:=&fakeResidentBackend{Reference:gpu.NewReference()}
 d,_:=newGPUDispatcher(fake,"test",1,4<<30)
 d.hotBytes=2<<30
 if got:=d.frequentCapLocked();got!=1536<<20 {t.Fatalf("frequent cap=%d",got)}
 d.hotBytes=3<<30
 if got:=d.frequentCapLocked();got!=1<<30 {t.Fatalf("full trunk cap=%d",got)}
 d.hotBytes=3584<<20
 if got:=d.frequentCapLocked();got!=512<<20 {t.Fatalf("pressure cap=%d",got)}
 t.Setenv("LIGHTLLAMA_METAL_ADAPTIVE_HOT","0")
 if got:=d.frequentCapLocked();got!=1<<30 {t.Fatalf("legacy cap=%d",got)}
}

func TestGPUMetalBudgetRebalance(t *testing.T) {
 t.Setenv("LIGHTLLAMA_BACKEND","metal")
 t.Setenv("LIGHTLLAMA_GPU_BUDGET_MB","auto")
 t.Setenv("LIGHTLLAMA_EXPERT_RAM_CACHE_MB","auto")
 t.Setenv("LIGHTLLAMA_RESOURCE_ADAPTIVE","1")
 t.Setenv("LIGHTLLAMA_ADAPTIVE_RAM_CACHE","1")
 t.Setenv("LIGHTLLAMA_METAL_GPU_FIRST_BUDGET","1")
 mem:=int64(16<<30)
 if got:=gpuPreferredBudgetMiB("darwin","arm64",mem);got!=4608 {t.Fatalf("preferred GPU budget=%d",got)}
 if got:=gpuPreferredBudgetMiB("linux","amd64",mem);got!=gpuAutoBudgetMiB("linux","amd64",mem) {t.Fatalf("non-Apple budget=%d",got)}
 t.Setenv("LIGHTLLAMA_EXPERT_RAM_CACHE_MB","4608")
 if got:=gpuPreferredBudgetMiB("darwin","arm64",mem);got!=4096 {t.Fatalf("fixed fetch budget ignored: %d",got)}
}

func TestGPUMergedHeadPreservesRowsAndReuses(t *testing.T) {
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1")
 fake:=&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()}}
 d,_:=newGPUDispatcher(fake,"test",1,1<<30)
 d.verify=true
 q,x:=testQ4KMatrix(t,79,512,919)
 ranges:=lmHeadChunkRanges(79,16)
 var reads atomic.Int64
 fetch:=func(start,count int)([]byte,error){
  reads.Add(1);rb:=len(q.data)/q.rows
  return append([]byte(nil),q.data[start*rb:(start+count)*rb]...),nil
 }
 run:=func(ns uint64)[]float32{
  out,err:=mergedLMHeadQuantized(d,x,make([]float32,79),ranges,q.typ,q.cols,int64(16*len(q.data)/q.rows),4,fetch,ns)
  if err!=nil {t.Fatal(err)}
  return out
 }
 want:=make([]float32,79);q.matvecCPUInto(x,want,0)
 a:=run(123);closeEnough(t,a,want)
 if reads.Load()!=int64(len(ranges))||d.commands.Load()!=1 {t.Fatalf("first reads=%d commands=%d",reads.Load(),d.commands.Load())}
 b:=run(123);closeEnough(t,b,want)
 if reads.Load()!=int64(len(ranges))||d.commands.Load()!=2 {t.Fatal("merged head read again")}
 run(124)
 if reads.Load()!=2*int64(len(ranges)) {t.Fatal("head reused across model namespaces")}
}

func TestGPUReleaseEntriesRepeatedPinsAndShrink(t *testing.T) {
 fake := &fakeResidentBackend{Reference: gpu.NewReference()}
 d,err:=newGPUDispatcher(fake,"test",1,1<<30);if err!=nil {t.Fatal(err)}
 q,_:=testQ4KMatrix(t,64,512,9)
 q2,_:=testQ4KMatrix(t,64,512,10)
 entries,ok:=d.acquireGroup([]*quantMatrix{q,q,q2});if !ok {t.Fatal("acquire group")}
 if entries[0]!=entries[1]||entries[0].refs!=2 {t.Fatal("duplicate pins not tracked")}
 d.resizeBudget(0)
 if fake.closes!=0 {t.Fatal("evicted pinned matrix")}
 d.releaseEntries(entries)
 if fake.closes!=2||d.bytes!=0||len(d.cache)!=0 {t.Fatalf("release closes=%d bytes=%d cache=%d",fake.closes,d.bytes,len(d.cache))}
 if entries[0].refs!=0||entries[2].refs!=0 {t.Fatal("reference leak")}
}

func TestGPUTrunkDirectFallbackAfterEviction(t *testing.T) {
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1")
 t.Setenv("LIGHTLLAMA_METAL_TRUNK_DIRECT","1")
 fake:=&fakeResidentBackend{Reference:gpu.NewReference()}
 d,err:=newGPUDispatcher(fake,"test",1,16<<20);if err!=nil{t.Fatal(err)}
 prev:=activeGPUDispatcher.Swap(d);defer activeGPUDispatcher.Store(prev)
 q,x:=testQ4KMatrix(t,64,512,123)
 q.gpuIdentity=gpuWeightIdentity{987,-2,1,0}
 want:=make([]float32,q.rows);q.matvecCPUInto(x,want,0)
 if !d.tryMatVec(q,x,make([]float32,q.rows)){t.Fatal("warm GPU")}
 reads:=0
 loader:=func()(weightMatrix,error){reads++;return weightMatrix{q:q,rows:q.rows,cols:q.cols},nil}
 proxy,ok:=residentTrunkMatrix(q.gpuIdentity,q.rows,q.cols,loader)
 if !ok||!proxy.present(){t.Fatal("missing proxy")}
 if _,ok:=residentTrunkMatrix(gpuWeightIdentity{988,-2,1,0},q.rows,q.cols,loader);ok{t.Fatal("namespace leak")}
 out,err:=proxy.matvec(x,q.rows,q.cols);if err!=nil{t.Fatal(err)}
 closeEnough(t,out,want)
 if reads!=0 {t.Fatal("host copy on resident hit")}
 d.resizeBudget(0)
 out,err=proxy.matvec(x,q.rows,q.cols);if err!=nil{t.Fatal(err)}
 closeEnough(t,out,want)
 if reads!=1 {t.Fatalf("expected one host fallback, got %d",reads)}
}

func TestGPUTrunkDirectGroupedAndFFN(t *testing.T) {
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1")
 t.Setenv("LIGHTLLAMA_METAL_TRUNK_DIRECT","1")
 t.Setenv("LIGHTLLAMA_METAL_FUSION","1")
 fake:=&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()},inter:256}
 d,err:=newGPUDispatcher(fake,"test",1,16<<20);if err!=nil{t.Fatal(err)}
 prev:=activeGPUDispatcher.Swap(d);defer activeGPUDispatcher.Store(prev)
 g,x:=testQ4KMatrix(t,256,512,201)
 u,_:=testQ4KMatrix(t,256,512,202)
 down,_:=testQ4KMatrix(t,512,256,203)
 qs:=[]*quantMatrix{g,u,down}
 for i,q:=range qs {q.gpuIdentity=gpuWeightIdentity{999,-2,i+1,0}}
 want:=make([]float32,512)
 if !d.tryFFN(g,u,down,x,want){t.Fatal("initial FFN")}
 reads:=0
 ws:=make([]weightMatrix,len(qs))
 for i,q:=range qs {
  qq:=q
  w,ok:=residentTrunkMatrix(q.gpuIdentity,q.rows,q.cols,func()(weightMatrix,error){reads++;return weightMatrix{q:qq,rows:qq.rows,cols:qq.cols},nil})
  if !ok {t.Fatal("proxy")};ws[i]=w
 }
 out,err:=ffnWeightMatricesW(x,ws[0],ws[1],ws[2],512,256,0);if err!=nil{t.Fatal(err)}
 closeEnough(t,out,want)
 if reads!=0 {t.Fatal("FFN reloaded weights")}
 // The grouped path has its own numerical first-use check. The next
 // invocation does not touch host bytes (unless a cache miss occurs).
 d.verify=true
 batch,ok:=d.runTrunkBatch(ws[:2],x);if !ok{t.Fatal("batch")}
 ref:=make([]float32,256);g.matvecCPUInto(x,ref,0);closeEnough(t,batch[0],ref)
 u.matvecCPUInto(x,ref,0);closeEnough(t,batch[1],ref)
 before:=reads
 if _,ok:=d.runTrunkBatch(ws[:2],x);!ok||reads!=before{t.Fatal("batch reloaded weights")}
 grouped,ok:=runTrunkSmallBatch(ws[:2],[][]float32{x,x},2)
 if !ok || len(grouped)!=2 || reads!=before{t.Fatal("small block reloaded weights")}
 for i:=range batch{for j:=range grouped[i]{closeEnough(t,grouped[i][j],batch[i])}}
 if _,ok:=runTrunkSmallBatch(ws[:2],[][]float32{x,x,x},2);ok{t.Fatal("large batch bypassed matmat")}
 fake.failGroup=true
 out,err=ffnWeightMatricesW(x,ws[0],ws[1],ws[2],512,256,0);if err!=nil{t.Fatal(err)}
 closeEnough(t,out,want)
 if !d.disabled.Load()||reads!=before+3 {t.Fatal("failed command did not recover entire FFN")}
}

type fakeMultiFFNBackend struct { *fakeGroupedBackend; batches int; failMulti bool }
func (f *fakeMultiFFNBackend) FusedFFNMultiQ(ctx context.Context,g,u,d gpu.ResidentMatrix,x,out []float32,positions int)error {
 f.batches++
 if f.failMulti {out[0]=123456;return errors.New("injected partial FFN")}
 width:=len(x)/positions
 for i:=0;i<positions;i++{if err:=f.FusedFFNQ(ctx,g,u,d,x[i*width:(i+1)*width],out[i*width:(i+1)*width]);err!=nil{return err}}
 return nil
}
func TestGPUPrefillFusedFFNMulti(t *testing.T) {
 t.Setenv("LIGHTLLAMA_METAL_PREFILL_FFN","1")
 t.Setenv("LIGHTLLAMA_METAL_FUSION","1")
 t.Setenv("LIGHTLLAMA_METAL_PROJECTIONS_PARALLEL","1")
 t.Setenv("LIGHTLLAMA_METAL_PREFILL_POSITIONS","4")
 fake:=&fakeMultiFFNBackend{fakeGroupedBackend:&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()},inter:256}}
 d,err:=newGPUDispatcher(fake,"multi-ffn",1,16<<20);if err!=nil{t.Fatal(err)}
 d.verify=true
 g,x:=testQ4KMatrix(t,256,512,271);u,_:=testQ4KMatrix(t,256,512,272);down,_:=testQ4KMatrix(t,512,256,273)
 xs:=make([][]float32,9);for i:=range xs{xs[i]=append([]float32(nil),x...);xs[i][i]+=float32(i+1)/4}
 got,ok:=d.tryMultiFFN(g,u,down,xs);if !ok{t.Fatal("multi FFN refused")}
 for i,v:=range xs {
  a,b:=make([]float32,256),make([]float32,256)
  g.matvecCPUInto(v,a,1);u.matvecCPUInto(v,b,1)
  for j:=range a{a[j]=silu(a[j])*b[j]}
  want:=make([]float32,512);down.matvecCPUInto(a,want,1);closeEnough(t,got[i],want)
 }
 if d.commands.Load()!=3||fake.batches!=2||fake.uploads!=3||d.multiFFNPositions.Load()!=8{t.Fatal("wrong grouped counts")}
 fake.failMulti=true
 if got,ok:=d.tryMultiFFN(g,u,down,xs);ok||got!=nil||!d.multiFFNFailed.Load()||d.disabled.Load(){t.Fatal("partial output accepted or entire backend disabled")}
 if _,ok:=d.tryMultiFFN(g,u,down,xs);ok{t.Fatal("failed path retried")}
}

func TestGPUMergedHeadWholeResidentCommand(t *testing.T) {
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1")
 t.Setenv("LIGHTLLAMA_METAL_HEAD_WIDE","1")
 fake:=&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()}}
 d,err:=newGPUDispatcher(fake,"wide merged",1,16<<20);if err!=nil{t.Fatal(err)}
 q,x:=testQ4KMatrix(t,128,512,291)
 ranges:=lmHeadChunkRanges(128,1)
 reads:=0
 fetch:=func(start,count int)([]byte,error){reads++;rb:=len(q.data)/q.rows;return q.data[start*rb:(start+count)*rb],nil}
 run:=func()[]float32{out,err:=mergedLMHeadQuantized(d,x,make([]float32,128),ranges,q.typ,q.cols,int64(len(q.data)/q.rows),1,fetch,991);if err!=nil{t.Fatal(err)};return out}
 want:=make([]float32,128);q.matvecCPUInto(x,want,1)
 closeEnough(t,run(),want)
 if reads!=128||d.commands.Load()!=2{t.Fatalf("cold reads=%d commands=%d",reads,d.commands.Load())}
 closeEnough(t,run(),want)
 if reads!=128||d.commands.Load()!=3{t.Fatalf("warm reads=%d commands=%d",reads,d.commands.Load())}
}

type fakeSSMPairBackend struct{*fakeGroupedBackend; firstRows int}
func (f *fakeSSMPairBackend) MatVecBatchQ(ctx context.Context,mats []gpu.ResidentMatrix,x,out []float32)error{
 if len(mats)!=2{return gpu.ErrUnsupported}
 if err:=mats[0].MatVecQ(ctx,x,out[:f.firstRows]);err!=nil{return err}
 return mats[1].MatVecQ(ctx,x,out[f.firstRows:])
}
func TestGPUSSMIndependentPairIncludesSmall(t *testing.T) {
 t.Setenv("LIGHTLLAMA_METAL_SSM_PAIR","1")
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1")
 fake:=&fakeSSMPairBackend{fakeGroupedBackend:&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()}},firstRows:256}
 d,err:=newGPUDispatcher(fake,"SSM pair",50000,16<<20);if err!=nil{t.Fatal(err)}
 d.verify=true
 a,x:=testQ4KMatrix(t,256,512,391);b,_:=testQ4KMatrix(t,64,512,392)
 a.gpuIdentity=gpuWeightIdentity{111,0,-1,0};b.gpuIdentity=gpuWeightIdentity{111,0,-1,1}
 wa,wb:=weightMatrix{q:a,rows:256,cols:512},weightMatrix{q:b,rows:64,cols:512}
 v,w,ok:=d.trySSMPair(&wa,&wb,x);if !ok{t.Fatal("pair refused")}
 av,bv:=make([]float32,256),make([]float32,64);a.matvecCPUInto(x,av,1);b.matvecCPUInto(x,bv,1)
 closeEnough(t,v,av);closeEnough(t,w,bv)
 if fake.uploads!=2||d.commands.Load()!=1||d.fallbackSmall.Load()!=0{t.Fatal("small projection not grouped")}
 reads:=0
 proxy:=func(q *quantMatrix)*weightMatrix{
  return &weightMatrix{rows:q.rows,cols:q.cols,trunk:&gpuTrunkWeight{d:d,id:q.gpuIdentity,load:func()(weightMatrix,error){reads++;return weightMatrix{q:q,rows:q.rows,cols:q.cols},nil}}}
 }
 v,w,ok=d.trySSMPair(proxy(a),proxy(b),x);if !ok||reads!=0{t.Fatal("resident pair reloaded")}
 closeEnough(t,v,av);closeEnough(t,w,bv)
 if fake.uploads!=2||d.commands.Load()!=2{t.Fatal("wrong resident pair counts")}
}


func TestGPUTrunkDirectMultiPrefill(t *testing.T) {
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1")
 t.Setenv("LIGHTLLAMA_METAL_TRUNK_DIRECT","1")
 t.Setenv("LIGHTLLAMA_METAL_TRUNK_PREFILL","1")
 t.Setenv("LIGHTLLAMA_METAL_PREFILL_MULTI","1")
 t.Setenv("LIGHTLLAMA_METAL_PREFILL_POSITIONS","4")
 fake:=&fakeMultiBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()}}
 d,err:=newGPUDispatcher(fake,"multi trunk",1,16<<20);if err!=nil{t.Fatal(err)}
 prev:=activeGPUDispatcher.Swap(d);defer activeGPUDispatcher.Store(prev)
 q,x:=testQ4KMatrix(t,64,512,123)
 q.gpuIdentity=gpuWeightIdentity{987,-2,1,0}
 if !d.tryMatVec(q,x,make([]float32,q.rows)){t.Fatal("warm GPU")}
 reads:=0
 loader:=func()(weightMatrix,error){reads++;return weightMatrix{q:q,rows:q.rows,cols:q.cols},nil}
 proxy,ok:=residentTrunkMatrix(q.gpuIdentity,q.rows,q.cols,loader)
 if !ok{t.Fatal("proxy")}
 xs:=make([][]float32,9)
 for i:=range xs{xs[i]=append([]float32(nil),x...);xs[i][i]+=float32(i+1)}
 d.verify=true // first multi-position check may read host weights once
 got,err:=proxy.matmat(xs,q.rows,q.cols);if err!=nil{t.Fatal(err)}
 for i,v:=range xs{want:=make([]float32,q.rows);q.matvecCPUInto(v,want,1);closeEnough(t,got[i],want)}
 before:=reads
 if before!=1 || fake.batches!=2 || fake.uploads!=1{t.Fatalf("reads=%d batches=%d uploads=%d",reads,fake.batches,fake.uploads)}
 if _,err:=proxy.matmat(xs,q.rows,q.cols);err!=nil||reads!=before{t.Fatalf("second batch reloaded: err=%v reads=%d",err,reads)}
 d.resizeBudget(0)
 got,err=proxy.matmat(xs,q.rows,q.cols);if err!=nil{t.Fatal(err)}
 if reads!=before+1{t.Fatalf("eviction must use exact host fallback: reads=%d",reads)}
 for i,v:=range xs{want:=make([]float32,q.rows);q.matvecCPUInto(v,want,1);closeEnough(t,got[i],want)}
}

func TestGPUTrunkDirectMultiFFNPrefill(t *testing.T) {
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1")
 t.Setenv("LIGHTLLAMA_METAL_TRUNK_DIRECT","1")
 t.Setenv("LIGHTLLAMA_METAL_TRUNK_PREFILL","1")
 t.Setenv("LIGHTLLAMA_METAL_FUSION","1")
 t.Setenv("LIGHTLLAMA_METAL_PREFILL_FFN","1")
 t.Setenv("LIGHTLLAMA_METAL_PROJECTIONS_PARALLEL","1")
 t.Setenv("LIGHTLLAMA_METAL_PREFILL_POSITIONS","4")
 fake:=&fakeMultiFFNBackend{fakeGroupedBackend:&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()},inter:256}}
 d,err:=newGPUDispatcher(fake,"multi trunk FFN",1,16<<20);if err!=nil{t.Fatal(err)}
 prev:=activeGPUDispatcher.Swap(d);defer activeGPUDispatcher.Store(prev)
 g,x:=testQ4KMatrix(t,256,512,201);u,_:=testQ4KMatrix(t,256,512,202);down,_:=testQ4KMatrix(t,512,256,203)
 qs:=[]*quantMatrix{g,u,down}
 for i,q:=range qs{q.gpuIdentity=gpuWeightIdentity{999,-2,i+1,0};if !d.tryMatVec(q,make([]float32,q.cols),make([]float32,q.rows)){t.Fatal("warm")}}
 reads:=0
 ws:=make([]weightMatrix,len(qs))
 for i,q:=range qs{qq:=q;w,ok:=residentTrunkMatrix(q.gpuIdentity,q.rows,q.cols,func()(weightMatrix,error){reads++;return weightMatrix{q:qq,rows:qq.rows,cols:qq.cols},nil});if !ok{t.Fatal("proxy")};ws[i]=w}
 xs:=make([][]float32,8)
 for i:=range xs{xs[i]=append([]float32(nil),x...);xs[i][i]+=float32(i+1)}
 d.verify=true
 got,ok:=d.runTrunkMultiFFN(ws[0],ws[1],ws[2],xs);if !ok{t.Fatal("resident fused batch failed")}
 for i,v:=range xs {
  gate,up,want:=make([]float32,256),make([]float32,256),make([]float32,512)
  g.matvecCPUInto(v,gate,1);u.matvecCPUInto(v,up,1)
  for j:=range gate{gate[j]=silu(gate[j])*up[j]}
  down.matvecCPUInto(gate,want,1);closeEnough(t,got[i],want)
 }
 before:=reads
 if before!=3 || fake.batches!=2 || fake.uploads!=3{t.Fatalf("reads=%d batches=%d uploads=%d",reads,fake.batches,fake.uploads)}
 if _,err:=ffnWeightMatricesBatch(xs,ws[0],ws[1],ws[2],512,256);err!=nil||reads!=before{t.Fatalf("unexpected second batch host reads: %d err=%v",reads,err)}
 fake.failMulti=true
 if got,ok:=d.runTrunkMultiFFN(ws[0],ws[1],ws[2],xs);ok||got!=nil||!d.multiFFNFailed.Load(){t.Fatal("partial output accepted")}
}

func TestGPUAtomicHotGroup(t *testing.T){
 t.Setenv("LIGHTLLAMA_METAL_ATOMIC_HOT_GROUP","1")
 f:=&fakeResidentBackend{Reference:gpu.NewReference()}
 d,_:=newGPUDispatcher(f,"hot group",1,16<<20)
 a,_:=testQ4KMatrix(t,256,512,701)
 b,_:=testQ4KMatrix(t,256,512,702)
 es,ok:=d.acquireGroup([]*quantMatrix{a,b});if !ok{t.Fatal("cold group")};d.releaseEntries(es)
 before:=gpuAtomicHotGroups.Load()
 es,ok=d.acquireGroup([]*quantMatrix{a,b,a});if !ok || len(es)!=3 || es[0]!=es[2] || f.uploads!=2{t.Fatal("hot group")}
 if gpuAtomicHotGroups.Load()!=before+1{t.Fatal("not grouped")}
 d.releaseEntries(es)
 for _,e:=range es{if e.refs!=0{t.Fatal("unbalanced pin")}}
}

type fakeProjectionMultiBackend struct {
 *fakeGroupedBackend
 widths []int
 calls int
 failAt int
}
func (f *fakeProjectionMultiBackend) MatVecProjectionMultiQ(ctx context.Context,mats []gpu.ResidentMatrix,x,out []float32,positions int)error {
 f.calls++
 if f.calls==f.failAt {out[0]=999;return errors.New("injected partial projection")}
 cols,width:=len(x)/positions,len(out)/positions
 for pos:=0;pos<positions;pos++ {
  off:=pos*width
  for i,m:=range mats {
   if err:=m.MatVecQ(ctx,x[pos*cols:(pos+1)*cols],out[off:off+f.widths[i]]);err!=nil{return err}
   off+=f.widths[i]
  }
 }
 return nil
}
func TestGPUProjectionMultiResident(t *testing.T) {
 t.Setenv("LIGHTLLAMA_METAL_PROJECTION_MULTI","1")
 t.Setenv("LIGHTLLAMA_METAL_PREFILL_POSITIONS","2")
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1")
 t.Setenv("LIGHTLLAMA_METAL_TRUNK_DIRECT","1")
 fake:=&fakeProjectionMultiBackend{fakeGroupedBackend:&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()}},widths:[]int{64,128}}
 d,err:=newGPUDispatcher(fake,"test",1,16<<20);if err!=nil{t.Fatal(err)}
 prev:=activeGPUDispatcher.Swap(d);defer activeGPUDispatcher.Store(prev)
 qs:=make([]*quantMatrix,2)
 ws:=make([]weightMatrix,2)
 reads:=0
 for i,rows:=range fake.widths {
  q,x:=testQ4KMatrix(t,rows,512,uint32(101+i))
  q.gpuIdentity=gpuWeightIdentity{1999,-2,i+1,0}
  if !d.tryMatVec(q,x,make([]float32,rows)){t.Fatal("warm GPU")}
  qs[i]=q
  w,ok:=residentTrunkMatrix(q.gpuIdentity,rows,512,func()(weightMatrix,error){reads++;return weightMatrix{q:q,rows:q.rows,cols:q.cols},nil})
  if !ok{t.Fatal("resident proxy")};ws[i]=w
 }
 d.verify=true
 xs:=[][]float32{quantTestX(512,1),quantTestX(512,2),quantTestX(512,3),quantTestX(512,4)}
 before:=d.commands.Load()
 result,ok:=runTrunkProjectionBatch(ws,xs)
 if !ok || fake.calls!=2 || d.commands.Load()-before!=2 {t.Fatalf("expected 2 grouped waits, calls=%d",fake.calls)}
 for i,q:=range qs {for pos,x:=range xs {want:=make([]float32,q.rows);q.matvecCPUInto(x,want,0);closeEnough(t,result[i][pos],want)}}
 warmReads:=reads
 if _,ok=runTrunkProjectionBatch(ws,xs);!ok || reads!=warmReads{t.Fatal("warm path loaded host weights")}
 // Multi-group failure after one good chunk must not expose partial results.
 fake.failAt=fake.calls+2
 if result,ok=runTrunkProjectionBatch(ws,xs);ok || result!=nil{t.Fatal("partial output escaped")}
 if !d.projectionMultiFailed.Load(){t.Fatal("failing optional path still enabled")}
 for _,e:=range d.cache{if e.refs!=0{t.Fatal("resident lease leaked")}}
}

type fakeMixedMoEBackend struct {
 *fakeGroupedBackend
 widths []int
 mixedCalls int
 distinctCalls int
 failMixed bool
 failDistinct bool
}
func (f *fakeMixedMoEBackend) MixedMoESupported()bool{return true}
func (f *fakeMixedMoEBackend) MixedMoEFFNQ(ctx context.Context,mats []gpu.ResidentMatrix,x,out []float32)error{
 f.mixedCalls++
 if f.failMixed{out[0]=999;return errors.New("injected mixed failure")}
 for i:=0;i<len(mats)/3;i++{
  f.inter=f.widths[i]
  if err:=f.FusedFFNQ(ctx,mats[3*i],mats[3*i+1],mats[3*i+2],x,out[i*len(x):(i+1)*len(x)]);err!=nil{return err}
 }
 return nil
}
func TestGPUMixedMoEWidthsAndFallback(t *testing.T){
 t.Setenv("LIGHTLLAMA_METAL_MOE_MIXED","1")
 t.Setenv("LIGHTLLAMA_METAL_MOE_BATCH","1")
 t.Setenv("LIGHTLLAMA_METAL_FUSION","1")
 f:=&fakeMixedMoEBackend{fakeGroupedBackend:&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()}},widths:[]int{256,512}}
 d,_:=newGPUDispatcher(f,"mixed",1,16<<20)
 d.verify=true
 x:=quantTestX(512,1)
 ws:=make([]expertFFNWeights,2)
 for i,inter:=range f.widths{
  g,_:=testQ4KMatrix(t,inter,512,uint32(11+i))
  u,_:=testQ4KMatrix(t,inter,512,uint32(21+i))
  down,_:=testQ4KMatrix(t,512,inter,uint32(31+i))
  ws[i]=expertFFNWeights{Hidden:512,Inter:inter,QGate:&weightMatrix{q:g,rows:inter,cols:512},QUp:&weightMatrix{q:u,rows:inter,cols:512},QDown:&weightMatrix{q:down,rows:512,cols:inter}}
 }
 got,ok:=d.tryMoE(ws,x)
 if !ok||f.mixedCalls!=1||d.commands.Load()!=1{t.Fatal("mixed group refused")}
 for i,w:=range ws {
  gate,up:=make([]float32,w.Inter),make([]float32,w.Inter)
  w.QGate.q.matvecCPUInto(x,gate,0);w.QUp.q.matvecCPUInto(x,up,0)
  for j:=range gate{gate[j]=silu(gate[j])*up[j]}
  want:=make([]float32,512);w.QDown.q.matvecCPUInto(gate,want,0);closeEnough(t,got[i],want)
 }
 f.failMixed=true
 if got,ok:=d.tryMoE(ws,x);ok||got!=nil||!d.mixedMoEFailed.Load()||d.disabled.Load(){t.Fatal("optional failure should discard only mixed group")}
 for _,e:=range d.cache{if e.refs!=0{t.Fatal("leaked lease")}}
}

func TestGPUSharedMoEAllResident(t *testing.T){
 t.Setenv("LIGHTLLAMA_METAL_MOE_MIXED","1");t.Setenv("LIGHTLLAMA_METAL_MOE_SHARED","1")
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1");t.Setenv("LIGHTLLAMA_METAL_TRUNK_DIRECT","1")
 t.Setenv("LIGHTLLAMA_METAL_FUSION","1");t.Setenv("LIGHTLLAMA_METAL_MOE_BATCH","1")
 f:=&fakeMixedMoEBackend{fakeGroupedBackend:&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()},inter:256},widths:[]int{256,256,256}}
 d,_:=newGPUDispatcher(f,"shared",1,16<<20)
 prev:=activeGPUDispatcher.Swap(d);defer activeGPUDispatcher.Store(prev)
 x:=quantTestX(512,1)
 var ws []expertFFNWeights
 var shared []weightMatrix
 var sharedQs []*quantMatrix
 for i:=0;i<3;i++ {
  g,_:=testQ4KMatrix(t,256,512,uint32(11+i));u,_:=testQ4KMatrix(t,256,512,uint32(21+i));down,_:=testQ4KMatrix(t,512,256,uint32(31+i))
  for j,q:=range []*quantMatrix{g,u,down}{
   if i<2{q.gpuTransient=true;q.gpuIdentity=gpuWeightIdentity{8,2,i,j}}else{q.gpuIdentity=gpuWeightIdentity{9,-2,j+1,0}}
  }
  if i<2{ws=append(ws,expertFFNWeights{Hidden:512,Inter:256,QGate:&weightMatrix{q:g,rows:256,cols:512},QUp:&weightMatrix{q:u,rows:256,cols:512},QDown:&weightMatrix{q:down,rows:512,cols:256}})}else{sharedQs=[]*quantMatrix{g,u,down}}
 }
 want,ok:=d.tryMoE(ws,x);if !ok{t.Fatal("warm routed")}
 sharedWant:=make([]float32,512);if !d.tryFFN(sharedQs[0],sharedQs[1],sharedQs[2],x,sharedWant){t.Fatal("warm shared")}
 for _,q:=range sharedQs{
  qq:=q
  w,ok:=residentTrunkMatrix(q.gpuIdentity,q.rows,q.cols,func()(weightMatrix,error){return weightMatrix{q:qq,rows:qq.rows,cols:qq.cols},nil})
  if !ok{t.Fatal("shared proxy")};shared=append(shared,w)
 }
 d.verify=true
 before:=d.commands.Load();callbacks:=0
 got,ok:=d.tryResidentSharedMoE(8,2,[]int{0,1},shared,x,func(){callbacks++})
 if !ok||len(got)!=3||callbacks!=1||d.commands.Load()!=before+1{t.Fatal("shared group did not use one command")}
 for i:=range want{closeEnough(t,got[i],want[i])};closeEnough(t,got[2],sharedWant)
 if got,ok:=d.tryResidentSharedMoE(8,2,[]int{0,99},shared,x,func(){callbacks++});ok||got!=nil||callbacks!=1{t.Fatal("partial resident path should refuse")}
 // Expert 99 is cold to the resident identity lookup. Its source
 // returns the same immutable data as expert 1 for an exact oracle.
 // The existing hot expert and shared FFN must execute together while
 // that cold sibling is fetched.
 fetches,fallbacks:=0,0
 src:=func(layer,id int)(expertFFNWeights,fetchStats,error){
  if layer!=2||id!=99{t.Fatalf("unexpected fetch: %d/%d",layer,id)}
  fetches++;return ws[1],fetchStats{},nil
 }
 batch:=&sharedDecodeBatch{weights:shared,fallback:func(){fallbacks++}}
 beforePartial:=gpuPartialSharedMoEGroups.Load()
 _,partial,errs:=moeReadyExpertBatchesShared(d,x,2,[]int{0,99},src,8,batch)
 if errs[0]!=nil||errs[1]!=nil||fetches!=1||fallbacks!=0||batch.result==nil||gpuPartialSharedMoEGroups.Load()!=beforePartial+1 {t.Fatal("partial shared group",errs,fetches,fallbacks)}
 closeEnough(t,partial[0],want[0]);closeEnough(t,partial[1],want[1]);closeEnough(t,batch.result,sharedWant)
 // An unavailable shared trunk must preserve the normal exact path,
 // start the fallback once and release every lease.
 fallback:=&sharedDecodeBatch{fallback:func(){fallbacks++}}
 _,partial,errs=moeReadyExpertBatchesShared(d,x,2,[]int{0,99},src,8,fallback)
 if errs[0]!=nil||errs[1]!=nil||fallbacks!=1||fallback.result!=nil{t.Fatal("partial fallback",errs,fallbacks)}
 closeEnough(t,partial[0],want[0]);closeEnough(t,partial[1],want[1])
 for _,e:=range d.cache{if e.refs!=0{t.Fatal("leaked lease")}}
}


func (f *fakeMixedMoEBackend) MixedMoEFFNInputsQ(ctx context.Context,mats []gpu.ResidentMatrix,x,out []float32)error{
 f.distinctCalls++
 if f.failDistinct{out[0]=999;return errors.New("injected distinct failure")}
 n:=len(mats)/3;hidden:=len(x)/n
 for i:=0;i<n;i++{
  if err:=f.FusedFFNQ(ctx,mats[3*i],mats[3*i+1],mats[3*i+2],x[i*hidden:(i+1)*hidden],out[i*hidden:(i+1)*hidden]);err!=nil{return err}
 }
 return nil
}

func TestGPUSpecMoEIndependentInputs(t *testing.T){
 for _,key:=range []string{"LIGHTLLAMA_METAL_MOE_SPEC_BATCH","LIGHTLLAMA_METAL_MOE_MIXED","LIGHTLLAMA_METAL_MOE_BATCH","LIGHTLLAMA_METAL_FUSION","LIGHTLLAMA_METAL_STABLE_WEIGHTS"}{t.Setenv(key,"1")}
 f:=&fakeMixedMoEBackend{fakeGroupedBackend:&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()},inter:256}}
 d,_:=newGPUDispatcher(f,"spec",1,16<<20)
 d.verify=true
 prev:=activeGPUDispatcher.Swap(nil);defer activeGPUDispatcher.Store(prev)
 xs:=[][]float32{quantTestX(512,1),quantTestX(512,29)}
 ws:=make([]expertFFNWeights,2)
 for i:=range ws {
  g,_:=testQ4KMatrix(t,256,512,uint32(11+i));u,_:=testQ4KMatrix(t,256,512,uint32(21+i));down,_:=testQ4KMatrix(t,512,256,uint32(31+i))
  for j,q:=range []*quantMatrix{g,u,down}{q.gpuTransient=true;q.gpuIdentity=gpuWeightIdentity{8,2,i,j}}
  ws[i]=expertFFNWeights{Hidden:512,Inter:256,QGate:&weightMatrix{q:g,rows:256,cols:512},QUp:&weightMatrix{q:u,rows:256,cols:512},QDown:&weightMatrix{q:down,rows:512,cols:256}}
 }
 var loads atomic.Int64
 src:=func(layer,id int)(expertFFNWeights,fetchStats,error){loads.Add(1);return ws[id],fetchStats{},nil}
 logits:=[][]float32{{2,1},{1,2}}
 want,_,_,err:=moeForwardLogitsBatchOnRoute(xs,logits,2,2,routerConfig{},src,nil,8);if err!=nil{t.Fatal(err)}
 activeGPUDispatcher.Store(d)
 if _,ok:=d.tryMoE(ws,xs[0]);!ok{t.Fatal("warm routed weights")}
 before:=d.commands.Load();loads.Store(0)
 got,_,_,err:=moeForwardLogitsBatchOnRoute(xs,logits,2,2,routerConfig{},src,nil,8)
 if err!=nil||f.distinctCalls!=1||d.commands.Load()!=before+1||loads.Load()!=0{t.Fatalf("expected one command, no fetch: calls=%d commands=%d loads=%d err=%v",f.distinctCalls,d.commands.Load()-before,loads.Load(),err)}
 for i:=range got{closeEnough(t,got[i],want[i])}
 // The same group can carry both shared FFN positions without a
 // separate command. All slots are bit-identical to reference.
 g,_:=testQ4KMatrix(t,256,512,501);u,_:=testQ4KMatrix(t,256,512,502);down,_:=testQ4KMatrix(t,512,256,503)
 var shared []weightMatrix
 for j,q:=range []*quantMatrix{g,u,down}{q.gpuIdentity=gpuWeightIdentity{9,-2,j+1,0}}
 tmp:=make([]float32,512)
 sharedWant:=make([][]float32,len(xs))
 for i,x:=range xs{if !d.tryFFN(g,u,down,x,tmp){t.Fatal("warm shared")};sharedWant[i]=append([]float32(nil),tmp...)}
 for _,q:=range []*quantMatrix{g,u,down}{qq:=q;w,ok:=residentTrunkMatrix(q.gpuIdentity,q.rows,q.cols,func()(weightMatrix,error){return weightMatrix{q:qq,rows:qq.rows,cols:qq.cols},nil});if !ok{t.Fatal("shared proxy")};shared=append(shared,w)}
 batch:=&sharedSpecBatch{weights:shared,results:make([][]float32,len(xs))}
 before=d.commands.Load()
 got,_,_,err=moeForwardLogitsBatchShared(xs,logits,2,2,routerConfig{},src,nil,batch,8)
 if err!=nil||d.commands.Load()!=before+1{t.Fatalf("shared spec command count %d %v",d.commands.Load()-before,err)}
 for i:=range got{closeEnough(t,got[i],want[i]);if !sameFloatBits(batch.results[i],sharedWant[i]){t.Fatal("shared spec changed output")}}
 // 16 independent jobs with duplicate weight handles but different
 // position inputs. Wide results must match two narrow submissions.
 t.Setenv("LIGHTLLAMA_METAL_SPEC_GROUP_JOBS","16")
 var ids []int
 var flatIn []float32
 for i:=0;i<16;i++{ids=append(ids,i%2);flatIn=append(flatIn,xs[i%2]...)}
 pinAll:=func(ids []int)[]*gpuCacheEntry{
  var es []*gpuCacheEntry
  for _,p:=range d.reserveResidentExperts(8,2,ids,512){es=append(es,p.entries[:]...)}
  return es
 }
 before=d.commands.Load()
 wide,ok:=d.runMixedEntriesLayout(pinAll(ids),nil,flatIn,512,true)
 if !ok||len(wide)!=16||d.commands.Load()!=before+1{t.Fatal("wide batch failed")}
 for from:=0;from<16;from+=8{
  narrow,ok:=d.runMixedEntriesLayout(pinAll(ids[from:from+8]),nil,flatIn[from*512:(from+8)*512],512,true)
  if !ok{t.Fatal("narrow baseline failed")}
  for j:=range narrow{if !sameFloatBits(narrow[j],wide[from+j]){t.Fatal("wide results differ")}}
 }
 // Wide failure has no effect on the existing nine-job route.
 f.failDistinct=true
 if got,ok:=d.runMixedEntriesLayout(pinAll(ids),nil,flatIn,512,true);ok||got!=nil||!d.mixedMoEWideFailed.Load()||d.mixedMoEInputsFailed.Load(){t.Fatal("wide failure must be isolated")}
 f.failDistinct=false
 if d.specMixedGroupLimit()!=9{t.Fatal("wide path not capped after failure")}
 if _,ok:=d.runMixedEntriesLayout(pinAll(ids[:8]),nil,flatIn[:8*512],512,true);!ok{t.Fatal("narrow fallback refused")}
 f.failDistinct=true
 var entries []*gpuCacheEntry
 for _,p:=range d.reserveResidentExperts(8,2,[]int{0,1},512){entries=append(entries,p.entries[:]...)}
 if got,ok:=d.runMixedEntriesLayout(entries,nil,append(append([]float32{},xs[0]...),xs[1]...),512,true);ok||got!=nil||!d.mixedMoEInputsFailed.Load()||d.mixedMoEFailed.Load()||d.disabled.Load(){t.Fatal("distinct path returned partial output or disabled decode")}
 for _,e:=range d.cache{if e.refs!=0{t.Fatal("leaked lease")}}
}


func TestGPUColdProjectionGroup(t *testing.T){
 t.Setenv("LIGHTLLAMA_METAL_COLD_PROJECTION_GROUP","1")
 t.Setenv("LIGHTLLAMA_METAL_FUSION","1")
 t.Setenv("LIGHTLLAMA_METAL_TRUNK_DIRECT","1")
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1")
 f:=&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()}}
 d,_:=newGPUDispatcher(f,"cold-projections",1,16<<20)
 d.verify=true
 prev:=activeGPUDispatcher.Swap(d);defer activeGPUDispatcher.Store(prev)
 a,x:=testQ4KMatrix(t,256,512,41)
 b,_:=testQ4KMatrix(t,256,512,42)
 a.gpuIdentity=gpuWeightIdentity{8,-2,1,0}
 b.gpuIdentity=gpuWeightIdentity{8,-2,2,0}
 wa,wb:=weightMatrix{q:a,rows:256,cols:512},weightMatrix{q:b,rows:256,cols:512}
 before:=d.commands.Load()
 got,ok:=runTrunkSmallBatch([]weightMatrix{wa,wb},[][]float32{x},1)
 if !ok||d.commands.Load()!=before+1{t.Fatal("cold projections not grouped")}
 wantA,wantB:=make([]float32,256),make([]float32,256)
 a.matvecCPUInto(x,wantA,0);b.matvecCPUInto(x,wantB,0)
 closeEnough(t,got[0][0],wantA);closeEnough(t,got[1][0],wantB)
 proxy,ok:=residentTrunkMatrix(a.gpuIdentity,a.rows,a.cols,func()(weightMatrix,error){return wa,nil})
 if !ok{t.Fatal("missing proxy")}
 uploads:=f.uploads
 got,ok=runTrunkSmallBatch([]weightMatrix{proxy,wb},[][]float32{x},1)
 if !ok||f.uploads!=uploads{t.Fatal("mixed group reuploaded")}
 closeEnough(t,got[0][0],wantA);closeEnough(t,got[1][0],wantB)
 f.failGroup=true
 if got,ok:=runTrunkSmallBatch([]weightMatrix{proxy,wb},[][]float32{x},1);ok||got!=nil{t.Fatal("partial output escaped")}
 for _,e:=range d.cache{if e.refs!=0{t.Fatal("leaked lease")}}
}

type fakeHCMixBackend struct{
 *fakeGroupedBackend
 calls int
 fail bool
}
func(f *fakeHCMixBackend) HCMixQ(ctx context.Context,down,up gpu.ResidentMatrix,x,gate,inject []float32,scale float32)error{
 f.calls++
 if f.fail{gate[0]=999;return errors.New("injected HC failure")}
 lo:=make([]float32,f.inter+len(inject))
 if err:=down.MatVecQ(ctx,x,lo);err!=nil{return err}
 copy(inject,lo[f.inter:])
 for i:=0;i<f.inter;i++{lo[i]=silu(lo[i]*scale)}
 return up.MatVecQ(ctx,lo[:f.inter],gate)
}
func TestGPUHCMixFusion(t *testing.T){
 t.Setenv("LIGHTLLAMA_METAL_HC_FUSED","1")
 t.Setenv("LIGHTLLAMA_METAL_COLD_PROJECTION_GROUP","1")
 f:=&fakeHCMixBackend{fakeGroupedBackend:&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()},inter:256}}
 d,_:=newGPUDispatcher(f,"hc",1,16<<20)
 d.verify=true
 down,x:=testQ4KMatrix(t,260,512,123)
 up,_:=testQ4KMatrix(t,512,256,345)
 dw,uw:=weightMatrix{q:down,rows:260,cols:512},weightMatrix{q:up,rows:512,cols:256}
 lo:=make([]float32,260);down.matvecCPUInto(x,lo,0)
 wantTail:=append([]float32(nil),lo[256:]...)
 for i:=0;i<256;i++{lo[i]=silu(lo[i]*0.25)}
 want:=make([]float32,512);up.matvecCPUInto(lo[:256],want,0)
 gate,tail,ok:=d.runHCMix(dw,uw,x,256,4,0.25)
 if !ok||f.calls!=1||d.commands.Load()!=1{t.Fatal("HC fusion refused")}
 closeEnough(t,gate,want);closeEnough(t,tail,wantTail)
 f.fail=true
 if gate,tail,ok:=d.runHCMix(dw,uw,x,256,4,0.25);ok||gate!=nil||tail!=nil||!d.hcMixFailed.Load()||d.disabled.Load(){t.Fatal("optional HC failure exposed partial result")}
 for _,e:=range d.cache{if e.refs!=0{t.Fatal("leaked HC lease")}}
}

func(f *fakeHCMixBackend) HCMixMultiQ(ctx context.Context,down,up gpu.ResidentMatrix,x,gate,inject []float32,scale float32,n int)error{
 for i:=0;i<n;i++{
  w,t:=len(x)/n,len(inject)/n
  if err:=f.HCMixQ(ctx,down,up,x[i*w:(i+1)*w],gate[i*w:(i+1)*w],inject[i*t:(i+1)*t],scale);err!=nil{return err}
 }
 return nil
}
func TestGPUHCMixMultiExactAndFallback(t *testing.T){
 t.Setenv("LIGHTLLAMA_METAL_HC_MULTI","1")
 t.Setenv("LIGHTLLAMA_METAL_HC_FUSED","1")
 t.Setenv("LIGHTLLAMA_METAL_COLD_PROJECTION_GROUP","1")
 f:=&fakeHCMixBackend{fakeGroupedBackend:&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()},inter:256}}
 d,_:=newGPUDispatcher(f,"hc-multi",1,16<<20)
 d.verify=true
 down,x:=testQ4KMatrix(t,260,512,123)
 up,_:=testQ4KMatrix(t,512,256,345)
 dw,uw:=weightMatrix{q:down,rows:260,cols:512},weightMatrix{q:up,rows:512,cols:256}
 var xs,wants,tails [][]float32
 for i:=0;i<4;i++{
  xx:=append([]float32(nil),x...);xx[i]+=float32(i+1);xs=append(xs,xx)
  g,tail,ok:=d.runHCMix(dw,uw,xx,256,4,.25)
  if !ok{t.Fatal("warm HC failed")};wants=append(wants,g);tails=append(tails,tail)
 }
 for n:=2;n<=4;n++{
  g,tail,ok:=d.runHCMixMulti(dw,uw,xs[:n],256,4,.25)
  if !ok{t.Fatalf("batch %d refused",n)}
  for i:=0;i<n;i++{if !sameFloatBits(g[i],wants[i])||!sameFloatBits(tail[i],tails[i]){t.Fatal("nonidentical HC output")}}
  before:=d.commands.Load()
  if _,_,ok:=d.runHCMixMulti(dw,uw,xs[:n],256,4,.25);!ok||d.commands.Load()!=before+1{t.Fatal("expected one warm command")}
 }
 f.fail=true
 if g,tail,ok:=d.runHCMixMulti(dw,uw,xs[:2],256,4,.25);ok||g!=nil||tail!=nil||!d.hcMixMultiFailed.Load()||d.disabled.Load(){t.Fatal("unsafe fallback")}
 for _,e:=range d.cache{if e.refs!=0{t.Fatal("leaked HC lease")}}
}

func TestGPUSpecWideRouterCommandSavings(t *testing.T){
 for _,key:=range []string{"LIGHTLLAMA_METAL_MOE_SPEC_BATCH","LIGHTLLAMA_METAL_MOE_MIXED","LIGHTLLAMA_METAL_MOE_BATCH","LIGHTLLAMA_METAL_FUSION","LIGHTLLAMA_METAL_STABLE_WEIGHTS"}{t.Setenv(key,"1")}
 f:=&fakeMixedMoEBackend{fakeGroupedBackend:&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()},inter:256}}
 d,_:=newGPUDispatcher(f,"wide-router",1,16<<20)
 d.verify=true
 prev:=activeGPUDispatcher.Swap(nil);defer activeGPUDispatcher.Store(prev)
 var ws []expertFFNWeights
 for i:=0;i<4;i++{
  g,_:=testQ4KMatrix(t,256,256,uint32(i+11));u,_:=testQ4KMatrix(t,256,256,uint32(i+21));down,_:=testQ4KMatrix(t,256,256,uint32(i+31))
  for j,q:=range []*quantMatrix{g,u,down}{q.gpuTransient=true;q.gpuIdentity=gpuWeightIdentity{8,2,i,j}}
  ws=append(ws,expertFFNWeights{Hidden:256,Inter:256,QGate:&weightMatrix{q:g,rows:256,cols:256},QUp:&weightMatrix{q:u,rows:256,cols:256},QDown:&weightMatrix{q:down,rows:256,cols:256}})
 }
 xs:=[][]float32{quantTestX(256,1),quantTestX(256,2),quantTestX(256,3),quantTestX(256,4)}
 logits:=[][]float32{{4,3,2,1},{1,4,3,2},{2,1,4,3},{3,2,1,4}}
 var loads atomic.Int64
 src:=func(layer,id int)(expertFFNWeights,fetchStats,error){loads.Add(1);return ws[id],fetchStats{},nil}
 if _,ok:=d.tryMoE(ws,xs[0]);!ok{t.Fatal("warm routed weights")}
 activeGPUDispatcher.Store(d)
 run:=func(width string)([][]float32,int64){
  t.Setenv("LIGHTLLAMA_METAL_SPEC_GROUP_JOBS",width)
  before:=d.commands.Load();loads.Store(0)
  out,_,_,err:=moeForwardLogitsBatchOnRoute(xs,logits,4,2,routerConfig{},src,nil,8)
  if err!=nil||loads.Load()!=0{t.Fatalf("wide=%s host loads=%d err=%v",width,loads.Load(),err)}
  return out,d.commands.Load()-before
 }
 narrow,n:=run("9")
 wide,w:=run("16")
 if n!=2||w!=1{t.Fatalf("expected 2 -> 1 commands, %d -> %d",n,w)}
 for i:=range narrow{if !sameFloatBits(narrow[i],wide[i]){t.Fatal("wide router results changed")}}
 for _,e:=range d.cache{if e.refs!=0{t.Fatal("leaked lease")}}
 t.Logf("synthetic 4-token/4-expert verified batch: %d -> %d commands, no host fetch and bitwise-identical fake backend output",n,w)
}

func TestGPUSharedUploadWantedTrunkGate(t *testing.T) {
	if gpuSharedUploadWanted(true, true, false) || gpuSharedUploadWanted(false, true, true) || gpuSharedUploadWanted(false, false, true) {
		t.Fatal("shared upload escaped opt-in/stable gates")
	}
	if !gpuSharedUploadWanted(true, true, true) || !gpuSharedUploadWanted(true, false, true) {
		t.Fatal("shared upload should cover experts and trunk/head")
	}
	t.Setenv("LIGHTLLAMA_METAL_SHARED_TRUNK", "0")
	if !gpuSharedUploadWanted(true, true, true) || gpuSharedUploadWanted(true, false, true) {
		t.Fatal("LIGHTLLAMA_METAL_SHARED_TRUNK=0 must restore expert-only shared uploads")
	}
}
