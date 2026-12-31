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
	"container/list"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"runtime"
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

// A namespace belongs to one immutable model/shard-set instance.
// A range ID is independent of Go backing allocation addresses.
type gpuWeightIdentity struct {namespace uint64;layer,expert,part int}
var nextGPUWeightNamespace atomic.Uint64

type gpuCacheKey struct {
	identity gpuWeightIdentity
	ptr        uintptr
	length     int
	typ        uint32
	rows, cols int
}

type gpuCacheEntry struct {
	key     gpuCacheKey
	data    []byte // pinned: prevents address reuse while cached
	mat     gpu.ResidentMatrix
 sharedPage *sharedPage
	bytes   int64
	refs    int
	protected bool
	frequent bool
 speculative bool // uploaded by the low-priority residency planner
	validated atomic.Bool // a full successful, verified GPU operation used this handle
	fusedChecked,moeChecked,multiFFNChecked atomic.Bool
	lru       *list.Element // only present while refs == 0
}

type gpuDispatcher struct {
	backend  gpu.Backend
	resident gpu.ResidentBackend
	note     string
	minElems int64
	budget   int64 // estimated host pin + device weight footprint
	baseBudget int64
	adaptiveBudget bool
 joinTune moeJoinPolicy
 sharedJoinTune moeJoinPolicy

	mu       sync.Mutex
	cache    map[gpuCacheKey]*gpuCacheEntry
	byIdentity map[gpuWeightIdentity]*gpuCacheEntry
	bytes    int64
	hotBytes int64
	frequentBytes int64
	hotLRU, transientLRU, frequentLRU, speculativeLRU list.List
 speculativeBytes int64
 residencyMu sync.Mutex
 residencyQueue []gpuResidencyJob
 residencyQueuedBytes int64
 residencyRunning bool
 residencyNextNS atomic.Int64
 residencyMissStreak atomic.Int32
	verify   bool
	checks   sync.Map // string -> *gpuVerification, per-op/type first use
	disabled atomic.Bool

	dispatched          atomic.Int64
	fusedFFN            atomic.Int64
	moeGroups           atomic.Int64
	moeExperts          atomic.Int64
	moeAttempts,moeSingletons,moeRejectShape,moeRejectType,moeRejectSize,moeRejectCache,moeRejectLaunch atomic.Int64
	batchedMatVec       atomic.Int64
	commands            atomic.Int64
	commandWallNS atomic.Int64
	uploadWallNS atomic.Int64
	cacheHits           atomic.Int64
	uploads             atomic.Int64
	residentHeadHits atomic.Int64
	residentExpertHits atomic.Int64
	evictions           atomic.Int64
	fallbackUnsupported atomic.Int64
	unsupportedTypes [64]atomic.Int64
	moeMismatch atomic.Int64
	multiFailed atomic.Bool
 projectionMultiFailed atomic.Bool
 mixedMoEFailed atomic.Bool
 mixedMoEInputsFailed atomic.Bool
 mixedMoEWideFailed atomic.Bool
 hcMixFailed atomic.Bool
 hcMixMultiFailed atomic.Bool
 hcMixMultiChecks sync.Map
 headMultiFailed atomic.Bool
 headMultiChecks sync.Map
 expertHeat map[gpuWeightIdentity]gpuExpertHeat
 expertEpoch map[gpuWeightIdentity]uint32
 multiFFNFailed atomic.Bool
 multiFFNGroups,multiFFNPositions atomic.Int64
	multiGroups,multiPositions atomic.Int64
	fallbackSmall       atomic.Int64
	fallbackBudget      atomic.Int64
	fallbackAdmission   atomic.Int64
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
		cache: map[gpuCacheKey]*gpuCacheEntry{},byIdentity:map[gpuWeightIdentity]*gpuCacheEntry{}}, nil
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
// On a large unified-memory cache leave room for routed experts
// instead of letting protected trunk entries consume the entire budget.
// Small/other-GPU configurations keep the original admission policy.
func (d *gpuDispatcher) trunkCapLocked() int64 {
	if d.backend.Kind() == gpu.KindMetal && d.budget >= 1<<30 &&
		speedEnvEnabled("LIGHTLLAMA_METAL_EXPERT_RESERVE") {
		return d.budget-d.budget/4
	}
	return d.budget
}

// Grow the frequent tier only out of otherwise available expert memory.
 // Keep a transient window for cold actual routes; never enlarge the
 // unified-memory budget or displace protected trunk weights.
func (d *gpuDispatcher) frequentCapLocked() int64 {
 base:=d.budget/4
 if d.backend.Kind()!=gpu.KindMetal || d.budget<1<<30 || !speedEnvEnabled("LIGHTLLAMA_METAL_ADAPTIVE_HOT") {return base}
 available:=max64(0,d.budget-d.hotBytes)
 return min(available,max64(base,min(d.budget*3/8,available*3/4)))
}

func (d *gpuDispatcher) weightCacheKey(q *quantMatrix)(gpuCacheKey,bool){
 if q==nil || len(q.data)==0{return gpuCacheKey{},false}
 key:=gpuCacheKey{ptr:uintptr(unsafe.Pointer(&q.data[0])),length:len(q.data),typ:q.typ,rows:q.rows,cols:q.cols}
 stable:=d.backend.Kind()==gpu.KindMetal && q.gpuIdentity.namespace!=0 && speedEnvEnabled("LIGHTLLAMA_METAL_STABLE_WEIGHTS")
 if stable{key.ptr=0;key.identity=q.gpuIdentity}
 return key,true
}
// No-copy shared upload was expert-only; stable trunk/head weights are
// equally immutable (identity-keyed, never mutated) and the Metal
// runner pins the backing allocation until the resident buffer is
// freed, so they can share pages too and skip the duplicate copy in
// unified memory. Alignment/capacity refusal falls back to the
// ordinary copy upload inside the backend, and the budget charge is
// unchanged, so admission/LRU accounting cannot grow. This only
// extends the existing opt-in LIGHTLLAMA_METAL_SHARED_WEIGHTS=1
// experiment; LIGHTLLAMA_METAL_SHARED_TRUNK=0 restores expert-only.
func gpuSharedUploadWanted(stable,transient,sharedEnabled bool) bool {
 if !stable || !sharedEnabled {return false}
 return transient || speedEnvEnabled("LIGHTLLAMA_METAL_SHARED_TRUNK")
}
func (d *gpuDispatcher) acquire(q *quantMatrix)(*gpuCacheEntry,bool){
 key,ok:=d.weightCacheKey(q);if !ok{return nil,false}
 d.mu.Lock();defer d.mu.Unlock()
 return d.acquireLocked(q,key)
}
// Caller holds d.mu. Hot grouped calls acquire all references atomically;
// cold calls retain the existing per-matrix locking/upload path.
func (d *gpuDispatcher) acquireLocked(q *quantMatrix,key gpuCacheKey)(*gpuCacheEntry,bool){
 stable:=key.identity.namespace!=0

	if d.disabled.Load() {
		return nil, false
	}
	if e, ok := d.cache[key]; ok {
		if e.refs == 0 {
			d.unlinkLocked(e)
		}
  wasSpeculative:=e.speculative
  if e.speculative {
   // Actual acquisition, not enqueue, earns credit. Numerical checks
   // remain on the existing real dispatch path.
   e.speculative=false;d.speculativeBytes-=e.bytes
   gpuResidencyUsed.Add(1)
  }
		if !q.gpuTransient && !e.protected {
			if e.frequent {
				e.frequent = false
				d.frequentBytes -= e.bytes
			}
			e.protected = true
			d.hotBytes += e.bytes
		} else if !wasSpeculative && q.gpuTransient && !e.protected && !e.frequent && speedEnvEnabled("LIGHTLLAMA_METAL_HOT_EXPERTS") {
			// A second actual use (never prediction alone) earns a
			// bounded frequent tier. Old frequent entries demote by LRU.
			d.demoteFrequentLocked(d.frequentCapLocked() - e.bytes)
			if e.bytes <= d.frequentCapLocked()-d.frequentBytes {
				e.frequent = true
				d.frequentBytes += e.bytes
			}
		}
		e.refs++
		d.cacheHits.Add(1)
		return e, true
	}
	charge := 2 * int64(len(q.data)) // retained Go slice + Metal buffer
	if stable {charge=int64(len(q.data))} // only the device copy is retained by this cache
	if charge > d.budget {
		d.fallbackBudget.Add(1)
		return nil, false
	}
	hotCap := d.trunkCapLocked()
	if hotCap < d.budget {
		if q.gpuTransient {
			// A pressure resize or a still-pinned projection can leave
			// the trunk temporarily above its share. Evict only excess.
			for charge > d.budget-d.hotBytes && d.hotBytes > hotCap {
				if !d.evictHotLocked() { break }
			}
		} else if charge <= hotCap {
			for d.hotBytes+charge > hotCap {
				if !d.evictHotLocked() { break }
			}
		}
	}
	if q.gpuTransient && charge > d.budget-d.hotBytes {
		d.fallbackAdmission.Add(1)
		return nil, false
	}
	// A routed expert can replace another routed expert, never
	// evict the always-used head/trunk just to upload a cold pick.
	// Pressure shrink may still evict all unreferenced matrices.
	for d.bytes+charge > d.budget {
		if !d.evictOneLocked(!q.gpuTransient) {
			if q.gpuTransient {
				d.fallbackAdmission.Add(1)
			} else {
				d.fallbackBudget.Add(1)
			}
			return nil, false
		}
	}
	startedGPU := time.Now()
	var mat gpu.ResidentMatrix
 var err error
 if shared,ok:=d.resident.(gpu.SharedResidentBackend);ok && gpuSharedUploadWanted(stable,q.gpuTransient,gpu.SharedWeightsEnabled()) {
  mat,err=shared.UploadSharedMatVecQ(q.typ,q.data,q.rows,q.cols)
 } else {mat,err=d.resident.UploadMatVecQ(q.typ,q.data,q.rows,q.cols)}
	d.uploadWallNS.Add(int64(time.Since(startedGPU)))
	if err != nil {
		d.fallbackError.Add(1)
		d.disable(err)
		d.trimLocked(0)
		return nil, false
	}
	e := &gpuCacheEntry{key: key, mat: mat,
		bytes: charge, refs: 1, protected: !q.gpuTransient}
	if m,ok:=mat.(interface{SharedWeightBacking() bool});ok && m.SharedWeightBacking() {
  e.sharedPage=sharedExpertPages.deviceAdd(q.data)
 }
 if !stable {e.data=q.data} // only pointer-keyed entries need a host pin
	d.cache[key] = e
	if stable {d.byIdentity[key.identity]=e}
	d.bytes += e.bytes
	if e.protected {
		d.hotBytes += e.bytes
	} else if stable && d.expertHeatScoreLocked(key.identity)>=3 && speedEnvEnabled("LIGHTLLAMA_METAL_HOT_EXPERTS") {
		// An actual route observed repeatedly before eviction can earn
		// residency on re-upload rather than waiting for another cache hit.
		if speedEnvEnabled("LIGHTLLAMA_METAL_HEAT_EVICTION") && e.bytes>d.frequentCapLocked()-d.frequentBytes {
   // A high-confidence re-upload may replace a colder frequent entry;
   // never demote a more valuable entry merely for speculative admission.
   if old:=d.frequentLRU.Back();old!=nil && d.expertHeatScoreLocked(key.identity)>d.expertHeatScoreLocked(old.Value.(*gpuCacheEntry).key.identity) {
    d.demoteFrequentLocked(d.frequentCapLocked()-e.bytes)
   }
  }
  if e.bytes<=d.frequentCapLocked()-d.frequentBytes {e.frequent=true;d.frequentBytes+=e.bytes;gpuHeatPromotions.Add(1)}
	}
	d.uploads.Add(1)
	return e, true
}

// Unreferenced entries live on one of two O(1) LRU lists. In-flight
// matrices are never evictable, including during a fused command.
func (d *gpuDispatcher) unlinkLocked(e *gpuCacheEntry) {
	if e.lru == nil {
		return
	}
 if e.speculative {d.speculativeLRU.Remove(e.lru)} else if e.protected {
		d.hotLRU.Remove(e.lru)
	} else if e.frequent {
		d.frequentLRU.Remove(e.lru)
	} else {
		d.transientLRU.Remove(e.lru)
	}
	e.lru = nil
}

func (d *gpuDispatcher) demoteFrequentLocked(target int64) {
	for d.frequentBytes > max64(0, target) {
		elem := d.frequentLRU.Back()
		if elem == nil { break } // referenced entries cannot move yet
		e := elem.Value.(*gpuCacheEntry)
		d.unlinkLocked(e)
		e.frequent = false
		d.frequentBytes -= e.bytes
		e.lru = d.transientLRU.PushBack(e)
	}
}

func (d *gpuDispatcher) evictOneLocked(allowProtected bool) bool {
 if elem:=d.speculativeLRU.Back();elem!=nil{d.evictEntryLocked(elem.Value.(*gpuCacheEntry));return true}
	elem := d.transientLRU.Back()
	if elem == nil { elem = d.frequentLRU.Back() }
	if elem == nil && allowProtected {
		elem = d.hotLRU.Back()
	}
	if elem == nil {
		return false
	}
 // The oldest few transient weights often belong to repeated
 // experts. Prefer a genuinely cold victim in this small bounded
 // window, without touching pinned or protected trunk entries.
 if d.backend.Kind()==gpu.KindMetal && speedEnvEnabled("LIGHTLLAMA_METAL_HEAT_EVICTION") && elem==d.transientLRU.Back() {
  best:=d.expertHeatScoreLocked(elem.Value.(*gpuCacheEntry).key.identity)
  if best>0{
   for candidate,n:=elem.Prev(),1;candidate!=nil&&n<16;candidate,n=candidate.Prev(),n+1 {
    e:=candidate.Value.(*gpuCacheEntry)
    if score:=d.expertHeatScoreLocked(e.key.identity);score<best{elem,best=candidate,score;if best==0{break}}
   }
  }
 }
	d.evictEntryLocked(elem.Value.(*gpuCacheEntry))
	return true
}

func (d *gpuDispatcher) evictHotLocked() bool {
	elem := d.hotLRU.Back()
	if elem == nil { return false }
	d.evictEntryLocked(elem.Value.(*gpuCacheEntry))
	return true
}

func (d *gpuDispatcher) evictEntryLocked(victim *gpuCacheEntry) {
	d.unlinkLocked(victim)
	delete(d.cache, victim.key)
	if victim.key.identity.namespace!=0 && d.byIdentity[victim.key.identity]==victim {delete(d.byIdentity,victim.key.identity)}
	d.bytes -= victim.bytes
 if victim.speculative {d.speculativeBytes-=victim.bytes;gpuResidencyWasted.Add(1)}
	if victim.protected {
		d.hotBytes -= victim.bytes
	}
	if victim.frequent { d.frequentBytes -= victim.bytes }
	d.evictions.Add(1)
	_ = victim.mat.Close()
 sharedExpertPages.deviceDrop(victim.sharedPage)
 victim.sharedPage=nil
}

func (d *gpuDispatcher) trimLocked(target int64) {
	for d.bytes > target && d.evictOneLocked(true) {
	}
}

func (d *gpuDispatcher) resizeBudget(target int64) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.budget = max64(0, target)
	d.demoteFrequentLocked(d.frequentCapLocked())
	d.trimLocked(d.budget)
}

func (d *gpuDispatcher) releaseEntryLocked(e *gpuCacheEntry) {
	e.refs--
	if e.refs == 0 {
  if e.speculative {e.lru=d.speculativeLRU.PushFront(e)} else if e.protected {
			e.lru = d.hotLRU.PushFront(e)
		} else if e.frequent {
			e.lru = d.frequentLRU.PushFront(e)
		} else {
			e.lru = d.transientLRU.PushFront(e)
		}
	}
}

func (d *gpuDispatcher) finishReleaseLocked() {
	d.demoteFrequentLocked(d.frequentCapLocked())
	target := d.budget
	if d.disabled.Load() {
		target = 0
	}
	d.trimLocked(target)
}

func (d *gpuDispatcher) release(e *gpuCacheEntry) {
	d.mu.Lock()
	d.releaseEntryLocked(e)
	d.finishReleaseLocked()
	d.mu.Unlock()
}

// Release a completed command's pins atomically; duplicate entries represent
// separate acquired references. Budget enforcement sees every newly idle entry.
func (d *gpuDispatcher) releaseEntries(entries []*gpuCacheEntry) {
	if len(entries) == 0 { return }
	d.mu.Lock()
	for _, e := range entries { d.releaseEntryLocked(e) }
	d.finishReleaseLocked()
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
        if q.typ<64 {d.unsupportedTypes[q.typ].Add(1)}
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
	startedGPU := time.Now()
	err := e.mat.MatVecQ(context.Background(), x, out)
	d.commandWallNS.Add(int64(time.Since(startedGPU)))
	d.release(e)
	if err != nil {
		d.fallbackError.Add(1)
		d.disable(err)
		d.resizeBudget(0)
		return false
	}
	if !d.verifyOnce(gpuVerificationKey{op: 1, g: q.typ}, func() bool {
		return gpuCheckRows(q, x, out)
	}) {
		return false
	}
	e.validated.Store(true)
	d.dispatched.Add(1)
	d.commands.Add(1)
	return true
}

// Batch independent prompt positions on one resident projection. On
// rejection discard the entire batch and retain the normal matmat path.
func (d *gpuDispatcher) tryMulti(q *quantMatrix,xs [][]float32)([][]float32,bool) {
    b,ok:=d.backend.(gpu.ResidentMultiVecBackend)
    if !ok || d.backend.Kind()!=gpu.KindMetal || d.disabled.Load() || d.multiFailed.Load() ||
        !speedEnvEnabled("LIGHTLLAMA_METAL_PREFILL_MULTI") || len(xs)<2 ||
        q.rows%4!=0 || q.cols%4!=0 || int64(q.rows)*int64(q.cols)<d.minElems ||
        !gpu.MatVecSupportedTypeFor(d.backend.Kind(),q.typ) {return nil,false}
    for _,x:=range xs {if len(x)!=q.cols {return nil,false}}
    e,ok:=d.acquire(q);if !ok {return nil,false}
    defer d.release(e)
    results:=make([][]float32,len(xs))
    maxBatch:=max(2,min(16,int(gpuEnvInt64("LIGHTLLAMA_METAL_PREFILL_POSITIONS",8))))
    for start:=0;start<len(xs); {
        count:=min(maxBatch,len(xs)-start)
        flatX,flatOut:=make([]float32,count*q.cols),make([]float32,count*q.rows)
        for i:=0;i<count;i++ {copy(flatX[i*q.cols:],xs[start+i])}
        begin:=time.Now()
        var err error
        if count==1 {err=e.mat.MatVecQ(context.Background(),flatX,flatOut)} else {err=b.MatVecMultiQ(context.Background(),e.mat,flatX,flatOut,count)}
        d.commandWallNS.Add(int64(time.Since(begin)))
        if err!=nil {d.multiFailed.Store(true);return nil,false}
        if !d.verifyOnce(gpuVerificationKey{op:6,g:q.typ},func()bool{
            for i:=0;i<count;i++ {if !gpuCheckRows(q,xs[start+i],flatOut[i*q.rows:(i+1)*q.rows]) {return false}}
            return true
        }) {return nil,false}
        for i:=0;i<count;i++ {results[start+i]=flatOut[i*q.rows:(i+1)*q.rows]}
        d.dispatched.Add(int64(count));d.commands.Add(1)
        if count>1 {d.multiGroups.Add(1);d.multiPositions.Add(int64(count))}
        start+=count
    }
    e.validated.Store(true)
    return results,true
}


func (d *gpuDispatcher) tryMultiFFN(g,u,down *quantMatrix,xs [][]float32)([][]float32,bool) {
 b,ok:=d.backend.(gpu.ResidentMultiFFNBackend)
 if !ok || d.backend.Kind()!=gpu.KindMetal || d.disabled.Load() || d.multiFFNFailed.Load() ||
  !speedEnvEnabled("LIGHTLLAMA_METAL_PREFILL_FFN") || !speedEnvEnabled("LIGHTLLAMA_METAL_FUSION") ||
  !speedEnvEnabled("LIGHTLLAMA_METAL_PROJECTIONS_PARALLEL") || len(xs)<2 || g==nil || u==nil || down==nil {return nil,false}
 if g.rows<=0 || g.cols<=0 || g.rows%4!=0 || g.cols%4!=0 || u.rows!=g.rows || u.cols!=g.cols ||
  down.rows!=g.cols || down.cols!=g.rows {return nil,false}
 for _,x:=range xs {if len(x)!=g.cols{return nil,false}}
 entries,ok:=d.acquireGroup([]*quantMatrix{g,u,down});if !ok{return nil,false}
 defer d.releaseEntries(entries)
 result:=make([][]float32,len(xs))
 batch:=max(2,min(16,int(gpuEnvInt64("LIGHTLLAMA_METAL_PREFILL_POSITIONS",8))))
 for start:=0;start<len(xs); {
  n:=min(batch,len(xs)-start)
  flatX,flatOut:=make([]float32,n*g.cols),make([]float32,n*down.rows)
  for i:=0;i<n;i++{copy(flatX[i*g.cols:],xs[start+i])}
  begin:=time.Now()
  var err error
  if n==1 {
   grouped,ok:=d.grouped();if !ok{return nil,false}
   err=grouped.FusedFFNQ(context.Background(),entries[0].mat,entries[1].mat,entries[2].mat,flatX,flatOut)
  } else {err=b.FusedFFNMultiQ(context.Background(),entries[0].mat,entries[1].mat,entries[2].mat,flatX,flatOut,n)}
  elapsed:=time.Since(begin);d.commandWallNS.Add(int64(elapsed))
  if err!=nil {d.multiFFNFailed.Store(true);return nil,false}
  if !d.verifyOnce(gpuVerificationKey{op:9,g:g.typ,u:u.typ,down:down.typ},func()bool{
   gate,up:=make([]float32,g.rows),make([]float32,u.rows)
   for i:=0;i<n;i++{
    g.matvecCPUInto(xs[start+i],gate,0);u.matvecCPUInto(xs[start+i],up,0)
    for j:=range gate {gate[j]=silu(gate[j])*up[j]}
    if !gpuCheckRows(down,gate,flatOut[i*down.rows:(i+1)*down.rows]){return false}
   }
   return true
  }) {return nil,false}
  for i:=0;i<n;i++{result[start+i]=flatOut[i*down.rows:(i+1)*down.rows:(i+1)*down.rows]}
  d.dispatched.Add(int64(n*3));d.commands.Add(1);d.fusedFFN.Add(int64(n))
  if n>1 {d.multiFFNGroups.Add(1);d.multiFFNPositions.Add(int64(n))}
  recordCompute(elapsed,int64(n)*int64(g.rows)*int64(g.cols)*3)
  start+=n
 }
 // No separate matvec verification has run on these entries; only
 // the fused multi-position operation is certified by the check above.
 for _,e:=range entries {e.multiFFNChecked.Store(true)}
 return result,true
}

type gpuVerificationKey struct {
	op         byte
	g, u, down uint32
 shape int
}

type gpuVerification struct {
	once  sync.Once
	valid bool
}

// Spot-check actual model weights on first use of each kernel family.
// The hardware selftest is still required; this cheap runtime gate
// catches bad codebooks/driver results and falls back without emitting
// a corrupt token. It is not a proof of token identity.
func (d *gpuDispatcher) verifyOnce(key gpuVerificationKey, check func() bool) bool {
	if !d.verify {
		return !d.disabled.Load()
	}
	value, ok := d.checks.Load(key)
	if !ok {
		value, _ = d.checks.LoadOrStore(key, &gpuVerification{})
	}
	v := value.(*gpuVerification)
	v.once.Do(func() {
		v.valid = check()
		if !v.valid {
			d.fallbackError.Add(1)
			d.disable(fmt.Errorf("numerical first-use check failed: %v", key))
			d.resizeBudget(0)
		}
	})
	return v.valid && !d.disabled.Load()
}

func gpuCheckRows(q *quantMatrix, x, out []float32) bool {
	if q.rows == 0 || len(out) != q.rows || len(x) != q.cols {
		return false
	}
	scratch := make([]float32, max(q.info.blockElems, scalarChunkElems))
	var maxErr, maxWant float64
	for _, row := range []int{0, q.rows / 4, q.rows / 2, q.rows - 1} {
		want := float64(q.rowDot(row, x, scratch))
		got := float64(out[row])
		if math.IsNaN(want) || math.IsNaN(got) || math.IsInf(want, 0) || math.IsInf(got, 0) {
			return false
		}
		maxErr = math.Max(maxErr, math.Abs(got-want))
		maxWant = math.Max(maxWant, math.Abs(want))
	}
	return maxErr <= 1e-3*math.Max(1, maxWant)
}

// Grouped operations hold every resident reference until the command
// completes. A failed or unsupported group is fully recomputed on CPU/
// ordinary matvec, never accepts a partial GPU output.
var gpuAtomicHotGroups atomic.Int64

func (d *gpuDispatcher) acquireGroup(qs []*quantMatrix) ([]*gpuCacheEntry, bool) {
	for _, q := range qs {
		if q == nil || !gpu.MatVecSupportedTypeFor(d.backend.Kind(), q.typ) ||
			int64(q.rows)*int64(q.cols) < d.minElems {
			return nil, false
		}
	}
 if speedEnvEnabled("LIGHTLLAMA_METAL_ATOMIC_HOT_GROUP") && len(qs)>1 && len(qs)<=64 {
  var keyBuf [64]gpuCacheKey
  keys:=keyBuf[:len(qs)]
  valid:=true
  for i,q:=range qs{var ok bool;keys[i],ok=d.weightCacheKey(q);if !ok{valid=false;break}}
  if valid{
   d.mu.Lock()
   hot:=!d.disabled.Load()
   for _,key:=range keys{if d.cache[key]==nil{hot=false;break}}
   if hot{
    entries:=make([]*gpuCacheEntry,0,len(qs))
    for i,q:=range qs{
     e,ok:=d.acquireLocked(q,keys[i])
     if !ok{for _,p:=range entries{d.releaseEntryLocked(p)};d.finishReleaseLocked();d.mu.Unlock();return nil,false}
     entries=append(entries,e)
    }
    d.mu.Unlock();gpuAtomicHotGroups.Add(1);return entries,true
   }
   d.mu.Unlock()
  }
 }

	var entries []*gpuCacheEntry
	for _, q := range qs {
		e, ok := d.acquire(q)
		if !ok {
			d.releaseEntries(entries)
			return nil, false
		}
		entries = append(entries, e)
	}
	return entries, true
}

func (d *gpuDispatcher) releaseGroup(entries []*gpuCacheEntry, err error) bool {
	d.releaseEntries(entries)
	if err != nil {
		if !errors.Is(err, gpu.ErrUnsupported) {
			d.fallbackError.Add(1)
			d.disable(err)
			d.resizeBudget(0)
		}
		return false
	}
	return true
}

func (d *gpuDispatcher) grouped() (gpu.ResidentGroupedBackend, bool) {
	b, ok := d.backend.(gpu.ResidentGroupedBackend)
	return b, ok && b.GroupedSupported() && !d.disabled.Load()
}

func (d *gpuDispatcher) tryFFN(gate, up, down *quantMatrix, x, out []float32) bool {
	b, ok := d.grouped()
	if !ok || !speedEnvEnabled("LIGHTLLAMA_METAL_FUSION") {
		return false
	}
	entries, ok := d.acquireGroup([]*quantMatrix{gate, up, down})
	if !ok {
		return false
	}
	startedGPU := time.Now()
	err := b.FusedFFNQ(context.Background(), entries[0].mat, entries[1].mat, entries[2].mat, x, out)
	d.commandWallNS.Add(int64(time.Since(startedGPU)))
	if !d.releaseGroup(entries, err) {
		return false
	}
	if !d.verifyOnce(gpuVerificationKey{op: 2, g: gate.typ, u: up.typ, down: down.typ}, func() bool {
		g, u := make([]float32, gate.rows), make([]float32, up.rows)
		gate.matvecCPUInto(x, g, 0)
		up.matvecCPUInto(x, u, 0)
		for i := range g {
			g[i] = silu(g[i]) * u[i]
		}
		return gpuCheckRows(down, g, out)
	}) {
		return false
	}
	for _,e:=range entries {e.validated.Store(true);e.fusedChecked.Store(true)}
	d.dispatched.Add(3)
	d.fusedFFN.Add(1)
	d.commands.Add(1)
	return true
}

func (d *gpuDispatcher) tryBatch(qs []*quantMatrix, x, out []float32) bool {
	b, ok := d.grouped()
	if !ok || len(qs) < 2 {
		return false
	}
	entries, ok := d.acquireGroup(qs)
	if !ok {
		return false
	}
	mats := make([]gpu.ResidentMatrix, len(entries))
	for i, e := range entries {
		mats[i] = e.mat
	}
	startedGPU := time.Now()
	err := b.MatVecBatchQ(context.Background(), mats, x, out)
	d.commandWallNS.Add(int64(time.Since(startedGPU)))
	if !d.releaseGroup(entries, err) {
		return false
	}
	if !d.verifyOnce(gpuVerificationKey{op: 3, g: qs[0].typ}, func() bool {
		offset := 0
		for i, q := range qs {
			if (i == 0 || i == len(qs)-1) && !gpuCheckRows(q, x, out[offset:offset+q.rows]) {
				return false
			}
			offset += q.rows
		}
		return true
	}) {
		return false
	}
	for _,e:=range entries {e.validated.Store(true)}
	d.dispatched.Add(int64(len(qs)))
	d.batchedMatVec.Add(1)
	d.commands.Add(1)
	return true
}

// The immutable head chunk identity also permits a cache-only dispatch.
// All handles must already have completed a verified GPU operation; any
// miss/error falls through to the normal fetch+compute path.
func (d *gpuDispatcher) tryResidentHead(namespace uint64,typ uint32,hidden int,ranges []rowRange,x,out []float32) bool {
	b,ok:=d.grouped()
	if !ok || d.backend.Kind()!=gpu.KindMetal || namespace==0 || len(ranges)==0 || !speedEnvEnabled("LIGHTLLAMA_METAL_STABLE_WEIGHTS") {return false}
	info,ok:=ggmlTypes[typ]
	if !ok || hidden%info.blockElems!=0 {return false}
	entries:=make([]*gpuCacheEntry,len(ranges))
	d.mu.Lock()
	if d.disabled.Load() {d.mu.Unlock();return false}
	for i,r:=range ranges {
		key:=gpuCacheKey{identity:gpuWeightIdentity{namespace,-1,r.start,0},typ:typ,rows:r.count,cols:hidden,length:r.count*(hidden/info.blockElems)*info.blockBytes}
		e:=d.cache[key]
		if e==nil || !e.validated.Load() {d.mu.Unlock();return false}
		entries[i]=e
	}
	for _,e:=range entries {if e.refs==0 {d.unlinkLocked(e)};e.refs++;d.cacheHits.Add(1)}
	d.mu.Unlock()
	mats:=make([]gpu.ResidentMatrix,len(entries))
	for i,e:=range entries {mats[i]=e.mat}
	start:=time.Now()
	var err error
	if len(mats)==1 {err=mats[0].MatVecQ(context.Background(),x,out)} else {err=b.MatVecBatchQ(context.Background(),mats,x,out)}
	d.commandWallNS.Add(int64(time.Since(start)))
	if !d.releaseGroup(entries,err) {return false}
	d.dispatched.Add(int64(len(mats)));d.commands.Add(1)
	if len(mats)>1 {d.batchedMatVec.Add(1)}
	d.residentHeadHits.Add(int64(len(mats)))
	return true
}

// Don't warm a second CPU/SSD copy of a verified GPU-resident decode
// expert merely because the predictor selected it. Opportunistic lock:
// speculation must not wait behind actual upload/compute work.
var gpuSpeculationSkipped atomic.Int64
func filterGPUResidentPredictions(namespace uint64,layer int,ids []int) []int {
	d:=activeGPUDispatcher.Load()
	if namespace==0 || d==nil || !d.moeSupported() || !speedEnvEnabled("LIGHTLLAMA_METAL_STABLE_WEIGHTS") || !d.mu.TryLock() {return ids}
	defer d.mu.Unlock()
	var out []int
	for _,id:=range ids {
		ready:=true
		for part:=0;part<3;part++ {e:=d.byIdentity[gpuWeightIdentity{namespace,layer,id,part}];if e==nil || !e.moeChecked.Load(){ready=false;break}}
		if ready {gpuSpeculationSkipped.Add(1)} else {out=append(out,id)}
	}
	return out
}


 // A trunk proxy retains an immutable identity, not a Metal handle. Every
 // execution pins the current entry, so eviction/pressure can never leave
 // a dangling buffer. On any miss the original host loader is invoked.
type gpuTrunkWeight struct {
 d *gpuDispatcher
 id gpuWeightIdentity
 load func() (weightMatrix,error)
}
var gpuTrunkHits,gpuTrunkBytes,gpuTrunkFallbacks,gpuTrunkPrefetchSkipped atomic.Int64

func (d *gpuDispatcher) residentTrunkAvailable(id gpuWeightIdentity,rows,cols int) bool {
 if d==nil || d.backend.Kind()!=gpu.KindMetal || d.disabled.Load() || id.namespace==0 {return false}
 d.mu.Lock();defer d.mu.Unlock()
 return d.residentTrunkAvailableLocked(id,rows,cols)
}
func (d *gpuDispatcher) residentTrunkAvailableLocked(id gpuWeightIdentity,rows,cols int) bool {
 if d.disabled.Load() || id.namespace==0{return false}
 e:=d.byIdentity[id]
 return e!=nil && e.protected && e.validated.Load() &&
  (rows==0 || e.key.rows==rows && e.key.cols==cols)
}

// A proxy is only created for a verified, currently resident projection.
// It never obtains ownership until dispatch time.
func residentTrunkMatrix(id gpuWeightIdentity,rows,cols int,load func()(weightMatrix,error)) (weightMatrix,bool) {
 if !speedEnvEnabled("LIGHTLLAMA_METAL_TRUNK_DIRECT") || !speedEnvEnabled("LIGHTLLAMA_METAL_STABLE_WEIGHTS") {return weightMatrix{},false}
 d:=activeGPUDispatcher.Load()
 if !d.residentTrunkAvailable(id,rows,cols) {return weightMatrix{},false}
 return weightMatrix{rows:rows,cols:cols,trunk:&gpuTrunkWeight{d:d,id:id,load:load}},true
}

func (d *gpuDispatcher) pinTrunk(ws []weightMatrix,fused bool) ([]*gpuCacheEntry,bool) {
 d.mu.Lock();defer d.mu.Unlock()
 if d.disabled.Load() {return nil,false}
 entries:=make([]*gpuCacheEntry,len(ws))
 for i,w:=range ws {
  if w.trunk==nil || w.trunk.d!=d {return nil,false}
  e:=d.byIdentity[w.trunk.id]
  if e==nil || !e.protected || !e.validated.Load() || e.key.rows!=w.rows || e.key.cols!=w.cols ||
    fused && !e.fusedChecked.Load() {return nil,false}
  entries[i]=e
 }
 for _,e:=range entries {if e.refs==0 {d.unlinkLocked(e)};e.refs++;d.cacheHits.Add(1)}
 return entries,true
}

func (d *gpuDispatcher) finishTrunk(entries []*gpuCacheEntry,err error) bool {
 if !d.releaseGroup(entries,err) {return false}
 d.dispatched.Add(int64(len(entries)));d.commands.Add(1)
 for _,e:=range entries {gpuTrunkHits.Add(1);gpuTrunkBytes.Add(int64(e.key.length))}
 return true
}

func (d *gpuDispatcher) runTrunkVec(w weightMatrix,x []float32)([]float32,bool) {
 if len(x)!=w.cols {return nil,false}
 entries,ok:=d.pinTrunk([]weightMatrix{w},false);if !ok{return nil,false}
 out:=make([]float32,w.rows)
 start:=time.Now()
 err:=entries[0].mat.MatVecQ(context.Background(),x,out)
 elapsed:=time.Since(start)
 d.commandWallNS.Add(int64(elapsed))
 if !d.finishTrunk(entries,err){return nil,false}
 recordCompute(elapsed,int64(w.rows)*int64(w.cols))
 return out,true
}




// A prefill batch must not reload the host bytes of a verified GPU-only
// trunk proxy. Pin the immutable resident entry across all positions and
// run the same multivec kernel as tryMulti, with the same first-use check.
// On any refusal, the caller recomputes the entire batch from the host.
func (d *gpuDispatcher) runTrunkMulti(w weightMatrix, xs [][]float32) ([][]float32, bool) {
 b,ok:=d.backend.(gpu.ResidentMultiVecBackend)
 if !ok || d.backend.Kind()!=gpu.KindMetal || d.multiFailed.Load() ||
    !speedEnvEnabled("LIGHTLLAMA_METAL_TRUNK_PREFILL") || !speedEnvEnabled("LIGHTLLAMA_METAL_PREFILL_MULTI") ||
    len(xs)<2 || w.rows<=0 || w.cols<=0 || w.rows%4!=0 || w.cols%4!=0 {return nil,false}
 for _,x:=range xs {if len(x)!=w.cols{return nil,false}}
 entries,ok:=d.pinTrunk([]weightMatrix{w},false);if !ok{return nil,false}
 defer d.releaseEntries(entries)
 e:=entries[0]
 if !gpu.MatVecSupportedTypeFor(d.backend.Kind(),e.key.typ) {return nil,false}
 results:=make([][]float32,len(xs))
 batch:=max(2,min(16,int(gpuEnvInt64("LIGHTLLAMA_METAL_PREFILL_POSITIONS",8))))
 for start:=0;start<len(xs);{
  n:=min(batch,len(xs)-start)
  flatX,flatOut:=make([]float32,n*w.cols),make([]float32,n*w.rows)
  for i:=0;i<n;i++{copy(flatX[i*w.cols:],xs[start+i])}
  begin:=time.Now()
  var err error
  if n==1 {err=e.mat.MatVecQ(context.Background(),flatX,flatOut)} else {err=b.MatVecMultiQ(context.Background(),e.mat,flatX,flatOut,n)}
  elapsed:=time.Since(begin);d.commandWallNS.Add(int64(elapsed))
  if err!=nil {d.multiFailed.Store(true);return nil,false}
  if !d.verifyOnce(gpuVerificationKey{op:6,g:e.key.typ},func()bool{
   host,err:=w.trunk.load();if err!=nil||host.q==nil{return false}
   for i:=0;i<n;i++{if !gpuCheckRows(host.q,xs[start+i],flatOut[i*w.rows:(i+1)*w.rows]){return false}}
   return true
  }) {return nil,false}
  for i:=0;i<n;i++{results[start+i]=flatOut[i*w.rows:(i+1)*w.rows:(i+1)*w.rows]}
  d.dispatched.Add(int64(n));d.commands.Add(1)
  if n>1 {d.multiGroups.Add(1);d.multiPositions.Add(int64(n))}
  recordCompute(elapsed,int64(n)*int64(w.rows)*int64(w.cols))
  start+=n
 }
 gpuTrunkHits.Add(1);gpuTrunkBytes.Add(int64(e.key.length))
 return results,true
}

// Shared expert gate/up/down for multiple positions, all pinned resident.
// The same fused multi-position kernel and first-use verification as
// tryMultiFFN; no raw host load after the numerical gate has passed.
func (d *gpuDispatcher) runTrunkMultiFFN(g,u,down weightMatrix,xs [][]float32)([][]float32,bool) {
 b,ok:=d.backend.(gpu.ResidentMultiFFNBackend)
 if !ok || d.backend.Kind()!=gpu.KindMetal || d.multiFFNFailed.Load() ||
  !speedEnvEnabled("LIGHTLLAMA_METAL_TRUNK_PREFILL") ||
  !speedEnvEnabled("LIGHTLLAMA_METAL_PREFILL_FFN") || !speedEnvEnabled("LIGHTLLAMA_METAL_FUSION") ||
  !speedEnvEnabled("LIGHTLLAMA_METAL_PROJECTIONS_PARALLEL") || len(xs)<2 ||
  g.rows<=0||g.cols<=0||g.rows%4!=0||g.cols%4!=0||u.rows!=g.rows||u.cols!=g.cols||
  down.rows!=g.cols||down.cols!=g.rows {return nil,false}
 for _,x:=range xs {if len(x)!=g.cols{return nil,false}}
 entries,ok:=d.pinTrunk([]weightMatrix{g,u,down},false);if !ok{return nil,false}
 defer d.releaseEntries(entries)
 for _,e:=range entries {if !gpu.MatVecSupportedTypeFor(d.backend.Kind(),e.key.typ){return nil,false}}
 results:=make([][]float32,len(xs))
 batch:=max(2,min(16,int(gpuEnvInt64("LIGHTLLAMA_METAL_PREFILL_POSITIONS",8))))
 for start:=0;start<len(xs);{
  n:=min(batch,len(xs)-start)
  flatX,flatOut:=make([]float32,n*g.cols),make([]float32,n*down.rows)
  for i:=0;i<n;i++{copy(flatX[i*g.cols:],xs[start+i])}
  begin:=time.Now()
  var err error
  if n==1 {
   grouped,ok:=d.grouped();if !ok{return nil,false}
   err=grouped.FusedFFNQ(context.Background(),entries[0].mat,entries[1].mat,entries[2].mat,flatX,flatOut)
  } else {err=b.FusedFFNMultiQ(context.Background(),entries[0].mat,entries[1].mat,entries[2].mat,flatX,flatOut,n)}
  elapsed:=time.Since(begin);d.commandWallNS.Add(int64(elapsed))
  if err!=nil{d.multiFFNFailed.Store(true);return nil,false}
  if !d.verifyOnce(gpuVerificationKey{op:9,g:entries[0].key.typ,u:entries[1].key.typ,down:entries[2].key.typ},func()bool {
   hg,eg:=g.trunk.load();hu,eu:=u.trunk.load();hd,ed:=down.trunk.load()
   if eg!=nil||eu!=nil||ed!=nil||hg.q==nil||hu.q==nil||hd.q==nil{return false}
   gate,up:=make([]float32,g.rows),make([]float32,u.rows)
   for i:=0;i<n;i++ {
    hg.q.matvecCPUInto(xs[start+i],gate,0);hu.q.matvecCPUInto(xs[start+i],up,0)
    for j:=range gate{gate[j]=silu(gate[j])*up[j]}
    if !gpuCheckRows(hd.q,gate,flatOut[i*down.rows:(i+1)*down.rows]){return false}
   }
   return true
  }) {return nil,false}
  for i:=0;i<n;i++ {results[start+i]=flatOut[i*down.rows:(i+1)*down.rows:(i+1)*down.rows]}
  d.dispatched.Add(int64(n*3));d.commands.Add(1);d.fusedFFN.Add(int64(n))
  if n>1{d.multiFFNGroups.Add(1);d.multiFFNPositions.Add(int64(n))}
  recordCompute(elapsed,int64(n)*int64(g.rows)*int64(g.cols)*3)
  start+=n
 }
 for _,e:=range entries{gpuTrunkHits.Add(1);gpuTrunkBytes.Add(int64(e.key.length))}
 return results,true
}

// Permit a group of already loaded quantized projections and protected
// GPU proxies. Decode need not break the group when one member is cold.
func (d *gpuDispatcher) pinProjectionGroup(ws []weightMatrix) ([]*gpuCacheEntry,bool) {
 allProxy:=true
 for _,w:=range ws {if w.trunk==nil{allProxy=false;break}}
 if allProxy{return d.pinTrunk(ws,false)}
 if d.backend.Kind()!=gpu.KindMetal || !speedEnvEnabled("LIGHTLLAMA_METAL_COLD_PROJECTION_GROUP"){return nil,false}
 useful:=false
 for _,w:=range ws {
  if w.trunk!=nil {if w.trunk.d!=d{return nil,false};useful=true;continue}
  if w.q==nil || w.q.rows!=w.rows || w.q.cols!=w.cols || !gpu.MatVecSupportedTypeFor(d.backend.Kind(),w.q.typ){return nil,false}
  if int64(w.rows)*int64(w.cols)>=d.minElems{useful=true}
 }
 if !useful{return nil,false}
 entries:=make([]*gpuCacheEntry,0,len(ws))
 for _,w:=range ws{
  if w.trunk!=nil{pinned,ok:=d.pinTrunk([]weightMatrix{w},false);if !ok{d.releaseEntries(entries);return nil,false};entries=append(entries,pinned[0])}else{
   e,ok:=d.acquire(w.q);if !ok{d.releaseEntries(entries);return nil,false};entries=append(entries,e)
  }
 }
 return entries,true
}

func projectionDispatcher(ws []weightMatrix)*gpuDispatcher{
 for _,w:=range ws{if w.trunk!=nil{return w.trunk.d}}
 if speedEnvEnabled("LIGHTLLAMA_METAL_COLD_PROJECTION_GROUP"){return activeGPUDispatcher.Load()}
 return nil
}

var gpuHCMixGroups atomic.Int64

// Down/inject and up share a dependent scaled-SiLU activation.
// Keep the raw injected tail and the final gate; never expose partial
// writes or replace the CPU path if a shape or driver refuses fusion.
func (d *gpuDispatcher) runHCMix(down,up weightMatrix,x []float32,rank,tail int,scale float32)([]float32,[]float32,bool){
 b,ok:=d.backend.(gpu.ResidentHCMixBackend)
 if !ok||d.backend.Kind()!=gpu.KindMetal||d.disabled.Load()||d.hcMixFailed.Load()||
  !speedEnvEnabled("LIGHTLLAMA_METAL_HC_FUSED")||rank<=0||rank%4!=0||tail<0||
  down.rows!=rank+tail||down.cols!=len(x)||up.cols!=rank||up.rows!=len(x){return nil,nil,false}
 ws:=[]weightMatrix{down,up}
 entries,ok:=d.pinProjectionGroup(ws);if !ok{return nil,nil,false}
 defer d.releaseEntries(entries)
 gate,inject:=make([]float32,up.rows),make([]float32,tail)
 started:=time.Now()
 err:=b.HCMixQ(context.Background(),entries[0].mat,entries[1].mat,x,gate,inject,scale)
 elapsed:=time.Since(started);d.commandWallNS.Add(int64(elapsed))
 if err!=nil{d.hcMixFailed.Store(true);return nil,nil,false}
 key:=gpuVerificationKey{op:15,g:entries[0].key.typ,u:entries[1].key.typ,shape:down.rows}
 if !d.verifyOnce(key,func()bool{return verifyHCMixCPU(ws,x,gate,inject,rank,scale)}){return nil,nil,false}
 for i,e:=range entries{e.validated.Store(true);if ws[i].trunk!=nil{gpuTrunkHits.Add(1);gpuTrunkBytes.Add(int64(e.key.length))}}
 d.commands.Add(1);d.dispatched.Add(2);gpuHCMixGroups.Add(1)
 recordCompute(elapsed,int64(down.rows)*int64(down.cols)+int64(up.rows)*int64(up.cols))
 return gate,inject,true
}

func verifyHCMixCPU(ws []weightMatrix,x,gate,inject []float32,rank int,scale float32)bool{
  qs:=make([]*quantMatrix,2)
  for i,w:=range ws {
   if w.trunk!=nil{var err error;w,err=w.trunk.load();if err!=nil{return false}}
   if w.q==nil{return false};qs[i]=w.q
  }
  lo:=make([]float32,ws[0].rows);qs[0].matvecCPUInto(x,lo,0)
  for j,v:=range inject{
   diff:=math.Abs(float64(v)-float64(lo[rank+j]))
   if math.IsNaN(diff)||math.IsInf(diff,0)||diff>1e-3*math.Max(1,math.Abs(float64(lo[rank+j]))){return false}
  }
  for j:=0;j<rank;j++{lo[j]=silu(lo[j]*scale)}
  return gpuCheckRows(qs[1],lo[:rank],gate)
}

var gpuHCMixMultiGroups,gpuHCMixMultiPositions atomic.Int64
func (d *gpuDispatcher) runHCMixMulti(down,up weightMatrix,xs [][]float32,rank,tail int,scale float32)([][]float32,[][]float32,bool){
 b,ok:=d.backend.(gpu.ResidentHCMixMultiBackend)
 serial,serialOK:=d.backend.(gpu.ResidentHCMixBackend)
 n:=len(xs)
 if !ok||!serialOK||d.backend.Kind()!=gpu.KindMetal||d.disabled.Load()||d.hcMixMultiFailed.Load()||
  !speedEnvEnabled("LIGHTLLAMA_METAL_HC_MULTI")||!speedEnvEnabled("LIGHTLLAMA_METAL_HC_FUSED")||n<2||n>4||rank<=0||rank%4!=0||tail<0||
  down.rows!=rank+tail||up.cols!=rank||up.rows!=down.cols{return nil,nil,false}
 width:=down.cols
 flat:=make([]float32,n*width)
 for i,x:=range xs{if len(x)!=width{return nil,nil,false};copy(flat[i*width:],x)}
 ws:=[]weightMatrix{down,up};entries,ok:=d.pinProjectionGroup(ws);if !ok{return nil,nil,false}
 defer d.releaseEntries(entries)
 for _,e:=range entries{if !e.validated.Load(){return nil,nil,false}}
 gates,inject:=make([]float32,n*width),make([]float32,n*tail)
 start:=time.Now()
 err:=b.HCMixMultiQ(context.Background(),entries[0].mat,entries[1].mat,flat,gates,inject,scale,n)
 d.commandWallNS.Add(int64(time.Since(start)));d.commands.Add(1)
 if err!=nil{d.hcMixMultiFailed.Store(true);return nil,nil,false}
 key:=[7]int{int(entries[0].key.typ),int(entries[1].key.typ),rank,tail,width,n,int(math.Float32bits(scale))}
 if _,verified:=d.hcMixMultiChecks.Load(key);!verified{
  cpuKey:=gpuVerificationKey{op:15,g:entries[0].key.typ,u:entries[1].key.typ,shape:down.rows}
  if !d.verifyOnce(cpuKey,func()bool{return verifyHCMixCPU(ws,xs[0],gates[:width],inject[:tail],rank,scale)}){return nil,nil,false}
  want,raw:=make([]float32,width),make([]float32,tail)
  for i,x:=range xs{
   start=time.Now()
   err=serial.HCMixQ(context.Background(),entries[0].mat,entries[1].mat,x,want,raw,scale)
   d.commandWallNS.Add(int64(time.Since(start)));d.commands.Add(1)
   if err!=nil||!sameFloatBits(want,gates[i*width:(i+1)*width])||!sameFloatBits(raw,inject[i*tail:(i+1)*tail]){
    d.hcMixMultiFailed.Store(true);return nil,nil,false
   }
  }
  d.hcMixMultiChecks.Store(key,true)
 }
 result,tails:=make([][]float32,n),make([][]float32,n)
 for i:=range xs{result[i]=gates[i*width:(i+1)*width:(i+1)*width];tails[i]=inject[i*tail:(i+1)*tail:(i+1)*tail]}
 for i,e:=range entries{e.validated.Store(true);if ws[i].trunk!=nil{gpuTrunkHits.Add(1);gpuTrunkBytes.Add(int64(e.key.length))}}
 d.dispatched.Add(int64(n*2));gpuHCMixMultiGroups.Add(1);gpuHCMixMultiPositions.Add(int64(n))
 return result,tails,true
}

func (d *gpuDispatcher) runTrunkBatch(ws []weightMatrix,x []float32)([][]float32,bool) {
 b,ok:=d.grouped();if !ok || len(ws)<2 || len(ws)>8{return nil,false}
 for _,w:=range ws{if w.cols!=len(x)||w.rows<=0||w.rows%4!=0{return nil,false}}
 entries,ok:=d.pinProjectionGroup(ws);if !ok{return nil,false}
 total:=0
 mats:=make([]gpu.ResidentMatrix,len(ws))
 for i,e:=range entries {
  if len(x)!=ws[i].cols || total%4!=0 {d.releaseEntries(entries);return nil,false}
  total+=ws[i].rows;mats[i]=e.mat
 }
 flat:=make([]float32,total)
 start:=time.Now()
 err:=b.MatVecBatchQ(context.Background(),mats,x,flat)
 elapsed:=time.Since(start);d.commandWallNS.Add(int64(elapsed))
 if !d.releaseGroup(entries,err){return nil,false}
 // A grouped projection is a different command path from individual
 // projections; first use checks every member, not only the endpoints.
 seen:=map[uint32]bool{}
 for _,entry:=range entries {
  typ:=entry.key.typ
  if seen[typ]{continue};seen[typ]=true
  if !d.verifyOnce(gpuVerificationKey{op:10,g:typ},func()bool{
   off:=0
   for i,w:=range ws {
    if entries[i].key.typ==typ {
     host:=w
     if w.trunk!=nil{var err error;host,err=w.trunk.load();if err!=nil{return false}}
     if host.q==nil || !gpuCheckRows(host.q,x,flat[off:off+w.rows]){return false}
    }
    off+=w.rows
   }
   return true
  }) {return nil,false}
 }
 d.dispatched.Add(int64(len(entries)));d.commands.Add(1)
 for i,e:=range entries{e.validated.Store(true);if ws[i].trunk!=nil{gpuTrunkHits.Add(1);gpuTrunkBytes.Add(int64(e.key.length))}}
 d.batchedMatVec.Add(1)
 out:=make([][]float32,len(ws));offset:=0
 for i,w:=range ws {out[i]=flat[offset:offset+w.rows:offset+w.rows];offset+=w.rows}
 recordCompute(elapsed,int64(total)*int64(len(x)))
 return out,true
}


var gpuProjectionMultiGroups,gpuProjectionMultiPositions,gpuProjectionMultiWaitsSaved atomic.Int64

// Hold all verified resident projections while a bounded set of independent
// positions is encoded into one command. On any failure discard every result,
// including earlier chunks; callers use the original exact projection path.
func (d *gpuDispatcher) runTrunkProjectionMulti(ws []weightMatrix,xs [][]float32)([][][]float32,bool) {
 b,ok:=d.backend.(gpu.ResidentProjectionMultiBackend)
 if !ok || d.backend.Kind()!=gpu.KindMetal || d.projectionMultiFailed.Load() ||
  !speedEnvEnabled("LIGHTLLAMA_METAL_PROJECTION_MULTI") || !speedEnvEnabled("LIGHTLLAMA_METAL_TRUNK_PREFILL") || !speedEnvEnabled("LIGHTLLAMA_METAL_PREFILL_MULTI") || len(ws)<2 || len(ws)>8 || len(xs)<2 || len(xs)>128 {return nil,false}
 cols:=ws[0].cols;total:=0
 if cols<=0 || cols%4!=0{return nil,false}
 for _,w:=range ws {if w.cols!=cols || w.rows<=0 || w.rows%4!=0 || (len(xs)>4 && w.trunk==nil){return nil,false};total+=w.rows}
 for _,x:=range xs {if len(x)!=cols{return nil,false}}
 entries,ok:=d.pinProjectionGroup(ws);if !ok{return nil,false}
 defer d.releaseEntries(entries)
 mats:=make([]gpu.ResidentMatrix,len(entries))
 for i,e:=range entries {mats[i]=e.mat}
 out:=make([][][]float32,len(ws))
 for i:=range out {out[i]=make([][]float32,len(xs))}
 batch:=max(2,min(16,int(gpuEnvInt64("LIGHTLLAMA_METAL_PREFILL_POSITIONS",8))))
 for start:=0;start<len(xs); {
  n:=min(batch,len(xs)-start)
  if n==1 {
   result,ok:=d.runTrunkBatch(ws,xs[start]);if !ok{return nil,false}
   for i,v:=range result {out[i][start]=append([]float32(nil),v...)}
   break
  }
  flatX,flatOut:=make([]float32,n*cols),make([]float32,n*total)
  for i:=0;i<n;i++ {copy(flatX[i*cols:],xs[start+i])}
  begin:=time.Now()
  err:=b.MatVecProjectionMultiQ(context.Background(),mats,flatX,flatOut,n)
  elapsed:=time.Since(begin);d.commandWallNS.Add(int64(elapsed))
  if err!=nil {d.projectionMultiFailed.Store(true);return nil,false}
  // Independent gate for the new command layout (not the single-vector
  // group gate); check every matrix of a type and every position.
  seen:=map[uint32]bool{}
  for _,e:=range entries {
   typ:=e.key.typ;if seen[typ]{continue};seen[typ]=true
   if !d.verifyOnce(gpuVerificationKey{op:12,g:typ},func()bool{
    off:=0
    for i,w:=range ws {
     if entries[i].key.typ==typ {
      host:=w;if w.trunk!=nil{var err error;host,err=w.trunk.load();if err!=nil{return false}};if host.q==nil{return false}
      for pos:=0;pos<n;pos++ {
       base:=pos*total+off
       if !gpuCheckRows(host.q,xs[start+pos],flatOut[base:base+w.rows]){return false}
      }
     }
     off+=w.rows
    }
    return true
   }){return nil,false}
  }
  // QSA K/V and index rows can live for the entire context. Never retain
  // unrelated Q/gate projections or other positions via shared backing.
  off:=0
  for i,w:=range ws {
   for pos:=0;pos<n;pos++ {base:=pos*total+off;out[i][start+pos]=append([]float32(nil),flatOut[base:base+w.rows]...)}
   off+=w.rows
  }
  d.dispatched.Add(int64(n*len(ws)));d.commands.Add(1)
  gpuProjectionMultiGroups.Add(1);gpuProjectionMultiPositions.Add(int64(n))
  // Compared with one multivec command per projection, not per token.
  gpuProjectionMultiWaitsSaved.Add(int64(len(ws)-1))
  recordCompute(elapsed,int64(n)*int64(total)*int64(cols))
  start+=n
 }
 for i,e:=range entries {e.validated.Store(true);if ws[i].trunk!=nil{gpuTrunkHits.Add(1);gpuTrunkBytes.Add(int64(e.key.length))}}
 return out,true
}

func runTrunkProjectionBatch(ws []weightMatrix,xs [][]float32)([][][]float32,bool) {
 if len(ws)<2 || len(xs)==0{return nil,false}
 d:=projectionDispatcher(ws);if d==nil{return nil,false}
 if len(xs)==1{return runTrunkSmallBatch(ws,xs,1)}
 return d.runTrunkProjectionMulti(ws,xs)
}

var gpuQSAWideGroups,gpuPLEPairGroups atomic.Int64

// Projection-major result for an independent small set of positions.
// Reuse the resident group command and its existing first-use checks.
// Large prompt batches keep the existing true matmat route.
func runTrunkSmallBatch(ws []weightMatrix,xs [][]float32,maxPositions int)([][][]float32,bool){
 if len(ws)<2 || len(xs)==0 || len(xs)>maxPositions{return nil,false}
 d:=projectionDispatcher(ws);if d==nil{return nil,false}
 out:=make([][][]float32,len(ws))
 for i:=range out{out[i]=make([][]float32,len(xs))}
 for pos,x:=range xs{
  result,ok:=d.runTrunkBatch(ws,x)
  if !ok{return nil,false}
  for i,v:=range result{out[i][pos]=append([]float32(nil),v...)}
 }
 return out,true
}

var gpuSSMPairGroups atomic.Int64
// QKVZ and beta/alpha are independent projections of the same SSM
// input. A small beta matrix can ride the large GPU command without
// paying a separate launch or CPU/GPU synchronization.
func (d *gpuDispatcher) trySSMPair(a,b *weightMatrix,x []float32)([]float32,[]float32,bool) {
 grouped,ok:=d.grouped()
 if !ok||d.backend.Kind()!=gpu.KindMetal||a==nil||b==nil||
   !speedEnvEnabled("LIGHTLLAMA_METAL_SSM_PAIR")||a.cols!=len(x)||b.cols!=len(x)||
   a.rows<=0||b.rows<=0||a.rows%4!=0 {return nil,nil,false}
 ws:=[]weightMatrix{*a,*b}
 entries:=make([]*gpuCacheEntry,0,2)
 for _,w:=range ws {
  if w.trunk!=nil {
   pinned,ok:=d.pinTrunk([]weightMatrix{w},false)
   if !ok {d.releaseEntries(entries);return nil,nil,false}
   entries=append(entries,pinned[0])
  } else {
   q:=w.q
   if q==nil || q.rows!=w.rows || q.cols!=w.cols || !gpu.MatVecSupportedTypeFor(d.backend.Kind(),q.typ) {
    d.releaseEntries(entries);return nil,nil,false
   }
   e,ok:=d.acquire(q);if !ok{d.releaseEntries(entries);return nil,nil,false}
   entries=append(entries,e)
  }
 }
 flat:=make([]float32,a.rows+b.rows)
 start:=time.Now()
 err:=grouped.MatVecBatchQ(context.Background(),[]gpu.ResidentMatrix{entries[0].mat,entries[1].mat},x,flat)
 elapsed:=time.Since(start);d.commandWallNS.Add(int64(elapsed))
 if !d.releaseGroup(entries,err){return nil,nil,false}
 if !d.verifyOnce(gpuVerificationKey{op:11,g:entries[0].key.typ,u:entries[1].key.typ},func()bool{
  off:=0
  for _,w:=range ws{
   if w.trunk!=nil {host,err:=w.trunk.load();if err!=nil{return false};w=host}
   if w.q==nil||!gpuCheckRows(w.q,x,flat[off:off+w.rows]){return false};off+=w.rows
  }
  return true
 }){return nil,nil,false}
 for i,e:=range entries{
  e.validated.Store(true)
  if ws[i].trunk!=nil{gpuTrunkHits.Add(1);gpuTrunkBytes.Add(int64(e.key.length))}
 }
 gpuSSMPairGroups.Add(1);d.commands.Add(1);d.dispatched.Add(2);d.batchedMatVec.Add(1)
 recordCompute(elapsed,int64(len(flat))*int64(len(x)))
 return flat[:a.rows:a.rows],flat[a.rows:],true
}

func (d *gpuDispatcher) runTrunkFFN(g,u,down weightMatrix,x []float32)([]float32,bool) {
 b,ok:=d.grouped();if !ok||!speedEnvEnabled("LIGHTLLAMA_METAL_FUSION") {return nil,false}
 if len(x)!=g.cols || g.cols!=u.cols || g.rows!=u.rows || down.cols!=g.rows || down.rows!=g.cols {return nil,false}
 entries,ok:=d.pinTrunk([]weightMatrix{g,u,down},true);if !ok{return nil,false}
 out:=make([]float32,down.rows)
 start:=time.Now()
 err:=b.FusedFFNQ(context.Background(),entries[0].mat,entries[1].mat,entries[2].mat,x,out)
 elapsed:=time.Since(start);d.commandWallNS.Add(int64(elapsed))
 if !d.finishTrunk(entries,err){return nil,false}
 d.fusedFFN.Add(1)
 recordCompute(elapsed,int64(g.rows)*int64(g.cols)*3)
 return out,true
}

var gpuMixedMoEGroups,gpuMixedMoEExperts,gpuSharedMoEGroups,gpuSpecMoEGroups,gpuSpecMoEJobs atomic.Int64

func (d *gpuDispatcher) mixedMoESupported() bool {
 b,ok:=d.backend.(gpu.ResidentMixedMoEBackend)
 return ok && b.MixedMoESupported() && d.moeSupported() && !d.mixedMoEFailed.Load() && speedEnvEnabled("LIGHTLLAMA_METAL_MOE_MIXED")
}

func heterogeneousExperts(entries []*gpuCacheEntry) bool {
 for i:=3;i<len(entries);i++{a,b:=entries[i],entries[i%3];if a.key.typ!=b.key.typ||a.key.rows!=b.key.rows||a.key.cols!=b.key.cols{return true}}
 return false
}

// Takes ownership of every lease. The mixed-layout gate is independent
// of the earlier homogeneous MoE gate. Raw experts check against the
// CPU; already verified resident-only experts check the old fused path.
func (d *gpuDispatcher) runMixedEntries(entries []*gpuCacheEntry,raw []*quantMatrix,x []float32)([][]float32,bool) {
 return d.runMixedEntriesLayout(entries,raw,x,len(x),false)
}
func (d *gpuDispatcher) mixedMoEInputsSupported() bool {
 _,ok:=d.backend.(gpu.ResidentMixedMoEInputsBackend)
 return ok && d.mixedMoESupported() && !d.mixedMoEInputsFailed.Load() && speedEnvEnabled("LIGHTLLAMA_METAL_MOE_SPEC_BATCH")
}
// A short verification batch can reuse the decode-verified entries, even
// before the older per-expert multi-position kernel has been exercised.
func (d *gpuDispatcher) residentMixedInputReady(ns uint64,layer,id,hidden int) bool {
 if ns==0 || !d.mixedMoEInputsSupported() || !speedEnvEnabled("LIGHTLLAMA_METAL_STABLE_WEIGHTS"){return false}
 d.mu.Lock();defer d.mu.Unlock()
 return d.residentMixedInputReadyLocked(ns,layer,id,hidden)
}
// Advisory snapshot: actual command leases recheck under the cache lock.
func (d *gpuDispatcher) residentMixedInputReadyBatch(ns uint64,layer int,ids []int,hidden int) []bool {
 ready:=make([]bool,len(ids))
 if ns==0 || !d.mixedMoEInputsSupported() || !speedEnvEnabled("LIGHTLLAMA_METAL_STABLE_WEIGHTS"){return ready}
 d.mu.Lock();defer d.mu.Unlock()
 for i,id:=range ids{ready[i]=d.residentMixedInputReadyLocked(ns,layer,id,hidden)}
 return ready
}
func (d *gpuDispatcher) residentMixedInputReadyLocked(ns uint64,layer,id,hidden int) bool {
 var es [3]*gpuCacheEntry
 for part:=range es {es[part]=d.byIdentity[gpuWeightIdentity{ns,layer,id,part}];if es[part]==nil || !es[part].moeChecked.Load(){return false}}
 g,u,down:=es[0],es[1],es[2]
 return g.key.cols==hidden && u.key.cols==hidden && g.key.rows==u.key.rows && down.key.cols==g.key.rows && down.key.rows==hidden
}
// Wider independent-position groups are experimental. A failed wide
// submission disables only that width, not the established narrow path.
func (d *gpuDispatcher) specMixedGroupLimit() int {
 if d.mixedMoEWideFailed.Load(){return 9}
 return max(9,min(16,int(gpuEnvInt64("LIGHTLLAMA_METAL_SPEC_GROUP_JOBS",9))))
}
func (d *gpuDispatcher) runMixedEntriesLayout(entries []*gpuCacheEntry,raw []*quantMatrix,x []float32,hidden int,separate bool)([][]float32,bool) {
 defer d.releaseEntries(entries)
 limit:=9;if separate{limit=d.specMixedGroupLimit()}
 if !d.mixedMoESupported() || len(entries)%3!=0 || len(entries)<3 || len(entries)>3*limit{return nil,false}
 b:=d.backend.(gpu.ResidentMixedMoEBackend)
 mats:=make([]gpu.ResidentMatrix,len(entries))
 for i,e:=range entries{mats[i]=e.mat}
 n:=len(entries)/3
 if hidden<=0 || (!separate && len(x)!=hidden) || (separate && (len(x)!=n*hidden || !d.mixedMoEInputsSupported())){return nil,false}
 flat:=make([]float32,n*hidden)
 start:=time.Now()
 var err error
 if separate {err=d.backend.(gpu.ResidentMixedMoEInputsBackend).MixedMoEFFNInputsQ(context.Background(),mats,x,flat)} else {err=b.MixedMoEFFNQ(context.Background(),mats,x,flat)}
 d.commandWallNS.Add(int64(time.Since(start)))
 if err!=nil{if separate&&n>9{d.mixedMoEWideFailed.Store(true)}else if separate{d.mixedMoEInputsFailed.Store(true)}else{d.mixedMoEFailed.Store(true)};return nil,false}
 keyFor:=func(i int)gpuVerificationKey{
  g,u,down:=entries[i*3],entries[i*3+1],entries[i*3+2]
  op:=byte(13);if separate{op=14};if separate&&n>9{op=16};return gpuVerificationKey{op:op,g:g.key.typ,u:u.key.typ,down:down.key.typ,shape:g.key.rows}
 }
 seen:=map[gpuVerificationKey]bool{}
 for i:=0;i<n;i++{
  key:=keyFor(i);if seen[key]{continue};seen[key]=true
  if !d.verifyOnce(key,func()bool{
   for j:=0;j<n;j++{
    if keyFor(j)!=key{continue}
    input:=x;if separate{input=x[j*hidden:(j+1)*hidden]}
    out:=flat[j*hidden:(j+1)*hidden]
    if len(raw)==len(entries)&&raw[3*j]!=nil&&raw[3*j+1]!=nil&&raw[3*j+2]!=nil{
     gate,up,down:=raw[3*j],raw[3*j+1],raw[3*j+2]
     g,u:=make([]float32,gate.rows),make([]float32,up.rows)
     gate.matvecCPUInto(input,g,0);up.matvecCPUInto(input,u,0)
     for k:=range g{g[k]=silu(g[k])*u[k]}
     if !gpuCheckRows(down,g,out){return false}
    }else{
     grouped,ok:=d.grouped();if !ok{return false}
     want:=make([]float32,hidden);at:=3*j
     if err:=grouped.FusedFFNQ(context.Background(),mats[at],mats[at+1],mats[at+2],input,want);err!=nil{return false}
     var diff,scale float64
     for k,v:=range want{
      a,b:=float64(v),float64(out[k])
      if math.IsNaN(a)||math.IsNaN(b)||math.IsInf(a,0)||math.IsInf(b,0){return false}
      diff=max(diff,math.Abs(a-b));scale=max(scale,math.Abs(a))
     }
     if diff>1e-3*max(1,scale){return false}
    }
   }
   return true
  }){return nil,false}
 }
 for _,e:=range entries{e.validated.Store(true);e.moeChecked.Store(true)}
 d.dispatched.Add(int64(len(entries)));d.fusedFFN.Add(int64(n));d.commands.Add(1)
 d.moeGroups.Add(1);d.moeExperts.Add(int64(n));gpuMixedMoEGroups.Add(1);gpuMixedMoEExperts.Add(int64(n));if separate{gpuSpecMoEGroups.Add(1);gpuSpecMoEJobs.Add(int64(n))}
 result:=make([][]float32,n)
 for i:=range result{result[i]=flat[i*hidden:(i+1)*hidden:(i+1)*hidden]}
 return result,true
}

// Fast path only if every actually routed expert and the shared FFN
// are verified and resident. In particular it never fetches predicted
// weights, and never holds any lease when falling back.
func (d *gpuDispatcher) tryResidentSharedMoE(ns uint64,layer int,ids []int,shared []weightMatrix,x []float32,onReady func()) ([][]float32,bool) {
 if !d.mixedMoESupported() || !speedEnvEnabled("LIGHTLLAMA_METAL_MOE_SHARED") || len(ids)==0||len(ids)>8||len(shared)!=3{return nil,false}
 pinned:=d.reserveResidentExperts(ns,layer,ids,len(x))
 entries:=make([]*gpuCacheEntry,0,3*(len(ids)+1))
 for _,p:=range pinned{entries=append(entries,p.entries[:]...)}
 if len(pinned)!=len(ids){d.releaseEntries(entries);return nil,false}
 ws,ok:=d.pinTrunk(shared,true);if !ok{d.releaseEntries(entries);return nil,false}
 entries=append(entries,ws...)
 if onReady!=nil{onReady()}
 out,ok:=d.runMixedEntries(entries,nil,x)
 if ok{gpuSharedMoEGroups.Add(1);d.residentExpertHits.Add(int64(len(ids)))}
 return out,ok
}

// A partial hot route can share the same device command with the
// shared FFN while its cold siblings load. The caller owns pinned
// references unless consumed is true; all outputs retain input order.
func (d *gpuDispatcher) runPinnedShared(batch []pinnedGPUExpert,shared []weightMatrix,x []float32)(out [][]float32,consumed,ok bool){
 if len(batch)==0||len(batch)>8||len(shared)!=3||!d.mixedMoESupported(){return nil,false,false}
 trunk,ready:=d.pinTrunk(shared,true);if !ready{return nil,false,false}
 entries:=make([]*gpuCacheEntry,0,3*(len(batch)+1))
 for _,p:=range batch{entries=append(entries,p.entries[:]...)}
 entries=append(entries,trunk...)
 out,ok=d.runMixedEntries(entries,nil,x)
 if ok{gpuSharedMoEGroups.Add(1);d.residentExpertHits.Add(int64(len(batch)))}
 return out,true,ok
}

// Join already fetched cold siblings with the resident shared expert.
// All leases are released on error; the caller retains fetched host bytes.
func(d *gpuDispatcher) tryJoinedSharedMoE(pinned []pinnedGPUExpert,ws []expertFFNWeights,shared []weightMatrix,x []float32)([][]float32,bool,bool){
 if len(pinned)==0||len(ws)==0||len(pinned)+len(ws)>8||len(shared)!=3||!d.mixedMoESupported(){return nil,false,false}
 qs:=make([]*quantMatrix,0,3*len(ws))
 for _,w:=range ws{
  if !w.quantized()||w.Hidden!=len(x)||!w.shapesOK(){return nil,false,false}
  for _,q:=range []*quantMatrix{w.QGate.q,w.QUp.q,w.QDown.q}{if q==nil{return nil,false,false};qs=append(qs,q)}
 }
 trunk,ok:=d.pinTrunk(shared,true);if !ok{return nil,false,false}
 fresh,ok:=d.acquireGroup(qs);if !ok{d.releaseEntries(trunk);return nil,false,false}
 entries:=make([]*gpuCacheEntry,0,3*(len(pinned)+len(ws)+1))
 for _,p:=range pinned{entries=append(entries,p.entries[:]...)}
 entries=append(entries,fresh...);entries=append(entries,trunk...)
 raw:=make([]*quantMatrix,len(entries));copy(raw[3*len(pinned):],qs)
 out,ok:=d.runMixedEntries(entries,raw,x)
 if ok{gpuSharedMoEGroups.Add(1);d.residentExpertHits.Add(int64(len(pinned)))}
 return out,true,ok
}

type pinnedGPUExpert struct {index int;entries [3]*gpuCacheEntry}

// Only real router choices may acquire GPU-only expert handles. Pin all
// three verified matrices under the cache lock before starting demand
// workers; no eviction can invalidate them while the command is pending.
func (d *gpuDispatcher) reserveResidentExperts(namespace uint64, layer int, experts []int,hidden int) []pinnedGPUExpert {
	if namespace==0 || !d.moeSupported() || !speedEnvEnabled("LIGHTLLAMA_METAL_STABLE_WEIGHTS") {return nil}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.disabled.Load() {return nil}
	var picked []pinnedGPUExpert
	for i,id:=range experts {
		p:=pinnedGPUExpert{index:i}
		for part:=0;part<3;part++ {p.entries[part]=d.byIdentity[gpuWeightIdentity{namespace,layer,id,part}]}
		g,u,down:=p.entries[0],p.entries[1],p.entries[2]
		if g==nil || u==nil || down==nil || !g.moeChecked.Load() || !u.moeChecked.Load() || !down.moeChecked.Load() {continue}
		if g.key.cols!=hidden || u.key.cols!=hidden || u.key.rows!=g.key.rows || down.key.cols!=g.key.rows || down.key.rows!=hidden {continue}
		for _,e:=range p.entries {
			if e.refs==0 {d.unlinkLocked(e)}
			if !e.protected && !e.frequent && speedEnvEnabled("LIGHTLLAMA_METAL_HOT_EXPERTS") {
				d.demoteFrequentLocked(d.frequentCapLocked()-e.bytes)
				if e.bytes<=d.frequentCapLocked()-d.frequentBytes {e.frequent=true;d.frequentBytes+=e.bytes}
			}
			e.refs++;d.cacheHits.Add(1)
		}
		picked=append(picked,p)
	}
	return picked
}
func (d *gpuDispatcher) runPinnedExperts(batch []pinnedGPUExpert,x []float32)([][]float32,bool) {
	if len(batch)==0 {return nil,false}
	entries:=make([]*gpuCacheEntry,0,3*len(batch))
	mats:=make([]gpu.ResidentMatrix,0,3*len(batch))
	for _,p:=range batch {for _,e:=range p.entries {entries=append(entries,e);mats=append(mats,e.mat)}}
	if d.disabled.Load(){d.releaseEntries(entries);return nil,false}
 if heterogeneousExperts(entries) {
  out,ok:=d.runMixedEntries(entries,nil,x);if ok{d.residentExpertHits.Add(int64(len(batch)))};return out,ok
 }
 out:=make([]float32,len(x)*len(batch))
	start:=time.Now()
	// A singleton can use the same verified MoE kernel as a larger group.
	// Do not reload its immutable weights merely to get a fused-FFN check.
	err:=d.backend.(gpu.ResidentMoEBackend).MoEFFNQ(context.Background(),mats,x,out)
	d.commandWallNS.Add(int64(time.Since(start)))
	if !d.releaseGroup(entries,err) {return nil,false}
	// The same immutable weights have already passed numerical verification
	// on the normal fused/grouped path. Group order is never used for sums.
	d.dispatched.Add(int64(len(entries)));d.fusedFFN.Add(int64(len(batch)));d.commands.Add(1)
	if len(batch)>1 {d.moeGroups.Add(1);d.moeExperts.Add(int64(len(batch)))}
	d.residentExpertHits.Add(int64(len(batch)))
	res:=make([][]float32,len(batch))
	for i:=range res {res[i]=out[i*len(x):(i+1)*len(x)]}
	return res,true
}

// Combine already pinned experts with freshly fetched siblings for the
// very same input vector. On refusal before launch the caller still owns
// the pinned batch; after launch all refs are consumed, even on failure.
// The caller preserves router order when assembling the weighted sum.
func (d *gpuDispatcher) tryJoinedMoE(pinned []pinnedGPUExpert,ws []expertFFNWeights,x []float32)(out [][]float32,consumed,ok bool){
 if len(pinned)==0 || len(ws)==0 || len(pinned)+len(ws)>8 || !d.moeSupported(){return nil,false,false}
 first:=pinned[0].entries
 for _,p:=range pinned {for j,e:=range p.entries {
  if e==nil || first[j]==nil{return nil,false,false};if !d.mixedMoESupported() && (e.key.typ!=first[j].key.typ || e.key.rows!=first[j].key.rows || e.key.cols!=first[j].key.cols){return nil,false,false}
 }}
 qs:=make([]*quantMatrix,0,3*len(ws))
 for _,w:=range ws {
  if !w.quantized() || w.Hidden!=len(x) || !w.shapesOK(){return nil,false,false}
  for j,q:=range []*quantMatrix{w.QGate.q,w.QUp.q,w.QDown.q}{
   if q==nil{return nil,false,false};if !d.mixedMoESupported() && (q.typ!=first[j].key.typ || q.rows!=first[j].key.rows || q.cols!=first[j].key.cols){return nil,false,false}
   qs=append(qs,q)
  }
 }
 fresh,yes:=d.acquireGroup(qs);if !yes{return nil,false,false}
 entries:=make([]*gpuCacheEntry,0,3*len(pinned)+len(fresh))
 for _,p:=range pinned {entries=append(entries,p.entries[:]...)}
 entries=append(entries,fresh...)
 if heterogeneousExperts(entries){
  raw:=make([]*quantMatrix,len(entries));copy(raw[3*len(pinned):],qs)
  out,ok:=d.runMixedEntries(entries,raw,x);if ok{d.residentExpertHits.Add(int64(len(pinned)))}
  return out,true,ok
 }
 mats:=make([]gpu.ResidentMatrix,len(entries))
 for i,e:=range entries{mats[i]=e.mat}
 n:=len(pinned)+len(ws)
 flat:=make([]float32,len(x)*n)
 start:=time.Now()
 err:=d.backend.(gpu.ResidentMoEBackend).MoEFFNQ(context.Background(),mats,x,flat)
 d.commandWallNS.Add(int64(time.Since(start)))
 if !d.releaseGroup(entries,err){return nil,true,false}
 if !d.verifyOnce(gpuVerificationKey{op:4,g:qs[0].typ,u:qs[1].typ,down:qs[2].typ},func()bool{
  for i:=range ws {
   gate,up,down:=qs[3*i],qs[3*i+1],qs[3*i+2]
   g,u:=make([]float32,gate.rows),make([]float32,up.rows)
   gate.matvecCPUInto(x,g,0);up.matvecCPUInto(x,u,0)
   for j:=range g{g[j]=silu(g[j])*u[j]}
   at:=(len(pinned)+i)*len(x)
   if !gpuCheckRows(down,g,flat[at:at+len(x)]){return false}
  }
  return true
 }){return nil,true,false}
 for _,e:=range fresh{e.validated.Store(true);e.moeChecked.Store(true)}
 d.dispatched.Add(int64(len(entries)));d.fusedFFN.Add(int64(n));d.commands.Add(1)
 d.moeGroups.Add(1);d.moeExperts.Add(int64(n));d.residentExpertHits.Add(int64(len(pinned)))
 res:=make([][]float32,n)
 for i:=range res{res[i]=flat[i*len(x):(i+1)*len(x)]}
 return res,true,true
}

func (d *gpuDispatcher) moeSupported() bool {
	b, ok := d.backend.(gpu.ResidentMoEBackend)
	return ok && b.MoESupported() && !d.disabled.Load() &&
		speedEnvEnabled("LIGHTLLAMA_METAL_FUSION") && speedEnvEnabled("LIGHTLLAMA_METAL_MOE_BATCH")
}

func (d *gpuDispatcher) tryMoE(ws []expertFFNWeights, x []float32) ([][]float32, bool) {
	if !d.moeSupported() {return nil,false}
	if len(ws)==0 {return nil,false}
	if len(ws)==1 {d.moeSingletons.Add(1)}
	d.moeAttempts.Add(1)
	if len(ws)>8 {d.moeRejectShape.Add(1);return nil,false}
	qs := make([]*quantMatrix, 0, len(ws)*3)
	for _, w := range ws {
		if !w.quantized() || w.QGate.q == nil || w.QUp.q == nil || w.QDown.q == nil ||
			w.Hidden != len(x) || !w.shapesOK() {d.moeRejectShape.Add(1);return nil,false}
		for i, q := range []*quantMatrix{w.QGate.q, w.QUp.q, w.QDown.q} {
			if !gpu.MatVecSupportedTypeFor(d.backend.Kind(),q.typ) {d.moeRejectType.Add(1);return nil,false}
			if int64(q.rows)*int64(q.cols)<d.minElems {d.moeRejectSize.Add(1);return nil,false}
			if len(qs)>=3 && q.typ!=qs[i].typ && !d.mixedMoESupported() {d.moeRejectType.Add(1);d.moeMismatch.Add(1);return nil,false}
			if len(qs)>=3 && (q.rows!=qs[i].rows || q.cols!=qs[i].cols) && !d.mixedMoESupported() {d.moeRejectShape.Add(1);return nil,false}
			qs = append(qs, q)
		}
	}
	entries, ok := d.acquireGroup(qs)
	if !ok {d.moeRejectCache.Add(1);return nil,false}
 if heterogeneousExperts(entries){return d.runMixedEntries(entries,qs,x)}
 mats := make([]gpu.ResidentMatrix, len(entries))
	for i, e := range entries { mats[i] = e.mat }
	flat := make([]float32, len(x)*len(ws))
	startedGPU := time.Now()
	err := d.backend.(gpu.ResidentMoEBackend).MoEFFNQ(context.Background(), mats, x, flat)
	d.commandWallNS.Add(int64(time.Since(startedGPU)))
	if !d.releaseGroup(entries, err) {d.moeRejectLaunch.Add(1);return nil,false}
	op:=byte(4);if len(ws)==1 {op=5}
	if !d.verifyOnce(gpuVerificationKey{op: op, g: qs[0].typ, u: qs[1].typ, down: qs[2].typ}, func() bool {
		for i := range ws {
			gate, up, down := qs[3*i], qs[3*i+1], qs[3*i+2]
			g, u := make([]float32, gate.rows), make([]float32, up.rows)
			gate.matvecCPUInto(x, g, 0)
			up.matvecCPUInto(x, u, 0)
			for j := range g { g[j] = silu(g[j])*u[j] }
			if !gpuCheckRows(down, g, flat[i*len(x):(i+1)*len(x)]) { return false }
		}
		return true
	}) {d.moeRejectLaunch.Add(1);return nil,false}
	out := make([][]float32, len(ws))
	for i := range out { out[i] = flat[i*len(x):(i+1)*len(x)] }
	for _,e:=range entries {e.validated.Store(true);e.moeChecked.Store(true)}
	d.dispatched.Add(int64(len(qs)))
	d.fusedFFN.Add(int64(len(ws)))
	if len(ws)>1 {d.moeGroups.Add(1);d.moeExperts.Add(int64(len(ws)))}
	d.commands.Add(1)
	return out, true
}

func gpuTryFFN(gate, up, down *quantMatrix, x []float32) ([]float32, bool) {
	d := gpuDispatcherFor()
	if d == nil || !speedEnvEnabled("LIGHTLLAMA_METAL_FUSION") {
		return nil, false
	}
	if _, ok := d.grouped(); !ok {
		return nil, false
	}
	out := make([]float32, down.rows)
	if !d.tryFFN(gate, up, down, x, out) {
		return nil, false
	}
	return out, true
}

func (d *gpuDispatcher) statsLine() string {
	d.mu.Lock()
	entries, bytes, budget, hotBytes, frequentBytes := len(d.cache), d.bytes, d.budget, d.hotBytes, d.frequentBytes
	d.mu.Unlock()
	return fmt.Sprintf("%s dispatched=%d cache_hits=%d uploads=%d evictions=%d resident=%d entries/%dMiB estimated_host+device budget=%dMiB min_elems=%d fallback[unsupported=%d small=%d budget=%d admission=%d error=%d] disabled=%v commands=%d fused_ffn=%d batched_matvec=%d protected_mib=%d moe_groups=%d moe_experts=%d frequent_mib=%d",
		d.backend.Kind(), d.dispatched.Load(), d.cacheHits.Load(),
		d.uploads.Load(), d.evictions.Load(), entries, bytes>>20,
		budget>>20, d.minElems, d.fallbackUnsupported.Load(),
		d.fallbackSmall.Load(), d.fallbackBudget.Load(), d.fallbackAdmission.Load(),
		d.fallbackError.Load(), d.disabled.Load(), d.commands.Load(), d.fusedFFN.Load(), d.batchedMatVec.Load(), hotBytes>>20, d.moeGroups.Load(), d.moeExperts.Load(), frequentBytes>>20)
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

// 4096 MiB charge = up to 2048 MiB of Metal buffers plus retained
// Go slices. The 16 GiB profile's shared envelope includes this
// full amount, and pressure can shrink it in two stages.
func gpuAutoBudgetMiB(goos, goarch string, memBytes int64) int64 {
	if apple16GiBPerformance(goos, goarch, memBytes) {
		return 4096
	}
	return gpuDefaultBudgetMiBForHost(memBytes)
}

// Rebalance the existing Apple unified-memory envelope: GPU weights are
// more useful than duplicate raw chunks once Metal supports the model.
// The adaptive fetch controller reserves this exact same GPU ceiling,
// reducing its maximum by the transferred 512 MiB. Fixed operator
// budgets are never silently rebalanced.
func gpuPreferredBudgetMiB(goos,goarch string,memBytes int64) int64 {
 base:=gpuAutoBudgetMiB(goos,goarch,memBytes)
 if apple16GiBPerformance(goos,goarch,memBytes) &&
    strings.EqualFold(strings.TrimSpace(os.Getenv("LIGHTLLAMA_BACKEND")),"metal") &&
    automaticResourceBudget("LIGHTLLAMA_GPU_BUDGET_MB") &&
    automaticResourceBudget("LIGHTLLAMA_EXPERT_RAM_CACHE_MB") &&
    speedEnvEnabled("LIGHTLLAMA_ADAPTIVE_RAM_CACHE") &&
    speedEnvEnabled("LIGHTLLAMA_METAL_GPU_FIRST_BUDGET") {
  return base+512
 }
 return base
}

func explicitGPURequested() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("LIGHTLLAMA_BACKEND"))) {
	case "metal", "cuda", "vulkan":
		return true
	}
	return false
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
			gpuEnvInt64("LIGHTLLAMA_GPU_BUDGET_MB", gpuPreferredBudgetMiB(runtime.GOOS, runtime.GOARCH, func() int64 { mem, _ := hostProfile(); return mem }()))<<20)
		if err != nil {
			_ = b.Close()
			gpuDispatchNote = err.Error()
			return
		}
		d.verify = speedEnvEnabled("LIGHTLLAMA_METAL_VERIFY")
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
			case gpu.TypeF16, gpu.TypeQ4_0, gpu.TypeIQ4_NL, gpu.TypeQ8_0, gpu.TypeIQ1_S, gpu.TypeIQ3_S, gpu.TypeIQ2_XXS, gpu.TypeIQ2_XS, gpu.TypeIQ3_XXS, gpu.TypeIQ2_S, gpu.TypeIQ4_XS:
				wts[blk], wts[blk+1] = 0x00, 0x2c
			case gpu.TypeIQ1_M:
                // The four high nibbles encode a single f16 scale (0x2c00).
                for k:=0;k<4;k++ {wts[blk+49+2*k]=(wts[blk+49+2*k]&15)|byte((uint16(0x2c00)>>(4*k)&15)<<4)}
            case gpu.TypeBF16:
                // finite varied BF16 values with fixed exponent band
                wts[blk+1]=(wts[blk+1]&0x80)|0x3e
            case gpu.TypeQ4_K, gpu.TypeQ5_K:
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
		{gpu.TypeF16, 37, 130},
		{gpu.TypeBF16, 37, 130},
		{gpu.TypeBF16, 512, 2048},
		{gpu.TypeQ5_K, 33, 2048},
		{gpu.TypeQ4_0, 33, 512},
		{gpu.TypeIQ4_NL, 33, 2048},
		{gpu.TypeQ8_0, 33, 64},
		{gpu.TypeQ4_K, 17, 512},
		{gpu.TypeQ6_K, 17, 512},
		{gpu.TypeQ4_K, 512, 2048},
		{gpu.TypeIQ1_S, 19, 512},
		{gpu.TypeIQ3_S, 19, 512},
		{gpu.TypeIQ2_XXS, 19, 2048},
		{gpu.TypeIQ2_XS, 19, 2048},
		{gpu.TypeIQ3_XXS, 19, 2048},
		{gpu.TypeIQ2_S, 19, 2048},
		{gpu.TypeIQ4_XS, 19, 2048},
		{gpu.TypeIQ1_M, 19, 2048},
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

	// Real grouped hardware gate. The same resident buffers are used
	// by both the ordinary path and the grouped command so only
	// grouping/activation lifetime is being validated.
	if grouped, ok := b.(gpu.ResidentGroupedBackend); ok && grouped.GroupedSupported() {
		rb := b.(gpu.ResidentBackend)
		const hidden, inter = 512, 256
		gw, uw, dw := randWeights(gpu.TypeIQ1_S, inter, hidden), randWeights(gpu.TypeIQ2_XS, inter, hidden), randWeights(gpu.TypeIQ2_XS, hidden, inter)
		gm, err := rb.UploadMatVecQ(gpu.TypeIQ1_S, gw, inter, hidden)
		if err != nil {
			return err
		}
		defer gm.Close()
		um, err := rb.UploadMatVecQ(gpu.TypeIQ2_XS, uw, inter, hidden)
		if err != nil {
			return err
		}
		defer um.Close()
		dm, err := rb.UploadMatVecQ(gpu.TypeIQ2_XS, dw, hidden, inter)
		if err != nil {
			return err
		}
		defer dm.Close()
		x := randX(hidden)
		g, u, mid := make([]float32, inter), make([]float32, inter), make([]float32, inter)
		if err := ref.MatVecQ(ctx, gpu.TypeIQ1_S, gw, inter, hidden, x, g); err != nil {
			return err
		}
		if err := ref.MatVecQ(ctx, gpu.TypeIQ2_XS, uw, inter, hidden, x, u); err != nil {
			return err
		}
		if err := ref.SiLUMul(ctx, g, u, mid); err != nil {
			return err
		}
		want, got := make([]float32, hidden), make([]float32, hidden)
		if err := ref.MatVecQ(ctx, gpu.TypeIQ2_XS, dw, hidden, inter, mid, want); err != nil {
			return err
		}
		if err := grouped.FusedFFNQ(ctx, gm, um, dm, x, got); err != nil {
			return fmt.Errorf("gpu-selftest fused FFN: %w", err)
		}
		if err := check("grouped fused FFN", got, want); err != nil {
			return err
		}

        // Mixed kernel families, different input positions and a single
        // fused activation dispatch all have a real hardware identity gate.
        mixed:=make([]float32,2*inter)
        if err:=grouped.MatVecBatchQ(ctx,[]gpu.ResidentMatrix{gm,um},x,mixed);err!=nil{return fmt.Errorf("gpu-selftest mixed projections: %w",err)}
        if err:=check("mixed IQ1_S projection",mixed[:inter],g);err!=nil{return err}
        if err:=check("mixed IQ2_XS projection",mixed[inter:],u);err!=nil{return err}
        smallW:=randWeights(gpu.TypeQ5_K,64,hidden)
        small,err:=rb.UploadMatVecQ(gpu.TypeQ5_K,smallW,64,hidden);if err!=nil{return err};defer small.Close()
        uneven:=make([]float32,inter+64);smallWant:=make([]float32,64)
        if err:=ref.MatVecQ(ctx,gpu.TypeQ5_K,smallW,64,hidden,x,smallWant);err!=nil{return err}
        if err:=grouped.MatVecBatchQ(ctx,[]gpu.ResidentMatrix{gm,small},x,uneven);err!=nil{return err}
        if err:=check("mixed unequal large projection",uneven[:inter],g);err!=nil{return err}
        if err:=check("mixed unequal small projection",uneven[inter:],smallWant);err!=nil{return err}

        if multi,ok:=b.(gpu.ResidentMultiFFNBackend);ok && speedEnvEnabled("LIGHTLLAMA_METAL_PROJECTIONS_PARALLEL") {
            const positions=4
            inputs:=randX(positions*hidden)
            actual:=make([]float32,positions*hidden)
            if err:=multi.FusedFFNMultiQ(ctx,gm,um,dm,inputs,actual,positions);err!=nil{return fmt.Errorf("gpu-selftest multi-position FFN: %w",err)}
            for i:=0;i<positions;i++ {
                a,bv,mv:=make([]float32,inter),make([]float32,inter),make([]float32,inter)
                expected:=make([]float32,hidden)
                input:=inputs[i*hidden:(i+1)*hidden]
                if err:=ref.MatVecQ(ctx,gpu.TypeIQ1_S,gw,inter,hidden,input,a);err!=nil{return err}
                if err:=ref.MatVecQ(ctx,gpu.TypeIQ2_XS,uw,inter,hidden,input,bv);err!=nil{return err}
                if err:=ref.SiLUMul(ctx,a,bv,mv);err!=nil{return err}
                if err:=ref.MatVecQ(ctx,gpu.TypeIQ2_XS,dw,hidden,inter,mv,expected);err!=nil{return err}
                if err:=check(fmt.Sprintf("prefill fused FFN position %d",i),actual[i*hidden:(i+1)*hidden],expected);err!=nil{return err}
            }
        }
		// Distinct gate, up and down weights catch scratch/output
		// aliasing between independent experts in the concurrent path.
		if moe, ok := b.(gpu.ResidentMoEBackend); ok && moe.MoESupported() {
			gw2, uw2, dw2 := randWeights(gpu.TypeIQ1_S, inter, hidden), randWeights(gpu.TypeIQ2_XS, inter, hidden), randWeights(gpu.TypeIQ2_XS, hidden, inter)
			gm2, err := rb.UploadMatVecQ(gpu.TypeIQ1_S, gw2, inter, hidden)
			if err != nil { return err }; defer gm2.Close()
			um2, err := rb.UploadMatVecQ(gpu.TypeIQ2_XS, uw2, inter, hidden)
			if err != nil { return err }; defer um2.Close()
			dm2, err := rb.UploadMatVecQ(gpu.TypeIQ2_XS, dw2, hidden, inter)
			if err != nil { return err }
			defer dm2.Close()
			want2 := make([]float32, hidden)
			g2,u2,mid2:=make([]float32,inter),make([]float32,inter),make([]float32,inter)
			if err:=ref.MatVecQ(ctx,gpu.TypeIQ1_S,gw2,inter,hidden,x,g2);err!=nil {return err}
			if err:=ref.MatVecQ(ctx,gpu.TypeIQ2_XS,uw2,inter,hidden,x,u2);err!=nil {return err}
			if err:=ref.SiLUMul(ctx,g2,u2,mid2);err!=nil {return err}
			if err := ref.MatVecQ(ctx, gpu.TypeIQ2_XS, dw2, hidden, inter, mid2, want2); err != nil { return err }
			batch := make([]float32, 2*hidden)
			if err := moe.MoEFFNQ(ctx, []gpu.ResidentMatrix{gm, um, dm, gm2, um2, dm2}, x, batch); err != nil {
				return fmt.Errorf("gpu-selftest grouped MoE: %w", err)
			}
			if err := check("grouped MoE expert 0", batch[:hidden], want); err != nil { return err }
			if err := check("grouped MoE expert 1", batch[hidden:], want2); err != nil { return err }
            single:=make([]float32,hidden)
            if err:=moe.MoEFFNQ(ctx,[]gpu.ResidentMatrix{gm2,um2,dm2},x,single);err!=nil {return fmt.Errorf("gpu-selftest singleton MoE: %w",err)}
            if err:=check("resident singleton MoE",single,want2);err!=nil {return err}
            eight:=make([]gpu.ResidentMatrix,0,24)
            for i:=0;i<4;i++ {eight=append(eight,gm,um,dm,gm2,um2,dm2)}
            wide:=make([]float32,8*hidden)
            if err:=moe.MoEFFNQ(ctx,eight,x,wide);err!=nil {return fmt.Errorf("gpu-selftest eight experts: %w",err)}
            for i:=0;i<8;i++ {
                expected:=want;if i%2!=0 {expected=want2}
                if err:=check(fmt.Sprintf("grouped MoE 8 expert %d",i),wide[i*hidden:(i+1)*hidden],expected);err!=nil {return err}
            }
            projections:=make([]float32,2*inter)
            if err:=grouped.MatVecBatchQ(ctx,[]gpu.ResidentMatrix{gm,gm2},x,projections);err!=nil {return err}
            if err:=check("parallel distinct projection 0",projections[:inter],g);err!=nil {return err}
            if err:=check("parallel distinct projection 1",projections[inter:],g2);err!=nil {return err}

		}
		// Two identical projections exercise offset output binding
		// and reuse without another weight upload.
		want, got = append(append([]float32(nil), g...), g...), make([]float32, 2*inter)
		if err := grouped.MatVecBatchQ(ctx, []gpu.ResidentMatrix{gm, gm}, x, got); err != nil {
			return fmt.Errorf("gpu-selftest batched matvec: %w", err)
		}
		if err := check("grouped matvec offsets", got, want); err != nil {
			return err
		}
	}

    if multi,ok:=b.(gpu.ResidentMultiVecBackend);ok && b.Kind()==gpu.KindMetal {
        rb:=b.(gpu.ResidentBackend)
        const rows,cols,positions=64,512,4
        weights:=randWeights(gpu.TypeQ5_K,rows,cols)
        mat,err:=rb.UploadMatVecQ(gpu.TypeQ5_K,weights,rows,cols);if err!=nil {return err};defer mat.Close()
        inputs:=randX(positions*cols)
        got,want:=make([]float32,positions*rows),make([]float32,positions*rows)
        if err:=multi.MatVecMultiQ(ctx,mat,inputs,got,positions);err!=nil {return fmt.Errorf("gpu-selftest multi-vector: %w",err)}
        for i:=0;i<positions;i++ {
            if err:=ref.MatVecQ(ctx,gpu.TypeQ5_K,weights,rows,cols,inputs[i*cols:(i+1)*cols],want[i*rows:(i+1)*rows]);err!=nil {return err}
            if err:=check(fmt.Sprintf("prefill multivec position %d",i),got[i*rows:(i+1)*rows],want[i*rows:(i+1)*rows]);err!=nil {return err}
        }
    }

    if multi,ok:=b.(gpu.ResidentProjectionMultiBackend);ok && b.Kind()==gpu.KindMetal {
        rb:=b.(gpu.ResidentBackend)
        const cols,positions,r1,r2=512,4,64,128
        w1,w2:=randWeights(gpu.TypeQ5_K,r1,cols),randWeights(gpu.TypeIQ2_XS,r2,cols)
        a,err:=rb.UploadMatVecQ(gpu.TypeQ5_K,w1,r1,cols);if err!=nil{return err};defer a.Close()
        c,err:=rb.UploadMatVecQ(gpu.TypeIQ2_XS,w2,r2,cols);if err!=nil{return err};defer c.Close()
        inputs:=randX(positions*cols)
        got,want:=make([]float32,positions*(r1+r2)),make([]float32,positions*(r1+r2))
        if err:=multi.MatVecProjectionMultiQ(ctx,[]gpu.ResidentMatrix{a,c},inputs,got,positions);err!=nil{return fmt.Errorf("gpu-selftest multi-projection: %w",err)}
        for i:=0;i<positions;i++ {
            x:=inputs[i*cols:(i+1)*cols];off:=i*(r1+r2)
            if err:=ref.MatVecQ(ctx,gpu.TypeQ5_K,w1,r1,cols,x,want[off:off+r1]);err!=nil{return err}
            if err:=ref.MatVecQ(ctx,gpu.TypeIQ2_XS,w2,r2,cols,x,want[off+r1:off+r1+r2]);err!=nil{return err}
        }
        if err:=check("multi-position mixed projection offsets",got,want);err!=nil{return err}
    }

 if mixed,ok:=b.(gpu.ResidentMixedMoEBackend);ok && mixed.MixedMoESupported(){
  rb:=b.(gpu.ResidentBackend);const hidden=512
  input:=randX(hidden);second:=randX(hidden);var mats []gpu.ResidentMatrix
  want:=make([]float32,2*hidden);wantSeparate:=make([]float32,2*hidden)
  for i,inter:=range []int{256,512}{
   typ:=uint32(gpu.TypeQ4_K);if i==1{typ=gpu.TypeIQ2_XS}
   gw,uw,dw:=randWeights(typ,inter,hidden),randWeights(typ,inter,hidden),randWeights(typ,hidden,inter)
   for j,w:=range [][]byte{gw,uw,dw}{
    rows,cols:=inter,hidden;if j==2{rows,cols=hidden,inter}
    mat,err:=rb.UploadMatVecQ(typ,w,rows,cols);if err!=nil{return err};defer mat.Close();mats=append(mats,mat)
   }
   g,u,mid:=make([]float32,inter),make([]float32,inter),make([]float32,inter)
   if err:=ref.MatVecQ(ctx,typ,gw,inter,hidden,input,g);err!=nil{return err}
   if err:=ref.MatVecQ(ctx,typ,uw,inter,hidden,input,u);err!=nil{return err}
   if err:=ref.SiLUMul(ctx,g,u,mid);err!=nil{return err}
   if err:=ref.MatVecQ(ctx,typ,dw,hidden,inter,mid,want[i*hidden:(i+1)*hidden]);err!=nil{return err}
   if i==0{copy(wantSeparate,want[:hidden])}else{
    if err:=ref.MatVecQ(ctx,typ,gw,inter,hidden,second,g);err!=nil{return err}
    if err:=ref.MatVecQ(ctx,typ,uw,inter,hidden,second,u);err!=nil{return err}
    if err:=ref.SiLUMul(ctx,g,u,mid);err!=nil{return err}
    if err:=ref.MatVecQ(ctx,typ,dw,hidden,inter,mid,wantSeparate[hidden:]);err!=nil{return err}
   }
  }
  got:=make([]float32,len(want))
  if err:=mixed.MixedMoEFFNQ(ctx,mats,input,got);err!=nil{return fmt.Errorf("gpu-selftest mixed expert widths: %w",err)}
  if err:=check("mixed expert widths and kernels",got,want);err!=nil{return err}
  if independent,ok:=b.(gpu.ResidentMixedMoEInputsBackend);ok {
   inputs:=append(append([]float32(nil),input...),second...)
   if err:=independent.MixedMoEFFNInputsQ(ctx,mats,inputs,got);err!=nil{return fmt.Errorf("gpu-selftest independent MoE inputs: %w",err)}
   if err:=check("mixed expert independent input offsets",got,wantSeparate);err!=nil{return err}
   if b.Kind()==gpu.KindMetal && gpuEnvInt64("LIGHTLLAMA_METAL_SPEC_GROUP_JOBS",9)>9{
    const jobs=16
    var wm []gpu.ResidentMatrix
    wideInput,wideWant,wideGot:=make([]float32,0,jobs*hidden),make([]float32,0,jobs*hidden),make([]float32,jobs*hidden)
    for i:=0;i<jobs;i++{
     j:=i%2;wm=append(wm,mats[j*3:j*3+3]...)
     wideInput=append(wideInput,inputs[j*hidden:(j+1)*hidden]...)
     wideWant=append(wideWant,wantSeparate[j*hidden:(j+1)*hidden]...)
    }
    if err:=independent.MixedMoEFFNInputsQ(ctx,wm,wideInput,wideGot);err!=nil{return fmt.Errorf("gpu-selftest wide independent MoE: %w",err)}
    if err:=check("wide MoE 16 independent jobs",wideGot,wideWant);err!=nil{return err}
   }
  }
 }

 if hc,ok:=b.(gpu.ResidentHCMixBackend);ok && b.Kind()==gpu.KindMetal {
  rb:=b.(gpu.ResidentBackend);const rank,hidden,tail=256,512,4
  typ:=uint32(gpu.TypeQ4_K);dw:=randWeights(typ,rank+tail,hidden);uw:=randWeights(typ,hidden,rank)
  down,err:=rb.UploadMatVecQ(typ,dw,rank+tail,hidden);if err!=nil{return err};defer down.Close()
  up,err:=rb.UploadMatVecQ(typ,uw,hidden,rank);if err!=nil{return err};defer up.Close()
  x:=randX(hidden);lo:=make([]float32,rank+tail)
  if err:=ref.MatVecQ(ctx,typ,dw,rank+tail,hidden,x,lo);err!=nil{return err}
  wantTail:=append([]float32(nil),lo[rank:]...)
  for i:=0;i<rank;i++{lo[i]=silu(lo[i]*0.25)}
  want,got,inject:=make([]float32,hidden),make([]float32,hidden),make([]float32,tail)
  if err:=ref.MatVecQ(ctx,typ,uw,hidden,rank,lo[:rank],want);err!=nil{return err}
  if err:=hc.HCMixQ(ctx,down,up,x,got,inject,0.25);err!=nil{return fmt.Errorf("gpu-selftest HC fusion: %w",err)}
  if err:=check("HC dependent projection",got,want);err!=nil{return err}
  if err:=check("HC raw injection tail",inject,wantTail);err!=nil{return err}
  if multi,ok:=b.(gpu.ResidentHCMixMultiBackend);ok{
   for n:=2;n<=4;n++{
    inputs:=randX(n*hidden);gates,raw:=make([]float32,n*hidden),make([]float32,n*tail)
    if err:=multi.HCMixMultiQ(ctx,down,up,inputs,gates,raw,.25,n);err!=nil{return fmt.Errorf("gpu-selftest HC multi: %w",err)}
    for i:=0;i<n;i++{
     if err:=hc.HCMixQ(ctx,down,up,inputs[i*hidden:(i+1)*hidden],got,inject,.25);err!=nil{return err}
     if !sameFloatBits(gates[i*hidden:(i+1)*hidden],got)||!sameFloatBits(raw[i*tail:(i+1)*tail],inject){return fmt.Errorf("gpu-selftest HC multi bitwise mismatch at %d/%d",i,n)}
    }
   }
   fmt.Fprintln(w,"  HC multi-position 2..4: bitwise match to singleton")
  }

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
