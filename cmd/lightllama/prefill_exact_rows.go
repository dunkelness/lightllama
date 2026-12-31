package main

// Bounded per-prefill memoization of exact immutable embedding rows.
// No guessed weight, approximate hash, or changed arithmetic: keys are
// actual token IDs or actual PLE table row numbers.
import (
 "fmt"
 "sync"
 "sync/atomic"
 "time"
)
const prefillExactRowBudget = 8 << 20
var prefillEmbeddingRowsAvoided, prefillPLERowsAvoided atomic.Int64
var prefillTuneUps,prefillTuneDowns atomic.Int64

type prefillExactRows[K comparable] struct {
 values map[K][]float32
 bytes int
 budget int
}
func newPrefillExactRows[K comparable]() *prefillExactRows[K] {
 return &prefillExactRows[K]{values:make(map[K][]float32),budget:prefillExactRowBudget}
}
func (c *prefillExactRows[K]) clearOnPressure() {
 if c!=nil && nativeResources.level.Load()!=0 {clear(c.values);c.bytes=0}
}
// Fetch each distinct missing row once. Report first error in original
// position order. Returned slices are immutable; callers copy into state.
func exactPrefillRows[K comparable](keys []K,width int,cache *prefillExactRows[K],fetch func(K)([]float32,error),avoided *atomic.Int64)([][]float32,error){
 if len(keys)==0{return nil,nil}
 if width<=0{return nil,fmt.Errorf("invalid prefill row width %d",width)}
 if cache!=nil {cache.clearOnPressure()}
 ids:=make(map[K]int,len(keys))
 distinct:=make([]K,0,len(keys))
 positions:=make([]int,len(keys))
 for i,k:=range keys {
  j,ok:=ids[k]
  if !ok{j=len(distinct);ids[k]=j;distinct=append(distinct,k)}
  positions[i]=j
 }
 rows:=make([][]float32,len(distinct));errs:=make([]error,len(distinct))
 missing:=make([]int,0,len(distinct))
 for i,k:=range distinct {
  if cache!=nil { rows[i]=cache.values[k] }
  if rows[i]==nil {missing=append(missing,i)}
 }
 if avoided!=nil {avoided.Add(int64(len(keys)-len(missing)))}
 workers:=min(fetchParallelWorkers(),len(missing))
 var wg sync.WaitGroup
 for w:=0;w<workers;w++ {wg.Add(1);go func(w int){
  defer wg.Done()
  for j:=w;j<len(missing);j+=workers{
   i:=missing[j];r,e:=fetch(distinct[i])
   if e==nil && len(r)!=width{e=fmt.Errorf("row length %d, want %d",len(r),width)}
   if e==nil {rows[i]=append([]float32(nil),r...)}
   errs[i]=e
  }
 }(w)}
 wg.Wait()
 out:=make([][]float32,len(keys))
 for i,j:=range positions {if errs[j]!=nil{return nil,fmt.Errorf("row position %d: %w",i,errs[j])};out[i]=rows[j]}
 if cache!=nil && nativeResources.level.Load()==0 {
  // Include conservative map/slice overhead; stop admitting at cap.
  cost:=width*4+64
  for _,j:=range missing {if cost>cache.budget-cache.bytes{break};cache.values[distinct[j]]=rows[j];cache.bytes+=cost}
 }
 return out,nil
}

// Per-generation chunk size controller. Only test larger chunks after a
// complete healthy sample. A >15% regression returns to the last size;
// pressure is handled outside this tuner and resets its comparison.
type prefillChunkTuner struct {
 size,base,prior int
 priorNS float64
 sampleNS float64
 samples int
 trying,blocked bool
 blockedSamples int
}
func (t *prefillChunkTuner) choose(base int,enabled bool,pressure int)int{
 if !enabled || pressure!=0 { *t=prefillChunkTuner{};return base }
 if t.base!=base || t.size==0 {*t=prefillChunkTuner{size:base,base:base}}
 return t.size
}
func (t *prefillChunkTuner) observe(n int,elapsed time.Duration,remaining int){
 if t.size==0 || n!=t.size || elapsed<=0{return}
 if t.blocked {
  t.blockedSamples++
  if t.blockedSamples<16{return}
  t.blocked=false;t.blockedSamples=0
 }
 ns:=float64(elapsed.Nanoseconds())/float64(n)
 // Require two complete chunks at each candidate size. A single CDN
 // miss or GPU cold upload must not decide the next several thousand tokens.
 t.sampleNS+=ns;t.samples++
 if t.samples<2{return}
 ns=t.sampleNS/float64(t.samples);t.sampleNS=0;t.samples=0
 if t.trying && ns>t.priorNS*1.15 {
  t.size=t.prior;t.trying=false;t.blocked=true;prefillTuneDowns.Add(1);return
 }
 t.trying=false
 if t.size>=128 || remaining<2*(t.size+32){return}
 t.prior,t.priorNS=t.size,ns
 t.size=min(128,t.size+32);t.trying=true;prefillTuneUps.Add(1)
}

// Do not carry timing samples from an abandoned candidate into a different
// chunk size on the next agent step.
func (t *prefillChunkTuner) finish(){
 if t.trying {t.size=t.prior;t.trying=false;t.samples=0;t.sampleNS=0}
}
