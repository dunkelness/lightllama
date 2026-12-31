package main

import (
 "context"
 "math"
 "os"
 "sync/atomic"
 "time"

 "github.com/dunkelness/lightllama/internal/gpu"
)

var gpuHeadMultiGroups,gpuHeadMultiPositions,gpuHeadMultiRejects atomic.Int64
var gpuResidentPrefillExperts,gpuResidentPrefillBytes,gpuHeatPromotions atomic.Int64

// Reuse the exact merged head identities created by ordinary decode. Only
// use already validated device weights; no new host staging or uploads.
// First use of each shape checks every logit against the same resident
// single-vector operation; if not bit-identical disable this optional path.
func (d *gpuDispatcher) tryResidentHeadMulti(ns uint64,typ uint32,hidden,vocab int,ranges []rowRange,xs [][]float32)([][]float32,bool){
 b,ok:=d.backend.(gpu.ResidentMultiVecBackend)
 if !ok || d.backend.Kind()!=gpu.KindMetal || d.headMultiFailed.Load() || ns==0 || len(xs)<2 || len(xs)>8 || len(ranges)==0 || len(ranges)>64 || hidden<=0 || vocab<=0 || nativeResources.level.Load()!=0 {return nil,false}
 gi,ok:=ggmlTypes[typ];if !ok || gi.blockElems<=0 || hidden%gi.blockElems!=0{return nil,false}
 for _,x:=range xs {if len(x)!=hidden{return nil,false}}
 entries:=make([]*gpuCacheEntry,len(ranges))
 d.mu.Lock()
 if d.disabled.Load(){d.mu.Unlock();return nil,false}
 pos:=0
 for i,r:=range ranges {
  if r.start!=pos || r.count<=0 || r.count%4!=0 || r.start+r.count>vocab {d.mu.Unlock();return nil,false}
  key:=gpuCacheKey{identity:gpuWeightIdentity{ns,-1,r.start,0},typ:typ,rows:r.count,cols:hidden,length:r.count*(hidden/gi.blockElems)*gi.blockBytes}
  e:=d.cache[key];if e==nil || !e.validated.Load(){d.mu.Unlock();return nil,false}
  entries[i]=e;pos+=r.count
 }
 if pos!=vocab {d.mu.Unlock();return nil,false}
 for _,e:=range entries {if e.refs==0{d.unlinkLocked(e)};e.refs++;d.cacheHits.Add(1)}
 d.mu.Unlock()
 defer d.releaseEntries(entries)
 flatX:=make([]float32,len(xs)*hidden)
 results:=make([][]float32,len(xs))
 for i,x:=range xs {copy(flatX[i*hidden:],x)}
 // One command can cover all resident head extents and all positions.
 // If a driver cannot encode that shape, retain the per-extent path.
 var grouped []float32
 groupFailureKey:=[5]uint64{ns,uint64(typ),0,uint64(vocab),uint64(len(xs))|1<<62}
 _,groupFailed:=d.headMultiChecks.Load(groupFailureKey)
 if multi,ok:=d.backend.(gpu.ResidentProjectionMultiBackend);ok && !groupFailed && len(entries)>=2 && len(entries)<=8 {
  matrices:=make([]gpu.ResidentMatrix,len(entries))
  for i,e:=range entries {matrices[i]=e.mat}
  out:=make([]float32,len(xs)*vocab)
  start:=time.Now()
  err:=multi.MatVecProjectionMultiQ(context.Background(),matrices,flatX,out,len(xs))
  d.commandWallNS.Add(int64(time.Since(start)));d.commands.Add(1)
  if err==nil{grouped=out}else{d.headMultiChecks.Store(groupFailureKey,true)}
 }
 // The grouped backend already writes complete position-major logits.
 // Expose capacity-clipped slices instead of copying each extent twice.
 for j:=range xs {
  if grouped!=nil {results[j]=grouped[j*vocab:(j+1)*vocab:(j+1)*vocab]} else {results[j]=make([]float32,vocab)}
 }
 for i,e:=range entries {
  r:=ranges[i];var flatOut []float32
  var start time.Time
  var err error
  if grouped==nil{
   flatOut=make([]float32,len(xs)*r.count)
   start=time.Now()
   err=b.MatVecMultiQ(context.Background(),e.mat,flatX,flatOut,len(xs))
   d.commandWallNS.Add(int64(time.Since(start)));d.commands.Add(1)
   if err!=nil {d.headMultiFailed.Store(true);gpuHeadMultiRejects.Add(1);return nil,false}
  }
  // Shape, namespace, quantization and candidate count matter. Include the
  // merged range so each immutable head extent gets a full first-use check.
  key:=[5]uint64{ns,uint64(typ),uint64(r.start),uint64(r.count),uint64(len(xs))}
  if grouped!=nil {key[4]|=1<<63}
  if _,verified:=d.headMultiChecks.Load(key);!verified {
   serial:=make([]float32,r.count)
   for j,x:=range xs {
    start=time.Now();err=e.mat.MatVecQ(context.Background(),x,serial)
    d.commandWallNS.Add(int64(time.Since(start)));d.commands.Add(1)
    var actual []float32
    if grouped!=nil {actual=results[j][r.start:r.start+r.count]} else {actual=flatOut[j*r.count:(j+1)*r.count]}
    if err!=nil || !sameFloatBits(serial,actual) {
     d.headMultiFailed.Store(true);gpuHeadMultiRejects.Add(1);return nil,false
    }
   }
   d.headMultiChecks.Store(key,true)
  }
  if grouped==nil {for j:=range xs {copy(results[j][r.start:r.start+r.count],flatOut[j*r.count:(j+1)*r.count])}}
  d.dispatched.Add(int64(len(xs)));d.residentHeadHits.Add(1)
  gpuHeadMultiGroups.Add(1);gpuHeadMultiPositions.Add(int64(len(xs)))
 }
 return results,true
}
func sameFloatBits(a,b []float32)bool{
 if len(a)!=len(b){return false}
 for i,x:=range a {if math.IsNaN(float64(x)) || math.IsInf(float64(x),0) || math.Float32bits(x)!=math.Float32bits(b[i]){return false}}
 return true
}

// Only matrices proven by the same fused multi-position path can skip
// the host read. Probe is non-pinning: on a race with eviction, demand
// performs the original load and compute. Pin a single expert at a time
// to leave room for demand uploads from other experts.
func (d *gpuDispatcher) residentPrefillEntriesLocked(ns uint64,layer,id,hidden int)([3]*gpuCacheEntry,bool){
 var es [3]*gpuCacheEntry
 if d.disabled.Load() || d.multiFFNFailed.Load() || ns==0{return es,false}
 for part:=range es {es[part]=d.byIdentity[gpuWeightIdentity{ns,layer,id,part}];if es[part]==nil || !es[part].multiFFNChecked.Load(){return es,false}}
 g,u,down:=es[0],es[1],es[2]
 return es,g.key.cols==hidden && u.key.cols==hidden && g.key.rows==u.key.rows && down.key.cols==g.key.rows && down.key.rows==hidden
}
func (d *gpuDispatcher) residentPrefillReady(ns uint64,layer,id,hidden int)bool{
 if !speedEnvEnabled("LIGHTLLAMA_METAL_RESIDENT_PREFILL_EXPERTS") || !speedEnvEnabled("LIGHTLLAMA_METAL_PREFILL_FFN") || !speedEnvEnabled("LIGHTLLAMA_METAL_FUSION") || !speedEnvEnabled("LIGHTLLAMA_METAL_PROJECTIONS_PARALLEL") || !speedEnvEnabled("LIGHTLLAMA_METAL_STABLE_WEIGHTS") || d.backend.Kind()!=gpu.KindMetal || nativeResources.level.Load()!=0{return false}
 if _,ok:=d.backend.(gpu.ResidentMultiFFNBackend);!ok{return false}
 d.mu.Lock();defer d.mu.Unlock()
 _,ok:=d.residentPrefillEntriesLocked(ns,layer,id,hidden);return ok
}
func (d *gpuDispatcher) runResidentPrefillExpert(ns uint64,layer,id int,xs [][]float32)([][]float32,bool){
 if len(xs)==0{return nil,false}
 hidden:=len(xs[0]);for _,x:=range xs {if len(x)!=hidden{return nil,false}}
 if !d.residentPrefillReady(ns,layer,id,hidden){return nil,false}
 b:=d.backend.(gpu.ResidentMultiFFNBackend)
 d.mu.Lock();es,ok:=d.residentPrefillEntriesLocked(ns,layer,id,hidden)
 if !ok{d.mu.Unlock();return nil,false}
 var weightBytes int64
 for _,e:=range es {if e.refs==0{d.unlinkLocked(e)};e.refs++;d.cacheHits.Add(1);weightBytes+=int64(e.key.length)}
 d.mu.Unlock();defer d.releaseEntries(es[:])
 results:=make([][]float32,len(xs))
 batch:=max(2,min(16,int(gpuEnvInt64("LIGHTLLAMA_METAL_PREFILL_POSITIONS",8))))
 for start:=0;start<len(xs);{
  n:=min(batch,len(xs)-start);flatX,flatOut:=make([]float32,n*hidden),make([]float32,n*hidden)
  for i:=0;i<n;i++{copy(flatX[i*hidden:],xs[start+i])}
  begin:=time.Now()
  var err error
  if n==1 {g,ok:=d.grouped();if !ok{return nil,false};err=g.FusedFFNQ(context.Background(),es[0].mat,es[1].mat,es[2].mat,flatX,flatOut)}else{err=b.FusedFFNMultiQ(context.Background(),es[0].mat,es[1].mat,es[2].mat,flatX,flatOut,n)}
  elapsed:=time.Since(begin);d.commandWallNS.Add(int64(elapsed))
  if err!=nil {d.multiFFNFailed.Store(true);return nil,false}
  for i:=0;i<n;i++{results[start+i]=flatOut[i*hidden:(i+1)*hidden:(i+1)*hidden]}
  d.dispatched.Add(int64(n*3));d.commands.Add(1);d.fusedFFN.Add(int64(n))
  if n>1 {d.multiFFNGroups.Add(1);d.multiFFNPositions.Add(int64(n))}
  recordCompute(elapsed,int64(n)*int64(es[0].key.rows)*int64(hidden)*3)
  start+=n
 }
 gpuResidentPrefillExperts.Add(1);gpuResidentPrefillBytes.Add(weightBytes)
 return results,true
}

// Bounded "ghost" history retains real router reuse across eviction. Decay
// in units of actual routing calls for the same layer, not global matrix
// traffic. No predictions, generated text or weights enter this history.
type gpuExpertHeat struct {epoch uint32;score uint8}
func (d *gpuDispatcher) expertHeatScoreLocked(key gpuWeightIdentity)uint8 {
 if key.layer<0 || key.expert<0{return 0}
 key.part=0
 h:=d.expertHeat[key];lk:=gpuWeightIdentity{namespace:key.namespace,layer:key.layer,expert:-1}
 age:=d.expertEpoch[lk]-h.epoch
 return h.score>>min(uint32(7),age/8)
}
func (d *gpuDispatcher) observeExpertHeat(ns uint64,layer int,choices [][]ExpertChoice){
 if ns==0 || layer<0 || d.backend.Kind()!=gpu.KindMetal || !speedEnvEnabled("LIGHTLLAMA_METAL_EXPERT_HEAT"){return}
 var seen [512]bool
 for _,cs:=range choices {for _,c:=range cs {if c.Expert>=0 && c.Expert<len(seen){seen[c.Expert]=true}}}
 d.mu.Lock();defer d.mu.Unlock()
 if d.expertHeat==nil {d.expertHeat=make(map[gpuWeightIdentity]gpuExpertHeat);d.expertEpoch=make(map[gpuWeightIdentity]uint32)}
 lk:=gpuWeightIdentity{namespace:ns,layer:layer,expert:-1}
 if _,ok:=d.expertEpoch[lk];!ok && len(d.expertEpoch)>=2048{return}
 d.expertEpoch[lk]++;epoch:=d.expertEpoch[lk]
 for id,used:=range seen {if used {
  k:=gpuWeightIdentity{ns,layer,id,0}
  if _,ok:=d.expertHeat[k];!ok && len(d.expertHeat)>=65536{continue}
  score:=d.expertHeatScoreLocked(k)
  d.expertHeat[k]=gpuExpertHeat{epoch:epoch,score:min(uint8(15),score+1)}
 }}
}

// After initial warmup, don't wait longer to group a ready expert than
// a fraction of an observed synchronous command. Explicit override wins.
// This reduces per-layer idle gaps while preserving every actual route.
func adaptiveMoECoalesceUS(d *gpuDispatcher)int64{
 capUS:=max(int64(0),min(int64(5000),gpuEnvInt64("LIGHTLLAMA_METAL_MOE_COALESCE_US",1800)))
 if os.Getenv("LIGHTLLAMA_METAL_MOE_COALESCE_US")!="" || !speedEnvEnabled("LIGHTLLAMA_METAL_ADAPTIVE_COALESCE"){return capUS}
 if d.commands.Load()<128{return min(capUS,250)}
 avgUS:=d.commandWallNS.Load()/max(int64(1),d.commands.Load())/1000
 return min(capUS,max(int64(50),min(int64(500),avgUS/2)))
}
