package main
import (
 "sync"
 "sync/atomic"
)
var earlyRouteStageCandidates atomic.Int64
type earlyExpertRoutes struct{
 mu sync.Mutex
 last [4][]int
 hits,total [4]int
}
// The later layers of this token have already run. Under its output
// projection predict the next token's first layers from exact recent
// routes. Use local-only staging, the existing pressure/probe gates,
// and a bounded total of eight candidates. GPU-resident experts need
// no duplicate host warmup. Learn precision independently for each layer.
func(m *qwen4Model) stageEarlyRoutes(choices [][]ExpertChoice)bool{
 if m.expCache==nil || m.expCache.residentLoader==nil || nativeResources.level.Load()!=0 || !speedEnvEnabled("LIGHTLLAMA_EARLY_ROUTE_STAGE"){return false}
 p:=&m.earlyRoutes;p.mu.Lock()
 var selected [4][]int
 remaining:=8
 for l:=0;l<min(len(choices),len(p.last));l++{
  ids,_:=dedupChoices(choices[l])
  for _,id:=range p.last[l]{
   p.total[l]++
   for _,actual:=range ids{if actual==id{p.hits[l]++;break}}
  }
  if p.total[l]>=128 {p.total[l]/=2;p.hits[l]/=2}
  old:=p.last[l];p.last[l]=append([]int(nil),ids...)
  if l==0 && p.total[l]<24 {selected[l]=append([]int(nil),ids[:min(2,len(ids))]...);remaining-=len(selected[l]);continue}
  if p.total[l]<24 || p.hits[l]*2<p.total[l]{continue}
  for _,id:=range ids{
   if len(selected[l])>=3 || remaining==0{break}
   for _,prev:=range old{if prev==id{selected[l]=append(selected[l],id);remaining--;break}}
  }
 }
 p.mu.Unlock()
 for l,ids:=range selected {
  if len(ids)==0{continue}
  ids=filterGPUResidentPredictions(m.gpuExpertNamespace,l,ids)
  if len(ids)>0 {earlyRouteStageCandidates.Add(int64(len(ids)));m.expCache.stagePredicted(l,ids)}
 }
 return true
}
