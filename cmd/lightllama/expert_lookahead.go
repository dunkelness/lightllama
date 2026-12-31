package main

import (
 "math/bits"
 "sync"
 "sync/atomic"
 "time"
)

// Direct skip-layer conditional model. A row is learned exclusively from
// observed routes of matching positions, never from another prediction.
// Sparse row allocation and uint16 counts bound the model to about 16 MiB
// at 40 layers / 256 experts, with periodic decay for changing workloads.
const maxExpertLookahead = 4
type lookaheadRow struct { n uint16; hits []uint16; active [8]uint64 }
func (r *lookaheadRow) rebuildActive(){
 clear(r.active[:])
 for i,h:=range r.hits {if h!=0 {r.active[i/64]|=uint64(1)<<uint(i%64)}}
}
type lookaheadScore struct { hits, total int64 }
type expertLookahead struct {
 mu sync.Mutex
 storeMu sync.Mutex // serialize snapshots without holding the training lock during disk writes
 layers, experts, distance int
 rows map[[3]int]*lookaheadRow // source layer, distance, source expert
 quality [maxExpertLookahead+1]lookaheadScore
 qualityBatch [maxExpertLookahead+1]lookaheadScore
 path string
 dirty int
 lastSaved time.Time
 lead int
 modeLead [2]int // independent learned decode/prefill horizons
 feedbackMode int
 feedbackCalls int
 lastLateNS,lastLateCount int64
 layerNS float64
 layerNSBatch, layerNSDecode float64 // do not mix 64-position prefill and single-token layer times
}
type lookaheadForecast struct { target, distance int; ids []int; deadlineNS int64 }
type expertLookaheadFrame struct {
 routes [maxExpertLookahead+1][][]int
 routeLayer [maxExpertLookahead+1]int
 pending map[int][]lookaheadForecast
 scheduled map[[2]int]int
 cdnPlannedBytes int64
 latestRouted atomic.Int32 // layer+1, published before enqueuing route work
 routeTime [128]atomic.Int64
 planDone chan struct{} // newest plan; owned by forward
 planPending []chan struct{} // oldest first, at most two plans in flight
}

// Keep two ordered plans in flight. One may be learning/retaining while
// the following layer routes and executes. Bound backlog and drain before
// reusing the frame: predictions never alter actual routing.
var routePlanJoinNS, routePlanStaleSkipped atomic.Int64
func (f *expertLookaheadFrame) noteRouted(layer int) { if layer>=0 && layer<len(f.routeTime){f.routeTime[layer].Store(time.Now().UnixNano())};f.latestRouted.Store(int32(layer+1)) }
func (f *expertLookaheadFrame) nextRoutePassed(layer int) bool {
 return speedEnvEnabled("LIGHTLLAMA_ROUTE_PLAN_DEADLINE") && f.latestRouted.Load() >= int32(layer+2)
}
func (f *expertLookaheadFrame) waitRoutePlan() {
 if f.planDone==nil {return}
 started:=time.Now();<-f.planDone;routePlanJoinNS.Add(int64(time.Since(started)))
 f.planDone=nil; f.planPending=nil
}
func (f *expertLookaheadFrame) startRoutePlan(work func()) {
 limit:=2
 if !speedEnvEnabled("LIGHTLLAMA_ROUTE_PLAN_QUEUE") {limit=1}
 // Reap completed plans without charging them as blocking time.
 for len(f.planPending)>0 {
  select {case <-f.planPending[0]: f.planPending=f.planPending[1:];continue; default:}
  break
 }
 if len(f.planPending)>=limit {
  started:=time.Now();<-f.planPending[0];routePlanJoinNS.Add(int64(time.Since(started)))
  f.planPending=f.planPending[1:]
 }
 prev:=f.planDone
 done:=make(chan struct{});f.planDone=done
 f.planPending=append(f.planPending,done)
 go func(){defer close(done);if prev!=nil {<-prev};work()}()
}
var prefillChunkCount,prefillPositionCount,prefillReusedCount,prefillTotalNS atomic.Int64
var lookaheadPredicted, lookaheadHits, lookaheadScheduled [maxExpertLookahead+1]atomic.Int64
var lookaheadPlanNS, lookaheadCloserRetries atomic.Int64

func newExpertLookahead(layers, experts, distance int) *expertLookahead {
 if layers<=0 || layers>128 || experts<2 || experts>512 || distance<2 {return nil}
 distance=min(distance,maxExpertLookahead)
 return &expertLookahead{layers:layers,experts:experts,distance:distance,rows:map[[3]int]*lookaheadRow{},lead:2}
}

// Sample at most four aligned positions per chunk. For single-token decode
// this is the actual full route; in prefill the positions remain aligned
// across layers (including the last token).
func lookaheadSample(choices [][]ExpertChoice, experts int) [][]int {
 n:=min(len(choices),4)
 out:=make([][]int,n)
 for i:=0;i<n;i++ {
  j:=len(choices)-1
  if n>1 {j=i*(len(choices)-1)/(n-1)}
  ids,_:=dedupChoices(choices[j])
  for _,id:=range ids {if id>=0 && id<experts {out[i]=append(out[i],id)}}
 }
 return out
}
func (p *expertLookahead) train(source, distance int, a,b [][]int) {
 if len(a)!=len(b) {return}
 for i,from:=range a {
  for _,id:=range from {
   k:=[3]int{source,distance,id}
   r:=p.rows[k]
   if r==nil {
    if len(p.rows)>=lookaheadMaxRows(p.experts) || nativeResources.level.Load()!=0 {continue}
    r=&lookaheadRow{hits:make([]uint16,p.experts)};p.rows[k]=r
   }
   if r.n>=2048 {r.n/=2;for j:=range r.hits {r.hits[j]/=2};r.rebuildActive()}
   r.n++
   for _,to:=range b[i] {r.hits[to]++;r.active[to/64]|=uint64(1)<<uint(to%64)}
  }
 }
}
func (p *expertLookahead) forecast(layer,distance int, routes [][]int) []int {
 var scoreBuf,bestBuf [512]float64
 scores,best:=scoreBuf[:p.experts],bestBuf[:p.experts]
 for _,ids:=range routes {
  clear(scores)
  var weight float64
  base:=float64(len(ids))/float64(p.experts)
  for _,id:=range ids {
   r:=p.rows[[3]int{layer,distance,id}]
   if r==nil || r.n<3 {continue}
   w:=float64(min(r.n,32))
   weight+=w
   denom:=float64(r.n)+6
   // Walk nonzero observations in ascending order, preserving exactly
   // the previous score arithmetic while avoiding scans of cold IDs.
   for word,mask:=range r.active {
    for mask!=0 {
     to:=word*64+bits.TrailingZeros64(mask)
     scores[to]+=w*(float64(r.hits[to])+6*base)/denom
     mask&=mask-1
    }
   }
  }
  if weight<12 {continue}
  for to,s:=range scores {best[to]=max(best[to],s/weight)}
 }
 threshold:=0.24+0.04*float64(distance-2)
 // Score the highest probabilities even when a horizon is suppressed,
 // so shadow measurements can re-enable it after a workload change.
 ids:=make([]int,0,4)
 for id,score:=range best {
  if score<threshold {continue}
  j:=0
  // IDs arrive in ascending order, so equal scores retain the old tie order.
  for j<len(ids) && best[ids[j]]>=score {j++}
  if j==4 {continue}
  if len(ids)<4 {ids=append(ids,0)}
  copy(ids[j+1:],ids[j:len(ids)-1]);ids[j]=id
 }
 return ids
}
func (p *expertLookahead) observe(frame *expertLookaheadFrame, layer int, choices [][]ExpertChoice, allow bool) []lookaheadForecast {
 if frame==nil || layer<0 || layer>=p.layers || len(choices)==0 {return nil}
 started:=time.Now()
 current:=lookaheadSample(choices,p.experts)
 p.mu.Lock()
 defer p.mu.Unlock()
 p.dirty++
 p.updateLead(frame,layer,len(choices)>1)
 quality:=&p.quality
 if len(choices)>1 {quality=&p.qualityBatch}
 if frame.pending==nil {frame.pending=make(map[int][]lookaheadForecast);frame.scheduled=make(map[[2]int]int)}
 var actual [512]bool
 if len(frame.pending[layer])>0 {for _,cs:=range choices {for _,c:=range cs {if c.Expert>=0 && c.Expert<p.experts {actual[c.Expert]=true}}}}
 for _,f:=range frame.pending[layer] {
  q:=&quality[f.distance]
  if q.total>=256 {q.total/=2;q.hits/=2}
  for _,id:=range f.ids {q.total++;lookaheadPredicted[f.distance].Add(1);if actual[id] {q.hits++;lookaheadHits[f.distance].Add(1)}}
 }
 delete(frame.pending,layer)
 for d:=2;d<=p.distance;d++ {
  source:=layer-d
  if source<0 {continue}
  slot:=source%len(frame.routes)
  if frame.routeLayer[slot]==source && frame.routes[slot]!=nil {p.train(source,d,frame.routes[slot],current)}
 }
 slot:=layer%len(frame.routes)
 frame.routes[slot],frame.routeLayer[slot]=current,layer
 if !allow {return nil}
 var plans []lookaheadForecast
 remaining:=p.candidateBudget(quality,len(choices)>1)
 order:=p.learnedHorizonOrder(quality)
 for _,d:=range order {
  if layer+d>=p.layers{continue}
  ids:=p.forecast(layer,d,current)
  if len(ids)==0 {continue}
  target:=layer+d
  frame.pending[target]=append(frame.pending[target],lookaheadForecast{target:target,distance:d,ids:ids})
  q:=quality[d]
  // The immediate layer can be stale while more distant targets
  // are still useful. Never spend the optional budget on a target
  // whose actual router has already run; retain shadow feedback.
  if speedEnvEnabled("LIGHTLLAMA_ROUTE_PLAN_DEADLINE") && frame.latestRouted.Load()>=int32(target+1) {continue}
  // Far horizons start as shadow forecasts until measured precision is
  // useful; distance two can start early on sufficiently strong rows.
  minPrecision:=0.25+0.05*float64(d-2)
  if !allow || (d>2 && q.total<24) || (q.total>=24 && float64(q.hits)/float64(q.total)<minPrecision) {continue}
  // Use the newest observed router timestamp when planning was queued
  // behind compute. Do not spend the candidate quota on already expired
  // plans; their shadow observations still train the model.
  deadline:=int64(0)
  if p.layerNS>0 {
   anchor:=layer
   if latest:=int(frame.latestRouted.Load())-1;latest>anchor && latest<target && latest<len(frame.routeTime){anchor=latest}
   if routedAt:=frame.routeTime[anchor].Load();routedAt>0 {deadline=routedAt+int64(float64(target-anchor)*p.layerNS)}
  }
  if speedEnvEnabled("LIGHTLLAMA_ROUTE_PLAN_DEADLINE") && deadline>0 && deadline<=time.Now().UnixNano(){continue}
  selected:=make([]int,0,len(ids))
  for _,id:=range ids {
   k:=[2]int{target,id}
   previous:=frame.scheduled[k]
   if remaining<=0 || (previous>0 && d>=previous) {continue}
   // A previous far plan may have been rejected by admission/deadline.
   // Retrying only at a closer horizon is bounded; cache/singleflight dedup.
   if previous>0 {lookaheadCloserRetries.Add(1)}
   frame.scheduled[k]=d;selected=append(selected,id);remaining--
  }
  if len(selected)>0 {
   plans=append(plans,lookaheadForecast{target:target,distance:d,ids:selected,deadlineNS:deadline})
  }
 }
 lookaheadPlanNS.Add(int64(time.Since(started)))
 return plans
}

// Favor the horizon that can hide observed late demand waits. Other
// horizons still generate shadow predictions and train on actual routing.
// This is a conservative feedback heuristic, not a measured per-horizon
// causal speed-up. Global late-wait counters may include other sessions;
// exact inference is independent of every decision here.
var lookaheadLeadChanges,lookaheadWarmScoreSkipped atomic.Int64
func (p *expertLookahead) updateLead(frame *expertLookaheadFrame,layer int,batch bool){
 ns:=&p.layerNSDecode
 if batch {ns=&p.layerNSBatch}
 if layer>0 && layer<len(frame.routeTime){
  a,b:=frame.routeTime[layer-1].Load(),frame.routeTime[layer].Load()
  if dt:=b-a;a>0 && dt>0 && dt<30_000_000_000 {
   if *ns==0{*ns=float64(dt)}else{*ns=.875 * (*ns)+.125*float64(dt)}
  }
 }
 p.layerNS=*ns
 if !speedEnvEnabled("LIGHTLLAMA_ADAPTIVE_LOOKAHEAD"){p.lead=2;return}
 mode:=0;if batch {mode=1}
 if p.feedbackMode!=mode {p.feedbackMode=mode;p.feedbackCalls=0}
 p.lead=min(p.distance,max(2,p.modeLead[mode]))
 nowNS,nowCount:=expertPrefetchLateNS.Load(),expertPrefetchLateJoins.Load()
 if p.feedbackCalls==0{p.lastLateNS,p.lastLateCount=nowNS,nowCount}
 p.feedbackCalls++
 if p.feedbackCalls<32{return}
 dn,dc:=nowNS-p.lastLateNS,nowCount-p.lastLateCount
 p.feedbackCalls=0
 if p.layerNS<=0 || dn<0 || dc<0{return}
 old:=p.lead
 if dc>=3 && float64(dn)/float64(dc)>p.layerNS*.75 {p.lead=min(p.distance,max(2,p.lead)+1)}
 if dc==0 {p.lead=max(2,p.lead-1)}
 p.modeLead[mode]=p.lead
 if old!=p.lead {lookaheadLeadChanges.Add(1);p.dirty++}
}
func (p *expertLookahead) horizonOrder() []int{
 order:=make([]int,0,p.distance-1)
 lead:=min(p.distance,max(2,p.lead))
 order=append(order,lead)
 for d:=2;d<=p.distance;d++{if d!=lead{order=append(order,d)}}
 return order
}

// Among mature horizons, use the measured quality to spend the limited
// candidate budget; keep a modest lead-time bonus and stable cold-start order.
// Separate batch/decode scores are already persisted as actual route counts.
func (p *expertLookahead) learnedHorizonOrder(q *[maxExpertLookahead+1]lookaheadScore) []int {
 order:=p.horizonOrder()
 if !speedEnvEnabled("LIGHTLLAMA_ADAPTIVE_LOOKAHEAD"){return order}
 for _,d:=range order {if q[d].total<24{return order}}
 score:=func(d int)float64{
  v:=float64(q[d].hits+4)/float64(q[d].total+8)
  if d==p.lead{v+=.08}
  return v
 }
 for i:=1;i<len(order);i++ {
  for j:=i;j>0 && score(order[j])>score(order[j-1]);j--{order[j],order[j-1]=order[j-1],order[j]}
 }
 return order
}

// The persisted precision of actual routes governs breadth. Batch
// precision is a union across multiple positions and must not justify
// increasing decode's speculative traffic. Unknown quality stays at six.
func (p *expertLookahead) candidateBudget(q *[maxExpertLookahead+1]lookaheadScore,batch bool)int{
 if !speedEnvEnabled("LIGHTLLAMA_ADAPTIVE_LOOKAHEAD"){return 6}
 var hits,total int64
 for d:=2;d<=p.distance;d++{if q[d].total>=24{hits+=q[d].hits;total+=q[d].total}}
 if total<48{return 6}
 if hits*100<total*40{return 3}
 if hits*100<total*55{return 4}
 if !batch && p.lead>=3 && hits*100>=total*75{return 8}
 return 6
}

// Bound optional CDN bytes by the observed time until the target layer.
// EWMA throughput is per request, not aggregate; allow at most four
// speculative transfer lanes, shrinking as the gate fills. Keep 25% of
// the estimate for latency/variance. Unknown throughput retains the
// existing byte cap so a first run can gather measurements.
func deadlinePrefetchBytes(cap,remainingNS,bps int64,inflight int) int64 {
 if cap<=0 || remainingNS<=0 {return 0}
 if bps<=0 {return cap}
 lanes:=max(1,4-min(3,inflight))
 est:=float64(remainingNS)/1e9*float64(bps)*float64(lanes)*0.75
 if est>=float64(cap) {return cap}
 return int64(est)
}
