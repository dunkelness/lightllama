package main

// MoE forward: router -> expert fetch (CDN HTTP Range / SSD cache) ->
// per-expert SwiGLU FFN over the still-quantized slices (qmatvec.go) ->
// weighted residual sum. Expert matrices are never expanded to float32
// unless a row is not ggml-block-aligned.
//
// This is the decode-time path HormigaAI needs: dense/router weights stay
// resident, routed experts are fetched only when the router picks them, in
// parallel, and the SSD chunk cache makes repeat picks local. It is generic
// over the expert source so tests can drive it from a seeded cache while
// production drives it from the remote GGUF.
//
// Honest limits: expert compute needs an exact dequantizer for the
// tensor type. Scalar/Q*/Q3_K/IQ* all have one (dequant.go, iq.go), so
// IQ1_S experts compute directly from their 50-byte blocks.

import (
	"fmt"
 "github.com/dunkelness/lightllama/internal/gpu"
	"math"
	"sort"
	"strconv"
	"strings"
	"sync"
 "sync/atomic"
	"time"
)

// fetchStats accounts expert slice traffic. Bytes counts slice bytes served
// (cache hits included); CacheHits/CacheMisses split where they came from.
type fetchStats struct {
	Bytes       int64 `json:"bytes"`
	Slices      int   `json:"slices"`
	CacheHits   int   `json:"cache_hits"`
	CacheMisses int   `json:"cache_misses"`
}

func (s *fetchStats) add(o fetchStats) {
	s.Bytes += o.Bytes
	s.Slices += o.Slices
	s.CacheHits += o.CacheHits
	s.CacheMisses += o.CacheMisses
}

// expertFFNWeights is one routed expert: SwiGLU gate/up are
// [Inter x Hidden], down is [Hidden x Inter], row-major. Weights arrive
// either float32 (Gate/Up/Down: in-memory sources, tests, unaligned-row
// fallback) or quantized-resident (QGate/QUp/QDown: CDN/shard sources,
// the production path — no float32 expansion of the expert).
type expertFFNWeights struct {
	Gate, Up, Down    []float32
	QGate, QUp, QDown *weightMatrix
	Hidden, Inter     int
}

// quantized reports whether all three matrices are in weightMatrix form.
func (w expertFFNWeights) quantized() bool {
	return w.QGate != nil && w.QUp != nil && w.QDown != nil
}

// run executes the expert SwiGLU FFN in whichever form the weights are.
func (w expertFFNWeights) run(x []float32) ([]float32, error) {
	return w.runW(x, 0)
}

// runW is run with a compute-worker budget for its projections:
// experts already compute concurrently with each other, so each
// expert's matvec pool must be capped or pools multiply
// (8 experts x GOMAXPROCS workers on an 8-core M1).
func (w expertFFNWeights) runW(x []float32, maxWorkers int) ([]float32, error) {
	if w.quantized() {
		return ffnWeightMatricesW(x, *w.QGate, *w.QUp, *w.QDown, w.Hidden, w.Inter, maxWorkers)
	}
	return ffnWeightMatricesW(x,
		weightMatrix{f32: w.Gate, rows: w.Inter, cols: w.Hidden},
		weightMatrix{f32: w.Up, rows: w.Inter, cols: w.Hidden},
		weightMatrix{f32: w.Down, rows: w.Hidden, cols: w.Inter},
		w.Hidden, w.Inter, maxWorkers)
}

// runBatch executes the expert SwiGLU FFN for every position that
// routed to this expert, sharing one pass over the weights (matmat).
// Per-position results are bit-identical to run.
func (w expertFFNWeights) runBatch(xs [][]float32) ([][]float32, error) {
	return w.runBatchW(xs, 0)
}

func (w expertFFNWeights) runBatchW(xs [][]float32, maxWorkers int) ([][]float32, error) {
	if w.quantized() {
		return ffnWeightMatricesBatchW(xs, *w.QGate, *w.QUp, *w.QDown, w.Hidden, w.Inter, maxWorkers)
	}
	return ffnWeightMatricesBatchW(xs,
		weightMatrix{f32: w.Gate, rows: w.Inter, cols: w.Hidden},
		weightMatrix{f32: w.Up, rows: w.Inter, cols: w.Hidden},
		weightMatrix{f32: w.Down, rows: w.Hidden, cols: w.Inter},
		w.Hidden, w.Inter, maxWorkers)
}

// shapesOK validates matrix shapes against Hidden/Inter for either form.
func (w expertFFNWeights) shapesOK() bool {
	if w.Hidden <= 0 || w.Inter <= 0 {
		return false
	}
	if w.quantized() {
		return w.QGate.rows == w.Inter && w.QGate.cols == w.Hidden &&
			w.QUp.rows == w.Inter && w.QUp.cols == w.Hidden &&
			w.QDown.rows == w.Hidden && w.QDown.cols == w.Inter
	}
	return len(w.Gate) >= w.Inter*w.Hidden && len(w.Up) >= w.Inter*w.Hidden &&
		len(w.Down) >= w.Hidden*w.Inter
}

// expertSource loads one expert of one layer. Implementations must return
// fetch stats even on error (bytes already pulled into the SSD cache count).
type expertSource func(layer, expert int) (expertFFNWeights, fetchStats, error)

// moeForward routes x through routerW ([nExpert x len(x)] row-major), fetches
// the top-k experts in parallel via src, runs each expert FFN and returns the
// router-weighted sum. Accumulation is in choice order, so results are
// deterministic regardless of fetch completion order.
func moeForward(x, routerW []float32, nExpert, topK, layer int, cfg routerConfig, src expertSource) ([]float32, []ExpertChoice, fetchStats, error) {
	var stats fetchStats
	if len(x) == 0 {
		return nil, nil, stats, fmt.Errorf("moeForward: empty hidden state")
	}
	if nExpert <= 0 || len(routerW) < nExpert*len(x) {
		return nil, nil, stats, fmt.Errorf("moeForward: router weight %d values, want %d experts x %d hidden", len(routerW), nExpert, len(x))
	}
	if topK <= 0 {
		return nil, nil, stats, fmt.Errorf("moeForward: topK must be > 0, got %d", topK)
	}
	if src == nil {
		return nil, nil, stats, fmt.Errorf("moeForward: nil expert source")
	}
	logits := matvecParallel(routerW, x, nExpert, len(x))
	return moeForwardLogits(x, logits, topK, layer, cfg, src)
}

// moeForwardLogits is moeForward with router logits already computed
// (the architecture path dots a quantized-resident router matrix).
func moeForwardLogits(x, logits []float32, topK, layer int, cfg routerConfig, src expertSource) ([]float32, []ExpertChoice, fetchStats, error) {
	return moeForwardLogitsOnRoute(x, logits, topK, layer, cfg, src, nil)
}

// moeForwardLogitsOnRoute is moeForwardLogits plus an onRoute hook
// invoked synchronously right after routing, BEFORE any expert fetch
// starts. The architecture path uses it to schedule next-layer
// predicted-expert prefetch (which needs this layer's choices as its
// prediction input) so that prefetch overlaps this layer's expert
// fetch+compute and the next attention block, instead of only
// starting once this layer's MoE has fully finished. onRoute must be
// cheap scheduling only (the fetch_cache hook is admission-controlled
// async warming); it runs on the critical path before demand fetch.
func moeForwardLogitsOnRoute(x, logits []float32, topK, layer int, cfg routerConfig, src expertSource, onRoute func([]ExpertChoice)) ([]float32, []ExpertChoice, fetchStats, error) {
	var stats fetchStats
	if len(x) == 0 {
		return nil, nil, stats, fmt.Errorf("moeForward: empty hidden state")
	}
	if topK <= 0 {
		return nil, nil, stats, fmt.Errorf("moeForward: topK must be > 0, got %d", topK)
	}
	if src == nil {
		return nil, nil, stats, fmt.Errorf("moeForward: nil expert source")
	}
	choices := moeRoute(logits, cfg, topK)
	if onRoute != nil {
		onRoute(choices)
	}

	type result struct {
		out   []float32
		stats fetchStats
		err   error
	}
	results := make([]result, len(choices))
	computeSlots := max(1, min(computeWorkers(), len(choices)))
	perExpert := max(1, computeWorkers()/computeSlots)
	computeGate := make(chan struct{}, computeSlots)
	var wg sync.WaitGroup
	for i, c := range choices {
		wg.Add(1)
		go func(i int, c ExpertChoice) {
			defer wg.Done()
			w, st, err := src(layer, c.Expert)
			results[i].stats = st
			if err != nil {
				results[i].err = fmt.Errorf("layer %d expert %d: %w", layer, c.Expert, err)
				return
			}
			if w.Hidden != len(x) || !w.shapesOK() {
				results[i].err = fmt.Errorf("layer %d expert %d: weight shapes gate=%d up=%d down=%d quantized=%v for hidden=%d inter=%d",
					layer, c.Expert, len(w.Gate), len(w.Up), len(w.Down), w.quantized(), w.Hidden, w.Inter)
				return
			}
			computeGate <- struct{}{}
			out, err := w.runW(x, perExpert)
			<-computeGate
			if err != nil {
				results[i].err = fmt.Errorf("layer %d expert %d: %w", layer, c.Expert, err)
				return
			}
			results[i].out = out
		}(i, c)
	}
	wg.Wait()

	out := make([]float32, len(x))
	var firstErr error
	for i, c := range choices {
		stats.add(results[i].stats)
		if results[i].err != nil {
			if firstErr == nil {
				firstErr = results[i].err
			}
			continue
		}
		axpyF32(out, c.Weight, results[i].out[:min(len(out), len(results[i].out))])
	}
	if firstErr != nil {
		return nil, choices, stats, firstErr
	}
	return out, choices, stats, nil
}

// moeForwardLogitsBatch is moeForwardLogits for a whole prefill chunk
// at one layer: positions are grouped by routed expert, so each
// distinct expert is fetched ONCE (not once per position that chose
// it — a 23-token chat prompt re-read the same hot slices from SSD up
// to 23 times) and its gate/up/down run as one matmat over its
// positions. Fetch+compute runs on a bounded worker pool (one expert
// resident per worker); accumulation per position stays in choice
// order, so outputs are bit-identical to moeForwardLogits per
// position. Stats count each distinct expert's slices once, which is
// the traffic actually served.
func moeForwardLogitsBatch(xs, logitsAll [][]float32, topK, layer int, cfg routerConfig, src expertSource) ([][]float32, [][]ExpertChoice, fetchStats, error) {
	return moeForwardLogitsBatchOnRoute(xs, logitsAll, topK, layer, cfg, src, nil)
}

// moeForwardLogitsBatchOnRoute is moeForwardLogitsBatch plus an
// onRoute hook invoked after every position is routed/grouped but
// BEFORE the first expert fetch (see moeForwardLogitsOnRoute).
// qwen4exp uses it to fire next-layer expert prediction from the
// last position's routing under this layer's fetch+compute instead
// of after it.
func moeForwardLogitsBatchOnRoute(xs, logitsAll [][]float32, topK, layer int, cfg routerConfig, src expertSource, onRoute func([][]ExpertChoice), namespace ...uint64) ([][]float32, [][]ExpertChoice, fetchStats, error) {
 return moeForwardLogitsBatchShared(xs,logitsAll,topK,layer,cfg,src,onRoute,nil,namespace...)
}

// Shared positions can fill unused slots in exact short verification
// commands. Missing positions use the unchanged shared FFN fallback.
type sharedSpecBatch struct{weights []weightMatrix; results [][]float32}
var gpuSpecSharedGroups,gpuSpecSharedPositions,gpuSharedJoinGroups,gpuSharedJoinTries,gpuSharedJoinWaitNS atomic.Int64
func moeForwardLogitsBatchShared(xs, logitsAll [][]float32, topK, layer int, cfg routerConfig, src expertSource, onRoute func([][]ExpertChoice), shared *sharedSpecBatch,namespace ...uint64) ([][]float32, [][]ExpertChoice, fetchStats, error) {
	var stats fetchStats
	if len(xs) == 0 || len(xs) != len(logitsAll) {
		return nil, nil, stats, fmt.Errorf("moeForwardBatch: %d positions but %d router logit rows", len(xs), len(logitsAll))
	}
	if topK <= 0 {
		return nil, nil, stats, fmt.Errorf("moeForwardBatch: topK must be > 0, got %d", topK)
	}
	if src == nil {
		return nil, nil, stats, fmt.Errorf("moeForwardBatch: nil expert source")
	}
	hidden := len(xs[0])
	choicesAll := make([][]ExpertChoice, len(xs))
	type assignment struct{ pos, choice int }
	groups := map[int][]assignment{}
	var distinct []int
	for pos := range xs {
		if len(xs[pos]) != hidden || hidden == 0 {
			return nil, nil, stats, fmt.Errorf("moeForwardBatch: xs[%d] has %d values, want %d", pos, len(xs[pos]), hidden)
		}
		choicesAll[pos] = moeRoute(logitsAll[pos], cfg, topK)
		for ci, c := range choicesAll[pos] {
			if _, ok := groups[c.Expert]; !ok {
				distinct = append(distinct, c.Expert)
			}
			groups[c.Expert] = append(groups[c.Expert], assignment{pos, ci})
		}
	}
	var ns uint64
 if len(namespace)>0 {ns=namespace[0]}
 d:=activeGPUDispatcher.Load()
 if d!=nil {d.observeExpertHeat(ns,layer,choicesAll)}
 if onRoute != nil {
		onRoute(choicesAll)
	}
	// outs[pos][choice] is written by exactly one expert job.
	outs := make([][][]float32, len(xs))
	for pos := range xs {
		outs[pos] = make([][]float32, len(choicesAll[pos]))
	}
	perStats := make([]fetchStats, len(distinct))
	perErr := make([]error, len(distinct))
	// Decode is one input shared by all routed experts. Submit ready
	// experts in small batches while remaining fetches continue in parallel.
	if len(xs) == 1 && len(distinct) >= 2 && len(distinct) <= 16 {
		if d := gpuDispatcherFor(); d != nil && d.moeSupported() {
			ws, results, errors := moeReadyExpertBatches(d, xs[0], layer, distinct, src,namespace...)
			var firstErr error
			for di, expert := range distinct {
				stats.add(ws[di])
				if errors[di] != nil {
					if firstErr == nil { firstErr = errors[di] }
					continue
				}
				for _, a := range groups[expert] { outs[a.pos][a.choice] = results[di] }
			}
			if firstErr != nil { return nil, choicesAll, stats, firstErr }
			out := make([]float32, hidden)
			for ci, c := range choicesAll[0] { axpyF32(out, c.Weight, outs[0][ci]) }
			return [][]float32{out}, choicesAll, stats, nil
		}
	}
	workers := fetchParallelWorkers()
	if workers > len(distinct) {
		workers = len(distinct)
	}
	// Compute budget split across the expert pool: fetch workers
	// bound IO concurrency, but each expert's projections draw
	// from the same cores. Decode (8 distinct, 8 workers) gives
	// each expert 1 worker = serial NEON matvec per expert, 8
	// experts across 8 cores, instead of 64 competing goroutines.
	computeSlots := max(1, min(computeWorkers(), workers))
 if len(xs)>1 && d!=nil && d.backend.Kind()==gpu.KindMetal && d.moeSupported() {
  // Metal has one serialized command queue. Keep host IO workers wide,
  // but avoid many concurrent submitters waiting on the same backend lock.
  if speedEnvEnabled("LIGHTLLAMA_METAL_PREFILL_COMPUTE_SLOTS"){computeSlots=min(computeSlots,int(gpuEnvInt64("LIGHTLLAMA_METAL_PREFILL_COMPUTE_SLOTS",2)))}
 }
	perExpert := max(1, computeWorkers()/computeSlots)
	type fetchedExpert struct {di int; w expertFFNWeights; resident bool}
	fetchHost:=func(di int)(fetchedExpert,bool){
		expert:=distinct[di]
		w,st,err:=src(layer,expert)
		perStats[di]=st
		if err!=nil {perErr[di]=fmt.Errorf("layer %d expert %d: %w",layer,expert,err);return fetchedExpert{},false}
		if w.Hidden!=hidden || !w.shapesOK() {perErr[di]=fmt.Errorf("layer %d expert %d: weight shapes gate=%d up=%d down=%d quantized=%v for hidden=%d inter=%d",layer,expert,len(w.Gate),len(w.Up),len(w.Down),w.quantized(),hidden,w.Inter);return fetchedExpert{},false}
		return fetchedExpert{di:di,w:w},true
	}
	shortMixed:=len(xs)>1 && len(xs)<=4 && len(distinct)>=2 && len(distinct)<=32 && nativeResources.level.Load()==0 && d!=nil && d.mixedMoEInputsSupported()
 fetchOne:=func(di int)(fetchedExpert,bool){
  if shortMixed && d.residentMixedInputReady(ns,layer,distinct[di],hidden){return fetchedExpert{di:di,resident:true},true}
  if len(xs)>1 && d!=nil && (len(groups[distinct[di]])>1 || speedEnvEnabled("LIGHTLLAMA_METAL_RESIDENT_PREFILL_SINGLE")) && d.residentPrefillReady(ns,layer,distinct[di],hidden){return fetchedExpert{di:di,resident:true},true}
  return fetchHost(di)
 }
 computeOne:=func(e fetchedExpert){
		assign:=groups[distinct[e.di]]
		sub:=make([][]float32,len(assign))
		for j,a:=range assign {sub[j]=xs[a.pos]}
		if e.resident {
   if res,ok:=d.runResidentPrefillExpert(ns,layer,distinct[e.di],sub);ok {for j,a:=range assign {outs[a.pos][a.choice]=res[j]};return}
   host,ok:=fetchHost(e.di);if !ok{return};e=host
  }
  res,err:=e.w.runBatchW(sub,perExpert)
		if err!=nil {perErr[e.di]=err;return}
		for j,a:=range assign {outs[a.pos][a.choice]=res[j]}
	}
 // Short verification batches can combine independent expert/position
 // jobs into one Metal command. Never wait for a cold fetch just to fill
 // a group. If any lease or kernel is refused, recompute the whole group.
 if shortMixed {
  jobs:=make(chan int,len(distinct))
  ready:=make(chan fetchedExpert,len(distinct))
  // Enqueue verified residents synchronously. Cold fetches can start
  // immediately without stealing slots from work already on Metal.
  snapshot:=d.residentMixedInputReadyBatch(ns,layer,distinct,hidden)
  for di,resident:=range snapshot {
   if resident{ready<-fetchedExpert{di:di,resident:true}}else{jobs<-di}
  }
  misses:=len(jobs);close(jobs)
  var wg sync.WaitGroup
  for i:=0;i<min(workers,misses);i++ {wg.Add(1);go func(){defer wg.Done();for di:=range jobs{if e,ok:=fetchOne(di);ok{ready<-e}}}()}
  if misses==0{close(ready)}else{go func(){wg.Wait();close(ready)}()}
  computeGroup:=func(batch []fetchedExpert)bool{
   if len(batch)==0 || !d.mixedMoEInputsSupported(){return false}
   limit:=d.specMixedGroupLimit()
   // Acquire all actual routed jobs in two bulk operations, rather
   // than locking the dispatcher for every expert and every position.
   // Outputs remain indexed by the original router assignment.
   var residentIDs []int
   var residentSlots,coldSlots []assignment
   var coldQs []*quantMatrix
   for _,e:=range batch {
    for _,a:=range groups[distinct[e.di]]{
     if e.resident{residentIDs=append(residentIDs,distinct[e.di]);residentSlots=append(residentSlots,a)}else{
      w:=e.w
      if !w.quantized(){return false}
      coldQs=append(coldQs,w.QGate.q,w.QUp.q,w.QDown.q)
      coldSlots=append(coldSlots,a)
     }
    }
   }
   entries:=make([]*gpuCacheEntry,0,3*limit)
   raw:=make([]*quantMatrix,0,3*limit)
   inputs:=make([]float32,0,hidden*limit)
   slots:=make([]assignment,0,limit)
   if len(residentIDs)>0{
    pinned:=d.reserveResidentExperts(ns,layer,residentIDs,hidden)
    for _,pin:=range pinned{entries=append(entries,pin.entries[:]...)}
    if len(pinned)!=len(residentIDs){d.releaseEntries(entries);return false}
    raw=append(raw,make([]*quantMatrix,len(entries))...)
    for _,a:=range residentSlots{slots=append(slots,a);inputs=append(inputs,xs[a.pos]...)}
   }
   residentJobs:=len(residentIDs)
   if len(coldQs)>0{
    pinned,ok:=d.acquireGroup(coldQs);if !ok{d.releaseEntries(entries);return false}
    entries=append(entries,pinned...);raw=append(raw,coldQs...)
    for _,a:=range coldSlots{slots=append(slots,a);inputs=append(inputs,xs[a.pos]...)}
   }
   var sharedPositions []int
   if shared!=nil{
    for p,x:=range xs{
     if len(entries)/3>=limit{break}
     if shared.results[p]!=nil{continue}
     pin,ok:=d.pinTrunk(shared.weights,true);if !ok{break}
     entries=append(entries,pin...);raw=append(raw,nil,nil,nil);inputs=append(inputs,x...);sharedPositions=append(sharedPositions,p)
    }
   }
   if len(entries)<6{d.releaseEntries(entries);return false}
   result,ok:=d.runMixedEntriesLayout(entries,raw,inputs,hidden,true)
   if !ok{return false}
   d.residentExpertHits.Add(int64(residentJobs))
   for j,a:=range slots{outs[a.pos][a.choice]=result[j]}
   if len(sharedPositions)>0{
    for j,p:=range sharedPositions{shared.results[p]=result[len(slots)+j]}
    gpuSpecSharedGroups.Add(1);gpuSpecSharedPositions.Add(int64(len(sharedPositions)))
   }
   return true
  }
  fallbackGate:=make(chan struct{},computeSlots)
  var fallbackWG sync.WaitGroup
  flush:=func(batch []fetchedExpert){
   if computeGroup(batch){return}
   for _,e:=range batch{fallbackGate<-struct{}{};fallbackWG.Add(1);go func(e fetchedExpert){defer fallbackWG.Done();defer func(){<-fallbackGate}();computeOne(e)}(e)}
  }
  var batch []fetchedExpert
  count:=0
  enqueue:=func(e fetchedExpert){
   n:=len(groups[distinct[e.di]])
   if count+n>d.specMixedGroupLimit(){flush(batch);batch=nil;count=0}
   batch=append(batch,e);count+=n
  }
  for e:=range ready {
   enqueue(e)
  drain:
   for count<d.specMixedGroupLimit() {
    select {case next,ok:=<-ready:if !ok{break drain};enqueue(next);default:break drain}
   }
   flush(batch);batch=nil;count=0
  }
  fallbackWG.Wait()
 } else if len(xs)>1 && len(distinct)>=4 && nativeResources.level.Load()==0 && speedEnvEnabled("LIGHTLLAMA_PREFILL_PIPELINE") {
		// Layer-major prefill: separate the IO workers from compute.
		// Load the largest expert batches first; each result still lands
		// in the original (position, choice) slot. Bounded queue limits
		// extra resident weights while CPU/GPU compute and IO overlap.
		order:=make([]int,len(distinct))
		for i:=range order {order[i]=i}
		// Prefer experts already on Metal before uploads can evict them.
		// Snapshot is advisory: fetchOne rechecks residency and computeOne
		// falls back to exact host weights if an eviction races with us.
		resident:=make([]bool,len(distinct))
		if d!=nil && speedEnvEnabled("LIGHTLLAMA_METAL_PREFILL_RESIDENT_FIRST") {
			for di,e:=range distinct {
				if len(groups[e])>1 || speedEnvEnabled("LIGHTLLAMA_METAL_RESIDENT_PREFILL_SINGLE") {resident[di]=d.residentPrefillReady(ns,layer,e,hidden)}
			}
		}
		sort.SliceStable(order,func(i,j int)bool{
			a,b:=order[i],order[j]
			if resident[a]!=resident[b]{return resident[a]}
			return len(groups[distinct[a]])>len(groups[distinct[b]])
		})
		jobs:=make(chan int,len(order))
		for _,di:=range order {jobs<-di};close(jobs)
		ready:=make(chan fetchedExpert,min(4,computeSlots))
		var fetchWG,computeWG sync.WaitGroup
		for i:=0;i<min(workers,8);i++ {
			fetchWG.Add(1)
			go func(){defer fetchWG.Done();for di:=range jobs {if e,ok:=fetchOne(di);ok {ready<-e}}}()
		}
		for i:=0;i<computeSlots;i++ {
			computeWG.Add(1)
			go func(){defer computeWG.Done();for e:=range ready {computeOne(e)}}()
		}
		fetchWG.Wait();close(ready);computeWG.Wait()
	} else {
		// Decode and explicit baseline retain the original pooled path.
		computeGate:=make(chan struct{},computeSlots)
		jobs:=make(chan int)
		var wg sync.WaitGroup
		for i:=0;i<workers;i++ {
			wg.Add(1)
			go func(){defer wg.Done();for di:=range jobs {if e,ok:=fetchOne(di);ok {computeGate<-struct{}{};computeOne(e);<-computeGate}}}()
		}
		for di:=range distinct {jobs<-di};close(jobs);wg.Wait()
	}

	var firstErr error
	for di := range distinct {
		stats.add(perStats[di])
		if perErr[di] != nil && firstErr == nil {
			firstErr = perErr[di]
		}
	}
	if firstErr != nil {
		return nil, choicesAll, stats, firstErr
	}
	out := make([][]float32, len(xs))
	for pos := range xs {
		out[pos] = make([]float32, hidden)
		for ci, c := range choicesAll[pos] {
			axpyF32(out[pos], c.Weight, outs[pos][ci][:min(hidden, len(outs[pos][ci]))])
		}
	}
	return out, choicesAll, stats, nil
}

// Only a bounded number of experts are fetched. A short coalescing
// window avoids waiting for a slow CDN request before dispatching ready
// work. Output and errors are stored by route index, not arrival order.
var moeJoinTries,moeJoinGroups,moeJoinWaitNS,gpuPartialSharedMoEGroups atomic.Int64

func moeReadyExpertBatches(d *gpuDispatcher, x []float32, layer int, experts []int, src expertSource,namespace ...uint64) ([]fetchStats, [][]float32, []error) {
 var ns uint64;if len(namespace)>0 {ns=namespace[0]}
 return moeReadyExpertBatchesShared(d,x,layer,experts,src,ns,nil)
}

// Fallback starts the independent shared FFN exactly once, only when
// the fused resident path cannot include it.
type sharedDecodeBatch struct{
 weights []weightMatrix
 result []float32
 fallback func()
}
func moeReadyExpertBatchesShared(d *gpuDispatcher,x []float32,layer int,experts []int,src expertSource,ns uint64,shared *sharedDecodeBatch)([]fetchStats,[][]float32,[]error){
	type readyExpert struct { index int; weights expertFFNWeights }
	n := len(experts)
	stats := make([]fetchStats, n)
	results := make([][]float32, n)
	errs := make([]error, n)
	pinned:=d.reserveResidentExperts(ns,layer,experts,len(x))
    maxBatch:=max(2,min(8,int(gpuEnvInt64("LIGHTLLAMA_METAL_MOE_BATCH_SIZE",8))))
    if shared!=nil && len(pinned)==n && n>0 {
     out,consumed,ok:=d.runPinnedShared(pinned,shared.weights,x)
     if ok{for j,p:=range pinned{results[p.index]=out[j]};shared.result=out[n];return stats,results,errs}
     if consumed{pinned=nil}
     shared.fallback();shared=nil
    }
    if shared!=nil && len(pinned)==0{shared.fallback();shared=nil}
    // All routed experts are already verified and resident. Avoid
    // opening channels, timers and fetch workers for the common hot path.
    if n>0 && len(pinned)==n && n<=maxBatch {
        if out,ok:=d.runPinnedExperts(pinned,x);ok {
            for j,p:=range pinned {results[p.index]=out[j]}
            return stats,results,errs
        }
        // runPinnedExperts releases all references on refusal.
        pinned=nil
    }
	ready := make(chan readyExpert, n)
	jobs := make(chan int, n)
	reserved:=make([]bool,n)
	for _,p:=range pinned {reserved[p.index]=true}
	for i := range experts { if !reserved[i] {jobs <- i} }
	var fetchWG sync.WaitGroup
	for i := 0; i < min(max(1,n-len(pinned)), fetchParallelWorkers()); i++ {
		fetchWG.Add(1)
		go func() {
			defer fetchWG.Done()
			for j := range jobs {
				w, st, err := src(layer, experts[j])
				stats[j] = st
				if err == nil && (w.Hidden != len(x) || !w.shapesOK()) {
					err = fmt.Errorf("invalid expert weight shapes")
				}
				if err != nil {
					errs[j] = fmt.Errorf("layer %d expert %d: %w", layer, experts[j], err)
					continue
				}
				ready <- readyExpert{j, w}
			}
		}()
	}
 // Try to save a second command if the last one or two cold siblings
 // arrive promptly. Never wait for CDN: the bounded adaptive probe
 // backs off when the saved command does not pay for the delay.
 var early []readyExpert
 if shared!=nil&&len(pinned)>0&&n<=maxBatch&&n-len(pinned)<=2&&speedEnvEnabled("LIGHTLLAMA_METAL_MOE_SHARED_JOIN")&&d.sharedJoinTune.allow(){
  gpuSharedJoinTries.Add(1)
  need:=n-len(pinned);started:=time.Now()
  for len(early)<need{select{case e:=<-ready:early=append(early,e);default:goto sharedJoinWait}}
 sharedJoinWait:
  us:=max(0,min(250,int(gpuEnvInt64("LIGHTLLAMA_METAL_MOE_JOIN_US",100))))
  if len(early)<need&&us>0{
   timer:=time.NewTimer(time.Duration(us)*time.Microsecond)
  collectShared:
   for len(early)<need{select{case e:=<-ready:early=append(early,e);case <-timer.C:break collectShared}}
   timer.Stop()
  }
  waited:=time.Since(started);gpuSharedJoinWaitNS.Add(int64(waited))
  if len(early)==need{
   weights:=make([]expertFFNWeights,len(early));for i,e:=range early{weights[i]=e.weights}
   out,consumed,ok:=d.tryJoinedSharedMoE(pinned,weights,shared.weights,x)
   if ok{
    for j,p:=range pinned{results[p.index]=out[j]}
    for j,e:=range early{results[e.index]=out[len(pinned)+j]}
    shared.result=out[n];gpuSharedJoinGroups.Add(1);gpuPartialSharedMoEGroups.Add(1)
    d.sharedJoinTune.observe(waited,true);close(jobs);fetchWG.Wait();return stats,results,errs
   }
   if consumed{for _,p:=range pinned{jobs<-p.index};pinned=nil;shared.fallback();shared=nil}
  }
  d.sharedJoinTune.observe(waited,false)
 }
 // The cold fetch workers are already running. A resident subgroup
 // and the independent shared FFN now use one command, no extra wait.
 if shared!=nil {
  out,consumed,ok:=d.runPinnedShared(pinned,shared.weights,x)
  if ok{
   for j,p:=range pinned{results[p.index]=out[j]}
   shared.result=out[len(pinned)]
   gpuPartialSharedMoEGroups.Add(1)
   pinned=nil
  }else{
   shared.fallback()
   if consumed{for _,p:=range pinned{jobs<-p.index};pinned=nil}
  }
 }
 // A mostly resident route with only one or two cold siblings can often
 // execute as a single command. Wait only a bounded amount; cold network
 // fetches still overlap the original resident command.
 if len(pinned)>0 && n<=maxBatch && n-len(pinned)>0 && n-len(pinned)<=2 && speedEnvEnabled("LIGHTLLAMA_METAL_MOE_JOIN_READY") && d.joinTune.allow() {
  moeJoinTries.Add(1)
  need:=n-len(pinned)
  started:=time.Now()
  us:=max(0,min(250,int(gpuEnvInt64("LIGHTLLAMA_METAL_MOE_JOIN_US",100))))
  // First collect ready siblings without waiting, then a short deadline.
  for len(early)<need {
   select {case e:=<-ready:early=append(early,e);default:goto joinWait}
  }
 joinWait:
  if len(early)<need && us>0 {
   timer:=time.NewTimer(time.Duration(us)*time.Microsecond)
  joinCollect:
   for len(early)<need {select{case e:=<-ready:early=append(early,e);case <-timer.C:break joinCollect}}
   timer.Stop()
  }
  wait:=time.Since(started)
  moeJoinWaitNS.Add(int64(wait))
  joined:=false
  if len(early)==need {
   ws:=make([]expertFFNWeights,len(early));for i,e:=range early{ws[i]=e.weights}
   out,consumed,ok:=d.tryJoinedMoE(pinned,ws,x)
   if ok {
    for j,p:=range pinned{results[p.index]=out[j]}
    for j,e:=range early{results[e.index]=out[len(pinned)+j]}
    moeJoinGroups.Add(1);joined=true;early=nil;pinned=nil
   }else if consumed {
    for _,p:=range pinned{jobs<-p.index}
    pinned=nil
   }
  }
  d.joinTune.observe(wait,joined)
 }
	// Misses fetch while cached experts compute. A refused resident group
	// re-enters the original demand pipeline and is recomputed fully.
	for i:=0;i<len(pinned);i+=maxBatch {
		batch:=pinned[i:min(i+maxBatch,len(pinned))]
		if out,ok:=d.runPinnedExperts(batch,x);ok {for j,p:=range batch {results[p.index]=out[j]}} else {for _,p:=range batch {jobs<-p.index}}
	}
	close(jobs)
	go func() { fetchWG.Wait(); close(ready) }()
	var flush func([]readyExpert)
	flush = func(batch []readyExpert) {
		weights := make([]expertFFNWeights, len(batch))
		for i, e := range batch { weights[i] = e.weights }
		if out, ok := d.tryMoE(weights, x); ok {
			for i, e := range batch { results[e.index] = out[i] }
			return
		}
		if len(batch) >= 4 && d.moeSupported() {
			mid := len(batch)/2
			flush(batch[:mid])
			flush(batch[mid:])
			return
		}
		var wg sync.WaitGroup
		workers := max(1, computeWorkers()/len(batch))
		for _, e := range batch {
			wg.Add(1)
			go func(e readyExpert) {
				defer wg.Done()
				out, err := e.weights.runW(x, workers)
				results[e.index] = out
				if err != nil { errs[e.index] = fmt.Errorf("layer %d expert %d: %w", layer, experts[e.index], err) }
			}(e)
		}
		wg.Wait()
	}
 // Siblings already collected before a refused/late join remain exact
 // demand results, not new fetches.
 for {
  var first readyExpert
  if len(early)>0{first=early[0];early=early[1:]}else{
   var ok bool
   first,ok=<-ready;if !ok{break}
  }
		batch := []readyExpert{first}
  for len(early)>0 && len(batch)<maxBatch{batch=append(batch,early[0]);early=early[1:]}
		// A short configurable coalescing interval helps slow SSD reads
		// arrive in one GPU command instead of many singletons.
		// Drain already ready experts before creating any timer. In
        // particular a full batch or a closed channel never waits.
        closed:=false
 drain:
  for len(batch)<maxBatch {
   select{case e,ok:=<-ready:if !ok{closed=true;break drain};batch=append(batch,e);default:break drain}
  }
  coalesce:=adaptiveMoECoalesceUS(d)
  if !closed && len(batch)<maxBatch && coalesce>0 {
   timer:=time.NewTimer(time.Duration(coalesce)*time.Microsecond)
  collect:
   for len(batch)<maxBatch{
    select{case e,ok:=<-ready:if !ok{break collect};batch=append(batch,e);case <-timer.C:break collect}
   }
   timer.Stop()
  }
		flush(batch)
	}
	return stats, results, errs
}

// prefetchExperts warms the SSD cache for predicted choices (router-trace
// prediction) without using the weights. With the CDN source this also
// dequantizes, so unsupported tensor types surface here too.
func prefetchExperts(layer int, choices []ExpertChoice, src expertSource) (fetchStats, error) {
	var stats fetchStats
	// Dedupe (a repeated prediction must not double-fetch or
	// double-count) and bound concurrency like every other fetch
	// path: unbounded goroutines over a large predicted set would
	// open that many CDN streams and hold that many experts in RAM.
	seen := map[int]bool{}
	var experts []int
	for _, c := range choices {
		if !seen[c.Expert] {
			seen[c.Expert] = true
			experts = append(experts, c.Expert)
		}
	}
	errs := make([]error, len(experts))
	per := make([]fetchStats, len(experts))
	workers := fetchParallelWorkers()
	if workers > len(experts) {
		workers = len(experts)
	}
	jobs := make(chan int)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				_, per[i], errs[i] = src(layer, experts[i])
			}
		}()
	}
	for i := range experts {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	var firstErr error
	for i := range experts {
		stats.add(per[i])
		if errs[i] != nil && firstErr == nil {
			firstErr = fmt.Errorf("prefetch layer %d expert %d: %w", layer, experts[i], errs[i])
		}
	}
	return stats, firstErr
}

// moeBlockWeights is a transformer block whose FFN is routed MoE instead of
// dense. Shared, when set, is an always-on shared expert added unweighted
// (DeepSeek/Qwen style); gated shared experts need arch-specific handling.
type moeBlockWeights struct {
	transformerWeights
	Router    []float32 // [NExpert x Dim]
	NExpert   int
	TopK      int
	Layer     int
	RouterCfg routerConfig
	Shared    *expertFFNWeights
}

// forwardBlockMoE runs attention (dense, resident) then the routed MoE FFN,
// fetching experts on demand. On expert error it returns the post-attention
// state and the error: the caller must not continue decoding that token.
func forwardBlockMoE(x []float32, w moeBlockWeights, kv *KVCache, pos int, src expertSource) ([]float32, []ExpertChoice, fetchStats, error) {
	x = attentionResidual(x, w.transformerWeights, kv, pos)
	h := rmsNorm(x, w.FFNNorm, w.eps())
	// The shared expert is deterministic and resident: run it
	// concurrently with routing + routed expert fetch/compute
	// instead of serialising it after them (cold, it hides under
	// the fetch; warm, total work is unchanged). The residual
	// addition order below is unchanged, so results are
	// bit-identical. Same pattern as qwen4exp/deepseek41 moe.
	type sharedResult struct {
		out []float32
		err error
	}
	var sharedCh chan sharedResult
	if w.Shared != nil {
		sharedCh = make(chan sharedResult, 1)
		go func() {
			out, err := w.Shared.run(h)
			sharedCh <- sharedResult{out, err}
		}()
	}
	moeOut, choices, stats, err := moeForward(h, w.Router, w.NExpert, w.TopK, w.Layer, w.RouterCfg, src)
	if err != nil {
		if sharedCh != nil {
			<-sharedCh // drain: no goroutine outlives the block
		}
		return x, choices, stats, err
	}
	for i := range x {
		x[i] += moeOut[i]
	}
	if sharedCh != nil {
		shared := <-sharedCh
		if shared.err != nil {
			return x, choices, stats, fmt.Errorf("shared expert: %w", shared.err)
		}
		for i := range x {
			x[i] += shared.out[i]
		}
	}
	return x, choices, stats, nil
}

// expertWeightsFromSlices wraps three raw expert slices (gate/up/down)
// as quantized-resident matrices. Rows are [hidden] for gate/up and
// [inter] for down; if either width is not ggml-block-aligned the slices
// fall back to whole-slice dequant (correct, just not memory-bounded).
func expertWeightsFromSlices(tensors []TensorInfo, slices [][]byte, hidden, inter int) (expertFFNWeights, error) {
	shapes := [][2]int{{inter, hidden}, {inter, hidden}, {hidden, inter}}
	mats := make([]weightMatrix, 3)
	for i, t := range tensors {
		rows, cols := shapes[i][0], shapes[i][1]
		if q, err := newQuantMatrix(t.Type, slices[i], rows, cols); err == nil {
			q.gpuTransient = true
			mats[i] = weightMatrix{q: q, rows: rows, cols: cols}
			continue
		}
		slice := TensorInfo{Name: t.Name, Dims: t.Dims[:2], Type: t.Type}
		vals, err := dequantTensor(slice, slices[i])
		if err != nil {
			return expertFFNWeights{}, fmt.Errorf("%s: %w", t.Name, err)
		}
		if len(vals) != rows*cols {
			return expertFFNWeights{}, fmt.Errorf("%s: dequantized %d values, want %d", t.Name, len(vals), rows*cols)
		}
		mats[i] = weightMatrix{f32: vals, rows: rows, cols: cols}
	}
	return expertFFNWeights{QGate: &mats[0], QUp: &mats[1], QDown: &mats[2], Hidden: hidden, Inter: inter}, nil
}

// cdnExpertSource builds an expertSource over a remote GGUF: each expert is
// three HTTP Range slices (gate/up/down) through the SSD chunk cache, kept
// quantized for the FFN. GGUF expert tensors are [ne0, ne1, nExpert] with
// the expert axis slowest, so one expert is one contiguous slice per matrix.
func cdnExpertSource(m Model, info *GGUFInfo) expertSource {
	byName := make(map[string]TensorInfo, len(info.Tensors))
	for _, t := range info.Tensors {
		byName[t.Name] = t
	}
	return func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		var stats fetchStats
		names := []string{
			fmt.Sprintf("blk.%d.ffn_gate_exps.weight", layer),
			fmt.Sprintf("blk.%d.ffn_up_exps.weight", layer),
			fmt.Sprintf("blk.%d.ffn_down_exps.weight", layer),
		}
		tensors := make([]TensorInfo, 3)
		for i, name := range names {
			t, ok := byName[name]
			if !ok {
				return expertFFNWeights{}, stats, fmt.Errorf("tensor %s not in mapped GGUF (split shard or dense layer?)", name)
			}
			if len(t.Dims) != 3 {
				return expertFFNWeights{}, stats, fmt.Errorf("tensor %s dims %v, want [in out nExpert]", name, t.Dims)
			}
			tensors[i] = t
		}
		hidden, inter := int(tensors[0].Dims[0]), int(tensors[0].Dims[1])
		if int(tensors[1].Dims[0]) != hidden || int(tensors[1].Dims[1]) != inter ||
			int(tensors[2].Dims[0]) != inter || int(tensors[2].Dims[1]) != hidden {
			return expertFFNWeights{}, stats, fmt.Errorf("layer %d expert shapes gate=%v up=%v down=%v inconsistent for hidden=%d inter=%d",
				layer, tensors[0].Dims, tensors[1].Dims, tensors[2].Dims, hidden, inter)
		}
		// Gate/up/down are independent ranges: fetch them in
		// parallel instead of serialising three CDN round trips per
		// expert. Stats accumulate in tensor order, so accounting is
		// unchanged. (The shard-aware source in shard.go still
		// fetches sequentially; moeForward's per-expert parallelism
		// is what overlaps slices there.)
		parts := make([][]byte, 3)
		hits := make([]bool, 3)
		errs := make([]error, 3)
		var wg sync.WaitGroup
		for i, t := range tensors {
			wg.Add(1)
			go func(i int, t TensorInfo) {
				defer wg.Done()
				parts[i], hits[i], errs[i] = fetchExpertSlice(m, info, t, expert)
			}(i, t)
		}
		wg.Wait()
		for i, t := range tensors {
			stats.Bytes += int64(len(parts[i]))
			stats.Slices++
			if hits[i] {
				stats.CacheHits++
			} else if errs[i] == nil {
				stats.CacheMisses++
			}
			if errs[i] != nil {
				return expertFFNWeights{}, stats, fmt.Errorf("%s: %w", t.Name, errs[i])
			}
		}
		w, err := expertWeightsFromSlices(tensors, parts, hidden, inter)
		if err != nil {
			return expertFFNWeights{}, stats, fmt.Errorf("expert %d: %w", expert, err)
		}
		return w, stats, nil
	}
}

// loadRouterWeight loads blk.<layer>.ffn_gate_inp.weight ([hidden x nExpert]
// in GGUF ne order, i.e. routerW[expert*hidden+i]) from CDN/SSD cache.
func loadRouterWeight(m Model, info *GGUFInfo, layer int) (w []float32, hidden, nExpert int, hit bool, err error) {
	name := fmt.Sprintf("blk.%d.ffn_gate_inp.weight", layer)
	for _, t := range info.Tensors {
		if t.Name != name {
			continue
		}
		if len(t.Dims) != 2 {
			return nil, 0, 0, false, fmt.Errorf("router %s dims %v, want [hidden nExpert]", name, t.Dims)
		}
		hidden, nExpert = int(t.Dims[0]), int(t.Dims[1])
		w, hit, err = loadTensorRemote(m, info, t)
		if err != nil {
			return nil, hidden, nExpert, hit, err
		}
		if len(w) != hidden*nExpert {
			return nil, hidden, nExpert, hit, fmt.Errorf("router %s: %d values, want %d", name, len(w), hidden*nExpert)
		}
		return w, hidden, nExpert, hit, nil
	}
	return nil, 0, 0, false, fmt.Errorf("router tensor %s not in mapped GGUF", name)
}

// probeHidden is a deterministic unit-RMS vector used ONLY to exercise the
// router/fetch/forward path in fetch-decode before real per-token hidden
// states exist. It is not a token embedding and its routing choices are not
// model behaviour.
func probeHidden(hidden int) []float32 {
	x := make([]float32, hidden)
	var sum float64
	for i := range x {
		x[i] = float32(math.Sin(float64(i)*0.37) + 0.5*math.Cos(float64(i)*0.11))
		sum += float64(x[i] * x[i])
	}
	scale := float32(math.Sqrt(float64(hidden) / sum))
	for i := range x {
		x[i] *= scale
	}
	return x
}

func vecNorm(x []float32) float64 {
	var sum float64
	for _, v := range x {
		sum += float64(v * v)
	}
	return math.Sqrt(sum)
}

// moeSelfTest drives router -> (in-memory) expert fetch -> FFN end to end
// with known weights, plus GQA attention. Numeric assertions live in
// moe_forward_test.go; this is the CLI-visible smoke line.
func moeSelfTest() string {
	x := []float32{1, -1}
	router := []float32{2, 0, 0, 0.5} // 2 experts x hidden 2
	ident := []float32{1, 0, 0, 1}
	src := func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		gate := ident
		if expert == 1 {
			gate = []float32{2, 0, 0, 2}
		}
		return expertFFNWeights{Gate: gate, Up: ident, Down: ident, Hidden: 2, Inter: 2},
			fetchStats{Bytes: 48, Slices: 3, CacheMisses: 3}, nil
	}
	out, choices, stats, err := moeForward(x, router, 2, 2, 0, routerConfig{}, src)
	cache := &KVCache{}
	cache.Append([]float32{1, 0}, []float32{10, 20})
	cache.Append([]float32{0, 1}, []float32{30, 40})
	gqa := attentionGQA([]float32{1, 0, 0, 1}, cache, 2, 1, 2)
	return fmt.Sprintf("moe out=%v choices=%v bytes=%d slices=%d err=%v gqa=%v", out, choices, stats.Bytes, stats.Slices, err, gqa)
}

// metadataInt reads an integer GGUF metadata value by key suffix, e.g.
// ".expert_used_count" matches "qwen3moe.expert_used_count".
func metadataInt(info *GGUFInfo, suffix string, fallback int) int {
	for k, v := range info.Metadata {
		if strings.HasSuffix(k, suffix) {
			if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && n > 0 {
				return n
			}
		}
	}
	return fallback
}
