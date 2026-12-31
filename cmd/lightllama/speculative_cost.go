package main
import (
 "sync/atomic"
 "time"
)

// Auto speculation is a cost policy, not a sampler. An unsuccessful round
// costs its full verification/rollback time and contributes zero saved forwards.
// Periodic probes reconsider decisions when context/cache temperature changes.
type speculativeCostPolicy struct {
 normalNS, trialNS, savedForwards float64
 samples,trials,cooldown,limit int
 trialsSinceNormal int
 probeFailures int
 recoveryPending,probing bool
 lengthStats [5]specLengthStats
}
type specLengthStats struct{ samples int; elapsed,accepted float64 }
var specTrialNS,specCooldownSkips,specCalibrationSkips atomic.Int64
var qwenSpecPrepNS,qwenSpecForwardNS,qwenSpecSampleNS,qwenSpecRollbackNS,qwenSpecPostNS,qwenSpecTimedTrials,qwenSpecCommitted,qwenNormalNS,qwenNormalCount atomic.Int64
func (p *speculativeCostPolicy) observeNormal(d time.Duration) {
 if d<=0{return}
 if p.samples==0{p.normalNS=float64(d)}else{p.normalNS=.8*p.normalNS+.2*float64(d)}
 p.samples++;p.trialsSinceNormal=0
}
func (p *speculativeCostPolicy) allow() bool {
 if p.cooldown>0 {p.cooldown--;specCooldownSkips.Add(1);return false}
 if p.recoveryPending {p.probing=true;p.recoveryPending=false}
 return true
}
func (p *speculativeCostPolicy) draftLimit() int {
 if p.limit==0 {return 2};return p.limit
}
func (p *speculativeCostPolicy) observeTrial(n int,accepted bool,d time.Duration){
 verified:=0;if accepted{verified=n};p.observeVerified(n,verified,d)
}
// Count only exact committed tokens, including a partially verified draft.
func (p *speculativeCostPolicy) observeVerified(n,verified int,d time.Duration){
 if d<=0 || n<2 || verified<0 || verified>n{return}
 specTrialNS.Add(int64(d))
 saved:=float64(verified)
 if p.trials==0 {p.trialNS=float64(d);p.savedForwards=saved}else{p.trialNS=.7*p.trialNS+.3*float64(d);p.savedForwards=.7*p.savedForwards+.3*saved}
 p.trials++;p.trialsSinceNormal++
 // Accepted rounds emit tokens without a normal forward, so with
 // fewer than two normal samples the A/B cost comparison below can
 // never fire and a losing policy would speculate forever. Pause
 // two tokens after 16 unjudged trials: the caller emits normally,
 // producing the baseline, then speculation resumes and is judged
 // (auto-off if it loses). Winning speculation pays 2 normal tokens
 // per cold start, not per generation: samples persist in the tune.
 if p.samples<2 && p.trialsSinceNormal>=16 {
  if p.cooldown<2 {p.cooldown=2}
  p.trialsSinceNormal=0
 }
 if n<len(p.lengthStats){
  q:=&p.lengthStats[n]
  if q.samples==0{q.elapsed=float64(d);q.accepted=float64(verified)}else{q.elapsed=.75*q.elapsed+.25*float64(d);q.accepted=.75*q.accepted+.25*float64(verified)}
  q.samples++
 }
 p.limit=p.draftLimit()
 if verified<n {p.limit=max(2,p.limit-1)}else if p.samples>=2 && float64(d)<float64(n)*p.normalNS*.85 {p.limit=min(4,p.limit+1)}
 if p.trials>=2 && p.samples>=2 && p.trialNS>=p.savedForwards*p.normalNS*.9 {
  p.cooldown=16
  p.recoveryPending=true
  p.limit=2
 }
 // Once multiple lengths have enough samples, choose based on measured
 // saved wall time per committed token. Every eighth trial still explores.
 if p.cooldown==0 && p.samples>=2 && p.trials%8!=0 && speedEnvEnabled("LIGHTLLAMA_SPEC_LENGTH_LEARNING") {
  best,bestGain:=0,0.0
  for k:=2;k<len(p.lengthStats);k++{
   q:=p.lengthStats[k];if q.samples<3 || q.accepted<=0{continue}
   gain:=p.normalNS-q.elapsed/q.accepted
   if gain>bestGain{best,bestGain=k,gain}
  }
  if best>0 && p.lengthStats[p.limit].samples>=3 {p.limit=best}
 }
 if p.probing {
  p.probing=false
  if verified==0 || (p.samples>=2 && float64(d)>=float64(verified)*p.normalNS*.9) {
   p.probeFailures=min(3,p.probeFailures+1)
   p.cooldown=16<<p.probeFailures;p.recoveryPending=true;p.limit=2
  }else{p.probeFailures=0;p.cooldown=0;p.recoveryPending=false;p.trials=0}
 }
}

// A short history match is eligible only when the exact, already sampled
// next token had a consistent successor in at least three prior examples.
// The proposal is still verified by the full target, never trusted directly.
func adaptiveNgramDraft(history []int,k,next int,auto bool)[]int {
 draft,_:=adaptiveNgramDraftSource(history,k,next,auto);return draft
}
// majorityVote is Boyer-Moore candidate selection. The consensus
// thresholds below (>=75% / >=90% agreement) make any passing successor
// a strict majority, hence the unique candidate this finds; a recount
// pass then applies the exact count/agreement thresholds. Outcomes are
// identical to counting every successor in a map, without allocating
// one (or growing it to thousands of distinct successors) per token.
type majorityVote struct{ cand,count int }
func (v *majorityVote) add(x int){
 if v.count==0 {v.cand=x;v.count=1;return}
 if x==v.cand {v.count++}else{v.count--}
}
// Source 0: exact context match; 1: repeated context consensus;
// 2: weaker successor-only consensus. Keep their feedback independent.
func adaptiveNgramDraftSource(history []int,k,next int,auto bool)([]int,int) {
 if draft:=ngramDraftKnown(history,k,next);len(draft)>=2{return draft,0}
 if !auto || k<2 || len(history)<9 || !speedEnvEnabled("LIGHTLLAMA_SPEC_CONSENSUS"){return nil,0}
 prev:=history[len(history)-1]
 from:=max(0,len(history)-4096)
 var vote majorityVote
 for i:=from;i+2<len(history)-1;i++ {
  if history[i]==prev && history[i+1]==next {vote.add(history[i+2])}
 }
 total,bestCount:=0,0
 for i:=from;i+2<len(history)-1;i++ {
  if history[i]!=prev || history[i+1]!=next{continue}
  total++;if history[i+2]==vote.cand{bestCount++}
 }
 best:=vote.cand
 if bestCount<3 || bestCount*4<total*3{
  // Cold history may not contain the previous-token context. Try a
  // very conservative unigram successor only after four observations
  // and >=90% agreement. The full model must still verify it.
  if !speedEnvEnabled("LIGHTLLAMA_SPEC_SUCCESSOR"){return nil,2}
  vote=majorityVote{}
  for i:=from;i+1<len(history)-1;i++ {
   if history[i]==next {vote.add(history[i+1])}
  }
  total,bestCount=0,0
  for i:=from;i+1<len(history)-1;i++ {
   if history[i]!=next{continue}
   total++;if history[i+1]==vote.cand{bestCount++}
  }
  best=vote.cand
  if bestCount<4 || bestCount*10<total*9{return nil,2}
  return []int{next,best},2
 }
 draft:=[]int{next,best}
 // Extend only from the same exact historical prefix, with at least
 // three examples and 75% agreement at every extra position.
 for len(draft)<k && len(draft)<4{
  vote=majorityVote{}
  for i:=from;i+len(draft)+1<len(history)-1;i++{
   if history[i]!=prev{continue}
   match:=true
   for j,v:=range draft{if history[i+1+j]!=v{match=false;break}}
   if match {vote.add(history[i+len(draft)+1])}
  }
  total,bestCount=0,0
  for i:=from;i+len(draft)+1<len(history)-1;i++{
   if history[i]!=prev{continue}
   match:=true
   for j,v:=range draft{if history[i+1+j]!=v{match=false;break}}
   if !match{continue}
   total++;if history[i+len(draft)+1]==vote.cand{bestCount++}
  }
  if bestCount<3 || bestCount*4<total*3{break}
  draft=append(draft,vote.cand)
 }
 return draft,1
}
