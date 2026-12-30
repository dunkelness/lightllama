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
 probeFailures int
 recoveryPending,probing bool
}
var specTrialNS,specCooldownSkips atomic.Int64
func (p *speculativeCostPolicy) observeNormal(d time.Duration) {
 if d<=0{return}
 if p.samples==0{p.normalNS=float64(d)}else{p.normalNS=.8*p.normalNS+.2*float64(d)}
 p.samples++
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
 p.trials++
 p.limit=p.draftLimit()
 if verified<n {p.limit=max(2,p.limit-1)}else if p.samples>=2 && float64(d)<float64(n)*p.normalNS*.85 {p.limit=min(4,p.limit+1)}
 if p.trials>=2 && p.samples>=2 && p.trialNS>=p.savedForwards*p.normalNS*.9 {
  p.cooldown=16
  p.recoveryPending=true
  p.limit=2
 }
 if p.probing {
  p.probing=false
  if verified==0 || (p.samples>=2 && float64(d)>=float64(verified)*p.normalNS*.9) {
   p.probeFailures=min(3,p.probeFailures+1)
   p.cooldown=16<<p.probeFailures;p.recoveryPending=true;p.limit=2
  }else{p.probeFailures=0;p.cooldown=0;p.recoveryPending=false;p.trials=0}
 }
}
