package main
import (
 "sync/atomic"
 "time"
)
type expertStageFlight struct {
 done chan struct{}
 w expertFFNWeights
 stats fetchStats
 err error
}
var stageDemandJoined,stageDemandJoinNS,stageDemandJoinTimeout atomic.Int64
// A local-only speculative read may be finishing just as the real router
// requests the expert. Share its immutable materialized weights instead of
// fetching/rebuilding three matrices again. Demand never waits indefinitely
// and a missing/failed/late speculative read falls back to the original path.
func(c *ds41ExpertCache) joinExpertStage(layer,expert int)(expertFFNWeights,fetchStats,bool){
 if c.residentLoader==nil || !speedEnvEnabled("LIGHTLLAMA_STAGE_DEMAND_JOIN"){return expertFFNWeights{},fetchStats{},false}
 c.mu.Lock();f:=c.stageFlights[[2]int{layer,expert}];c.mu.Unlock()
 if f==nil{return expertFFNWeights{},fetchStats{},false}
 started:=time.Now()
 select{
 case <-f.done:
 default:
  timer:=time.NewTimer(2*time.Millisecond)
  defer timer.Stop()
  select{case <-f.done:case <-timer.C:stageDemandJoinTimeout.Add(1);return expertFFNWeights{},fetchStats{},false}
 }
 if f.err!=nil || !f.w.shapesOK(){return expertFFNWeights{},fetchStats{},false}
 stageDemandJoined.Add(1);stageDemandJoinNS.Add(int64(time.Since(started)))
 return f.w,f.stats,true
}
