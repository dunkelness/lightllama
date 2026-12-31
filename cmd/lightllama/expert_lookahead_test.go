package main
import (
 "reflect"
 "testing"
 "time"
)
func TestMoELookaheadLearnsDirectRoutes(t *testing.T) {
 p:=newExpertLookahead(8,32,4)
 far:=[5]bool{}
 for iteration:=0;iteration<100;iteration++ {
  f:=&expertLookaheadFrame{}
  for layer:=0;layer<8;layer++ {
   // Each input position follows a different deterministic route.
   choices:=[][]ExpertChoice{{{Expert:layer+1}},{{Expert:layer+17}}}
   plans:=p.observe(f,layer,choices,true)
   for _,plan:=range plans {
    if plan.target!=layer+plan.distance || plan.target>=8 {t.Fatalf("invalid forecast %+v",plan)}
    for _,id:=range plan.ids {if id!=plan.target+1 && id!=plan.target+17 {t.Fatalf("unlearned target %+v",plan)}}
    far[plan.distance]=true
   }
  }
 }
 for d:=2;d<=4;d++ {if !far[d] {t.Fatalf("distance %d never enabled: %+v",d,p.quality[d])}}
}
func TestMoELookaheadNeverLearnsFromForecasts(t *testing.T) {
 p:=newExpertLookahead(8,32,4)
 for i:=0;i<100;i++ {p.observe(&expertLookaheadFrame{},0,[][]ExpertChoice{{{Expert:1}}},true)}
 if len(p.rows)!=0 {t.Fatal("learned without an observed target")}
 f:=&expertLookaheadFrame{}
 p.observe(f,0,[][]ExpertChoice{{{Expert:1}}},false)
 if plans:=p.observe(f,2,[][]ExpertChoice{{{Expert:7}}},false);len(plans)>0 {t.Fatal("prefetch disabled")}
 r:=p.rows[[3]int{0,2,1}]
 if r==nil || r.n!=1 || r.hits[7]!=1 {t.Fatal("missing observed direct transition")}
}
func TestMoEStageDiscardAndColdVictim(t *testing.T) {
 c:=newDS41ExpertCache(nil,1024)
 c.residentLoader=func(int,int)(expertFFNWeights,fetchStats,error){return expertFFNWeights{},fetchStats{},nil}
 mk:=func(staged bool,last uint64,demands uint16)*ds41ExpertEntry {
  e:=&ds41ExpertEntry{staged:staged,bytes:16,lastUse:last,demands:demands,ready:make(chan struct{})};close(e.ready);return e
 }
 c.clock=1000
 c.entries[[2]int{1,1}]=mk(true,990,0)
 c.entries[[2]int{1,2}]=mk(true,990,0)
 c.entries[[2]int{2,1}]=mk(false,990,4)
 c.entries[[2]int{2,2}]=mk(false,10,1)
 c.bytes=64;c.stagedBytes=32;c.stageKeys=map[int]map[int]bool{1:{1:true,2:true}}
 c.finishSpeculation(1,[][]ExpertChoice{{{Expert:1}}})
 if c.entries[[2]int{1,2}]!=nil || c.entries[[2]int{1,1}]==nil || c.stagedBytes!=16 {t.Fatal("incorrect speculative eviction")}
 key,victim:=c.stageVictimLocked(16)
 if victim==nil || key!=([2]int{2,2}) {t.Fatal("cold expert not selected")}
 t.Setenv("LIGHTLLAMA_STAGE_PROBE","1")
 c.stageUsed,c.stageLost,c.stageGateCalls=5,95,16
 if _,victim:=c.stageVictimLocked(16);victim!=nil {t.Fatal("low-utility prefetch must preserve confirmed weights")}
 c.stageGateCalls=128
 if _,victim:=c.stageVictimLocked(16);victim==nil {t.Fatal("periodic recovery probe must remain possible")}
}
func TestMoEPrefillPipelineSameOutput(t *testing.T) {
 xs:=[][]float32{{1,2},{2,3},{3,4},{4,5},{5,6}}
 logits:=[][]float32{{8,0,0,0},{0,8,0,0},{0,0,8,0},{0,0,0,8},{8,0,0,0}}
 src:=func(layer,expert int)(expertFFNWeights,fetchStats,error){
  m:=[]float32{float32(expert+1),0,0,1}
  return expertFFNWeights{Gate:m,Up:m,Down:m,Hidden:2,Inter:2},fetchStats{Bytes:48},nil
 }
 t.Setenv("LIGHTLLAMA_PREFILL_PIPELINE","0")
 a,ar,as,err:=moeForwardLogitsBatch(xs,logits,1,0,routerConfig{},src)
 if err!=nil {t.Fatal(err)}
 t.Setenv("LIGHTLLAMA_PREFILL_PIPELINE","1")
 b,br,bs,err:=moeForwardLogitsBatch(xs,logits,1,0,routerConfig{},src)
 if err!=nil {t.Fatal(err)}
 if !reflect.DeepEqual(a,b) || !reflect.DeepEqual(ar,br) || as!=bs {t.Fatalf("different pipeline result: %v vs %v",a,b)}
}

func TestMoERoutePlanOverlapOrder(t *testing.T) {
 var f expertLookaheadFrame
 started,release:=make(chan struct{}),make(chan struct{})
 var order []int
 f.startRoutePlan(func(){close(started);<-release;order=append(order,1)})
 <-started // forward is free to do attention while plan 1 is blocked
 close(release)
 f.startRoutePlan(func(){order=append(order,2)})
 f.waitRoutePlan()
 if !reflect.DeepEqual(order,[]int{1,2}) || f.planDone!=nil {t.Fatalf("route plan order/drain: %v",order)}
}

func TestMoERoutePlanQueueDoesNotBlockSecondLayer(t *testing.T) {
 t.Setenv("LIGHTLLAMA_ROUTE_PLAN_QUEUE","1")
 var f expertLookaheadFrame
 started,release:=make(chan struct{}),make(chan struct{})
 second:=make(chan struct{})
 f.startRoutePlan(func(){close(started);<-release})
 <-started
 f.startRoutePlan(func(){close(second)})
 select {case <-second: t.Fatal("second plan ran out of order");default:}
 if len(f.planPending)!=2 {t.Fatal("expected a bounded two-plan queue")}
 close(release)
 f.waitRoutePlan()
 select {case <-second: default:t.Fatal("second plan not drained")}
 if len(f.planPending)!=0 || f.planDone!=nil {t.Fatal("queue not drained")}
}

func TestMoEWarmPlanHysteresis(t *testing.T) {
 var p warmIndexPlanState
 if p.fast(0,0,1,0) {t.Fatal("cold plan")}
 for i:=1;i<=64;i++ {p.fast(int64(i*8),0,1,0)}
 if !p.fast(520,0,1,0) {t.Fatal("warm plan not enabled")}
 if p.fast(528,0,0,0) {t.Fatal("periodic full prediction skipped")}
 if p.fast(529,12,1,0) {t.Fatal("miss burst must resume full planning")}
 if p.fast(0,0,1,0) {t.Fatal("reset must be cold")}
}

func TestMoERoutePlanDeadline(t *testing.T) {
 t.Setenv("LIGHTLLAMA_ROUTE_PLAN_DEADLINE","1")
 var frame expertLookaheadFrame
 frame.noteRouted(1)
 if frame.nextRoutePassed(1) {t.Fatal("next route has not run")}
 frame.noteRouted(2)
 if !frame.nextRoutePassed(1) || frame.nextRoutePassed(2) {t.Fatal("wrong layer deadline")}
 t.Setenv("LIGHTLLAMA_ROUTE_PLAN_DEADLINE","0")
 if frame.nextRoutePassed(1) {t.Fatal("deadline kill switch ignored")}
}

func TestExpertLookaheadPrefetchDeadlineBudget(t *testing.T) {
 const capBytes=int64(24<<20)
 if got:=deadlinePrefetchBytes(capBytes,100_000_000,0,0);got!=capBytes {t.Fatal("cold EWMA",got)}
 if got:=deadlinePrefetchBytes(capBytes,0,10<<20,0);got!=0 {t.Fatal("already late",got)}
 idle:=deadlinePrefetchBytes(capBytes,100_000_000,10<<20,0)
 busy:=deadlinePrefetchBytes(capBytes,100_000_000,10<<20,3)
 if idle<=busy || busy<=0 || idle>=capBytes {t.Fatalf("bad deadline adaptation: %d / %d",idle,busy)}
 if got:=deadlinePrefetchBytes(capBytes,1_000_000_000,1<<30,0);got!=capBytes {t.Fatal("hard cap",got)}
}

func TestExpertLookaheadAdaptiveStageProbeRecoversAndHasKillSwitch(t *testing.T) {
 t.Setenv("LIGHTLLAMA_STAGE_PROBE","1")
 c:=newDS41ExpertCache(nil,1024)
 if !c.stageProbeAllowedLocked() {t.Fatal("cold probe rejected")}
 c.stageLost=100;c.stageUsed=1;c.stageGateCalls=0
 allowed:=0
 for i:=0;i<32;i++ {if c.stageProbeAllowedLocked(){allowed++}}
 if allowed!=2 {t.Fatalf("low utility must allow occasional probes, got %d",allowed)}
 c.stageUsed=80
 if !c.stageProbeAllowedLocked() {t.Fatal("useful staging not restored")}
 t.Setenv("LIGHTLLAMA_STAGE_PROBE","0")
 c.stageUsed=0
 if !c.stageProbeAllowedLocked() {t.Fatal("kill switch ignored")}
}

func TestMoELookaheadSparseScoringAndDecay(t *testing.T) {
 p:=newExpertLookahead(8,256,4)
 for i:=0;i<32;i++ {p.train(0,2,[][]int{{1}},[][]int{{7,129,255}})}
 got:=p.forecast(0,2,[][]int{{1}})
 if !reflect.DeepEqual(got,[]int{7,129,255}) {t.Fatalf("sparse IDs=%v",got)}
 r:=p.rows[[3]int{0,2,1}]
 r.n=2048;r.hits[7]=1;r.rebuildActive()
 p.train(0,2,[][]int{{1}},[][]int{{129}})
 if r.hits[7]!=0 || r.active[0]&(1<<7)!=0 {t.Fatal("decayed zero remained active")}
 for j,h:=range r.hits {if (h!=0)!=(r.active[j/64]&(uint64(1)<<uint(j%64))!=0){t.Fatalf("stale mask %d",j)}}
}

func TestMoELookaheadSkipsAlreadyRoutedTarget(t *testing.T){
 t.Setenv("LIGHTLLAMA_ROUTE_PLAN_DEADLINE","1")
 p:=newExpertLookahead(8,32,4)
 for i:=0;i<100;i++{
  f:=&expertLookaheadFrame{}
  for layer:=0;layer<8;layer++{p.observe(f,layer,[][]ExpertChoice{{{Expert:layer+1}}},true)}
 }
 f:=&expertLookaheadFrame{}
 f.noteRouted(2)
 plans:=p.observe(f,0,[][]ExpertChoice{{{Expert:1}}},true)
 if len(plans)==0{t.Fatal("lost all useful distant plans")}
 for _,plan:=range plans{if plan.target<=2{t.Fatalf("stale plan %+v",plan)}}
 if len(f.pending[2])==0{t.Fatal("lost shadow feedback")}
}

func TestMoELookaheadExpiredDeadlineSkipsQuota(t *testing.T){
 t.Setenv("LIGHTLLAMA_ROUTE_PLAN_DEADLINE","1")
 p:=newExpertLookahead(8,32,4)
 for i:=0;i<100;i++{
  f:=&expertLookaheadFrame{}
  for layer:=0;layer<8;layer++{p.observe(f,layer,[][]ExpertChoice{{{Expert:layer+1}}},true)}
 }
 p.layerNSDecode=float64(time.Millisecond)
 f:=&expertLookaheadFrame{}
 f.routeTime[0].Store(time.Now().Add(-time.Second).UnixNano())
 f.latestRouted.Store(1)
 if plans:=p.observe(f,0,[][]ExpertChoice{{{Expert:1}}},true);len(plans)!=0{t.Fatalf("expired plans: %+v",plans)}
 if len(f.scheduled)!=0||len(f.pending)==0{t.Fatal("expired plan consumed quota or lost shadow feedback")}
}
