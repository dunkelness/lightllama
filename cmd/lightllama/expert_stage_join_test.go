package main
import "testing"
func TestExpertLookaheadDemandStageJoin(t *testing.T){
 t.Setenv("LIGHTLLAMA_STAGE_DEMAND_JOIN","1")
 calls:=0
 w:=expertFFNWeights{Gate:[]float32{1,2,3,4},Up:[]float32{1,2,3,4},Down:[]float32{1,2,3,4},Hidden:2,Inter:2}
 src:=func(int,int)(expertFFNWeights,fetchStats,error){calls++;return w,fetchStats{},nil}
 c:=newDS41ExpertCache(src,1<<20);c.residentLoader=src
 f:=&expertStageFlight{done:make(chan struct{}),w:w};close(f.done)
 c.stageFlights=map[[2]int]*expertStageFlight{{1,2}:f}
 got,_,err:=c.source()(1,2)
 if err!=nil||!got.shapesOK()||calls!=0{t.Fatalf("did not reuse stage: calls=%d err=%v",calls,err)}
 if _,_,err=c.source()(1,3);err!=nil||calls!=1{t.Fatal("ordinary miss did not fetch")}
}
