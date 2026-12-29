package main
import (
 "strings"
 "testing"
 "time"
)
func TestChatSpeedPerfReportDeltas(t *testing.T) {
 a:=perfSnapshot{gpu:telemetryGPU{Commands:10,CommandNS:1000000000},ready:4,plans:2}
 b:=perfSnapshot{gpu:telemetryGPU{Backend:"metal",Commands:15,CommandNS:3000000000},ready:6,plans:3}
 out:=formatPerfReport(&turnStats{DecodeKnown:true,DecodeTokPerS:2.5,GeneratedTokens:16,Total:8*time.Second},a,b)
 for _,want:=range []string{"decode_tok_s=2.50","backend=metal","gpu_device_s=2.000","commands=5","ready=2","plan_calls=1"} {
  if !strings.Contains(out,want) { t.Fatalf("report missing %q: %s",want,out) }
 }
}
func TestMoEExpertStagingNeverUsesDemandLoader(t *testing.T) {
 c:=newDS41ExpertCache(func(int,int)(expertFFNWeights,fetchStats,error){
  t.Error("speculation called demand loader")
  return expertFFNWeights{},fetchStats{},nil
 },1<<20)
 c.residentLoader=func(int,int)(expertFFNWeights,fetchStats,error){
  return expertFFNWeights{Gate:[]float32{1},Up:[]float32{2},Down:[]float32{3}},fetchStats{},nil
 }
 if nativeResources.level.Load()!=0 { t.Skip("memory pressure") }
 c.stagePredicted(1,[]int{2})
 deadline:=time.Now().Add(time.Second)
 for {
  c.mu.Lock(); e:=c.entries[[2]int{1,2}]; c.mu.Unlock()
  if e!=nil { break }
  if time.Now().After(deadline) { t.Fatal("stage did not complete") }
  time.Sleep(time.Millisecond)
 }
 w,_,err:=c.source()(1,2)
 if err!=nil || len(w.Gate)!=1 || w.Gate[0]!=1 {t.Fatalf("invalid staged expert: %v %v",w.Gate,err)}
 c.mu.Lock(); defer c.mu.Unlock()
 if c.stagedBytes!=0 { t.Fatal("demand did not promote staged bytes") }
}
