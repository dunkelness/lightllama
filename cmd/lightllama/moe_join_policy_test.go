package main
import("testing";"time")
func TestGPUMoEJoinPolicy(t *testing.T){
 var p moeJoinPolicy
 for i:=0;i<32;i++{if !p.allow(){t.Fatal("initial warmup")};p.observe(time.Millisecond,false)}
 for i:=0;i<128;i++{if p.allow(){t.Fatal("wasteful join not paused")}}
 for i:=0;i<64;i++{if !p.allow(){t.Fatal("profitable join paused")};p.observe(20*time.Microsecond,true)}
}
