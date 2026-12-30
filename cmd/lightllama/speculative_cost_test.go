package main
import ("testing";"time")
func TestQwen4SpeculativeCost(t *testing.T){
 var p speculativeCostPolicy
 p.observeNormal(time.Second);p.observeNormal(time.Second)
 p.observeTrial(2,true,400*time.Millisecond);p.observeTrial(3,true,500*time.Millisecond)
 if !p.allow() || p.draftLimit()!=4 {t.Fatalf("beneficial: %+v",p)}
 for i:=0;i<6;i++ {p.observeTrial(2,false,2*time.Second)}
 for i:=0;i<16;i++ {if p.allow(){t.Fatal("unprofitable trial allowed")}}
 if !p.allow(){t.Fatal("no recovery probe")}
}
