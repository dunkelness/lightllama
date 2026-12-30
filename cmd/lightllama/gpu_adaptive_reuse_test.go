package main
import (
 "testing"
 "time"
 "github.com/dunkelness/lightllama/internal/gpu"
)
func TestGPUResidentSpecHeadMulti(t *testing.T){
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1")
 f:=&fakeMultiBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()}}
 d,_:=newGPUDispatcher(f,"head multi",1,16<<20)
 q,x:=testQ4KMatrix(t,64,512,811)
 q.gpuIdentity=gpuWeightIdentity{123,-1,0,0}
 serial:=make([]float32,64)
 if !d.tryMatVec(q,x,serial){t.Fatal("warm head")}
 xs:=[][]float32{x,append([]float32(nil),x...)}
 xs[1][1]+=1
 out,ok:=d.tryResidentHeadMulti(123,q.typ,512,64,[]rowRange{{0,64}},xs)
 if !ok||!sameFloatBits(out[0],serial){t.Fatal("resident head")}
 before:=f.uploads
 if out,ok:=d.tryResidentHeadMulti(123,q.typ,512,64,[]rowRange{{0,64}},xs);!ok||!sameFloatBits(out[0],serial)||f.uploads!=before{t.Fatal("head reloaded")}
 if _,ok:=d.tryResidentHeadMulti(124,q.typ,512,64,[]rowRange{{0,64}},xs);ok{t.Fatal("wrong namespace")}
}
func TestGPUResidentPrefillExpertReuse(t *testing.T){
 t.Setenv("LIGHTLLAMA_METAL_STABLE_WEIGHTS","1")
 f:=&fakeMultiFFNBackend{fakeGroupedBackend:&fakeGroupedBackend{fakeResidentBackend:&fakeResidentBackend{Reference:gpu.NewReference()},inter:256}}
 d,_:=newGPUDispatcher(f,"expert multi",1,16<<20)
 g,x:=testQ4KMatrix(t,256,512,901);u,_:=testQ4KMatrix(t,256,512,902);down,_:=testQ4KMatrix(t,512,256,903)
 for i,q:=range []*quantMatrix{g,u,down}{q.gpuTransient=true;q.gpuIdentity=gpuWeightIdentity{111,2,7,i}}
 xs:=[][]float32{x,append([]float32(nil),x...)};xs[1][0]+=1
 want,ok:=d.tryMultiFFN(g,u,down,xs);if !ok{t.Fatal("warm")}
 got,ok:=d.runResidentPrefillExpert(111,2,7,xs);if !ok||f.uploads!=3{t.Fatal("resident path reloaded weights")}
 for i:=range want{if !sameFloatBits(got[i],want[i]){t.Fatal("different batch results")}}
 single,ok:=d.runResidentPrefillExpert(111,2,7,xs[:1]);if !ok || len(single)!=1 || f.uploads!=3 {t.Fatal("singleton reused resident weights incorrectly")}
 for i,v:=range want[0] {if diff:=single[0][i]-v;diff>0.001||diff< -0.001 {t.Fatalf("singleton differs: %g",diff)}}
 f.failMulti=true
 if got,ok:=d.runResidentPrefillExpert(111,2,7,xs);ok||got!=nil{t.Fatal("accepted failed batch")}
}
func TestGPUExpertHeatAndCoalesce(t *testing.T){
 t.Setenv("LIGHTLLAMA_METAL_EXPERT_HEAT","1");t.Setenv("LIGHTLLAMA_METAL_ADAPTIVE_COALESCE","1");t.Setenv("LIGHTLLAMA_METAL_MOE_COALESCE_US","")
 f:=&fakeResidentBackend{Reference:gpu.NewReference()}
 d,_:=newGPUDispatcher(f,"heat",1,16<<20)
 for i:=0;i<5;i++{d.observeExpertHeat(42,1,[][]ExpertChoice{{{Expert:3}}})}
 if d.expertHeatScoreLocked(gpuWeightIdentity{42,1,3,2})!=5{t.Fatal("did not learn")}
 for i:=0;i<48;i++{d.observeExpertHeat(42,1,[][]ExpertChoice{{{Expert:4}}})}
 if d.expertHeatScoreLocked(gpuWeightIdentity{42,1,3,0})!=0{t.Fatal("did not decay")}
 d.commands.Store(1000);d.commandWallNS.Store(int64(800*time.Millisecond))
 if got:=adaptiveMoECoalesceUS(d);got!=400{t.Fatalf("coalesce=%d",got)}
}
