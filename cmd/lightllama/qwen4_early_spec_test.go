package main

import (
 "math/rand"
 "os"
 "path/filepath"
 "reflect"
 "testing"
 "time"
)
func TestQwen4EarlyLearnerConservativeVotes(t *testing.T){
 var l earlyDraftLearner
 s:=earlySignature(7,[]float32{-1,2,3,-4,5,6,7,-8,9})
 if _,ok:=l.predict(s);ok||l.mayPredict(s.token){t.Fatal("untrained sketch proposed token")}
 for i:=0;i<3;i++{l.observe(s,9)}
 if n,ok:=l.predict(s);!ok||n!=9||!l.mayPredict(s.token){t.Fatalf("learned %d %v",n,ok)}
 for i:=0;i<3;i++{l.observe(s,10)}
 if _,ok:=l.predict(s);ok||l.mayPredict(s.token){t.Fatal("conflicting sketch should abstain")}
}
func TestQwen4EarlySpecSharedLayersExact(t *testing.T){
 t.Setenv("LIGHTLLAMA_BACKEND","cpu")
 t.Setenv("LIGHTLLAMA_SPEC_EARLY_LAYER","1")
 t.Setenv("LIGHTLLAMA_SPEC_EARLY_HEAD","0")
 t.Setenv("LIGHTLLAMA_SPEC_CHECKPOINT_MB","64")
 for _,match:=range []bool{true,false}{
  m:=qwen4SyntheticModel(t,qwen4SyntheticInfo())
  st,ref:=m.NewState(),m.NewState()
  prompt:=[]int{1,2,3}
  for _,tok:=range prompt{
   if _,err:=m.Forward(tok,st);err!=nil{t.Fatal(err)}
   if _,err:=m.Forward(tok,ref);err!=nil{t.Fatal(err)}
  }
  cfg:=SamplerConfig{Temperature:0,RepeatPenalty:1}
  rng:=rand.New(rand.NewSource(1))
  first:=4
  a,err:=m.Forward(first,ref);if err!=nil{t.Fatal(err)}
  target:=sampleLogits(a.Logits,cfg,append(append([]int(nil),prompt...),first),rng)
  candidate:=target;if !match{candidate=(target+1)%m.Cfg.Vocab}
  for i:=0;i<3;i++{m.earlyLearner.observe(a.Early,candidate)}
  base:=m.snapshotState(st,nil)
  got,step,_,drafted:=m.tryEarlySpec(st,base,first,prompt,cfg,map[int]bool{},rng,1)
  if drafted!=2{t.Fatalf("expected a learned two-token proposal, drafted=%d sequence=%v",drafted,got)}
  if match{
   if !reflect.DeepEqual(got,[]int{first,target}){t.Fatalf("exact accepted draft %v",got)}
   a,err=m.Forward(target,ref);if err!=nil{t.Fatal(err)}
  }else if !reflect.DeepEqual(got,[]int{first}){t.Fatalf("rejected token escaped: %v",got)}
  if !reflect.DeepEqual(step.Logits,a.Logits)||st.Pos!=ref.Pos{t.Fatal("shared verification differs from full forward")}
  b,err:=m.Forward(8,st);if err!=nil{t.Fatal(err)}
  c,err:=m.Forward(8,ref);if err!=nil{t.Fatal(err)}
  if !reflect.DeepEqual(b.Logits,c.Logits){t.Fatal("reused state changed following token")}
 }
}

func TestQwen4PLEPrefillJoinChangedChunkExact(t *testing.T){
 m:=qwen4SyntheticModel(t,qwen4SyntheticInfo())
 prev:=[]int{1,2}
 tokens:=[]int{3,4,5,6}
 want,err:=m.pleBatchEmbeddingsCached(tokens,prev,nil);if err!=nil{t.Fatal(err)}
 for _,n:=range []int{2,4,5}{
  seq:=append(append([]int(nil),tokens...),7)
  partial,err:=m.pleBatchEmbeddingsCached(seq[:n],prev,nil);if err!=nil{t.Fatal(err)}
  got,err:=m.joinPLEPrefill(tokens,prev,n,pleBatchResult{embs:partial},nil)
  if err!=nil||!reflect.DeepEqual(got,want){t.Fatalf("planned=%d changed exact PLE rows: %v",n,err)}
 }
}

func TestQwen4EarlyLearnerPersistentAndBounded(t *testing.T) {
 path:=filepath.Join(t.TempDir(),"draft.bin")
 s:=earlySignature(7,[]float32{-1,2,3,-4,5,6,7,-8,9})
 var a,b earlyDraftLearner
 a.attachStore(path,20000)
 for i:=0;i<5;i++{a.observe(s,9)}
 a.flushStore()
 b.attachStore(path,20000)
 if n,ok:=b.predict(s);!ok||n!=9||!b.mayPredict(s.token){t.Fatalf("persisted draft %d %v",n,ok)}
 data,err:=os.ReadFile(path);if err!=nil{t.Fatal(err)}
 if b.loadStore(data[:len(data)-1],20000)||b.loadStore(data,19999){t.Fatal("accepted truncated or incompatible learner")}
 if n,ok:=b.predict(s);!ok||n!=9{t.Fatal("invalid input replaced learner")}
 for token:=100;token<10000;token++{b.observe(earlySignature(token,[]float32{1,2,3}),9)}
 if len(b.votes)>earlyDraftLimit{t.Fatal("unbounded table")}
}


func TestQwen4BatchedEarlySignaturesExact(t *testing.T){
 t.Setenv("LIGHTLLAMA_BACKEND","cpu")
 t.Setenv("LIGHTLLAMA_SPEC_EARLY_LAYER","1")
 m:=qwen4SyntheticModel(t,qwen4SyntheticInfo())
 ids:=[]int{1,2,3,4}
 _,steps,err:=m.prefillBatchCollect(ids,m.NewState(),false,time.Now(),true)
 if err!=nil||len(steps)!=len(ids){t.Fatalf("batch steps=%d err=%v",len(steps),err)}
 st:=m.NewState()
 for i,id:=range ids{
  want,err:=m.Forward(id,st);if err!=nil{t.Fatal(err)}
  if !steps[i].Early.valid||steps[i].Early!=want.Early||!reflect.DeepEqual(steps[i].Logits,want.Logits){t.Fatalf("batched early signature/target differs at %d",i)}
 }
}
