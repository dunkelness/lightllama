package main

import (
 "reflect"
 "testing"
 "time"
)

// Prefix checkpoints must match a fresh exact sequential pass through SSM,
// PLE and QSA, including after a rejected compressed attention block.
func TestQwen4SpecJournalPrefixIdentity(t *testing.T){
 t.Setenv("LIGHTLLAMA_BACKEND","cpu")
 m:=qwen4SyntheticModel(t,qwen4SyntheticInfo())
 initial:=[]int{1,2,3}
 draft:=[]int{4,5,6,7}
 for want:=1;want<len(draft);want++{
  st:=m.NewState()
  ref:=m.NewState()
  for _,tok:=range initial{
   if _,err:=m.Forward(tok,st);err!=nil{t.Fatal(err)}
   if _,err:=m.Forward(tok,ref);err!=nil{t.Fatal(err)}
  }
  base:=m.snapshotState(st,nil)
  j:=newQwen4SpecJournal(st,base,len(draft),64<<20)
  if j==nil{t.Fatal("synthetic checkpoint budget unexpectedly exhausted")}
  _,collected,err:=m.prefillBatchJournal(draft,st,false,time.Now(),true,j)
  if err!=nil || len(collected)!=len(draft){t.Fatalf("verification: %v count=%d",err,len(collected))}
  n,snap:=j.checkpoint(want)
  if n!=want||snap==nil{t.Fatalf("checkpoint %d unavailable: %d",want,n)}
  m.restoreState(st,snap)
  for _,tok:=range draft[:want]{if _,err=m.Forward(tok,ref);err!=nil{t.Fatal(err)}}
  // A different continuation tests both rollback and exact prefix reuse.
  got,err:=m.Forward(9,st);if err!=nil{t.Fatal(err)}
  expected,err:=m.Forward(9,ref);if err!=nil{t.Fatal(err)}
  if !reflect.DeepEqual(got.Logits,expected.Logits)||st.Pos!=ref.Pos{t.Fatalf("prefix %d: rollback changed output/state",want)}
 }
}
func TestQwen4SpecJournalBudgetAndIncomplete(t *testing.T){
 m:=qwen4SyntheticModel(t,qwen4SyntheticInfo())
 st:=m.NewState()
 base:=m.snapshotState(st,nil)
 if j:=newQwen4SpecJournal(st,base,4,1);j!=nil{t.Fatal("journal exceeded byte cap")}
 j:=newQwen4SpecJournal(st,base,4,64<<20)
 if j==nil{t.Fatal("journal missing")}
 if n,s:=j.checkpoint(3);n!=0||s!=nil{t.Fatal("unverified journal accepted")}
}
func TestQwen4PLEPrefillPipelineExact(t *testing.T){
 m:=qwen4SyntheticModel(t,qwen4SyntheticInfo())
 old:=qwen4PrefillChunkSize
 qwen4PrefillChunkSize=2
 defer func(){qwen4PrefillChunkSize=old}()
 t.Setenv("LIGHTLLAMA_PLE_PREFILL_OVERLAP","1")
 t.Setenv("LIGHTLLAMA_PLE_OVERLAP","1")
 t.Setenv("LIGHTLLAMA_PREFILL_AUTOTUNE","0")
 t.Setenv("LIGHTLLAMA_PREFILL_CHUNK","")
 prompt:=[]int{1,2,3,4,5,6,7}
 t.Setenv("LIGHTLLAMA_PLE_PREFILL_PIPELINE","0")
 st:=m.NewState()
 want,err:=m.prefillBatch(prompt,st,false,time.Now());if err!=nil{t.Fatal(err)}
 t.Setenv("LIGHTLLAMA_PLE_PREFILL_PIPELINE","1")
 fast:=m.NewState()
 got,err:=m.prefillBatch(prompt,fast,false,time.Now());if err!=nil{t.Fatal(err)}
 if !reflect.DeepEqual(got.Logits,want.Logits)||fast.Pos!=st.Pos{t.Fatal("pipeline changed final prefill output")}
 a,err:=m.Forward(8,fast);if err!=nil{t.Fatal(err)}
 b,err:=m.Forward(8,st);if err!=nil{t.Fatal(err)}
 if !reflect.DeepEqual(a.Logits,b.Logits){t.Fatal("pipeline changed carried state")}
}

func TestSpeculativeCostCountsExactPartial(t *testing.T){
 var p speculativeCostPolicy
 p.observeNormal(time.Second)
 p.observeNormal(time.Second)
 p.observeVerified(4,2,time.Second)
 if p.savedForwards!=2 || p.trials!=1 {t.Fatalf("partial result counted incorrectly: %+v",p)}
}

func TestQwen4SpecJournalReuse(t *testing.T){
 m:=qwen4SyntheticModel(t,qwen4SyntheticInfo())
 st:=m.NewState()
 base:=m.snapshotState(st,nil)
 j:=newQwen4SpecJournal(st,base,3,64<<20)
 if j==nil{t.Fatal("journal")}
 if _,_,err:=m.prefillBatchJournal([]int{1,2,3},st,false,time.Now(),true,j);err!=nil{t.Fatal(err)}
 n,s:=j.checkpoint(2);if n!=2||s==nil{t.Fatal("first checkpoint")}
 m.restoreState(st,s)
 // Another trial reuses allocations, not old validity or old route/state.
 base=m.snapshotState(st,base)
 j2:=newQwen4SpecJournal(st,base,3,64<<20,j)
 if j2!=j{t.Fatal("did not reuse journal")}
 if n,s=j2.checkpoint(2);n!=0||s!=nil{t.Fatal("stale verified prefix")}
 if _,_,err:=m.prefillBatchJournal([]int{4,5,6},st,false,time.Now(),true,j2);err!=nil{t.Fatal(err)}
 n,s=j2.checkpoint(1);if n!=1||s==nil{t.Fatal("second checkpoint")}
 m.restoreState(st,s)
 got,err:=m.Forward(7,st);if err!=nil{t.Fatal(err)}
 ref:=m.NewState()
 var want qwen4Step
 for _,token:=range []int{1,2,4,7}{want,err=m.Forward(token,ref);if err!=nil{t.Fatal(err)}}
 if !reflect.DeepEqual(got.Logits,want.Logits)||st.Pos!=ref.Pos{t.Fatal("reused checkpoint changed logits")}
}
