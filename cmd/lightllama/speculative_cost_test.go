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
 p.observeTrial(2,false,2*time.Second)
 for i:=0;i<32;i++ {if p.allow(){t.Fatal("failed recovery probe retried too early")}}
 if !p.allow(){t.Fatal("second recovery probe missing")}
 p.observeTrial(2,true,400*time.Millisecond)
 if !p.allow() || p.probeFailures!=0 {t.Fatal("profitable probe did not recover")}
}

func TestQwen4SpeculativeConsensus(t *testing.T){
 t.Setenv("LIGHTLLAMA_SPEC_CONSENSUS","1")
 history:=[]int{1,2,3,7, 1,2,3,8, 1,2,3,9, 1}
 d:=adaptiveNgramDraft(history,4,2,true)
 if len(d)!=2 || d[0]!=2 || d[1]!=3 {t.Fatalf("consensus: %v",d)}
 if d:=adaptiveNgramDraft(history,4,2,false);len(d)!=0{t.Fatal("forced baseline changed")}
 history=[]int{1,2,3,7,1,2,4,8,1,2,5,9,1}
 if d:=adaptiveNgramDraft(history,4,2,true);len(d)!=0{t.Fatal("ambiguous prediction")}
}

func TestQwen4SpeculativeLongConsensus(t *testing.T){
 t.Setenv("LIGHTLLAMA_SPEC_CONSENSUS","1")
 history:=[]int{1,2,3,4,5,7,1,2,3,4,5,8,1,2,3,4,5,9,1}
 draft:=adaptiveNgramDraft(history,4,2,true)
 if len(draft)!=4 || draft[0]!=2 || draft[3]!=5{t.Fatal(draft)}
}
func TestQwen4SpeculativeLengthLearning(t *testing.T){
 t.Setenv("LIGHTLLAMA_SPEC_LENGTH_LEARNING","1")
 var p speculativeCostPolicy
 p.observeNormal(time.Second);p.observeNormal(time.Second)
 for i:=0;i<5;i++{p.observeVerified(2,2,200*time.Millisecond)}
 for i:=0;i<5;i++{p.observeVerified(4,4,1400*time.Millisecond)}
 p.limit=4
 p.observeVerified(4,4,1400*time.Millisecond)
 if p.draftLimit()!=2{t.Fatal("did not prefer cheaper exact tokens",p)}
}

func TestQwen4SpeculativeSuccessor(t *testing.T){
 t.Setenv("LIGHTLLAMA_SPEC_SUCCESSOR","1")
 history:=[]int{9,2,3,7,8,2,3,7,6,2,3,7,5,2,3,7,1}
 draft:=adaptiveNgramDraft(history,4,2,true)
 if len(draft)!=2 || draft[0]!=2 || draft[1]!=3{t.Fatal(draft)}
 history[14]=4
 if draft:=adaptiveNgramDraft(history,4,2,true);len(draft)!=0{t.Fatal("ambiguous successor",draft)}
 t.Setenv("LIGHTLLAMA_SPEC_SUCCESSOR","0")
 history[14]=3
 if draft:=adaptiveNgramDraft(history,4,2,true);len(draft)!=0{t.Fatal("disabled successor",draft)}
}

func TestQwen4SpeculativeDraftSources(t *testing.T){
 t.Setenv("LIGHTLLAMA_SPEC_CONSENSUS","1");t.Setenv("LIGHTLLAMA_SPEC_SUCCESSOR","1")
 context:=[]int{1,2,3,4,9,1,2}
 if d,s:=adaptiveNgramDraftSource(context,2,3,true);len(d)!=2||s!=0{t.Fatal("context",d,s)}
 consensus:=[]int{1,2,3,7,1,2,3,8,1,2,3,9,1}
 if d,s:=adaptiveNgramDraftSource(consensus,2,2,true);len(d)!=2||s!=1{t.Fatal("consensus",d,s)}
 successor:=[]int{9,2,3,7,8,2,3,7,6,2,3,7,5,2,3,7,1}
 if d,s:=adaptiveNgramDraftSource(successor,2,2,true);len(d)!=2||s!=2{t.Fatal("successor",d,s)}
}

// A/B auto-off needs a normal baseline. Accepted speculative rounds
// emit tokens without a normal forward, so without a calibration
// pause a losing policy can run forever with samples<2 and the
// cost comparison never fires.
func TestQwen4SpeculativeCalibrationPause(t *testing.T){
 var p speculativeCostPolicy
 p.observeNormal(time.Second) // one baseline sample only
 for i:=0;i<16;i++{
  if !p.allow(){t.Fatalf("trial %d blocked before calibration bound",i)}
  p.observeVerified(2,1,2*time.Second) // losing: 2s per committed token
 }
 if p.allow(){t.Fatal("no calibration pause: losing speculation never A/B-judged")}
 // Caller emits normally during cooldown, producing baseline samples.
 p.observeNormal(time.Second)
 if p.allow(){t.Fatal("calibration pause shorter than 2 tokens")}
 p.observeNormal(time.Second)
 if !p.allow(){t.Fatal("speculation did not resume after calibration")}
 // Now judged: repeated losing trials must auto-off.
 for i:=0;i<4;i++{p.observeVerified(2,1,2*time.Second)}
 if p.allow(){t.Fatal("losing speculation not auto-off after baseline")}
}

func BenchmarkAdaptiveNgramConsensus4096(b *testing.B){
 b.Setenv("LIGHTLLAMA_SPEC_CONSENSUS","1");b.Setenv("LIGHTLLAMA_SPEC_SUCCESSOR","1")
 // (9,2)->3 consensus with a unique preceding context each time, so
 // the exact-context draft misses and the consensus scan runs.
 history:=make([]int,0,4098)
 for i:=0;i<1024;i++{history=append(history,1000+i,9,2,3)}
 history=append(history,999999,9)
 b.ReportAllocs();b.ResetTimer()
 for i:=0;i<b.N;i++{
  if d:=adaptiveNgramDraft(history,4,2,true);len(d)<2{b.Fatal(d)}
 }
}
