package main

import (
 "fmt"
 "math/rand"
 "os"
 "strconv"
 "sync"
 "sync/atomic"
)

// Experimental shared-compute early exit. Only greedy target verification
// may accept an emitted token. A proposal is never an answer.
var earlySpecTrials,earlySpecDrafted,earlySpecAccepted,earlySpecReusedLayers,earlySpecLearned,earlySpecHead atomic.Int64
var earlyDraftObservations,earlyDraftNoCandidate atomic.Int64
var cheapSpecTrials,cheapSpecAccepted,learnedSpecTrials,learnedSpecAccepted,contextSpecTrials,contextSpecAccepted atomic.Int64

func qwen4EarlyExit(layers int)int{
 raw:=os.Getenv("LIGHTLLAMA_SPEC_EARLY_LAYER")
 if (raw=="" || raw=="auto") && layers>=2{return max(1,layers/2)}
 n,err:=strconv.Atoi(raw);if err!=nil||n<1||n>=layers{return 0};return n
}

func earlySplitEnabled()bool{
 if raw:=os.Getenv("LIGHTLLAMA_SPEC_EARLY_SPLIT");raw!=""{return speedEnvEnabled("LIGHTLLAMA_SPEC_EARLY_SPLIT")}
 return os.Getenv("LIGHTLLAMA_SPEC_EARLY_LAYER")!=""||os.Getenv("LIGHTLLAMA_SPEC_EARLY_HEAD")=="1"
}

// A small contextual sketch, not a cached activation or a replacement for
// the target router. Train only from exact greedy target outcomes.
type earlyDraftSignature struct{ token int; bands [3]uint8; valid bool }
type earlyDraftKey struct{token,band int; bits uint8}
type earlyDraftVote struct{candidate,total,margin int}
const earlyDraftLimit = 8192
type earlyDraftLearner struct {
 mu sync.Mutex
 votes map[earlyDraftKey]earlyDraftVote
 tokenKeys map[int][]earlyDraftKey
 eligible map[int]int // count of sufficiently confident signatures per token
 storeMu sync.Mutex
 storePath string
 storeVocab int
 dirty uint64
}
func earlySignature(token int,x []float32)earlyDraftSignature{
 s:=earlyDraftSignature{token:token,valid:len(x)>0}
 for band:=range s.bands{
  for b:=0;b<8;b++{
   if len(x)>0 && x[((band*8+b)*7919+37)%len(x)]>=0{s.bands[band]|=1<<b}
  }
 }
 return s
}
func earlyVoteEligible(v earlyDraftVote) bool {
 return v.total>=3&&v.margin>=2&&v.margin*2>=v.total
}
func(l *earlyDraftLearner) rebuildEligibleLocked(){
 l.eligible=make(map[int]int)
 l.tokenKeys=make(map[int][]earlyDraftKey)
 for k,v:=range l.votes{l.tokenKeys[k.token]=append(l.tokenKeys[k.token],k);if earlyVoteEligible(v){l.eligible[k.token]++}}
}
func(l *earlyDraftLearner) mayPredict(token int)bool{
 l.mu.Lock();defer l.mu.Unlock()
 ok:=l.eligible[token]>=2
 if !ok{earlyDraftNoCandidate.Add(1)}
 return ok
}
func(l *earlyDraftLearner) observe(s earlyDraftSignature,next int){
 if !s.valid||next<0{return}
 l.mu.Lock();defer l.mu.Unlock()
 if l.votes==nil{l.votes=make(map[earlyDraftKey]earlyDraftVote)}
 if l.eligible==nil{l.rebuildEligibleLocked()}
 // Age out weak entries first; do not throw away the whole learned
 // table when a high-diversity coding task fills it.
 if len(l.votes)+3>earlyDraftLimit{
  target:=earlyDraftLimit-1024
  for k,v:=range l.votes{if v.total<3||v.margin*2<v.total{delete(l.votes,k);if len(l.votes)<=target{break}}}
  for k:=range l.votes{if len(l.votes)<=target{break};delete(l.votes,k)}
  l.rebuildEligibleLocked()
 }
 l.dirty++
 earlyDraftObservations.Add(1)
 for b,bits:=range s.bands{
  key:=earlyDraftKey{s.token,b,bits};v,exists:=l.votes[key]
  if !exists{l.tokenKeys[s.token]=append(l.tokenKeys[s.token],key)}
  wasEligible:=earlyVoteEligible(v)
  if v.total>=255{v.total/=2;v.margin/=2}
  v.total++
  if v.margin==0{v.candidate=next;v.margin=1}else if v.candidate==next{v.margin++}else{v.margin--}
  l.votes[key]=v
  if now:=earlyVoteEligible(v);now!=wasEligible{if now{l.eligible[s.token]++}else{l.eligible[s.token]--;if l.eligible[s.token]==0{delete(l.eligible,s.token)}}}
 }
}
// A cheap proposal needs agreement across two distinct signature bands.
// No hidden-state evaluation is necessary; the full target verifies it.
func(l *earlyDraftLearner) cheapDraft(next,k int)[]int{
 if k<2{return nil}
 l.mu.Lock();defer l.mu.Unlock()
 out:=[4]int{next};n:=1
 for n<min(k,len(out)){
  candidate:=-1;var bands uint8
  for _,key:=range l.tokenKeys[out[n-1]]{
   v:=l.votes[key]
   if v.margin==0{continue}
   if candidate>=0&&v.candidate!=candidate{if n<2{return nil};return out[:n]}
   candidate=v.candidate
   if v.total>=3&&v.margin==v.total{bands|=1<<key.band}
  }
  if candidate<0||bands&(bands-1)==0{break}
  repeated:=false;for _,id:=range out[:n]{if id==candidate{repeated=true;break}}
  if repeated{break}
  out[n]=candidate;n++
 }
 if n<2{return nil};return out[:n]
}

func(l *earlyDraftLearner) predict(s earlyDraftSignature)(int,bool){
 if !s.valid{return 0,false}
 l.mu.Lock();defer l.mu.Unlock()
 var candidates [3]int;var eligible [3]bool
 for b,bits:=range s.bands{
  v:=l.votes[earlyDraftKey{s.token,b,bits}]
  if earlyVoteEligible(v){eligible[b]=true;candidates[b]=v.candidate}
 }
 for i:=range candidates{if eligible[i]{for j:=i+1;j<len(candidates);j++{if eligible[j]&&candidates[i]==candidates[j]{return candidates[i],true}}}}
 return 0,false
}

func(m *qwen4Model) earlyEmbed(token int)([]float32,error){
 row,err:=m.src.embedRow(token);if err!=nil{return nil,err}
 if len(row)!=m.Cfg.Hidden{return nil,fmt.Errorf("early embedding width mismatch")}
 x:=make([]float32,m.Cfg.hcDim())
 for i:=0;i<m.Cfg.HC;i++{copy(x[i*m.Cfg.Hidden:(i+1)*m.Cfg.Hidden],row)}
 return x,nil
}
func(m *qwen4Model) earlyPrev(prev,tokens []int)[]int{
 out:=append([]int(nil),prev...)
 if m.Cfg.PLE!=nil{out=append(out,tokens...);if keep:=m.Cfg.PLE.NGram-1;len(out)>keep{out=out[len(out)-keep:]}}
 return out
}

// Run only the requested layer range on the exact residuals left by the
// preceding range. Positions are explicit: the shared state's Pos is not
// advanced until all layers for all candidates have been evaluated.
func(m *qwen4Model) earlyLayers(st *qwen4State,ids,prev []int,residuals [][]float32,choices [][][]ExpertChoice,start,end,pos,offset int,j *qwen4SpecJournal)(stats fetchStats,err error){
 cfg:=m.Cfg
 // Exact PLE rows are independent of trunk arithmetic. Preload only
 // when the layer range has useful compute before the PLE join.
 var pleFuture chan pleBatchResult
 if cfg.PLE!=nil&&cfg.PLE.Layer>start&&cfg.PLE.Layer<end&&nativeResources.level.Load()==0&&speedEnvEnabled("LIGHTLLAMA_PLE_OVERLAP"){
  pleFuture=make(chan pleBatchResult,1)
  ch:=pleFuture
  go func(){embs,e:=m.pleBatchEmbeddings(ids,prev);ch<-pleBatchResult{embs,e}}()
 }
 defer func(){if pleFuture!=nil{<-pleFuture}}()
 for layer:=start;layer<end;layer++{
  telemetrySetLayer(layer,cfg.Layers)
  m.prefetchLayer(layer+1)
  name:=fmt.Sprintf("blk.%d.",layer)
  if cfg.PLE!=nil&&cfg.PLE.Layer==layer{
   w,e:=m.loadPLE(layer);if e!=nil{return stats,e}
   var embs [][]float32
   if pleFuture!=nil{r:=<-pleFuture;pleFuture=nil;embs,e=r.embs,r.err}else{embs,e=m.pleBatchEmbeddings(ids,prev)}
   if e!=nil{return stats,e}
   e=m.pleBatchApply(residuals,ids,embs,st.PLE,w,func(p int,state *pleState){j.capturePLE(offset+p,state)})
   if e!=nil{return stats,e}
  }
  attn,e:=m.loadHC(name+"hc_attn",true);if e!=nil{return stats,e}
  mixed,inject,e:=m.hcMixBatch(residuals,attn);if e!=nil{return stats,e}
  var branch [][]float32
  if cfg.Recurrent[layer]{
   w,e:=m.loadSSM(layer);if e!=nil{return stats,e}
   l,e:=newSSMLayer(cfg.SSM,w);if e!=nil{return stats,e}
   branch,e=l.StepBatch(mixed,st.SSM[layer],func(p int,state *ssmState){j.captureSSM(layer,offset+p,state)})
   if e!=nil{return stats,e}
  }else{
   positions:=make([]int,len(ids));for p:=range positions{positions[p]=pos+p}
   w,e:=m.loadQSA(layer);if e!=nil{return stats,e}
   branch,e=m.qsaBatch(layer,mixed,positions,st.QSA[layer],w);if e!=nil{return stats,e}
  }
  for p:=range ids{if e=m.hcCombine(residuals[p],branch[p],inject[p]);e!=nil{return stats,e}}
  ffn,e:=m.loadHC(name+"hc_ffn",true);if e!=nil{return stats,e}
  mixed,inject,e=m.hcMixBatch(residuals,ffn);if e!=nil{return stats,e}
  w,e:=m.loadMoE(layer);if e!=nil{return stats,e}
  branch,routed,fs,e:=m.moeBatchMode(layer,mixed,w,false)
  stats.add(fs);if e!=nil{return stats,e}
  for p:=range ids{
   choices[p][layer]=routed[p]
   if e=m.hcCombine(residuals[p],branch[p],inject[p]);e!=nil{return stats,e}
  }
 }
 return stats,nil
}

// Verify a two-token proposal. The first token is known from the full
// target. Its early layers and the candidate's early layers are evaluated
// once each; remaining layers are batched. The journal captures the
// exact first-token recurrent state, so a mismatch does not redo it.
func(m *qwen4Model) tryEarlySpec(st *qwen4State,base *qwen4StateSnapshot,first int,history []int,cfg SamplerConfig,eos map[int]bool,rng *rand.Rand,exit int)(tokens []int,step qwen4Step,stats fetchStats,drafted int){
 if exit<=0||exit>=m.Cfg.Layers||cfg.sanitized().Temperature>0{return}
 j:=newQwen4SpecJournal(st,base,2,speedEnvMB("LIGHTLLAMA_SPEC_CHECKPOINT_MB",64))
 if j==nil{return}
 earlySpecTrials.Add(1)
 committed:=false
 defer func(){if !committed{m.restoreState(st,base)}}()
 pos:=st.Pos;prev:=append([]int(nil),st.Prev...)
 x,e:=m.earlyEmbed(first);if e!=nil{return}
 ids:=[]int{first};residuals:=[][]float32{x};routes:=[][][]ExpertChoice{make([][]ExpertChoice,m.Cfg.Layers)}
 fs,e:=m.earlyLayers(st,ids,prev,residuals,routes,0,exit,pos,0,j);stats.add(fs);if e!=nil{return}
 sig:=earlySignature(first,x)
 head,e:=m.loadHC("output_hc",false);if e!=nil{return}
 hist:=append(append([]int(nil),history...),first)
 second,ok:=m.earlyLearner.predict(sig)
 if ok{earlySpecLearned.Add(1)}else if os.Getenv("LIGHTLLAMA_SPEC_EARLY_HEAD")=="1"{
  mixed,_,err:=m.hcMix(x,head)
  if err==nil{if logits,err:=m.src.lmHead(mixed);err==nil&&len(logits)==m.Cfg.Vocab{second=sampleLogits(logits,cfg,hist,rng);ok=true;earlySpecHead.Add(1)}}
 }
 sigs:=[]earlyDraftSignature{sig}
 if ok&&second>=0&&second<m.Cfg.Vocab&&!eos[second]&&nativeResources.level.Load()==0{
  y,err:=m.earlyEmbed(second);if err!=nil{return}
  r:=[][][]ExpertChoice{make([][]ExpertChoice,m.Cfg.Layers)}
  fs,e=m.earlyLayers(st,[]int{second},m.earlyPrev(prev,ids),[][]float32{y},r,0,exit,pos+1,1,j);stats.add(fs);if e!=nil{return}
  ids=append(ids,second);residuals=append(residuals,y);routes=append(routes,r[0]);sigs=append(sigs,earlySignature(second,y))
  drafted=2
 }
 fs,e=m.earlyLayers(st,ids,prev,residuals,routes,exit,m.Cfg.Layers,pos,0,j);stats.add(fs);if e!=nil{return}
 st.Pos=pos+len(ids);st.Prev=m.earlyPrev(prev,ids)
 if len(ids)==2{j.finish(st,prev,ids,m.Cfg)}
 mixeds,_,e:=m.hcMixBatch(residuals,head);if e!=nil{return}
 var headBatch [][]float32
 if len(ids)>1&&m.src.lmHeadMulti!=nil{
  if b,ok:=m.src.lmHeadMulti(mixeds);ok&&len(b)==len(ids){headBatch=b}
 }
 project:=func(i int)(qwen4Step,error){
  mixed:=mixeds[i]
  var logits []float32
  if headBatch!=nil{logits=headBatch[i]}else{var err error;logits,err=m.src.lmHead(mixed);if err!=nil{return qwen4Step{},err}}
  if len(logits)!=m.Cfg.Vocab{return qwen4Step{},fmt.Errorf("early verifier output width mismatch")}
  return qwen4Step{Residual:residuals[i],Mixed:mixed,Logits:logits,Choices:routes[i],Early:sigs[i]},nil
 }
 firstStep,e:=project(0);if e!=nil{return}
 verified:=sampleLogits(firstStep.Logits,cfg,hist,rng)
 count:=1;step=firstStep
 if len(ids)==2{
  if verified==ids[1]{
   secondStep,err:=project(1);if err!=nil{return nil,qwen4Step{},stats,drafted}
   step=secondStep;count=2
   m.earlyLearner.observe(sig,verified)
  }else{
   n,s:=j.checkpoint(1);if n!=1||s==nil{return nil,qwen4Step{},stats,drafted}
   m.restoreState(st,s)
  }
  earlySpecDrafted.Add(2);earlySpecAccepted.Add(int64(count))
 }
 earlySpecReusedLayers.Add(int64(len(ids)*exit))
 committed=true
 return ids[:count],step,stats,drafted
}
