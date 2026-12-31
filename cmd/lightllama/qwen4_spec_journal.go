package main

// qwen4SpecJournal retains exact per-position mutable state while the
// verifier executes layer-major. Attention KV rows are append-only and
// therefore only their prefix lengths need to be recorded. It is
// request-local, bounded, and used only after successful full verification.
type qwen4SpecJournal struct {
 base *qwen4StateSnapshot
 prefixes []*qwen4StateSnapshot
 ready bool
}

func newQwen4SpecJournal(st *qwen4State,base *qwen4StateSnapshot,n int,budget int64,reuse ...*qwen4SpecJournal)*qwen4SpecJournal{
 if base==nil || n<2 || budget<=0 || nativeResources.level.Load()!=0{return nil}
 // Budget includes copies of recurrent buffers and PLE history; reserve
 // overhead for per-layer slice headers, lengths and predecessor IDs.
 bytes:=int64(1024+256*len(st.SSM)+128*len(st.QSA))
 for _,ss:=range st.SSM{if ss!=nil{bytes+=4*int64(len(ss.Conv)+len(ss.Delta))}}
 if st.PLE!=nil{for _,row:=range st.PLE.History{bytes+=4*int64(len(row))+64}}
 if bytes<=0{return nil}
 count:=int(min(int64(n-1),budget/bytes))
 if count==0{return nil}
 // Reuse the bounded mutable checkpoint buffers on the next trial.
 // Invalidate every prefix before capture, even if an earlier trial
 // finished successfully. The journal must never restore stale state.
 if len(reuse)>0 && reuse[0]!=nil && len(reuse[0].prefixes)==count && len(reuse[0].prefixes[0].ssmConv)==len(st.SSM) && len(reuse[0].prefixes[0].qsaLen)==len(st.QSA) {
  j:=reuse[0];j.ready=false;j.base=base
  for _,s:=range j.prefixes {
   clear(s.ssmSteps);clear(s.qsaLen);s.pos=0;s.prev=s.prev[:0]
   for i:=range s.ssmConv{s.ssmConv[i]=s.ssmConv[i][:0];s.ssmDelta[i]=s.ssmDelta[i][:0]}
   for i:=range s.pleHist{s.pleHist[i]=s.pleHist[i][:0]}
  }
  return j
 }
 j:=&qwen4SpecJournal{base:base,prefixes:make([]*qwen4StateSnapshot,count)}
 for i:=range j.prefixes{
  j.prefixes[i]=&qwen4StateSnapshot{
   ssmConv:make([][]float32,len(st.SSM)),ssmDelta:make([][]float32,len(st.SSM)),
   ssmSteps:make([]int,len(st.SSM)),qsaLen:make([]int,len(st.QSA)),
  }
 }
 return j
}

func(j *qwen4SpecJournal) captureSSM(layer,p int,state *ssmState){
 if p>=len(j.prefixes){return}
 s:=j.prefixes[p]
 s.ssmConv[layer]=append(s.ssmConv[layer][:0],state.Conv...)
 s.ssmDelta[layer]=append(s.ssmDelta[layer][:0],state.Delta...)
 s.ssmSteps[layer]=state.Steps
}

func(j *qwen4SpecJournal) capturePLE(p int,state *pleState){
 if p>=len(j.prefixes){return}
 s:=j.prefixes[p]
 if len(s.pleHist)!=len(state.History){s.pleHist=make([][]float32,len(state.History))}
 for i,row:=range state.History{s.pleHist[i]=append(s.pleHist[i][:0],row...)}
}

func(j *qwen4SpecJournal) finish(st *qwen4State,prev,chunk []int,cfg qwen4Config){
 if st.Pos!=j.base.pos+len(chunk) || len(chunk)<=len(j.prefixes){return}
 for p,s:=range j.prefixes{
  count:=p+1
  for i,ss:=range st.SSM{
   if ss!=nil && (s.ssmSteps[i]!=j.base.ssmSteps[i]+count || len(s.ssmConv[i])!=len(ss.Conv) || len(s.ssmDelta[i])!=len(ss.Delta)){return}
  }
  for i,qs:=range st.QSA{
   if qs==nil{continue}
   expected:=j.base.qsaLen[i]+len(chunk)
   if len(qs.K)!=expected || len(qs.V)!=expected || len(qs.Pos)!=expected{return}
   s.qsaLen[i]=j.base.qsaLen[i]+count
  }
  if st.PLE!=nil{
   if len(s.pleHist)!=len(st.PLE.History){return}
   for i,row:=range st.PLE.History{if len(s.pleHist[i])!=len(row){return}}
  }
  s.prev=append(s.prev[:0],prev...)
  if cfg.PLE!=nil{
   s.prev=append(s.prev,chunk[:count]...)
   if keep:=cfg.PLE.NGram-1;len(s.prev)>keep{s.prev=s.prev[len(s.prev)-keep:]}
  }
  s.pos=j.base.pos+count
 }
 j.ready=true
}

// longest available checkpoint at or before a verified prefix. No
// checkpoint can be returned for rejected/unverified tokens.
func(j *qwen4SpecJournal) checkpoint(verified int)(int,*qwen4StateSnapshot){
 if j==nil || !j.ready || verified<1{return 0,nil}
 n:=min(verified,len(j.prefixes))
 if n<1{return 0,nil}
 return n,j.prefixes[n-1]
}
