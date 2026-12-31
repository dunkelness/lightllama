package main

import (
 "bytes"
 "io"
 "strings"
 "testing"
)
func TestBenchtestProfiles(t *testing.T){
 o,e:=parseBenchtest([]string{"test:model","--backend","metal","--repeat","2"},io.Discard)
 if e!=nil || o.model!="test:model" || o.repeat!=2{t.Fatalf("%+v %v",o,e)}
 ps,e:=benchtestProfiles(o);if e!=nil || len(ps)!=3{t.Fatalf("%+v %v",ps,e)}
 if ps[1].Env["LIGHTLLAMA_ML_PREDICTOR"]!="1" || ps[2].Env["LIGHTLLAMA_PREFETCH"]!="0" || ps[0].Env["LIGHTLLAMA_PREFETCH"]!=""{t.Fatal(ps)}
 o.profiles="auto,auto";if _,e=benchtestProfiles(o);e==nil{t.Fatal("duplicate profile accepted")}
}
func TestBenchtestIdentityRotation(t *testing.T){
 o:=benchtestOptions{model:"fake",backend:"cpu",repeat:2,maxNew:4,timeout:1}
 var order []string
 runner:=func(b benchmarkOptions,h string)(benchmarkChildResult,error){
  p:="auto";ids:=[]int{1,2}
  if b.Env["LIGHTLLAMA_ML_PREDICTOR"]=="1"{p="ml-alt";ids=[]int{1,3}}
  if b.Env["LIGHTLLAMA_PREFETCH"]=="0"{p="prefetch-off"}
  if b.Raw || b.Prompt!=benchtestPrompt{t.Fatal("not chat prompt")}
  order=append(order,p)
  return benchmarkChildResult{Report:metricsReport{Runs:[]metricsRun{{Generated:2,Tokens:ids,DecodeTokPerS:2}}}},nil
 }
 r,e:=executeBenchtest(o,runner,io.Discard)
 if e!=nil || len(r.Runs)!=6{t.Fatalf("%+v %v",r,e)}
 if strings.Join(order,",")!="auto,ml-alt,prefetch-off,ml-alt,prefetch-off,auto"{t.Fatal(order)}
 if r.Runs[1].Identity!="DIFF" || r.Runs[2].Identity!="match"{t.Fatal(r.Runs)}
 var buf bytes.Buffer;printBenchtest(r,&buf)
 if !strings.Contains(buf.String(),"median weekdays/ml-alt/as-found n=0 excluded=2"){t.Fatal(buf.String())}
}

func TestBenchtestLongPrefill(t *testing.T){
 o,e:=parseBenchtest([]string{"--prefill-long","--max-new","8"},io.Discard)
 if e!=nil{t.Fatal(e)}
 ps,e:=benchtestProfiles(o);if e!=nil || len(ps)!=2 || ps[1].Env["LIGHTLLAMA_PREFILL_AUTOTUNE"]!="1"{t.Fatal(ps,e)}
 runner:=func(b benchmarkOptions,h string)(benchmarkChildResult,error){
  if len(b.Prompt)<2000 || b.MaxNew!=8 || b.Raw{t.Fatal("not long chat prompt")}
  return benchmarkChildResult{Report:metricsReport{Runs:[]metricsRun{{Generated:1,Tokens:[]int{1}}}}},nil
 }
 r,e:=executeBenchtest(o,runner,io.Discard)
 if e!=nil || len(r.Runs)!=2 || r.Runs[0].Workload!="prefill-html"{t.Fatal(r,e)}
}

func TestBenchtestLargePromptCost(t *testing.T) {
 o,e:=parseBenchtest([]string{"--prefill-long","--prefill-rows","128","--profiles","auto","--max-new","8"},io.Discard)
 if e!=nil {t.Fatal(e)}
 if _,e=parseBenchtest([]string{"--prefill-rows","128"},io.Discard);e==nil {t.Fatal("rows accepted without long")}
 run:=func(b benchmarkOptions,h string)(benchmarkChildResult,error){
  if strings.Count(b.Prompt,"<button")!=128 {t.Fatal("incorrect HTML size")}
  return benchmarkChildResult{Report:metricsReport{Runs:[]metricsRun{{PromptTokens:6000,Generated:8,Tokens:[]int{1},DecodeTokPerS:2.5,Pipeline:&metricsPipeline{PrefillTokens:6000,PrefillS:1200}}}}},nil
 }
 r,e:=executeBenchtest(o,run,io.Discard)
 if e!=nil || len(r.Runs)!=1 || r.Runs[0].PrefillTokPerS!=5 || r.Runs[0].DecodeMSPerToken!=400 || r.Runs[0].PromptTokens!=6000 {t.Fatal(r,e)}
}

func TestBenchtestCacheControls(t *testing.T) {
 o:=benchtestOptions{backend:"cpu",profiles:"auto,cache-coord-off,time-budget-off,stage-probe-off"}
 p,e:=benchtestProfiles(o)
 if e!=nil || len(p)!=4 || p[1].Env["LIGHTLLAMA_CACHE_COORDINATION"]!="0" || p[2].Env["LIGHTLLAMA_PREFETCH_TIME_BUDGET"]!="0" || p[3].Env["LIGHTLLAMA_STAGE_PROBE"]!="0" {t.Fatal(p,e)}
}

func TestBenchtestDecodeABProfiles(t *testing.T){
 o:=benchtestOptions{backend:"metal",profiles:"decode-prev,decode-fast,decode-ssm-interleave"}
 ps,err:=benchtestProfiles(o);if err!=nil||len(ps)!=3{t.Fatal(ps,err)}
 for _,key:=range []string{"LIGHTLLAMA_METAL_MOE_SHARED_PARTIAL","LIGHTLLAMA_METAL_HEAT_EVICTION","LIGHTLLAMA_METAL_SHARED_BUDGET","LIGHTLLAMA_METAL_QUIET_WARM_PLAN","LIGHTLLAMA_QWEN4_SSM_VECTOR_CACHE"}{
  if ps[0].Env[key]!="0"||ps[1].Env[key]!="1"{t.Fatal(key,ps)}
 }
 for _,p:=range ps{if p.Env["LIGHTLLAMA_METAL_SHARED_WEIGHTS"]!="1"||p.Env["LIGHTLLAMA_METAL_VERIFY"]!="1"{t.Fatal(p)}}
}

func TestBenchtestIsolatedDecodeDiagnostics(t *testing.T){
 ps,err:=benchtestProfiles(benchtestOptions{backend:"metal",profiles:"diagnose-base,diagnose-wide,diagnose-no-res,diagnose-no-spec,diagnose-context-off,diagnose-no-hints,diagnose-memory,diagnose-short"})
 if err!=nil||len(ps)!=8{t.Fatal(ps,err)}
 for _,p:=range ps[1:]{
  diffs:=0
  for k,v:=range p.Env{if ps[0].Env[k]!=v{diffs++}}
  if diffs!=1||p.Env["LIGHTLLAMA_METAL_VERIFY"]!="1"{t.Fatal(p,diffs)}
 }
}
