package main

// benchtest compares controlled, fresh-process greedy chat runs. The shared
// cache deliberately learns across runs; report this as as-found, not cold.
// Never silently install a winning profile or change the model's routing.

import (
 "crypto/sha256"
 "encoding/json"
 "flag"
 "fmt"
 "io"
 "os"
 "path/filepath"
 "runtime"
 "strings"
 "time"
)

const benchtestPrompt = "dime los dias de la semana"
type benchtestOptions struct {
 model, backend, profiles, report string
 repeat, maxNew, timeout, prefillRows int
 full, json, ssdMatrix, prefillLong bool
}
type benchtestProfile struct {
 Name string `json:"name"`
 Env map[string]string `json:"env"`
}
type benchtestRun struct {
 Profile string `json:"profile"`
 Workload string `json:"workload"`
 State string `json:"cache_state"`
 Round int `json:"round"`
 Env map[string]string `json:"env"`
 Wall, Load, TTFT, Decode, Overall, P95 float64
 Tokens int
 PromptTokens int `json:"prompt_tokens"`
 PrefillTokPerS float64 `json:"prefill_tok_s"`
 DecodeMSPerToken float64 `json:"decode_ms_per_token"`
 TokenHash string
 Identity string
 EOS bool
 CDNBytes, CDNFetched, CacheHits, CacheMisses, LocalHits, RAMHits, PeakRSS, CacheBytesBefore, CacheBytesAfter int64
 Pipeline *metricsPipeline `json:"pipeline,omitempty"`
 Error string `json:"error,omitempty"`
}
type benchtestReport struct {
 Version, Started, Model, OSArch, Backend string
 MaxNew, Repeat int
 Profiles []benchtestProfile
 Runs []benchtestRun
 Notes []string
}
func parseBenchtest(args []string, out io.Writer) (benchtestOptions,error) {
 o:=benchtestOptions{model:"qwen4:35b-a3b",backend:"auto"}
 if runtime.GOOS=="darwin" && runtime.GOARCH=="arm64" {o.backend="metal"}
 if len(args)>0 && !strings.HasPrefix(args[0],"-"){o.model=args[0];args=args[1:]}
 f:=flag.NewFlagSet("benchtest",flag.ContinueOnError);f.SetOutput(out)
 f.StringVar(&o.backend,"backend",o.backend,"auto, metal or cpu")
 f.StringVar(&o.profiles,"profiles","","comma-separated: auto,spec-off,prefill-tune-off,ml-alt,prefetch-off,ram-only-off,deadline-off,adaptive-off,prefill-64,prefill-128,prefill-tune,rows-off,lookahead-static,cache-coord-off,time-budget-off,stage-probe-off,spec-auto,spec-ngram,spec-head,spec-partial-off,ple-pipeline-off,spec-early,spec-early-learned,resident-prefill-off,heat-off,stage-join-off,coalesce-static,layer-probe-20,model-rows-off,early-stage-off,decode-prev,decode-fast,decode-next,decode-current,decode-172,decode-3ts,decode-memory,decode-ssm-interleave,route-persist,residency-plan,residency-drafts,route-memory,route-cdn,queue-wide,queue-one,spec-calibrate-off,diagnose-base,diagnose-wide,diagnose-no-res,diagnose-no-spec,diagnose-context-off,diagnose-no-hints,diagnose-memory,diagnose-short")
 f.IntVar(&o.repeat,"repeat",1,"repetitions per profile (3+ recommended)")
 f.IntVar(&o.maxNew,"max-new",64,"max generated tokens per run")
 f.IntVar(&o.timeout,"timeout",600,"timeout seconds per child")
 f.StringVar(&o.report,"report","","also write JSON to a new file (never overwrites)")
 f.BoolVar(&o.full,"full",false,"all profiles and an additional coding prompt")
 f.BoolVar(&o.prefillLong,"prefill-long",false,"synthetic long HTML context (prefill-only focused chat workload)")
 f.IntVar(&o.prefillRows,"prefill-rows",32,"HTML rows in long context (128 approximates a large agent prompt)")
 f.BoolVar(&o.json,"json",false,"JSON report on stdout")
 f.BoolVar(&o.ssdMatrix,"ssd-matrix",false,"isolated cold CDN runs at 2, 5, 10 GiB SSD caps (may be slow)")
 f.Usage=func(){fmt.Fprintln(out,"usage: lightllama benchtest [model] [options]");f.PrintDefaults()}
 if err:=f.Parse(args);err!=nil{return o,err}
 if f.NArg()!=0 || o.repeat<1 || o.repeat>20 || o.maxNew<1 || o.maxNew>1024 || o.timeout<1 || o.timeout>86400 {return o,fmt.Errorf("benchtest: invalid arguments (repeat 1..20, max-new 1..1024, timeout 1..86400)")}
 if o.prefillRows<1 || o.prefillRows>256 || (!o.prefillLong && o.prefillRows!=32) {return o,fmt.Errorf("benchtest: --prefill-rows 1..256 requires --prefill-long")}
 if o.backend!="auto" && o.backend!="cpu" && o.backend!="metal" {return o,fmt.Errorf("benchtest: invalid backend %q",o.backend)}
 if o.ssdMatrix && (o.full || o.prefillLong || o.profiles!="" || isLocalGGUFSpec(o.model)){return o,fmt.Errorf("benchtest: --ssd-matrix requires CDN model and cannot be combined with --full or --profiles")}
 return o,nil
}
func benchtestProfiles(o benchtestOptions)([]benchtestProfile,error){
 knobs:=map[string]map[string]string{
  "auto":{},
  "decode-prev":{"LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1","LIGHTLLAMA_METAL_MOE_SHARED_PARTIAL":"0","LIGHTLLAMA_METAL_HEAT_EVICTION":"0","LIGHTLLAMA_METAL_SHARED_BUDGET":"0","LIGHTLLAMA_METAL_QUIET_WARM_PLAN":"0","LIGHTLLAMA_QWEN4_SSM_VECTOR_CACHE":"0"},
  "decode-fast":{"LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1","LIGHTLLAMA_METAL_MOE_SHARED_PARTIAL":"1","LIGHTLLAMA_METAL_HEAT_EVICTION":"1","LIGHTLLAMA_METAL_SHARED_BUDGET":"1","LIGHTLLAMA_METAL_QUIET_WARM_PLAN":"1","LIGHTLLAMA_QWEN4_SSM_VECTOR_CACHE":"1"},
  "decode-current":{"LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1","LIGHTLLAMA_METAL_HC_MULTI":"0","LIGHTLLAMA_SPEC_EARLY_CHEAP":"0","LIGHTLLAMA_SPEC_LEARNED_PERSIST":"0","LIGHTLLAMA_SPEC_EARLY_SPLIT":"1"},
  "decode-next":{"LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1","LIGHTLLAMA_METAL_HC_MULTI":"1","LIGHTLLAMA_SPEC_EARLY_CHEAP":"1","LIGHTLLAMA_SPEC_LEARNED_PERSIST":"1","LIGHTLLAMA_SPEC_EARLY_SPLIT":"0"},
  "decode-172":{"LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1","LIGHTLLAMA_METAL_MOE_SHARED_JOIN":"0","LIGHTLLAMA_METAL_MOE_SPEC_SHARED":"0","LIGHTLLAMA_SPEC_SAMPLED_LEARNING":"0","LIGHTLLAMA_SPEC_CONTEXT":"0","LIGHTLLAMA_METAL_FAR_SCORE_SKIP":"0"},
  "decode-3ts":{"LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1","LIGHTLLAMA_METAL_MOE_SHARED_JOIN":"1","LIGHTLLAMA_METAL_MOE_SPEC_SHARED":"1","LIGHTLLAMA_SPEC_SAMPLED_LEARNING":"1","LIGHTLLAMA_SPEC_CONTEXT":"1","LIGHTLLAMA_METAL_FAR_SCORE_SKIP":"1"},
  "residency-drafts":{"LIGHTLLAMA_METAL_RESIDENCY_PLAN":"1","LIGHTLLAMA_METAL_RESIDENCY_DRAFTS":"1","LIGHTLLAMA_TOKEN_ROUTE_HINT":"1","LIGHTLLAMA_TOKEN_ROUTE_PERSIST":"1","LIGHTLLAMA_TOKEN_ROUTE_CDN":"0","LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1"},
  "residency-plan":{"LIGHTLLAMA_METAL_RESIDENCY_PLAN":"1","LIGHTLLAMA_TOKEN_ROUTE_HINT":"1","LIGHTLLAMA_TOKEN_ROUTE_PERSIST":"1","LIGHTLLAMA_TOKEN_ROUTE_CDN":"0","LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1"},
  "route-persist":{"LIGHTLLAMA_TOKEN_ROUTE_HINT":"1","LIGHTLLAMA_TOKEN_ROUTE_PERSIST":"1","LIGHTLLAMA_TOKEN_ROUTE_CDN":"0","LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1"},
  "route-memory":{"LIGHTLLAMA_TOKEN_ROUTE_HINT":"1","LIGHTLLAMA_TOKEN_ROUTE_PERSIST":"0","LIGHTLLAMA_TOKEN_ROUTE_CDN":"0","LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1"},
  "route-cdn":{"LIGHTLLAMA_TOKEN_ROUTE_HINT":"1","LIGHTLLAMA_TOKEN_ROUTE_PERSIST":"1","LIGHTLLAMA_TOKEN_ROUTE_CDN":"1","LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1"},
  "queue-wide":{"LIGHTLLAMA_METAL_PREFILL_COMPUTE_SLOTS":"0","LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1"},
  "queue-one":{"LIGHTLLAMA_METAL_PREFILL_COMPUTE_SLOTS":"1","LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1"},
  "spec-calibrate-off":{"LIGHTLLAMA_SPEC_CALIBRATE":"0","LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1"},
  "decode-memory":{"LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1","LIGHTLLAMA_METAL_SHARED_BUDGET_EXTENDED":"1"},
  "decode-ssm-interleave":{"LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1","LIGHTLLAMA_SSM_INTERLEAVE":"1"},
  "spec-off":{"LIGHTLLAMA_SPECULATIVE":"off"},
  "prefill-tune-off":{"LIGHTLLAMA_PREFILL_AUTOTUNE":"0"},
  "spec-auto":{"LIGHTLLAMA_SPECULATIVE":"auto"},
  "spec-early":{"LIGHTLLAMA_SPECULATIVE":"auto","LIGHTLLAMA_SPEC_EARLY_LAYER":"auto","LIGHTLLAMA_SPEC_EARLY_HEAD":"1","LIGHTLLAMA_METAL_SPEC_HEAD_MULTI":"1"},
  "spec-early-learned":{"LIGHTLLAMA_SPECULATIVE":"auto","LIGHTLLAMA_SPEC_EARLY_LAYER":"auto","LIGHTLLAMA_SPEC_EARLY_HEAD":"0","LIGHTLLAMA_METAL_SPEC_HEAD_MULTI":"1"},
  "spec-ngram":{"LIGHTLLAMA_SPECULATIVE":"ngram"},
  "spec-partial-off":{"LIGHTLLAMA_SPECULATIVE":"auto","LIGHTLLAMA_SPEC_PARTIAL":"0"},
  "ple-pipeline-off":{"LIGHTLLAMA_PLE_PREFILL_PIPELINE":"0"},
  "spec-head":{"LIGHTLLAMA_SPECULATIVE":"auto","LIGHTLLAMA_METAL_SPEC_HEAD_MULTI":"1"},
  "resident-prefill-off":{"LIGHTLLAMA_METAL_RESIDENT_PREFILL_EXPERTS":"0"},
  "heat-off":{"LIGHTLLAMA_METAL_EXPERT_HEAT":"0"},
  "stage-join-off":{"LIGHTLLAMA_STAGE_DEMAND_JOIN":"0"},
  "coalesce-static":{"LIGHTLLAMA_METAL_ADAPTIVE_COALESCE":"0"},
  "layer-probe-20":{"LIGHTLLAMA_LAYER_PROBE":"20"},
  "model-rows-off":{"LIGHTLLAMA_MODEL_EXACT_ROWS":"0"},
  "early-stage-off":{"LIGHTLLAMA_EARLY_ROUTE_STAGE":"0"},
  "ml-alt":{"LIGHTLLAMA_ML_PREDICTOR":"1"},
  "prefetch-off":{"LIGHTLLAMA_PREFETCH":"0"},
  "ram-only-off":{"LIGHTLLAMA_CDN_RAM_ONLY_PREFETCH":"0"},
  "deadline-off":{"LIGHTLLAMA_ROUTE_PLAN_DEADLINE":"0"},
  "adaptive-off":{"LIGHTLLAMA_ADAPTIVE_PREDICTION":"0"},
  "prefill-64":{"LIGHTLLAMA_PREFILL_CHUNK":"64"},
  "prefill-128":{"LIGHTLLAMA_PREFILL_CHUNK":"128"},
  "prefill-tune":{"LIGHTLLAMA_PREFILL_AUTOTUNE":"1"},
  "rows-off":{"LIGHTLLAMA_PREFILL_EXACT_ROWS":"0"},
  "lookahead-static":{"LIGHTLLAMA_ADAPTIVE_LOOKAHEAD":"0"},
  "cache-coord-off":{"LIGHTLLAMA_CACHE_COORDINATION":"0"},
  "time-budget-off":{"LIGHTLLAMA_PREFETCH_TIME_BUDGET":"0"},
  "stage-probe-off":{"LIGHTLLAMA_STAGE_PROBE":"0"},
  "ssd-2g":{"LIGHTLLAMA_CACHE_BUDGET_MB":"2048"},
  "ssd-5g":{"LIGHTLLAMA_CACHE_BUDGET_MB":"5120"},
  "ssd-10g":{"LIGHTLLAMA_CACHE_BUDGET_MB":"10240"},
 }
 // All diagnostic profiles start from the exact same Metal flags; each
 // changes one experimental dimension instead of comparing bundles.
 for name,change:=range map[string]map[string]string{
  "diagnose-base":{},
  "diagnose-wide":{"LIGHTLLAMA_METAL_SPEC_GROUP_JOBS":"16"},
  "diagnose-no-res":{"LIGHTLLAMA_METAL_RESIDENCY_PLAN":"0"},
  "diagnose-no-spec":{"LIGHTLLAMA_SPECULATIVE":"off"},
  "diagnose-context-off":{"LIGHTLLAMA_SPEC_CONTEXT":"0"},
  "diagnose-no-hints":{"LIGHTLLAMA_TOKEN_ROUTE_HINT":"0"},
  "diagnose-memory":{"LIGHTLLAMA_METAL_SHARED_BUDGET_EXTENDED":"1"},
  "diagnose-short":{"LIGHTLLAMA_SPEC_CONTEXT_MAX":"2"},
 }{
  env:=map[string]string{"LIGHTLLAMA_METAL_SHARED_WEIGHTS":"1","LIGHTLLAMA_TOKEN_ROUTE_HINT":"1","LIGHTLLAMA_TOKEN_ROUTE_PERSIST":"1","LIGHTLLAMA_TOKEN_ROUTE_CDN":"1","LIGHTLLAMA_METAL_RESIDENCY_PLAN":"1","LIGHTLLAMA_METAL_SPEC_GROUP_JOBS":"9"}
  for k,v:=range change{env[k]=v};knobs[name]=env
 }
 names:="auto,ml-alt,prefetch-off"
 if o.full {names+=",ram-only-off,deadline-off,adaptive-off"}
 if o.prefillLong {names="auto,prefill-tune"}
 if o.profiles!="" {names=o.profiles}
 if o.ssdMatrix {names="ssd-2g,ssd-5g,ssd-10g"}
 var ps []benchtestProfile
 seen:=map[string]bool{}
 for _,name:=range strings.Split(names,","){
  name=strings.TrimSpace(name);k,ok:=knobs[name]
  if !ok || seen[name] || (!o.ssdMatrix && strings.HasPrefix(name,"ssd-")) {return nil,fmt.Errorf("benchtest: invalid or repeated profile %q",name)}
  seen[name]=true
  env:=map[string]string{"LIGHTLLAMA_BACKEND":o.backend,"LIGHTLLAMA_FETCH_PARALLEL":"16"}
  if o.backend=="metal" {env["LIGHTLLAMA_METAL_SIMD_ROWS"]="1";env["LIGHTLLAMA_METAL_VERIFY"]="1"}
  for key,val:=range k {env[key]=val}
  ps=append(ps,benchtestProfile{name,env})
 }
 return ps,nil
}
// Synthetic reproducible source context; never opens or changes user files.
func benchtestLongPrompt(rows ...int)string {
 n:=32
 if len(rows)>0 && rows[0]>0 {n=rows[0]}
 var b strings.Builder
 b.WriteString("Revisa este HTML de una calculadora. Di solo si hay etiquetas de cierre incorrectas.\n<!doctype html><html><body><main>\n")
 for i:=0;i<n;i++ {fmt.Fprintf(&b,"<div class=\"key\"><label for=\"key%d\">Función %d</label><button id=\"key%d\" type=\"button\">Calcular</button></div>\n",i,i,i)}
 b.WriteString("</main></body></html>")
 return b.String()
}
func benchtestTokenHash(ids []int) string {
 b,_:=json.Marshal(ids);return fmt.Sprintf("%x",sha256.Sum256(b))
}
func executeBenchtest(o benchtestOptions,runner benchmarkRunner,progress io.Writer)(benchtestReport,error){
 ps,err:=benchtestProfiles(o);if err!=nil{return benchtestReport{},err}
 rep:=benchtestReport{Version:buildVersion(),Started:time.Now().UTC().Format(time.RFC3339),Model:o.model,OSArch:runtime.GOOS+"/"+runtime.GOARCH,Backend:o.backend,MaxNew:o.maxNew,Repeat:o.repeat,Profiles:ps}
 rep.Notes=[]string{"greedy chat template; fresh process each run; inherited LIGHTLLAMA knobs stripped; no tools executed; output may be truncated at max-new","token identity compares actual generated IDs, not semantic quality; a matched short prompt is not a full correctness gate","pipeline sums may overlap; only wall timings describe elapsed time; peak RSS is not unified-memory footprint","as-found cache and persistent routing learning evolve between profiles; rotate order; repeat >=3; no automatic profile changes"}
 cacheHome:=home()
 homes:=map[string]string{}
 if o.ssdMatrix {
  rep.Notes=append(rep.Notes,"SSD matrix uses independent temporary homes; first run empty, subsequent runs as-found; CDN fetch counters exclude model resolution/header reads that bypass the chunk cache")
  root,e:=os.MkdirTemp("","lightllama-benchtest-");if e!=nil{return rep,e};defer os.RemoveAll(root)
  for _,p:=range ps {h:=filepath.Join(root,p.Name);for _,sub:=range []string{".benchmark-home/tmp",".benchmark-home/.cache",".benchmark-home/.config",".benchmark-home/.local/share"}{if e:=os.MkdirAll(filepath.Join(h,sub),0700);e!=nil{return rep,e}};homes[p.Name]=h}
 }
 workloads:=[]struct{name,prompt string}{{"weekdays",benchtestPrompt}}
 if o.full {workloads=append(workloads,struct{name,prompt string}{"coding","Crea un HTML y JavaScript de una calculadora científica. Devuelve el código completo."})}
 if o.prefillLong {workloads=[]struct{name,prompt string}{{"prefill-html",benchtestLongPrompt(o.prefillRows)}}}
 failures:=0
 for _,w:=range workloads {
  for round:=0;round<o.repeat;round++ {
   for i:=range ps {
    p:=ps[(i+round)%len(ps)]
    h:=cacheHome;mode:="warm";state:="as-found";pinnedHome:=""
    if o.ssdMatrix {h=homes[p.Name];pinnedHome=h;if round==0 {mode="cold";state="cold-empty"}else{state="isolated-as-found"}}
    b:=benchmarkOptions{Model:o.model,Prompt:w.prompt,Mode:mode,Home:pinnedHome,Raw:false,MaxNew:o.maxNew,Repeat:1,TimeoutSeconds:o.timeout,Env:p.Env}
    r:=benchtestRun{Profile:p.Name,Workload:w.name,Round:round+1,State:state,Env:p.Env,Identity:"n/a"}
    fmt.Fprintf(progress,"benchtest %s %s round=%d/%d (%s) ...\n",w.name,p.Name,round+1,o.repeat,state)
    r.CacheBytesBefore=dirBytes(filepath.Join(h,"cache"))
    child,e:=runner(b,h)
    r.CacheBytesAfter=dirBytes(filepath.Join(h,"cache"))
    r.Wall=child.WallSeconds;r.Load=child.Report.LoadSeconds;r.PeakRSS=child.ChildPeakRSSBytes
    if e!=nil {r.Error=e.Error()}else if child.TimedOut {r.Error="timeout"}else if len(child.Report.Runs)!=1 {r.Error="missing child metrics"}
    if len(child.Report.Runs)==1 {
     m:=child.Report.Runs[0];tot:=sumMetricsPhases(append(append([]metricsPhase(nil),child.Report.Phases...),m.Phases...))
     r.TTFT=m.TTFTInclLoadSecs;r.Decode=m.DecodeTokPerS;r.Overall=m.OverallTokPerS;r.P95=m.TokenLatencyP95Ms
     r.PromptTokens=m.PromptTokens
     if m.Pipeline!=nil && m.Pipeline.PrefillS>0 {r.PrefillTokPerS=float64(m.Pipeline.PrefillTokens)/m.Pipeline.PrefillS}
     if r.Decode>0 {r.DecodeMSPerToken=1000/r.Decode}
     r.Tokens=m.Generated;r.EOS=m.HitEOS;r.TokenHash=benchtestTokenHash(m.Tokens);r.Pipeline=m.Pipeline
     r.CDNBytes=tot.CDNBytes;r.CDNFetched=tot.CDNFetches;r.CacheHits=tot.CacheHits;r.CacheMisses=tot.CacheMisses;r.RAMHits=tot.MemHits;r.LocalHits=tot.LocalHits
     if r.State=="cold-empty" && (r.LocalHits>0 || child.Report.LocalModelPath!=""){r.Error="not CDN-cold: local weights used"}
     if r.Tokens==0 && r.Error=="" {r.Error="zero generated tokens"}
    }
    if r.Error!="" {failures++}
    rep.Runs=append(rep.Runs,r)
    fmt.Fprintf(progress,"  tokens=%d decode=%.2f tok/s TTFT=%.2fs error=%q\n",r.Tokens,r.Decode,r.TTFT,r.Error)
   }
  }
 }
 // Compare to first successful auto run, or first successful selected
 // profile if auto was not selected. Never compare across prompts.
 refs:=map[string]string{}
 for _,r:=range rep.Runs {if r.Error=="" && r.Profile=="auto" && refs[r.Workload]==""{refs[r.Workload]=r.TokenHash}}
 for _,r:=range rep.Runs {if r.Error=="" && refs[r.Workload]==""{refs[r.Workload]=r.TokenHash}}
 for i:=range rep.Runs {r:=&rep.Runs[i];if r.Error=="" {r.Identity="match";if r.TokenHash!=refs[r.Workload]{r.Identity="DIFF"}}}
 if failures>0{return rep,fmt.Errorf("benchtest: %d failed runs (report retained)",failures)}
 return rep,nil
}
func printBenchtest(rep benchtestReport,out io.Writer){
 fmt.Fprintf(out,"BENCHTEST v1 version=%s model=%s os=%s backend=%s started=%s max_new=%d repeat=%d\n",rep.Version,rep.Model,rep.OSArch,rep.Backend,rep.Started,rep.MaxNew,rep.Repeat)
 for _,p:=range rep.Profiles {b,_:=json.Marshal(p.Env);fmt.Fprintf(out,"profile %s %s\n",p.Name,b)}
 for _,r:=range rep.Runs {
  fmt.Fprintf(out,"%s %s #%d cache=%s tokens=%d eos=%t identity=%s hash=%s decode=%.3f tok/s ttft_incl_load=%.3fs overall=%.3f wall=%.3fs load=%.3fs p95=%.1fms cdn=%.2fMiB fetches=%d hits=%d ram_hits=%d misses=%d local_hits=%d peak_rss=%.1fMiB cache_before=%.1fMiB cache_after=%.1fMiB error=%q\n",r.Workload,r.Profile,r.Round,r.State,r.Tokens,r.EOS,r.Identity,r.TokenHash,r.Decode,r.TTFT,r.Overall,r.Wall,r.Load,r.P95,float64(r.CDNBytes)/(1<<20),r.CDNFetched,r.CacheHits,r.RAMHits,r.CacheMisses,r.LocalHits,float64(r.PeakRSS)/(1<<20),float64(r.CacheBytesBefore)/(1<<20),float64(r.CacheBytesAfter)/(1<<20),r.Error)
  fmt.Fprintf(out,"  cost prompt_tokens=%d prefill_tok_s=%.3f decode_ms_per_token=%.1f target_5_tok_s_ms=200\n",r.PromptTokens,r.PrefillTokPerS,r.DecodeMSPerToken)
  if r.Pipeline!=nil {b,_:=json.Marshal(r.Pipeline);fmt.Fprintf(out,"pipeline %s\n",b)}
 }
 // Keep cold and as-found separate; mismatched tokens cannot enter medians.
 seen:=map[string]bool{}
 for _,r:=range rep.Runs {
  key:=r.Workload+"/"+r.Profile+"/"+r.State;if seen[key]{continue};seen[key]=true
  var speeds,ttfts []float64;excluded:=0
  for _,v:=range rep.Runs {if v.Workload!=r.Workload || v.Profile!=r.Profile || v.State!=r.State {continue};if v.Error!="" || v.Identity!="match" || v.Decode<=0 {excluded++;continue};speeds=append(speeds,v.Decode);ttfts=append(ttfts,v.TTFT)}
  if len(speeds)>0 {fmt.Fprintf(out,"median %s n=%d excluded=%d decode=%.3f tok/s ttft=%.3fs\n",key,len(speeds),excluded,medianFloat(speeds),medianFloat(ttfts))}else{fmt.Fprintf(out,"median %s n=0 excluded=%d\n",key,excluded)}
 }
 for _,note:=range rep.Notes {fmt.Fprintln(out,"note:",note)}
 fmt.Fprintln(out,"END BENCHTEST")
}
func runBenchtestCommand(args []string,out,progress io.Writer)error{
 o,err:=parseBenchtest(args,progress);if err==flag.ErrHelp{return nil};if err!=nil{return err}
 var reportFile *os.File
 if o.report!="" {reportFile,err=os.OpenFile(o.report,os.O_WRONLY|os.O_CREATE|os.O_EXCL,0600);if err!=nil{return err};defer reportFile.Close()}
 rep,runErr:=executeBenchtest(o,runBenchmarkChild,progress)
 if o.json {enc:=json.NewEncoder(out);enc.SetIndent("","  ");if err=enc.Encode(rep);err!=nil{return err}}else{printBenchtest(rep,out)}
 if reportFile!=nil {enc:=json.NewEncoder(reportFile);enc.SetIndent("","  ");if err=enc.Encode(rep);err!=nil{return err};if err=reportFile.Close();err!=nil{return err}}
 return runErr
}
