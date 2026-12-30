package main

// Local browser harness: same native serve engine, never exposed to LAN.
// The per-launch token and exact Host/Origin checks protect file-agent and
// model registration endpoints from other pages (including other localhost ports).
import (
 "bytes"
 "encoding/json"
 "io"
 "crypto/rand"
 "crypto/subtle"
 "embed"
 "encoding/hex"
 "fmt"
 "net"
 "net/http"
 "os"
 "os/exec"
 "path/filepath"
 "runtime"
 "runtime/debug"
 "sort"
 "strconv"
 "strings"
 "sync"
 "time"
)

//go:embed webui/index.html webui/style.css webui/app.js
var webAssets embed.FS

func splitWebFlag(args []string)([]string,bool) {
 // Only interpret the explicit flag before the prompt, or immediately after the model.
 for i,a:=range args {
  if a=="--web" && i<=1 {out:=append([]string(nil),args[:i]...);return append(out,args[i+1:]...),true}
 }
 return args,false
}
type webOptions struct { model string; port int; open bool }
func parseWebOptions(args []string)(webOptions,error) {
 o:=webOptions{model:"qwen4:35b-a3b",open:true,port:11436}
 modelSet:=false
 for i:=0;i<len(args);i++ {
  a:=args[i]
  switch {
  case a=="--no-open":o.open=false
  case a=="--port" || strings.HasPrefix(a,"--port="):
   v:=strings.TrimPrefix(a,"--port=");if a=="--port" {i++;if i>=len(args){return o,fmt.Errorf("web: missing port")};v=args[i]}
   n,e:=strconv.Atoi(v);if e!=nil || n<0 || n>65535{return o,fmt.Errorf("web: invalid port")};o.port=n
  case !strings.HasPrefix(a,"-") && !modelSet:o.model=a;modelSet=true
  default:return o,fmt.Errorf("usage: lightllama web [model] [--port N] [--no-open]")
  }
 }
 return o,nil
}
type webHarness struct {
 host,token,model string
 serve *serveMux
 api http.Handler
 work sync.Mutex
}
func newWebHarness(host,token,model string,b serveBackend)*webHarness {
 s:=&serveMux{backend:b,loaded:map[string]*loadedModel{},defaultKeep:defaultKeepAliveSeconds(),heartbeat:streamHeartbeat(),now:time.Now}
 return &webHarness{host:host,token:token,model:model,serve:s,api:s.handler()}
}
func (h *webHarness) ServeHTTP(w http.ResponseWriter,r *http.Request) {
 w.Header().Set("X-Content-Type-Options","nosniff")
 w.Header().Set("Cache-Control","no-store")
 w.Header().Set("Referrer-Policy","no-referrer")
 w.Header().Set("Content-Security-Policy","default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
 if r.Host!=h.host || (r.Header.Get("Origin")!="" && r.Header.Get("Origin")!="http://"+h.host) {http.Error(w,"Forbidden host/origin",http.StatusForbidden);return}
 if r.URL.Path=="/" || r.URL.Path=="/style.css" || r.URL.Path=="/app.js" {
  if !requireMethod(w,r,http.MethodGet){return}
  file,typ:="index.html","text/html; charset=utf-8"
  if r.URL.Path=="/style.css" {file,typ="style.css","text/css; charset=utf-8"}
  if r.URL.Path=="/app.js" {file,typ="app.js","text/javascript; charset=utf-8"}
  data,e:=webAssets.ReadFile("webui/"+file);if e!=nil {http.Error(w,"Missing UI",500);return}
  if file=="index.html" {data=[]byte(strings.ReplaceAll(string(data),"__LOCAL_WEB_TOKEN__",h.token))}
  w.Header().Set("Content-Type",typ);_,_=w.Write(data);return
 }
 if subtle.ConstantTimeCompare([]byte(r.Header.Get("X-LightLlama-Web")),[]byte(h.token))!=1 {http.Error(w,"Forbidden token",http.StatusForbidden);return}
 switch r.URL.Path {
 case "/web/api/models":
  if !requireMethod(w,r,http.MethodGet){return};h.models(w,r)
 case "/web/api/telemetry":
  if !requireMethod(w,r,http.MethodGet){return}
  snaps:=readTelemetrySnapshots(telemetryDir(),time.Now())
  writeJSON(w,map[string]any{"processes":snaps})
 case "/web/api/pull","/web/api/agent","/api/chat":
  if !requireMethod(w,r,http.MethodPost){return}
  if !h.work.TryLock(){writeAPIError(w,r,429,"busy","A local task is already running");return}
  defer h.work.Unlock()
  switch r.URL.Path {
  case "/web/api/pull":h.pull(w,r)
  case "/web/api/agent":
   webAgentHandler(w,r,h.releaseForAgent)
  case "/api/chat":h.chat(w,r)
  }
 default:http.NotFound(w,r)
 }
}
func(h *webHarness) models(w http.ResponseWriter,r *http.Request) {
 entries,e:=storedModelEntriesErr();if e!=nil {writeAPIError(w,r,500,"models",e.Error());return}
 type item struct {Name string `json:"name"`;Kind string `json:"kind"`; Size float64 `json:"size_gb"`; Installed bool `json:"installed"`}
 items:=make([]item,0,len(entries)+len(aliases))
 seen:=map[string]bool{}
 for _,e:=range entries {seen[e.Name]=true;items=append(items,item{e.Name,e.Model.Kind,float64(e.Size)/1e9,true})}
 for name,m:=range aliases {if !seen[name]{items=append(items,item{name,m.Kind,m.SizeGB,false});seen[name]=true}}
 if !seen[h.model] {items=append(items,item{Name:h.model})}
 sort.Slice(items,func(i,j int)bool{if items[i].Installed!=items[j].Installed{return items[i].Installed};return items[i].Name<items[j].Name})
 writeJSON(w,map[string]any{"models":items,"default":h.model,"version":buildVersion()})
}
func(h *webHarness) pull(w http.ResponseWriter,r *http.Request) {
 var p struct{Model string `json:"model"`}
 if !decodeJSONBody(w,r,&p){return}
 p.Model=strings.TrimSpace(p.Model)
 if p.Model=="" || len(p.Model)>1024 {badRequest(w,r,"invalid model");return}
 // Browser registration allows known catalogue names and HF specs, not arbitrary URL/local file reads.
 if strings.Contains(p.Model,"://") || filepath.IsAbs(p.Model) || strings.HasPrefix(p.Model,".") {badRequest(w,r,"Use a catalogue alias or Hugging Face owner/repo:file.gguf");return}
 if _,e:=resolveServeModel(p.Model);e!=nil{badRequest(w,r,"%v",e);return}
 if _,_,e:=pullModel(p.Model,inspectShardModel);e!=nil{writeAPIError(w,r,500,"pull",e.Error());return}
 writeJSON(w,map[string]any{"ok":true,"model":p.Model})
}
func(h *webHarness) chat(w http.ResponseWriter,r *http.Request) {
 // Reuse the current model across turns, but do not retain multiple full
 // native sessions on a memory-constrained desktop when the selector changes.
 var raw json.RawMessage
 if !decodeJSONBody(w,r,&raw){return}
 var p struct{Model string `json:"model"`}
 if e:=json.Unmarshal(raw,&p);e!=nil{badRequest(w,r,"invalid chat request");return}
 m,e:=resolveServeModel(p.Model);if e!=nil{badRequest(w,r,"%v",e);return}
 for _,loaded:=range h.serve.loadedModels(){if loaded.model.Name!=m.Name {h.releaseForAgent();break}}
 r.Body=io.NopCloser(bytes.NewReader(raw));r.ContentLength=int64(len(raw))
 h.api.ServeHTTP(w,r)
}
func(h *webHarness) releaseForAgent() {
 // Avoid two full engines occupying unified memory. Child starts only when
 // no chat request is active. Persisted disk cache and task state stay intact.
 for _,e:=range h.serve.loadedModels(){h.serve.unloadNow(e.model)}
 if d:=activeGPUDispatcher.Load();d!=nil {d.mu.Lock();d.trimLocked(0);d.mu.Unlock()}
 c:=defaultExpertFetchCache()
 c.mu.Lock();old:=c.cfg.MemBudgetBytes;c.mu.Unlock()
 c.ResizeMem(0);c.ResizeMem(old)
 debug.FreeOSMemory()
}
func runWebCommand(args []string)error {
 o,e:=parseWebOptions(args);if e!=nil{return e}
 if _,e=resolveServeModel(o.model);e!=nil{return e}
 ln,e:=net.Listen("tcp",fmt.Sprintf("127.0.0.1:%d",o.port));if e!=nil{return e};defer ln.Close()
 var rnd [32]byte;if _,e=rand.Read(rnd[:]);e!=nil{return e}
 host:=ln.Addr().String();url:="http://"+host
 telemetrySetPhase("idle")
 h:=newWebHarness(host,hex.EncodeToString(rnd[:]),o.model,newNativeServeBackend())
 fmt.Printf("LightLlama Web: %s (local only; Ctrl-C to stop)\n",url)
 if o.open {
  var command *exec.Cmd
  switch runtime.GOOS {
  case "darwin":command=exec.Command("open",url)
  case "windows":command=exec.Command("rundll32","url.dll,FileProtocolHandler",url)
  default:command=exec.Command("xdg-open",url)
  }
  if e=command.Start();e==nil{go func(){_ = command.Wait()}()}else{fmt.Fprintln(os.Stderr,"Open the address in your browser.")}
 }
 server:=&http.Server{Handler:h,ReadHeaderTimeout:10*time.Second,IdleTimeout:120*time.Second}
 return server.Serve(ln)
}
