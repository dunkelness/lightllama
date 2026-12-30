package main

import (
 "net/http"
 "net/http/httptest"
 "strings"
 "testing"
)
func TestTerminalAgentWebHarnessSecurity(t *testing.T) {
 host:="127.0.0.1:11436"
 h:=newWebHarness(host,"test-token","qwen4:35b-a3b",legacyBackend{run:func(Model,string)(string,error){t.Fatal("unexpected inference");return "",nil}})
 req:=func(method,path,origin,key,reqHost string)(int,string){
  r:=httptest.NewRequest(method,"http://"+host+path,strings.NewReader("{}"));r.Host=reqHost;r.Header.Set("Content-Type","application/json")
  if origin!=""{r.Header.Set("Origin",origin)};if key!=""{r.Header.Set("X-LightLlama-Web",key)}
  w:=httptest.NewRecorder();h.ServeHTTP(w,r);return w.Code,w.Body.String()
 }
 for _,x:=range []struct{path,origin,key,host string}{{"/web/api/telemetry","","",host},{"/api/chat","http://127.0.0.1:9000","test-token",host},{"/","", "", "rebound.example"}} {
  if status,_:=req(http.MethodGet,x.path,x.origin,x.key,x.host);status!=403{t.Fatalf("expected 403, got %d for %+v",status,x)}
 }
 if status,body:=req(http.MethodGet,"/","","",host);status!=200||!strings.Contains(body,"test-token")||!strings.Contains(body,"Monitor en vivo"){t.Fatalf("HTML %d %q",status,body)}
 if status,_:=req(http.MethodPost,"/web/api/agent","http://"+host,"test-token",host);status!=400{t.Fatalf("invalid agent request got %d",status)}
 h.work.Lock();status,_:=req(http.MethodPost,"/api/chat","http://"+host,"test-token",host);h.work.Unlock()
 if status!=429{t.Fatal(status)}
}
func TestTerminalAgentWebOptions(t *testing.T) {
 args,ok:=splitWebFlag([]string{"qwen4:35b-a3b","--web","--no-open"});if !ok{t.Fatal("flag missed")}
 o,e:=parseWebOptions(args);if e!=nil||o.model!="qwen4:35b-a3b"||o.open||o.port!=11436{t.Fatal(o,e)}
 if _,e=parseWebOptions([]string{"--port","-1"});e==nil{t.Fatal("invalid port accepted")}
 if _,ok=splitWebFlag([]string{"model","explain","--web"});ok{t.Fatal("prompt interpreted as flag")}
}
