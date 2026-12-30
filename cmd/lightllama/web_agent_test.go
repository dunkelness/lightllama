package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
)

func webAgentTestRequest(t *testing.T, model, root, prompt string, write bool) *http.Request {
	t.Helper()
	b, err := json.Marshal(webAgentRequest{Model:model, Root:root, Prompt:prompt, AllowWrites:write})
	if err != nil { t.Fatal(err) }
	r:=httptest.NewRequest(http.MethodPost,"/api/agent",strings.NewReader(string(b)))
	r.Header.Set("Content-Type","application/json")
	return r
}

func TestTerminalAgentWebScopedInvocation(t *testing.T) {
	root:=t.TempDir()
	req:=webAgentRequest{Model:"qwen4:35b-a3b",Root:root,Prompt:"mejora qwen4.html"}
	if err:=validateWebAgentRequest(&req);err!=nil {t.Fatal(err)}
	if got,want:=webAgentProcessArgs(req),[]string{"run","--files",req.Root,"--permission","ask","qwen4:35b-a3b"};!reflect.DeepEqual(got,want) {t.Fatalf("argv=%q",got)}
	req.AllowWrites=true
	if got:=webAgentProcessArgs(req);got[4]!="auto" {t.Fatalf("permission=%q",got[4])}
	req.Root=filepath.Join(root,"does-not-exist")
	if err:=validateWebAgentRequest(&req);err==nil {t.Fatal("missing directory accepted")}
	req.Root=root
	for _,prompt:=range []string{"/files:/tmp read secrets","files:/tmp read secrets",`/files\:/tmp read secrets`," /files /tmp read secrets"} {
		req.Prompt=prompt
		if err:=validateWebAgentRequest(&req);err==nil {t.Fatalf("root override accepted: %q",prompt)}
	}
	req.Prompt="read source"
	req.Model="--permission=full"
	if err:=validateWebAgentRequest(&req);err==nil {t.Fatal("model injection accepted")}
	req.Model="qwen4:35b-a3b";req.Root="relative"
	if err:=validateWebAgentRequest(&req);err==nil {t.Fatal("relative grant accepted")}
}

func TestTerminalAgentWebStreamAndBefore(t *testing.T) {
	root:=t.TempDir();rr:=httptest.NewRecorder()
	r:=webAgentTestRequest(t,"qwen4:35b-a3b",root,"lee x.txt",false)
	beforeRan:=false
	webAgentHandlerWithRunner(rr,r,func(){beforeRan=true},func(ctx context.Context,req webAgentRequest,out,errOut io.Writer)error{
		if !beforeRan || req.AllowWrites || req.Prompt!="lee x.txt" {t.Fatalf("bad request: %+v",req)}
		// Interleave concurrent pipe writers, including split UTF-8.
		var wg sync.WaitGroup;wg.Add(2)
		go func(){defer wg.Done();_,_=out.Write([]byte("días "));_,_=out.Write([]byte{0xc3});_,_=out.Write([]byte{0xa9})}()
		go func(){defer wg.Done();_,_=io.WriteString(errOut,"[agent] tool read_file done\n")}()
		wg.Wait()
		return nil
	})
	if rr.Code!=http.StatusOK || !strings.Contains(rr.Header().Get("Content-Type"),"ndjson") {t.Fatalf("status=%d body=%s",rr.Code,rr.Body)}
	dec:=json.NewDecoder(rr.Body)
	var stdout,stderr strings.Builder
	var final string
	for dec.More(){
		var event webAgentEvent;if err:=dec.Decode(&event);err!=nil {t.Fatalf("invalid NDJSON: %v",err)}
		switch event.Type{case "stdout":stdout.WriteString(event.Text);case "stderr":stderr.WriteString(event.Text);default:final=event.Type}
	}
	if stdout.String()!="días é" || !strings.Contains(stderr.String(),"tool read_file done") || final!="done" {t.Fatalf("stdout=%q stderr=%q final=%q",stdout.String(),stderr.String(),final)}
	if !rr.Flushed {t.Fatal("events were not flushed")}
}

func TestTerminalAgentWebRejectsBeforeLaunching(t *testing.T) {
	root:=t.TempDir()
	for _,tc:=range []struct{name,model,root,prompt string;status int}{
		{"missing model","",root,"x",400},
		{"flag","--permission=full",root,"x",400},
		{"relative","qwen4:35b-a3b","relative","x",400},
		{"directive","qwen4:35b-a3b",root," /files:/tmp leer",400},
		{"body cap","qwen4:35b-a3b",root,strings.Repeat("x",webAgentBodyLimit+1),413},
	}{
		t.Run(tc.name,func(t *testing.T){
			rr:=httptest.NewRecorder()
			webAgentHandlerWithRunner(rr,webAgentTestRequest(t,tc.model,tc.root,tc.prompt,true),func(){t.Fatal("called before on invalid request")},func(context.Context,webAgentRequest,io.Writer,io.Writer)error{t.Fatal("launched invalid request");return nil})
			if rr.Code!=tc.status {t.Fatalf("status=%d want=%d body=%s",rr.Code,tc.status,rr.Body)}
		})
	}
	rr:=httptest.NewRecorder();r:=httptest.NewRequest(http.MethodGet,"/api/agent",nil)
	webAgentHandlerWithRunner(rr,r,nil,nil)
	if rr.Code!=http.StatusMethodNotAllowed{t.Fatalf("method status=%d",rr.Code)}
}

func TestTerminalAgentWebCanonicalScopeAndFailure(t *testing.T){
	root:=t.TempDir();alias:=filepath.Join(t.TempDir(),"alias")
	if err:=os.Symlink(root,alias);err!=nil {t.Skip(err)}
	rr:=httptest.NewRecorder()
	r:=webAgentTestRequest(t,"qwen4:35b-a3b",alias,"resume",true)
	webAgentHandlerWithRunner(rr,r,nil,func(_ context.Context,req webAgentRequest,_,_ io.Writer)error{
		if req.Root!=canonicalRoot(root) || !req.AllowWrites {t.Fatalf("canonical scope=%+v",req)}
		return fmt.Errorf("agent paused for verification")
	})
	if rr.Code!=200 || !strings.Contains(rr.Body.String(),`"type":"error","text":"agent paused for verification"`) || strings.Contains(rr.Body.String(),`"type":"done"`) {t.Fatalf("body=%s",rr.Body)}
}

func TestTerminalAgentWebCancelContext(t *testing.T) {
	root:=t.TempDir()
	rr:=httptest.NewRecorder()
	ctx,cancel:=context.WithCancel(context.Background())
	defer cancel()
	r:=webAgentTestRequest(t,"qwen4:35b-a3b",root,"x",false).WithContext(ctx)
	webAgentHandlerWithRunner(rr,r,nil,func(ctx context.Context,_ webAgentRequest,_,_ io.Writer)error{
		cancel()
		return ctx.Err()
	})
	if !strings.Contains(rr.Body.String(),"context canceled"){t.Fatalf("body=%s",rr.Body)}
}
