package main

import (
 "bytes"
 "fmt"
 "os"
 "path/filepath"
 "strings"
 "testing"
)

func TestRecoverTruncatedAgentDraft(t *testing.T) {
 prefix:=strings.Repeat("línea completa\n",20)
 raw:=`<tool_call>{"name":"write_file","arguments":{"path":"x.html","content":"`+strings.ReplaceAll(prefix,"\n",`\n`)+"incomplete"
 path,got,ok:=recoverTruncatedAgentWrite(raw)
 if !ok||path!="x.html"||got!=prefix{t.Fatalf("salvage: %q %q %v",path,got,ok)}
 for _,bad:=range []string{raw+`"}}</tool_call>`,`<tool_call>{"name":"shell","arguments":{"path":"x.html","content":"`+raw,raw+"<tool_call>"} {
  if _,_,ok:=recoverTruncatedAgentWrite(bad);ok{t.Fatal("ambiguous or complete call recovered")}
 }
}

func TestAgentDraftAtomicAndConflict(t *testing.T){
 root:=t.TempDir()
 w,err:=newAgentWorkspace(root);if err!=nil{t.Fatal(err)}
 file:=filepath.Join(root,"x.html")
 if err=os.WriteFile(file,[]byte("original"),0600);err!=nil{t.Fatal(err)}
 st:=&agentTaskState{}
 step:=func(mode,path,content string,off int64)error{_,err:=st.applyDraft(w,agentToolArgs{Mode:mode,Path:path,Content:content,Offset:off});return err}
 if err=step("start","x.html","<html>",0);err!=nil{t.Fatal(err)}
 if err=step("append","x.html","ok",1);err==nil{t.Fatal("invalid offset accepted")}
 if err=step("append","../outside","ok",6);err==nil{t.Fatal("escape accepted")}
 if err=step("append","x.html","ok</html>",6);err!=nil{t.Fatal(err)}
 if b,_:=os.ReadFile(file);string(b)!="original"{t.Fatal("draft altered original")}
 if err=os.WriteFile(file,[]byte("user change"),0600);err!=nil{t.Fatal(err)}
 if err=step("commit","x.html","",15);err==nil{t.Fatal("concurrent change overwritten")}
 if b,_:=os.ReadFile(file);string(b)!="user change"{t.Fatal("original lost")}
 if err=step("discard","x.html","",15);err!=nil{t.Fatal(err)}
 if err=step("start","x.html","<html>ok</html>",0);err!=nil{t.Fatal(err)}
 if err=step("commit","x.html","",15);err!=nil{t.Fatal(err)}
 if b,_:=os.ReadFile(file);string(b)!="<html>ok</html>"||st.DraftPath!=""{t.Fatalf("commit=%q state=%+v",b,st)}
}

func TestAgentDraftRecoveryEndToEnd(t *testing.T){
 root:=t.TempDir()
 t.Setenv("LIGHTLLAMA_MAX_NEW","")
 prefix:=strings.Repeat("complete line\n",20)
 raw:=`<tool_call>{"name":"write_file","arguments":{"path":"x.html","content":"`+strings.ReplaceAll(prefix,"\n",`\n`)+"incomplete"
 rest:="</html>"
 replies:=[]string{raw,
 fmt.Sprintf(`<tool_call>{"name":"write_chunk","arguments":{"path":"x.html","mode":"append","offset":%d,"content":%q}}</tool_call>`,len(prefix),rest),
 fmt.Sprintf(`<tool_call>{"name":"write_chunk","arguments":{"path":"x.html","mode":"commit","offset":%d}}</tool_call>`,len(prefix)+len(rest)),
 `<tool_call>{"name":"read_file","arguments":{"path":"x.html"}}</tool_call>`,
 "FINAL: creado y verificado."}
 var out,errOut bytes.Buffer
 var seen [][]ChatMessage
 if err:=runChat([]string{"--files",root,"--permission","full","qwen2.5:0.5b","crea x.html"},strings.NewReader(""),&out,&errOut,false,capturingAgentDeps(&replies,&seen));err!=nil{t.Fatalf("%v\n%s",err,errOut.String())}
 if b,_:=os.ReadFile(filepath.Join(root,"x.html"));string(b)!=prefix+rest{t.Fatalf("file=%q",b)}
 if st:=loadAgentTask(t,root);st.Status!=agentTaskCompleted||st.Mutations!=1||!st.Verified||st.DraftPath!=""{t.Fatalf("state=%+v",st)}
 if !strings.Contains(errOut.String(),"recovered")||seenContains(seen,"incomplete"){t.Fatalf("recovery failed: %s",errOut.String())}
}

func TestAgentFunctionalFinishGate(t *testing.T) {
 st:=&agentTaskState{Task:"mejora x.html y que funcione", Mutations:1, Verified:true}
 if _,ok,_:=st.assessFinal("FINAL: funciona.");ok{t.Fatal("unrun functional test accepted")}
 exit:=0
 st.ShellRan=true;st.LastShellExit=&exit
 if _,ok,reason:=st.assessFinal("FINAL: probado.");!ok{t.Fatalf("successful check rejected: %s",reason)}
 exit=1
 if _,ok,_:=st.assessFinal("FINAL: funciona.");ok{t.Fatal("failed test accepted")}
}

func TestAgentRecoverQwenAndAppendTruncation(t *testing.T) {
 root:=t.TempDir()
 w,err:=newAgentWorkspace(root);if err!=nil{t.Fatal(err)}
 prefix:=strings.Repeat("<div>line</div>\n",14)
 raw:="<tool_call>\n<function=write_file>\n<parameter=path>\nx.html\n</parameter>\n<parameter=content>\n"+prefix+"unfinished"
 args,ok:=recoverTruncatedAgentFragment(raw)
 if !ok||args.Path!="x.html"||args.Content!=prefix||args.Mode!="start"{t.Fatalf("bad Qwen salvage: %+v %v",args,ok)}
 st:=&agentTaskState{}
 if _,err:=st.recoverDraft(w,args);err!=nil{t.Fatal(err)}
 more:=strings.Repeat("next line\n",20)
 raw=fmt.Sprintf(`<tool_call>{"name":"write_chunk","arguments":{"path":"x.html","mode":"append","offset":%d,"content":"`,len(prefix))+strings.ReplaceAll(more,"\n",`\n`)+"partial"
 args,ok=recoverTruncatedAgentFragment(raw)
 if !ok||args.Mode!="append"||args.Content!=more{t.Fatalf("bad Hermes append salvage: %+v",args)}
 wrong:=args;wrong.Offset++
 if _,err:=st.recoverDraft(w,wrong);err==nil{t.Fatal("wrong offset accepted")}
 if _,err:=st.recoverDraft(w,args);err!=nil{t.Fatal(err)}
 if st.DraftContent!=prefix+more{t.Fatal("lost complete source")}
 if _,err:=os.Stat(filepath.Join(root,"x.html"));!os.IsNotExist(err){t.Fatal("partial source committed")}
 if _,ok:=recoverTruncatedAgentFragment(`<tool_call>{"name":"shell","arguments":{"command":"rm`);ok{t.Fatal("partial shell accepted")}
}
