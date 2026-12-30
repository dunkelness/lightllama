package main

import (
 "crypto/sha256"
 "encoding/json"
 "fmt"
 "os"
 "strconv"
 "strings"
 "unicode/utf8"
)

const agentDraftChunkBytes = 12 << 10

// Drafts are private task-state data, not executable tools or workspace writes.
func draftFingerprint(w *agentWorkspace, path string) (string, string, error) {
 if strings.TrimSpace(path)=="" {return "", "", fmt.Errorf("draft path required")}
 real,err:=w.resolve(path)
 if err!=nil{return "", "", err}
 rel:=w.rel(real)
 if rel=="." || rel==".lightllama-agent" || strings.HasPrefix(rel,".lightllama-agent/"){return "", "", fmt.Errorf("invalid draft target")}
 info,err:=os.Stat(real)
 if os.IsNotExist(err){return rel,"missing",nil}
 if err!=nil{return "", "", err}
 if !info.Mode().IsRegular() || info.Size()>16<<20{return "", "", fmt.Errorf("draft target must be a regular file <=16MiB")}
 b,err:=os.ReadFile(real)
 if err!=nil{return "", "", err}
 return rel,fmt.Sprintf("%x",sha256.Sum256(b)),nil
}

func (st *agentTaskState) startDraft(w *agentWorkspace,path,content string)(string,error){
 if st.DraftPath!="" {return "",fmt.Errorf("a draft is already pending")}
 if len(content)>agentMaxWriteBytes || !utf8.ValidString(content){return "",fmt.Errorf("invalid draft content")}
 rel,hash,err:=draftFingerprint(w,path)
 if err!=nil{return "",err}
 st.DraftPath,st.DraftOriginalHash,st.DraftContent=rel,hash,content
 return st.draftReceipt(),nil
}

func (st *agentTaskState) draftReceipt() string {
 if st.DraftPath=="" {return ""}
 tail:=st.DraftContent
 if len(tail)>600 {i:=len(tail)-600;for i<len(tail)&& !utf8.RuneStart(tail[i]){i++};tail=tail[i:]}
 return fmt.Sprintf("Private source draft: path=%q exact byte offset=%d. Original untouched. Append only the next fragment using write_chunk; commit at this offset only when the entire file is complete. Last draft bytes:\n%s",st.DraftPath,len(st.DraftContent),tail)
}

func (st *agentTaskState) checkDraft(w *agentWorkspace,args agentToolArgs) error {
 if st.DraftPath=="" {return fmt.Errorf("no pending draft")}
 rel,_,err:=draftFingerprint(w,args.Path)
 if err!=nil{return err}
 if rel!=st.DraftPath || args.Offset!=int64(len(st.DraftContent)){return fmt.Errorf("draft path/offset mismatch; %s",st.draftReceipt())}
 return nil
}

func (st *agentTaskState) clearDraft(){st.DraftPath="";st.DraftContent="";st.DraftOriginalHash=""}

func (st *agentTaskState) draftPreview(w *agentWorkspace,args agentToolArgs) string {
 if err:=st.checkDraft(w,args);err!=nil{return err.Error()}
 real,err:=w.resolve(st.DraftPath)
 if err!=nil{return err.Error()}
 old,_:=os.ReadFile(real)
 diff:=simpleDiff(string(old),st.DraftContent)
 if len(diff)>4000 {diff=diff[:4000]+"\n..."}
 return fmt.Sprintf("Commit complete draft (%d bytes):\n%s",len(st.DraftContent),diff)
}

func (st *agentTaskState) applyDraft(w *agentWorkspace,args agentToolArgs)(string,error){
 if len(args.Content)>agentDraftChunkBytes || !utf8.ValidString(args.Content){return "",fmt.Errorf("chunk exceeds 12KiB or is invalid UTF-8")}
 if args.Mode=="start" {
  if args.Offset!=0{return "",fmt.Errorf("draft start offset must be zero")}
  return st.startDraft(w,args.Path,args.Content)
 }
 if err:=st.checkDraft(w,args);err!=nil{return "",err}
 switch args.Mode {
 case "append":
  if args.Content=="" || len(st.DraftContent)+len(args.Content)>agentMaxWriteBytes{return "",fmt.Errorf("empty chunk or draft size limit exceeded")}
  st.DraftContent+=args.Content
  return st.draftReceipt(),nil
 case "discard":
  if args.Content!="" {return "",fmt.Errorf("discard must not include content")}
  st.clearDraft()
  return "Private draft discarded; original unchanged",nil
 case "commit":
  if args.Content!="" || st.DraftContent=="" {return "",fmt.Errorf("commit requires a nonempty complete draft and no additional content")}
  _,hash,err:=draftFingerprint(w,args.Path)
  if err!=nil{return "",err}
  if hash!=st.DraftOriginalHash{return "",fmt.Errorf("original changed since draft began; discard and re-read before replacing")}
  args.Content=st.DraftContent
  args.Path=st.DraftPath
  out,err:=w.toolWrite(args)
  if err!=nil{return "",err}
  st.clearDraft()
  return out,nil
 default:return "",fmt.Errorf("unknown draft mode: %s",args.Mode)
 }
}

// Salvage an unambiguous truncated write into private draft state only.
// The path, mode and offset must be complete before content begins.
// Never infer a missing path/offset or execute partial shell/edit/commit.
func partialDraftArgs(name string, fields map[string]string, content string)(agentToolArgs,bool){
 if len(content)<128 || len(content)>agentDraftChunkBytes || !utf8.ValidString(content) || strings.ContainsRune(content,'\uFFFD') {return agentToolArgs{},false}
 args:=agentToolArgs{Path:fields["path"],Content:content}
 if args.Path==""{return agentToolArgs{},false}
 if name=="write_file" && len(fields)==1 {args.Mode="start";return args,true}
 if name!="write_chunk" || len(fields)!=3{return agentToolArgs{},false}
 args.Mode=fields["mode"]
 off,err:=strconv.ParseInt(fields["offset"],10,64)
 if err!=nil || off<0 || (args.Mode!="append" && (args.Mode!="start" || off!=0)){return agentToolArgs{},false}
 args.Offset=off
 return args,true
}
func (st *agentTaskState) recoverDraft(w *agentWorkspace,args agentToolArgs)(string,error){
 if args.Mode=="start" && st.DraftPath!="" {return "",fmt.Errorf("existing draft requires exact append offset")}
 return st.applyDraft(w,args)
}
func recoverTruncatedAgentWrite(reply string)(string,string,bool){
 args,ok:=recoverTruncatedAgentFragment(reply)
 if !ok || args.Mode!="start" {return "","",false}
 return args.Path,args.Content,true
}
func recoverTruncatedAgentFragment(reply string)(agentToolArgs,bool){
 bad:=func()(agentToolArgs,bool){return agentToolArgs{},false}
 reply=strings.TrimSpace(reply)
 if strings.HasPrefix(reply,"<tool_call>") {
  if strings.Count(reply,"<tool_call>")!=1 || strings.Contains(reply,"</tool_call>"){return bad()}
  reply=strings.TrimSpace(strings.TrimPrefix(reply,"<tool_call>"))
 }
 if strings.HasPrefix(reply,"<function=") {
  raw:=reply
  if strings.Contains(raw,"</function>") || strings.Count(raw,"<function=")!=1 {return bad()}
  name,rest,ok:=strings.Cut(strings.TrimPrefix(raw,"<function="),">")
  if !ok || (name!="write_file" && name!="write_chunk"){return bad()}
  fields:=map[string]string{}
  for {
   rest=strings.TrimLeft(rest," \t\r\n")
   if !strings.HasPrefix(rest,"<parameter="){return bad()}
   key,body,ok:=strings.Cut(strings.TrimPrefix(rest,"<parameter="),">")
   if !ok {return bad()}
   if key=="content" {
    if strings.Contains(body,"</parameter>"){return bad()} // complete argument is not partial source
    body=strings.TrimPrefix(strings.TrimPrefix(body,"\r\n"),"\n")
    cut:=strings.LastIndexByte(body,'\n')
    if cut<0{return bad()}
    return partialDraftArgs(name,fields,body[:cut+1])
   }
   if key!="path" && key!="mode" && key!="offset" {return bad()}
   if _,exists:=fields[key];exists{return bad()}
   value,remaining,ok:=strings.Cut(body,"</parameter>")
   if !ok || strings.Contains(value,"<parameter="){return bad()}
   fields[key]=strings.TrimSpace(value);rest=remaining
  }
 }
 // Hermes: parse complete structural tokens, then decode only through
 // the last complete escaped newline in the truncated content value.
 raw:=reply
 d:=json.NewDecoder(strings.NewReader(raw));d.UseNumber()
 expect:=func(want any)bool{v,e:=d.Token();return e==nil&&v==want}
 if !expect(json.Delim('{')) || !expect("name"){return bad()}
 v,e:=d.Token();name,ok:=v.(string)
 if e!=nil || !ok || (name!="write_file" && name!="write_chunk") || !expect("arguments") || !expect(json.Delim('{')){return bad()}
 fields:=map[string]string{}
 for {
  v,e=d.Token();key,ok:=v.(string)
  if e!=nil || !ok{return bad()}
  if key=="content"{break}
  if key!="path" && key!="mode" && key!="offset"{return bad()}
  if _,exists:=fields[key];exists{return bad()}
  v,e=d.Token();if e!=nil{return bad()}
  switch val:=v.(type){case string:fields[key]=val;case json.Number:if key!="offset"{return bad()};fields[key]=string(val);default:return bad()}
 }
 rest:=strings.TrimSpace(raw[d.InputOffset():])
 if !strings.HasPrefix(rest,":"){return bad()}
 rest=strings.TrimSpace(rest[1:])
 if !strings.HasPrefix(rest,"\""){return bad()}
 cut:=0
 for i:=1;i<len(rest);i++ {
  c:=rest[i]
  if c=='"' {return bad()}
  if c<' ' {break}
  if c!='\\' {continue}
  i++
  if i>=len(rest){break}
  switch rest[i] {
  case 'n':cut=i+1
  case 'u':
   if i+4>=len(rest){i=len(rest);break}
   i+=4
  case '"','\\','/','b','f','r','t':
  default:i=len(rest)
  }
 }
 if cut==0{return bad()}
 var content string
 if json.Unmarshal([]byte(rest[:cut]+"\""),&content)!=nil{return bad()}
 return partialDraftArgs(name,fields,content)
}
