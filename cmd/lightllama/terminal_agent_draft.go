package main

import (
 "crypto/sha256"
 "encoding/json"
 "fmt"
 "os"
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

// Salvage only an unambiguous single Hermes write_file prefix and only
// completed source lines. Nothing from a truncated call is executed.
func recoverTruncatedAgentWrite(reply string)(string,string,bool){
 reply=strings.TrimSpace(reply)
 if !strings.HasPrefix(reply,"<tool_call>") || strings.Count(reply,"<tool_call>")!=1 || strings.Contains(reply,"</tool_call>"){return "","",false}
 raw:=strings.TrimSpace(strings.TrimPrefix(reply,"<tool_call>"))
 d:=json.NewDecoder(strings.NewReader(raw))
 expect:=func(want any)bool{v,e:=d.Token();return e==nil&&v==want}
 if !expect(json.Delim('{')) || !expect("name") || !expect("write_file") || !expect("arguments") || !expect(json.Delim('{')) || !expect("path"){return "","",false}
 p,e:=d.Token();path,ok:=p.(string)
 if e!=nil || !ok || path=="" || !expect("content"){return "","",false}
 rest:=strings.TrimSpace(raw[d.InputOffset():])
 if !strings.HasPrefix(rest,":"){return "","",false}
 rest=strings.TrimSpace(rest[1:])
 if !strings.HasPrefix(rest,"\""){return "","",false}
 cut:=0
 for i:=1;i<len(rest);i++ {
  c:=rest[i]
  if c=='"' {return "","",false}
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
 if cut==0{return "","",false}
 var content string
 if json.Unmarshal([]byte(rest[:cut]+"\""),&content)!=nil || len(content)<128 || !utf8.ValidString(content) || strings.ContainsRune(content,'\uFFFD'){return "","",false}
 return path,content,true
}
