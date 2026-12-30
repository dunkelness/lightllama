package main

// Bounded binary persistence for learned direct skip-layer observations.
// Only probabilities/counts derived from real router choices are stored;
// no prompts, token text, model tensors or generated content.
import (
 "bytes"
 "encoding/binary"
 "os"
 "path/filepath"
 "strings"
 "time"
)
const lookaheadStoreLimit=24<<20
const lookaheadStoreMagic="LLH1"
const lookaheadQualityBytes=2*(maxExpertLookahead+1)*4
func lookaheadMaxRows(experts int)int{return max(1,(lookaheadStoreLimit-64)/(2*experts+32))}
func (p *expertLookahead) attachStore(path string){
 if p==nil || !speedEnvEnabled("LIGHTLLAMA_LOOKAHEAD_PERSIST"){return}
 p.path=path
 info,err:=os.Stat(path)
 if err!=nil || info.Size()<=0 || info.Size()>lookaheadStoreLimit{return}
 data,err:=os.ReadFile(path);if err!=nil{return}
 p.loadCounts(data)
}
func (p *expertLookahead) loadCounts(data []byte)bool{
 if len(data)<16 || len(data)>lookaheadStoreLimit || string(data[:4])!=lookaheadStoreMagic{return false}
 u16:=func(off int)int{return int(binary.LittleEndian.Uint16(data[off:off+2]))}
 if u16(4)!=p.layers || u16(6)!=p.experts || u16(8)!=p.distance{return false}
 count:=int(binary.LittleEndian.Uint32(data[12:16]))
 stride:=8+2*p.experts
 version:=u16(10)
 offset:=16
 var quality, batch [maxExpertLookahead+1]lookaheadScore
 if version==1 || version==2 {
  offset+=lookaheadQualityBytes
  if len(data)<offset{return false}
  pos:=16
  for _,qs:=range []*[maxExpertLookahead+1]lookaheadScore{&quality,&batch} {for i:=range qs {h,n:=u16(pos),u16(pos+2);pos+=4;if h>n || n>512{return false};qs[i]=lookaheadScore{hits:int64(h),total:int64(n)}}}
 } else if version!=0{return false}
 var leads [2]int
 if version==2 {
  if len(data)<offset+4{return false}
  for i:=range leads {leads[i]=u16(offset+2*i);if leads[i]<2 || leads[i]>p.distance{return false}}
  offset+=4
 }
 if count>lookaheadMaxRows(p.experts) || count<0 || len(data)!=offset+count*stride{return false}
 rows:=make(map[[3]int]*lookaheadRow,count)
 for off:=offset;off<len(data);off+=stride{
  l,d,e,n:=u16(off),u16(off+2),u16(off+4),u16(off+6)
  if l>=p.layers || d<2 || d>p.distance || l+d>=p.layers || e>=p.experts || n<=0 || n>2048{return false}
  key:=[3]int{l,d,e}
  if rows[key]!=nil{return false}
  r:=&lookaheadRow{n:uint16(n),hits:make([]uint16,p.experts)}
  for i:=range r.hits {v:=u16(off+8+2*i);if v>n{return false};r.hits[i]=uint16(v)}
  r.rebuildActive()
  rows[key]=r
 }
 p.mu.Lock();p.rows=rows;p.quality=quality;p.qualityBatch=batch;p.modeLead=leads;p.mu.Unlock()
 return true
}
func (p *expertLookahead) flushCounts(){
 if p==nil || p.path=="" {return}
 p.storeMu.Lock()
 defer p.storeMu.Unlock()
 p.mu.Lock()
 // Avoid copying and writing many MiB after each short agent step.
 // Save when enough new routes accumulated, at most once per 2 min.
 if p.dirty<64 || (!p.lastSaved.IsZero() && time.Since(p.lastSaved)<2*time.Minute){p.mu.Unlock();return}
 var b bytes.Buffer
 b.Grow(20+lookaheadQualityBytes+len(p.rows)*(8+2*p.experts))
 b.WriteString(lookaheadStoreMagic)
 put:=func(v int){var a [2]byte;binary.LittleEndian.PutUint16(a[:],uint16(v));b.Write(a[:])}
 put(p.layers);put(p.experts);put(p.distance);put(2)
 var count [4]byte
 binary.LittleEndian.PutUint32(count[:],uint32(len(p.rows)));b.Write(count[:])
 for _,qs:=range []*[maxExpertLookahead+1]lookaheadScore{&p.quality,&p.qualityBatch} {for _,q:=range qs {put(int(q.hits));put(int(q.total))}}
 for _,lead:=range p.modeLead {put(min(p.distance,max(2,lead)))}
 for k,r:=range p.rows {put(k[0]);put(k[1]);put(k[2]);put(int(r.n));for _,h:=range r.hits{put(int(h))}}
 dirty:=p.dirty
 p.mu.Unlock()
 if b.Len()>lookaheadStoreLimit{return}
 if err:=os.MkdirAll(filepath.Dir(p.path),0700);err!=nil{return}
 if err:=writeFileAtomicGraceful(p.path,b.Bytes(),0600,".lookahead-*.tmp");err!=nil{return}
 p.mu.Lock();p.dirty=max(0,p.dirty-dirty);p.lastSaved=time.Now();p.mu.Unlock()
}
func lookaheadStorePath(m Model)string{return strings.TrimSuffix(indexMLPath(m),".ml.json")+".lookahead.bin"}
