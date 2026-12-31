package main

// Shared immutable expert pages have two independent lifetimes: the fetch
// cache entry and the Metal resident buffer. The registry does not keep a
// third copy or prolong residency beyond those owners. Lock order: caller
// may hold either cache's mutex; this mutex never calls either cache.
import (
 "sync"
 "sync/atomic"
)
type sharedPageKey struct { owner *expertFetchCache; key string }
type sharedPage struct {
 key sharedPageKey
 data []byte
 host bool
 gpu int
}
type sharedPageRegistry struct {
 mu sync.Mutex
 byKey map[sharedPageKey]*sharedPage
 byPtr map[*byte]*sharedPage
 overlap int64
}
var sharedExpertPages sharedPageRegistry
var sharedExpertHits,sharedExpertHitBytes atomic.Int64

func (r *sharedPageRegistry) hostAdd(c *expertFetchCache,key string,data []byte)*sharedPage {
 if len(data)==0{return nil}
 r.mu.Lock();defer r.mu.Unlock()
 k:=sharedPageKey{c,key}
 if p:=r.byPtr[&data[0]];p!=nil {
  if p.key!=k || len(p.data)!=len(data){return nil}
  if !p.host {p.host=true;if p.gpu>0 {r.overlap+=int64(len(data))}}
  r.byKey[k]=p
  return p
 }
 if r.byKey==nil {r.byKey=make(map[sharedPageKey]*sharedPage);r.byPtr=make(map[*byte]*sharedPage)}
 p:=&sharedPage{key:k,data:data,host:true}
 r.byKey[k]=p;r.byPtr[&data[0]]=p
 return p
}
func (r *sharedPageRegistry) removeDead(p *sharedPage) {
 if p.host || p.gpu!=0{return}
 if r.byKey[p.key]==p {delete(r.byKey,p.key)}
 delete(r.byPtr,&p.data[0])
}
func (r *sharedPageRegistry) hostDrop(p *sharedPage){
 if p==nil{return};r.mu.Lock();defer r.mu.Unlock()
 if !p.host{return}
 p.host=false;if p.gpu>0 {r.overlap-=int64(len(p.data))}
 r.removeDead(p)
}
func (r *sharedPageRegistry) deviceAdd(data []byte)*sharedPage{
 if len(data)==0{return nil}
 r.mu.Lock();defer r.mu.Unlock()
 p:=r.byPtr[&data[0]]
 if p==nil || len(p.data)!=len(data){return nil}
 if p.gpu==0 && p.host {r.overlap+=int64(len(data))}
 p.gpu++
 return p
}
func (r *sharedPageRegistry) deviceDrop(p *sharedPage){
 if p==nil{return};r.mu.Lock();defer r.mu.Unlock()
 if p.gpu<=0{return}
 p.gpu--
 if p.gpu==0 && p.host {r.overlap-=int64(len(p.data))}
 r.removeDead(p)
}
func (r *sharedPageRegistry) lookup(c *expertFetchCache,key string,want int64)[]byte{
 r.mu.Lock();defer r.mu.Unlock()
 p:=r.byKey[sharedPageKey{c,key}]
 if p==nil || p.gpu==0 || (want>0 && int64(len(p.data))!=want){return nil}
 // The returned slice is a normal Go reference, safe even after Metal
 // unpins its allocation; clients must treat the immutable bytes read-only.
 return p.data
}
func (r *sharedPageRegistry) overlapBytes()int64{r.mu.Lock();defer r.mu.Unlock();return r.overlap}
