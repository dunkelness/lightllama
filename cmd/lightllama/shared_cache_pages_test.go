package main
import "testing"

func TestFetchCacheSharedMetalPageLifetime(t *testing.T){
 var r sharedPageRegistry
 c,other:=new(expertFetchCache),new(expertFetchCache)
 data:=make([]byte,270336)
 data[12]=29
 h:=r.hostAdd(c,"expert",data)
 if r.lookup(c,"expert",0)!=nil || r.overlapBytes()!=0 {t.Fatal("host only must not count as device resident")}
 g:=r.deviceAdd(data)
 if g!=h || r.overlapBytes()!=int64(len(data)){t.Fatal("overlap missing")}
 if r.deviceAdd(data)!=g || r.overlapBytes()!=int64(len(data)){t.Fatal("duplicate device ref counted twice")}
 r.hostDrop(h)
 if r.overlapBytes()!=0{t.Fatal("host eviction left double charge")}
 got:=r.lookup(c,"expert",int64(len(data)))
 if len(got)!=len(data) || &got[0]!=&data[0] || got[12]!=29{t.Fatal("shared page not reused")}
 if r.lookup(other,"expert",0)!=nil || r.lookup(c,"expert",1)!=nil{t.Fatal("scope/size mismatch")}
 if r.hostAdd(c,"expert",got)!=h || r.overlapBytes()!=int64(len(data)){t.Fatal("readmission did not restore overlap")}
 r.deviceDrop(g)
 if r.lookup(c,"expert",0)==nil{t.Fatal("early release")}
 r.deviceDrop(g)
 if r.overlapBytes()!=0 || r.lookup(c,"expert",0)!=nil{t.Fatal("stale device ownership")}
 r.hostDrop(h)
 if len(r.byKey)!=0 || len(r.byPtr)!=0{t.Fatal("page retained without an owner")}
}
func TestFetchCacheSharedMetalPageReplacement(t *testing.T){
 var r sharedPageRegistry
 c:=new(expertFetchCache)
 old:=r.hostAdd(c,"x",make([]byte,10))
 r.deviceAdd(old.data);r.hostDrop(old)
 next:=r.hostAdd(c,"x",make([]byte,10))
 r.deviceAdd(next.data)
 r.deviceDrop(old)
 if r.lookup(c,"x",0)==nil{t.Fatal("old eviction erased new entry")}
 r.deviceDrop(next);r.hostDrop(next)
 if len(r.byKey)!=0 || len(r.byPtr)!=0 {t.Fatal("leaked ownership")}
}
