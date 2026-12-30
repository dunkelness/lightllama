package main
import (
 "testing"
 "sync/atomic"
)
func TestQwen4ModelExactRowsReuseAndBound(t *testing.T){
 c:=newModelExactRows[int](2*(4*2+128),2)
 calls:=0;var hits atomic.Int64
 fetch:=func(id int)([]float32,error){calls++;return []float32{float32(id),float32(id+1)},nil}
 a,_:=c.get(2,fetch,&hits);b,_:=c.get(2,fetch,&hits)
 if calls!=1||hits.Load()!=1||!sameFloatBits(a,b){t.Fatal(calls,hits.Load(),a,b)}
 c.get(3,fetch,&hits);c.get(4,fetch,&hits);c.get(2,fetch,&hits)
 if calls!=4||len(c.entries)!=2||c.bytes>c.budget{t.Fatal(calls,len(c.entries),c.bytes)}
}
