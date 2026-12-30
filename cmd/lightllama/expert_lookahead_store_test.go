package main
import (
 "os"
 "path/filepath"
 "testing"
)
func TestExpertLookaheadPersistence(t *testing.T){
 t.Setenv("LIGHTLLAMA_LOOKAHEAD_PERSIST","1")
 path:=filepath.Join(t.TempDir(),"model.lookahead.bin")
 p:=newExpertLookahead(5,8,4)
 p.attachStore(path);p.rows[[3]int{0,2,1}]=&lookaheadRow{n:6,hits:[]uint16{0,0,6,0,0,0,0,0}}
 p.quality[3]=lookaheadScore{hits:31,total:40};p.qualityBatch[2]=lookaheadScore{hits:20,total:30};p.dirty=64;p.flushCounts()
 if _,e:=os.Stat(path);e!=nil{t.Fatal(e)}
 q:=newExpertLookahead(5,8,4);q.attachStore(path)
 r:=q.rows[[3]int{0,2,1}];if r==nil || r.n!=6 || r.hits[2]!=6{t.Fatal("lost counts")}
 if q.quality[3]!=p.quality[3] || q.qualityBatch[2]!=p.qualityBatch[2]{t.Fatal("lost horizon quality")}
 raw,e:=os.ReadFile(path);if e!=nil{t.Fatal(e)}
 raw[len(raw)-1]=255
 if q.loadCounts(raw){t.Fatal("corrupt payload accepted")}
 wrong:=newExpertLookahead(5,9,4);wrong.attachStore(path)
 if len(wrong.rows)!=0{t.Fatal("incompatible model shape")}
}
func TestExpertLookaheadAdaptiveHorizon(t *testing.T){
 p:=newExpertLookahead(8,8,4);p.lead=4
 x:=p.horizonOrder()
 if len(x)!=3 || x[0]!=4 || x[1]!=2 || x[2]!=3{t.Fatal(x)}
}
