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
 p.quality[3]=lookaheadScore{hits:31,total:40};p.qualityBatch[2]=lookaheadScore{hits:20,total:30};p.modeLead=[2]int{3,4};p.dirty=64;p.flushCounts()
 if _,e:=os.Stat(path);e!=nil{t.Fatal(e)}
 q:=newExpertLookahead(5,8,4);q.attachStore(path)
 r:=q.rows[[3]int{0,2,1}];if r==nil || r.n!=6 || r.hits[2]!=6{t.Fatal("lost counts")}
 if q.quality[3]!=p.quality[3] || q.qualityBatch[2]!=p.qualityBatch[2]{t.Fatal("lost horizon quality")}
 if q.modeLead!=p.modeLead{t.Fatal("lost mode-specific lead")}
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

func TestExpertLookaheadFailedSaveRetries(t *testing.T) {
 t.Setenv("LIGHTLLAMA_LOOKAHEAD_PERSIST","1")
 dir:=filepath.Join(t.TempDir(),"blocked")
 if err:=os.WriteFile(dir,[]byte("file"),0600);err!=nil {t.Fatal(err)}
 p:=newExpertLookahead(5,8,4)
 p.attachStore(filepath.Join(dir,"model.lookahead.bin"))
 p.train(0,2,[][]int{{1}},[][]int{{3}})
 p.dirty=64
 p.flushCounts()
 if p.dirty!=64 || !p.lastSaved.IsZero(){t.Fatal("failed save consumed retry window")}
 if err:=os.Remove(dir);err!=nil{t.Fatal(err)}
 p.flushCounts()
 q:=newExpertLookahead(5,8,4);q.attachStore(p.path)
 r:=q.rows[[3]int{0,2,1}]
 if r==nil || r.hits[3]!=1 || r.active[0]&(1<<3)==0 {t.Fatal("learned row not restored")}
}

func TestExpertLookaheadLearnedHorizonOrder(t *testing.T){
 t.Setenv("LIGHTLLAMA_ADAPTIVE_LOOKAHEAD","1")
 p:=newExpertLookahead(8,8,4)
 p.lead=4
 p.quality[2]=lookaheadScore{hits:60,total:64}
 p.quality[3]=lookaheadScore{hits:40,total:64}
 p.quality[4]=lookaheadScore{hits:20,total:64}
 order:=p.learnedHorizonOrder(&p.quality)
 if order[0]!=2 || order[1]!=3 || order[2]!=4 {t.Fatal(order)}
 order=p.learnedHorizonOrder(&p.qualityBatch)
 if order[0]!=4{t.Fatal("cold prefill must preserve lead",order)}
}

func TestExpertLookaheadAdaptiveBreadth(t *testing.T){
 t.Setenv("LIGHTLLAMA_ADAPTIVE_LOOKAHEAD","1")
 p:=newExpertLookahead(8,8,4)
 if p.candidateBudget(&p.quality,false)!=6{t.Fatal("cold start")}
 p.quality[2]=lookaheadScore{hits:16,total:64}
 if p.candidateBudget(&p.quality,false)!=3{t.Fatal("wasteful forecasts")}
 p.quality[2]=lookaheadScore{hits:60,total:64};p.lead=3
 if p.candidateBudget(&p.quality,false)!=8 || p.candidateBudget(&p.quality,true)!=6{t.Fatal("mode breadth")}
}
