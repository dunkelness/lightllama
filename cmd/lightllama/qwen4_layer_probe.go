package main
import (
 "math"
 "os"
 "strconv"
 "sync/atomic"
 "time"
)
var intermediateProbeCount,intermediateProbeHits,intermediateProbeNS atomic.Int64
// Diagnostic only. One-based layer number; never emit the draft or
// alter router decisions. Run at most one probe every 64 forwarded tokens.
func qwen4ProbeLayer(pos,layers int)int{
 raw:=os.Getenv("LIGHTLLAMA_LAYER_PROBE")
 if raw=="" || pos%64!=0 || nativeResources.level.Load()!=0{return -1}
 n,err:=strconv.Atoi(raw);if err!=nil || n<1 || n>=layers{return -1};return n-1
}
func logitsArgmaxExact(xs []float32)int{
 best:=-1
 for i,x:=range xs {if math.IsNaN(float64(x)){continue};if best<0 || x>xs[best]{best=i}}
 return best
}
func(m *qwen4Model) probeIntermediateHead(residual []float32,head hcWeights,final []float32){
 started:=time.Now();defer func(){intermediateProbeNS.Add(int64(time.Since(started)))}()
 mixed,_,err:=m.hcMix(residual,head);if err!=nil{return}
 draft,err:=m.src.lmHead(mixed);if err!=nil||len(draft)!=len(final){return}
 a,b:=logitsArgmaxExact(draft),logitsArgmaxExact(final)
 if a<0 || b<0{return}
 intermediateProbeCount.Add(1);if a==b{intermediateProbeHits.Add(1)}
}
