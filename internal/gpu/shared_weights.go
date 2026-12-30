package gpu

// Experimental shared host/Metal weights. Only the engine's immutable
// weight path opts in; the public UploadMatVecQ retains copy semantics.
import (
 "os"
 "runtime"
 "sync/atomic"
 "unsafe"
)

type SharedResidentBackend interface {
 UploadSharedMatVecQ(typ uint32,weights []byte,rows,cols int)(ResidentMatrix,error)
}

var sharedUploadCount,sharedUploadBytes,sharedUploadFallbacks atomic.Int64
func SharedWeightUploadStats()(int64,int64,int64){return sharedUploadCount.Load(),sharedUploadBytes.Load(),sharedUploadFallbacks.Load()}
func SharedWeightsEnabled()bool{
 v:=os.Getenv("LIGHTLLAMA_METAL_SHARED_WEIGHTS")
 return runtime.GOOS=="darwin" && runtime.GOARCH=="arm64" && (v=="1" || v=="force")
}
func sharedPageLength(a []byte,page int)int{
 if len(a)==0 || page<=0 || page&(page-1)!=0 || len(a)>int(^uint(0)>>1)-page{return 0}
 n:=(len(a)+page-1)&^(page-1)
 if uintptr(unsafe.Pointer(&a[0]))%uintptr(page)!=0 || cap(a)<n{return 0}
 return n
}
func alignWeightBytes(data []byte,page int)[]byte{
 if len(data)==0 || page<=0 || page&(page-1)!=0 || len(data)>int(^uint(0)>>1)-2*page{return data}
 if sharedPageLength(data,page)>0{return data}
 n:=(len(data)+page-1)&^(page-1)
 raw:=make([]byte,n+page-1)
 offset:=int((uintptr(page)-uintptr(unsafe.Pointer(&raw[0]))%uintptr(page))%uintptr(page))
 out:=raw[offset:offset+len(data):offset+n]
 copy(out,data)
 return out
}
// Retains the exact payload length and provides backing padding for Metal.
// Only large expert slices are worth the bounded extra alignment overhead.
func PrepareSharedWeightBytes(data []byte)[]byte{
 if !SharedWeightsEnabled() || len(data)<128<<10{return data}
 return alignWeightBytes(data,os.Getpagesize())
}
