package gpu
import ("bytes";"testing")
func TestGPUSharedWeightAlignment(t *testing.T){
 const page=16384
 src:=make([]byte,270337)
 for i:=range src {src[i]=byte(i*17)}
 out:=alignWeightBytes(src,page)
 if len(out)!=len(src) || !bytes.Equal(out,src){t.Fatal("payload changed")}
 n:=(len(src)+page-1)&^(page-1)
 if sharedPageLength(out,page)!=n || cap(out)<n{t.Fatal("invalid backing page range")}
 again:=alignWeightBytes(out,page)
 if &again[0]!=&out[0]{t.Fatal("aligned payload copied again")}
 if sharedPageLength(out[:len(out):len(out)],page)!=0{t.Fatal("missing padding accepted")}
 if sharedPageLength(nil,page)!=0 || sharedPageLength(out,3)!=0{t.Fatal("invalid page accepted")}
}
