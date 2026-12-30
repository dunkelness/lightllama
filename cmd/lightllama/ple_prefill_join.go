package main

// A next-chunk PLE future may cover a smaller or larger prefix than the
// autotuner eventually chooses. The token sequence and predecessor
// window are exact, so retain its valid prefix and fetch only a missing
// tail. A failed speculative fetch is retried as normal demand.
func(m *qwen4Model) joinPLEPrefill(tokens,prev []int,planned int,result pleBatchResult,cache *prefillExactRows[uint64])([][]float32,error){
 if result.err!=nil||planned<=0||len(result.embs)!=planned{return m.pleBatchEmbeddingsCached(tokens,prev,cache)}
 n:=min(planned,len(tokens))
 embs:=result.embs[:n]
 if n==len(tokens){return embs,nil}
 tail,err:=m.pleBatchEmbeddingsCached(tokens[n:],m.earlyPrev(prev,tokens[:n]),cache)
 if err!=nil{return nil,err}
 return append(append([][]float32(nil),embs...),tail...),nil
}
