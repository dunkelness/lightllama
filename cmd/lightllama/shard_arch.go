package main

// Shard-aware architecture assembly.
//
// loadArchModel (architecture.go) loads every tensor from one Model file
// at Merged.DataStart offsets. Handing it a split model's merged view
// (the old nativeDecode wiring) fetches tensors living in shards 2..N
// from shard 1's file at wrong offsets — for DeepSeek-V4.1-Flash shard
// 1/5 is a 5,782,365-byte header-only file, so those Ranges are past
// EOF or, worse, silently wrong bytes on other splits. This file is the
// multi-shard counterpart: config/tokenizer come from the merged view,
// but resident weights, routed experts, embedding rows and lm-head rows
// are all fetched from the shard that owns the tensor, reusing the
// shardSet loaders in shard.go. Assembly still performs no weight I/O
// beyond the up-front embedding/head dequantizability check, and
// unsupported architecture pieces (MLA, SSM, IQ embedding, ...) fail
// here with the tensor named, never as fabricated generation.

import (
	"fmt"
	"sync"
)

// tensorRawRowFetcher is tensorRowFetcher without the dequant step,
// routed to the owning shard, for the quantized lm-head. ok=false when
// rows are not block-aligned (caller keeps the dequantized chunk path).
func (s *shardSet) tensorRawRowFetcher(name string, hidden int) (rawRowFetcher, uint32, bool) {
	st, ok := s.tensor(name)
	if !ok {
		return nil, 0, false
	}
	rowBytes, aligned := tensorRowBytes(st.Tensor, hidden)
	if !aligned {
		return nil, 0, false
	}
	sm := s.shardModel(st.Shard)
	base := st.absOffset()
	typ := st.Tensor.Type
	// Persistent index row geometry is the principal source when
	// attached (index_wiring.go); header geometry is the fallback.
	if ism, istart, irowBytes, ityp, iok := s.indexRowGeometry(name, hidden); iok {
		sm, base, rowBytes, typ = ism, istart, irowBytes, ityp
	}
	return func(start, count int) ([]byte, error) {
		length := int64(count) * rowBytes
		byteStart := base + int64(start)*rowBytes
		key := rowChunkCacheKey(sm, name, start, count, byteStart, length)
		data, _, err := fetchModelChunk(sm, key, byteStart, length)
		return data, err
	}, typ, true
}

// fetchPLEPagedRow fetches an exact row from a small aligned page. Existing
// single-row chunks remain useful; a page is only requested when that exact
// row is not already cached. Concurrent requests for the same page use the
// existing range-cache singleflight. Quantization is decoded AFTER slicing,
// so the returned bytes are identical to the single-row path.
// The page never crosses the tensor boundary and failure falls back to the
// exact original request (e.g. unavailable range or network issue).
func fetchPLEPagedRow(start, pageRows int, totalRows uint64, rowBytes int64,
    cached func(int,int) bool, load func(int,int)([]byte,error)) ([]byte,error) {
    if pageRows<=1 || start<0 || uint64(start)>=totalRows || rowBytes<=0 ||
        cached(start,1) {
        return load(start,1)
    }
    // Clamp overfetch to 16 KiB, even on an unexpectedly wide table.
    pageRows=min(pageRows,int((16<<10)/rowBytes))
    if pageRows<=1 { return load(start,1) }
    base:=start-start%pageRows
    count:=pageRows
    if left:=totalRows-uint64(base); left<uint64(count) { count=int(left) }
    if count<=1 {return load(start,1)}
    plePageLookups.Add(1)
    data,err:=load(base,count)
    if err!=nil || int64(len(data))!=int64(count)*rowBytes {
        plePageFallbacks.Add(1)
        return load(start,1)
    }
    offset:=int64(start-base)*rowBytes
    return data[offset:offset+rowBytes],nil
}

// shardTensorRowFetcher is tensorRowFetcher routed to the owning shard:
// row Ranges use that shard's file and DataStart, and the SSD cache key
// carries the shard file name so rows never collide across shards.
func (s *shardSet) tensorRowFetcher(name string, hidden int) (func(start, count int) ([]float32, error), error) {
	st, ok := s.tensor(name)
	if !ok {
		return nil, fmt.Errorf("tensor %s not in any of %d shard(s) of %s", name, len(s.Files), s.Model.File)
	}
	rowBytes, aligned := tensorRowBytes(st.Tensor, hidden)
	if !aligned {
		var once sync.Once
		var whole []float32
		var wholeErr error
		return func(start, count int) ([]float32, error) {
			once.Do(func() { whole, _, wholeErr = s.loadTensor(name) })
			if wholeErr != nil {
				return nil, wholeErr
			}
			if (start+count)*hidden > len(whole) {
				return nil, fmt.Errorf("%s: rows [%d,%d) beyond %d values", name, start, start+count, len(whole))
			}
			return append([]float32(nil), whole[start*hidden:(start+count)*hidden]...), nil
		}, nil
	}
	sm := s.shardModel(st.Shard)
	base := st.absOffset()
	typ := st.Tensor.Type
	if ism, istart, irowBytes, ityp, iok := s.indexRowGeometry(name, hidden); iok {
		sm, base, rowBytes, typ = ism, istart, irowBytes, ityp
	}
	fetchRows := func(start, count int) ([]byte,error) {
		length := int64(count) * rowBytes
		byteStart := base + int64(start)*rowBytes
		key := rowChunkCacheKey(sm, name, start, count, byteStart, length)
		data, _, err := fetchModelChunk(sm, key, byteStart, length)
		return data,err
	}
	pageRows:=0
	var totalRows uint64
	if name=="per_layer_token_embd.weight" && len(st.Tensor.Dims)==2 && speedEnvEnabled("LIGHTLLAMA_PLE_PAGE_ROWS") {
		totalRows=st.Tensor.Dims[1]
		pageRows=int(min(int64(64),max(int64(0),gpuEnvInt64("LIGHTLLAMA_PLE_PAGE_ROWS",16))))
	}
	return func(start, count int) ([]float32, error) {
		var data []byte
		var err error
		if count==1 && pageRows>1 && nativeResources.level.Load()==0 {
			data,err=fetchPLEPagedRow(start,pageRows,totalRows,rowBytes,
				func(row,n int)bool {
					length:=int64(n)*rowBytes;byteStart:=base+int64(row)*rowBytes
					key:=rowChunkCacheKey(sm,name,row,n,byteStart,length)
					return defaultExpertFetchCache().hasStored(key,length)
				},fetchRows)
		} else {data,err=fetchRows(start,count)}
		if err != nil {
			return nil, err
		}
		slice := TensorInfo{Name: name, Dims: []uint64{uint64(hidden), uint64(count)}, Type: typ}
		return dequantTensor(slice, data)
	}, nil
}

// loadArchModelShards maps a (possibly split) model into an archModel
// with every weight source routed per shard. Single-file models behave
// exactly like loadArchModel, through a 1-shard set.
func loadArchModelShards(set *shardSet) (*archModel, error) {
	if set == nil || set.Merged == nil {
		return nil, fmt.Errorf("architecture: nil shard set")
	}
	info := set.Merged
	cfg, err := parseArchConfig(info)
	if err != nil {
		return nil, err
	}
	embd, ok := set.tensor("token_embd.weight")
	if !ok {
		return nil, fmt.Errorf("architecture %s: token_embd.weight not in any of %d shard(s) of %s", cfg.Arch, len(set.Files), set.Model.File)
	}
	if err := validateDequant(embd.Tensor); err != nil {
		return nil, fmt.Errorf("architecture %s: token_embd.weight (shard %d/%d %s): %w", cfg.Arch, embd.Shard+1, len(set.Files), embd.File, err)
	}
	headName := "token_embd.weight"
	if !cfg.Tied {
		headName = "output.weight"
		head, ok := set.tensor(headName)
		if !ok {
			return nil, fmt.Errorf("architecture %s: output.weight not in any of %d shard(s) of %s", cfg.Arch, len(set.Files), set.Model.File)
		}
		if err := validateDequant(head.Tensor); err != nil {
			return nil, fmt.Errorf("architecture %s: output.weight (shard %d/%d %s): %w", cfg.Arch, head.Shard+1, len(set.Files), head.File, err)
		}
	}
	get := func(name string) ([]float32, error) {
		vals, _, err := set.loadTensor(name)
		return vals, err
	}
	getRaw := func(name string) (TensorInfo, []byte, error) {
		st, ok := set.tensor(name)
		if !ok {
			return TensorInfo{}, nil, fmt.Errorf("tensor %s not in any of %d shard(s) of %s", name, len(set.Files), set.Model.File)
		}
		data, _, err := set.fetchTensorRaw(name)
		return st.Tensor, data, err
	}
	embedRows, err := set.tensorRowFetcher("token_embd.weight", cfg.Hidden)
	if err != nil {
		return nil, err
	}
	embedRow := func(token int) ([]float32, error) { return embedRows(token, 1) }
	var lmHead func(h []float32) ([]float32, error)
	if headRaw, headType, aligned := set.tensorRawRowFetcher(headName, cfg.Hidden); aligned {
		lmHead = func(h []float32) ([]float32, error) {
			return chunkedLMHeadQuantized(h, cfg.Vocab, cfg.Hidden, lmHeadChunkRows, headType, headRaw)
		}
	} else {
		headRows, err := set.tensorRowFetcher(headName, cfg.Hidden)
		if err != nil {
			return nil, err
		}
		lmHead = func(h []float32) ([]float32, error) {
			return chunkedLMHead(h, cfg.Vocab, cfg.Hidden, lmHeadChunkRows, headRows)
		}
	}
	if keepDenseResident(info, cfg, true) {
		lmHead = residentLMHead(getRaw, headName, cfg.Vocab, cfg.Hidden, lmHead)
	}
	var experts expertSource
	if cfg.ExpertCount > 0 {
		experts = set.expertSource()
	}
	return assembleArch(info, cfg, get, getRaw, experts, embedRow, lmHead)
}
