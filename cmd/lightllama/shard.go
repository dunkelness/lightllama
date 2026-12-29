package main

// Split-GGUF (shard-aware) mapping and loading.
//
// llama.cpp split models are several complete GGUF files named
// "<name>-00001-of-0000N.gguf" ... "<name>-0000N-of-0000N.gguf". Each
// shard has its own header, tensor table and data blob; tensor offsets
// are relative to the OWNING shard's DataStart. Shard 0 carries the full
// architecture/tokenizer metadata, later shards only the split keys
// (split.no, 0-based; split.count; split.tensors.count, the total
// across all shards). Catalog examples: Qwen4-35B-A3B UD-IQ1_S is 2
// shards, DeepSeek-V4.1-Flash UD-IQ1_S is 5, Muse-Glimmer is a single
// file (no split suffix, treated as a 1-shard set).
//
// Inspecting only the first file (the old inspectModel path) silently
// misses every tensor in shards 2..N, so expert/router loads for layers
// living there fail or, worse, would fetch from the wrong file. This
// file expands the shard names, merges the per-shard headers into one
// tensor directory that remembers each tensor's shard, and loads
// tensors/experts/router weights from the shard that owns them, reusing
// the existing CDN Range + SSD chunk cache (cache keys already include
// the file name, so they are shard-correct as long as the shard's own
// Model is passed, which is what the loaders below do).
//
// Integration note: shardSet.Merged is a union view for metadata and
// tensor listing. Its Tensors' offsets are still relative to their
// owning shard, NOT to Merged.DataStart, so Merged must not be handed
// to loadTensorRemote/fetchExpertSlice directly. Use the shardSet
// loader methods (loadTensor, fetchExpertSlice, expertSource,
// loadRouterWeight, decodeFetchExperts), which route per shard.

import (
	"fmt"
	"os"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
)

// maxGGUFShards bounds name expansion so a corrupt/hostile registry
// entry cannot fan out into thousands of header fetches. Real split
// models are far below this (DeepSeek-V4.1-Flash: 5).
const maxGGUFShards = 1024

var shardNameRe = regexp.MustCompile(`^(.*)-(\d+)-of-(\d+)(\.[Gg][Gg][Uu][Ff])$`)

type shardName struct {
	prefix string // everything before "-00001-of-00002", incl. any directory
	index  int    // 1-based, as written in the file name
	count  int
	width  int // zero-padding width, preserved on expansion
	ext    string
	split  bool // false: plain single-file GGUF (e.g. Muse-Glimmer)
}

// parseShardName recognizes the llama.cpp split suffix. A name that
// looks like a split name but is inconsistent (index 0, index > count,
// mismatched padding widths, absurd count) is an error, never silently
// downgraded to a single file: that would map only part of the model.
func parseShardName(file string) (shardName, error) {
	if strings.TrimSpace(file) == "" {
		return shardName{}, fmt.Errorf("empty GGUF file name")
	}
	m := shardNameRe.FindStringSubmatch(file)
	if m == nil {
		return shardName{}, nil
	}
	if len(m[2]) != len(m[3]) {
		return shardName{}, fmt.Errorf("split GGUF %q: shard numbers %q and %q have different widths", file, m[2], m[3])
	}
	index, err1 := strconv.Atoi(m[2])
	count, err2 := strconv.Atoi(m[3])
	if err1 != nil || err2 != nil {
		return shardName{}, fmt.Errorf("split GGUF %q: unparsable shard numbers", file)
	}
	if count < 1 || count > maxGGUFShards {
		return shardName{}, fmt.Errorf("split GGUF %q: shard count %d out of range [1,%d]", file, count, maxGGUFShards)
	}
	if index < 1 || index > count {
		return shardName{}, fmt.Errorf("split GGUF %q: shard index %d out of range [1,%d]", file, index, count)
	}
	return shardName{prefix: m[1], index: index, count: count, width: len(m[2]), ext: m[4], split: true}, nil
}

// expandShardFiles returns every shard file of a model in shard order,
// starting from any one shard's name. A single-file GGUF expands to
// itself. Directory prefixes (e.g. "UD-IQ1_S/") are preserved.
func expandShardFiles(file string) ([]string, error) {
	sn, err := parseShardName(file)
	if err != nil {
		return nil, err
	}
	if !sn.split {
		return []string{file}, nil
	}
	files := make([]string, sn.count)
	for i := 1; i <= sn.count; i++ {
		files[i-1] = fmt.Sprintf("%s-%0*d-of-%0*d%s", sn.prefix, sn.width, i, sn.width, sn.count, sn.ext)
	}
	return files, nil
}

// isSplitGGUF reports whether file names a multi-shard GGUF set.
func isSplitGGUF(file string) bool {
	sn, err := parseShardName(file)
	return err == nil && sn.split && sn.count > 1
}

// shardModels returns one Model per shard, identical to m except for
// File. SizeGB stays the whole-model size on every entry (per-shard
// sizes are not known from the name); do not sum it over shards.
func shardModels(m Model) ([]Model, error) {
	files, err := expandShardFiles(m.File)
	if err != nil {
		return nil, err
	}
	models := make([]Model, len(files))
	for i, f := range files {
		models[i] = m
		models[i].File = f
	}
	return models, nil
}

// shardTensor is a tensor plus the shard that owns it. Tensor.Offset is
// relative to that shard's DataStart (kept here), never to shard 0's.
type shardTensor struct {
	Tensor    TensorInfo
	Shard     int    // 0-based shard index
	File      string // owning shard's file name
	DataStart int64  // owning shard's data start
}

// absOffset is the tensor's byte offset inside its own shard file,
// or -1 when DataStart+Offset cannot be represented in int64 (a
// corrupt/hostile header). -1 fails every downstream fetch/local
// read instead of wrapping to a plausible wrong offset.
func (st shardTensor) absOffset() int64 {
	if st.DataStart < 0 || st.Tensor.Offset > uint64(math.MaxInt64-st.DataStart) {
		return -1
	}
	return st.DataStart + int64(st.Tensor.Offset)
}

// shardSet is a merged view over all shards of one model.
type shardSet struct {
	Model   Model       // as catalogued (File may name any one shard)
	Files   []string    // shard files in order
	Shards  []*GGUFInfo // per-shard headers, same order as Files
	Merged  *GGUFInfo   // union metadata/tokenizer/tensor listing (see file header)
	Tensors []shardTensor
	byName  map[string]shardTensor
	// index is the persistent model index attached by
	// attachModelIndex (index_wiring.go): principal source of
	// tensor/expert/row ranges and expert prediction. Nil =
	// header-derived ranges/predictor (fallback, disabled, or
	// not yet attached: analyze/inspect/prewarm paths).
	index *indexWiring
	gpuNamespace atomic.Uint64
}

func (s *shardSet) shardCount() int { return len(s.Files) }

// tensor looks a tensor up in the merged directory.
func (s *shardSet) tensor(name string) (shardTensor, bool) {
	st, ok := s.byName[name]
	return st, ok
}

// shardModel is the Model pointing at shard i's file, for hfURL and
// cache keys.
func (s *shardSet) shardModel(i int) Model {
	m := s.Model
	m.File = s.Files[i]
	return m
}

func (s *shardSet) summary() string {
	return fmt.Sprintf("shards=%d tensors=%d expert_tensors=%d files=%s",
		len(s.Files), len(s.Tensors), s.Merged.ExpertTensors, strings.Join(s.Files, ","))
}

func mergeShardSlice[T comparable](dst, src []T, what string, shard int) ([]T, error) {
	if len(src) == 0 {
		return dst, nil
	}
	if len(dst) == 0 {
		return append([]T(nil), src...), nil
	}
	if !slices.Equal(dst, src) {
		return nil, fmt.Errorf("shard %d: %s conflicts with earlier shard (%d vs %d entries)", shard, what, len(src), len(dst))
	}
	return dst, nil
}

// truncateMetaValue keeps merge-conflict errors readable when a value
// is a long template/padding string.
func truncateMetaValue(v string) string {
	if len(v) > 80 {
		return v[:80] + fmt.Sprintf("...[%d bytes]", len(v))
	}
	return v
}

func splitMetadataInt(info *GGUFInfo, key string, shard int) (int, bool, error) {
	v, ok := info.Metadata[key]
	if !ok {
		return 0, false, nil
	}
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil {
		return 0, true, fmt.Errorf("shard %d: metadata %s=%q is not an integer", shard, key, v)
	}
	return n, true, nil
}

// mergeShardInfos fuses per-shard headers (in shard order) into one
// shardSet. It validates the split metadata when present (parseGGUF
// caps retained metadata, so split.* may be missing from shard 0; the
// file name expansion is the source of truth for the shard list),
// rejects duplicate tensor names and conflicting metadata/tokenizer
// arrays, and drops split.no from the merged metadata (there is no
// single value) while keeping split.count/split.tensors.count.
func mergeShardInfos(m Model, infos []*GGUFInfo) (*shardSet, error) {
	files, err := expandShardFiles(m.File)
	if err != nil {
		return nil, err
	}
	if len(infos) != len(files) {
		return nil, fmt.Errorf("model %s (%s): %d shard headers for %d shard files", m.Name, m.File, len(infos), len(files))
	}
	set := &shardSet{Model: m, Files: files, Shards: infos, byName: map[string]shardTensor{}}
	merged := &GGUFInfo{Metadata: map[string]string{}, MetadataArrays: map[string]ggufArray{}}
	splitTensorsCount, haveSplitTensorsCount := 0, false

	for i, info := range infos {
		if info == nil {
			return nil, fmt.Errorf("shard %d (%s): nil GGUF header", i, files[i])
		}
		if merged.Version == 0 {
			merged.Version = info.Version
		} else if info.Version != 0 && info.Version != merged.Version {
			return nil, fmt.Errorf("shard %d (%s): GGUF version %d, earlier shards have %d", i, files[i], info.Version, merged.Version)
		}
		if info.TensorCount != 0 && info.TensorCount != uint64(len(info.Tensors)) {
			return nil, fmt.Errorf("shard %d (%s): tensor table truncated: header says %d tensors, parsed %d",
				i, files[i], info.TensorCount, len(info.Tensors))
		}
		// Split bookkeeping, when the shard carries it.
		if n, ok, err := splitMetadataInt(info, "split.no", i); err != nil {
			return nil, err
		} else if ok && n != i {
			return nil, fmt.Errorf("shard %d (%s): split.no=%d, headers are misordered or duplicated", i, files[i], n)
		}
		if n, ok, err := splitMetadataInt(info, "split.count", i); err != nil {
			return nil, err
		} else if ok && n != len(files) {
			return nil, fmt.Errorf("shard %d (%s): split.count=%d, file name expansion has %d shards", i, files[i], n, len(files))
		}
		if n, ok, err := splitMetadataInt(info, "split.tensors.count", i); err != nil {
			return nil, err
		} else if ok {
			if haveSplitTensorsCount && n != splitTensorsCount {
				return nil, fmt.Errorf("shard %d (%s): split.tensors.count=%d conflicts with earlier %d", i, files[i], n, splitTensorsCount)
			}
			splitTensorsCount, haveSplitTensorsCount = n, true
		}
		// Metadata union; identical repeats are fine (some writers copy
		// KV into every shard), differing values are a corrupt set.
		// Padding keys are the exception: unsloth writes a
		// "unsloth.reflink_pad" string of spaces whose length varies
		// per shard to align the header, so it must neither conflict
		// nor land in the merged metadata.
		for k, v := range info.Metadata {
			if k == "split.no" || strings.HasSuffix(k, ".reflink_pad") || strings.HasSuffix(k, ".padding") {
				continue
			}
			if prev, ok := merged.Metadata[k]; ok && prev != v {
				return nil, fmt.Errorf("shard %d (%s): metadata %s=%q conflicts with earlier %q", i, files[i], k, truncateMetaValue(v), truncateMetaValue(prev))
			}
			merged.Metadata[k] = v
		}
		// Typed metadata arrays union the same way: identical repeats
		// are fine, differing values (exact uint64 PLE constants
		// included) are a corrupt set. The summary string in Metadata
		// alone would miss a same-length, same-first-element conflict.
		for k, a := range info.MetadataArrays {
			if prev, ok := merged.MetadataArrays[k]; ok && !prev.equal(a) {
				return nil, fmt.Errorf("shard %d (%s): metadata array %s (%s) conflicts with earlier (%s)",
					i, files[i], k, a.summary(), prev.summary())
			}
			cp := a
			cp.Uints = append([]uint64(nil), a.Uints...)
			cp.Ints = append([]int64(nil), a.Ints...)
			cp.Floats = append([]float64(nil), a.Floats...)
			cp.Strings = append([]string(nil), a.Strings...)
			merged.MetadataArrays[k] = cp
		}
		// Tokenizer arrays normally live only in shard 0.
		if merged.TokenizerTokens, err = mergeShardSlice(merged.TokenizerTokens, info.TokenizerTokens, "tokenizer.ggml.tokens", i); err != nil {
			return nil, err
		}
		if merged.TokenizerMerges, err = mergeShardSlice(merged.TokenizerMerges, info.TokenizerMerges, "tokenizer.ggml.merges", i); err != nil {
			return nil, err
		}
		if merged.TokenizerTypes, err = mergeShardSlice(merged.TokenizerTypes, info.TokenizerTypes, "tokenizer.ggml.token_type", i); err != nil {
			return nil, err
		}
		if merged.TokenizerScores, err = mergeShardSlice(merged.TokenizerScores, info.TokenizerScores, "tokenizer.ggml.scores", i); err != nil {
			return nil, err
		}
		if info.DataStart < 0 {
			return nil, fmt.Errorf("shard %d (%s): negative data start %d", i, files[i], info.DataStart)
		}
		for _, t := range info.Tensors {
			if t.Offset > uint64(math.MaxInt64-info.DataStart) {
				return nil, fmt.Errorf("shard %d (%s): tensor %s offset %d with data start %d overflows int64", i, files[i], t.Name, t.Offset, info.DataStart)
			}
			if prev, dup := set.byName[t.Name]; dup {
				return nil, fmt.Errorf("tensor %s appears in both shard %d (%s) and shard %d (%s)",
					t.Name, prev.Shard, prev.File, i, files[i])
			}
			cp := t
			cp.Dims = append([]uint64(nil), t.Dims...)
			st := shardTensor{Tensor: cp, Shard: i, File: files[i], DataStart: info.DataStart}
			set.byName[t.Name] = st
			set.Tensors = append(set.Tensors, st)
			mergedCp := cp
			mergedCp.Dims = append([]uint64(nil), t.Dims...)
			merged.Tensors = append(merged.Tensors, mergedCp)
			if expertRe.MatchString(t.Name) {
				merged.ExpertTensors++
			}
		}
		merged.HeaderBytes += info.HeaderBytes
	}

	if len(set.Tensors) == 0 {
		return nil, fmt.Errorf("model %s (%s): no tensors in %d shard(s)", m.Name, m.File, len(files))
	}
	if haveSplitTensorsCount && splitTensorsCount != len(set.Tensors) {
		return nil, fmt.Errorf("model %s: split.tensors.count=%d but shards hold %d tensors (missing or extra shard?)",
			m.Name, splitTensorsCount, len(set.Tensors))
	}
	merged.TensorCount = uint64(len(set.Tensors))
	if len(files) > 1 {
		// Record the split shape even if metadata capping dropped the
		// keys from every retained header.
		merged.Metadata["split.count"] = strconv.Itoa(len(files))
		merged.Metadata["split.tensors.count"] = strconv.Itoa(len(set.Tensors))
	}
	// Retained-metadata count (parseGGUF caps bulk KV), not the raw
	// on-disk KV count of shard 0.
	merged.MetadataCount = uint64(len(merged.Metadata))
	merged.DataStart = infos[0].DataStart
	set.Merged = merged
	return set, nil
}

// inspectShardModel maps every shard's header from the CDN and merges
// them. Single-file models (Muse-Glimmer) behave exactly like
// inspectModel plus the merge wrapper.
func inspectShardModel(m Model) (*shardSet, error) {
	return inspectShardModelWith(m, inspectModel)
}

// inspectShardModelWith is inspectShardModel with an injectable header
// fetcher, so tests can drive the merge offline. Shard headers are
// fetched concurrently (bounded): shard 0's is the big one (tokenizer),
// later shards are small, and order is preserved regardless.
func inspectShardModelWith(m Model, inspect func(Model) (*GGUFInfo, error)) (*shardSet, error) {
	if inspect == nil {
		return nil, fmt.Errorf("inspectShardModel: nil inspect function")
	}
	models, err := shardModels(m)
	if err != nil {
		return nil, err
	}
	infos := make([]*GGUFInfo, len(models))
	errs := make([]error, len(models))
	sem := make(chan struct{}, 4)
	var wg sync.WaitGroup
	for i, sm := range models {
		wg.Add(1)
		go func(i int, sm Model) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			infos[i], errs[i] = inspect(sm)
		}(i, sm)
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			return nil, fmt.Errorf("shard %d/%d %s: %w", i+1, len(models), models[i].File, err)
		}
	}
	return mergeShardInfos(m, infos)
}

// loadTensor dequantizes a tensor from whichever shard owns it.
// Raw bytes come through fetchTensorRaw, so the persistent index
// (when attached) supplies the coordinates; cache keys are the
// historical tensor keys either way.
func (s *shardSet) loadTensor(name string) ([]float32, bool, error) {
	st, ok := s.tensor(name)
	if !ok {
		return nil, false, fmt.Errorf("tensor %s not in any of %d shard(s) of %s", name, len(s.Files), s.Model.File)
	}
	data, hit, err := s.fetchTensorRaw(name)
	if err != nil {
		return nil, hit, err
	}
	vals, err := dequantTensor(st.Tensor, data)
	return vals, hit, err
}

// fetchTensorRaw pulls a tensor's raw bytes from its owning shard via
// the SSD chunk cache. The cache key matches loadTensorRemote's, so
// raw and dequantized loads share cached chunks.
func (s *shardSet) fetchTensorRaw(name string) ([]byte, bool, error) {
	if data, hit, handled, err := s.indexFetchTensorRaw(name); handled {
		return data, hit, err
	}
	st, ok := s.tensor(name)
	if !ok {
		return nil, false, fmt.Errorf("tensor %s not in any of %d shard(s) of %s", name, len(s.Files), s.Model.File)
	}
	length := int64(tensorBytes(st.Tensor))
	if length <= 0 {
		return nil, false, fmt.Errorf("%s: unknown GGUF tensor type %d, cannot size fetch", name, st.Tensor.Type)
	}
	sm := s.shardModel(st.Shard)
	start := st.absOffset()
	if start < 0 {
		return nil, false, fmt.Errorf("%s: tensor offset %d with data start %d overflows int64", name, st.Tensor.Offset, st.DataStart)
	}
	key := fmt.Sprintf("%s/%s:%s:%d:%d", sm.cacheID(), sm.File, name, start, length)
	return fetchModelChunk(sm, key, start, length)
}

// fetchExpertSlice pulls one expert's slice from the shard owning the
// expert tensor (gate/up/down of one layer may sit in different shards).
func (s *shardSet) fetchExpertSlice(name string, expert int) ([]byte, bool, error) {
	if data, hit, handled, err := s.indexFetchExpertSlice(name, expert); handled {
		return data, hit, err
	}
	st, ok := s.tensor(name)
	if !ok {
		return nil, false, fmt.Errorf("tensor %s not in any of %d shard(s) of %s", name, len(s.Files), s.Model.File)
	}
	return fetchExpertSlice(s.shardModel(st.Shard), s.Shards[st.Shard], st.Tensor, expert)
}

// expertSource is the shard-aware counterpart of cdnExpertSource: same
// contract for moeForward, but each of gate/up/down is fetched from its
// owning shard.
func (s *shardSet) expertSource() expertSource {
	return s.expertSourceUsing(s.fetchExpertSlice)
}

// residentExpertSource may read local model bytes or an already cached
// slice. It cannot issue CDN requests or credit speculative reads as
// demand hits, even if a chunk is evicted between planning and execution.
func (s *shardSet) residentExpertSource() expertSource {
	resolve:=func(name string,expert int)(Model,TensorInfo,int64,int64,error){
		sm,t,start,size,ok:=s.indexExpertSliceRange(name,expert)
		if ok {return sm,t,start,size,nil}
		st,found:=s.tensor(name)
		if !found {return sm,t,0,0,fmt.Errorf("unknown expert part %s",name)}
		sm,t=s.shardModel(st.Shard),st.Tensor
		start,size,err:=expertSliceGeometry(s.Shards[st.Shard],t,expert)
		return sm,t,start,size,err
	}
	cache:=defaultExpertFetchCache()
	load:=s.expertSourceUsing(func(name string,expert int)([]byte,bool,error){
		sm,t,start,size,err:=resolve(name,expert)
		if err!=nil {return nil,false,err}
		key:=expertCacheKey(sm,t,expert,start,size)
		if data,hit:=cache.readResidentOnly(key,size);hit {return data,true,nil}
		if data,hit:=localModelRange(sm,start,size);hit {return data,true,nil}
		return nil,false,fmt.Errorf("expert part not locally resident")
	})
	return func(layer,expert int)(expertFFNWeights,fetchStats,error){
		// Avoid starting two potentially large SSD reads when the third
		// required range is known absent. Demand still handles races.
		for _,part:=range []string{"gate","up","down"} {
			sm,t,start,size,err:=resolve(fmt.Sprintf("blk.%d.ffn_%s_exps.weight",layer,part),expert)
			if err!=nil {return expertFFNWeights{},fetchStats{},err}
			if !cache.hasStored(expertCacheKey(sm,t,expert,start,size),size) && !localRangeAvailable(sm,start,size) {
				return expertFFNWeights{},fetchStats{},fmt.Errorf("expert not fully resident")
			}
		}
		return load(layer,expert)
	}
}

func (s *shardSet) expertSourceUsing(fetchPart func(string,int)([]byte,bool,error)) expertSource {
	// Demand and local-only staging share the exact same model namespace.
	// A new shard set is a new identity, even if paths or shapes match.
	ns:=s.gpuNamespace.Load()
	if ns==0 {s.gpuNamespace.CompareAndSwap(0,nextGPUWeightNamespace.Add(1));ns=s.gpuNamespace.Load()}
	// Shared across all routed and predicted experts of this model.
	// Parts are independent ranges; cap total concurrency rather than
	// multiplying the network pool by three for every MoE worker.
	partsWorkers := fetchParallelWorkers()
	if partsWorkers > 1 && os.Getenv("LIGHTLLAMA_FETCH_PARALLEL") == "" {
		partsWorkers = 12
	}
	partSlots := make(chan struct{}, partsWorkers)
	return func(layer, expert int) (expertFFNWeights, fetchStats, error) {
		var stats fetchStats
		names := []string{
			fmt.Sprintf("blk.%d.ffn_gate_exps.weight", layer),
			fmt.Sprintf("blk.%d.ffn_up_exps.weight", layer),
			fmt.Sprintf("blk.%d.ffn_down_exps.weight", layer),
		}
		tensors := make([]TensorInfo, 3)
		for i, name := range names {
			st, ok := s.tensor(name)
			if !ok {
				return expertFFNWeights{}, stats, fmt.Errorf("tensor %s not in any of %d shard(s) of %s (dense layer?)",
					name, len(s.Files), s.Model.File)
			}
			if len(st.Tensor.Dims) != 3 {
				return expertFFNWeights{}, stats, fmt.Errorf("tensor %s dims %v, want [in out nExpert]", name, st.Tensor.Dims)
			}
			tensors[i] = st.Tensor
			// Index is the principal geometry source when attached
			// (validated identical to the header at attach time).
			if e, _, ok := s.indexTensorEntry(name); ok && len(e.Dims) == 3 {
				tensors[i].Dims = append([]uint64(nil), e.Dims...)
				tensors[i].Type = e.Type
			}
		}
		hidden, inter := int(tensors[0].Dims[0]), int(tensors[0].Dims[1])
		if int(tensors[1].Dims[0]) != hidden || int(tensors[1].Dims[1]) != inter ||
			int(tensors[2].Dims[0]) != inter || int(tensors[2].Dims[1]) != hidden {
			return expertFFNWeights{}, stats, fmt.Errorf("layer %d expert shapes gate=%v up=%v down=%v inconsistent for hidden=%d inter=%d",
				layer, tensors[0].Dims, tensors[1].Dims, tensors[2].Dims, hidden, inter)
		}
		parts := make([][]byte, 3)
		var hits [3]bool
		var errs [3]error
		var wg sync.WaitGroup
		for i, name := range names {
			wg.Add(1)
			go func(i int, name string) {
				defer wg.Done()
				partSlots <- struct{}{}
				defer func() { <-partSlots }()
				parts[i], hits[i], errs[i] = fetchPart(name, expert)
			}(i, name)
		}
		wg.Wait()
		var firstErr error
		for i, name := range names {
			stats.Bytes += int64(len(parts[i]))
			stats.Slices++
			if hits[i] {
				stats.CacheHits++
			} else if errs[i] == nil {
				stats.CacheMisses++
			}
			if errs[i] != nil && firstErr == nil {
				firstErr = fmt.Errorf("%s: %w", name, errs[i])
			}
		}
		if firstErr != nil {
			return expertFFNWeights{}, stats, firstErr
		}
		w, err := expertWeightsFromSlices(tensors, parts, hidden, inter)
		if err != nil {
			return expertFFNWeights{}, stats, fmt.Errorf("expert %d: %w", expert, err)
		}
		for part,m:=range []*weightMatrix{w.QGate,w.QUp,w.QDown} {
			if m!=nil && m.q!=nil {m.q.gpuIdentity=gpuWeightIdentity{ns,layer,expert,part}}
		}
		return w, stats, nil
	}
}

// loadRouterWeight is the shard-aware counterpart of loadRouterWeight.
func (s *shardSet) loadRouterWeight(layer int) (w []float32, hidden, nExpert int, hit bool, err error) {
	name := fmt.Sprintf("blk.%d.ffn_gate_inp.weight", layer)
	st, ok := s.tensor(name)
	if !ok {
		return nil, 0, 0, false, fmt.Errorf("router tensor %s not in any of %d shard(s) of %s", name, len(s.Files), s.Model.File)
	}
	if len(st.Tensor.Dims) != 2 {
		return nil, 0, 0, false, fmt.Errorf("router %s dims %v, want [hidden nExpert]", name, st.Tensor.Dims)
	}
	hidden, nExpert = int(st.Tensor.Dims[0]), int(st.Tensor.Dims[1])
	w, hit, err = s.loadTensor(name)
	if err != nil {
		return nil, hidden, nExpert, hit, err
	}
	if len(w) != hidden*nExpert {
		return nil, hidden, nExpert, hit, fmt.Errorf("router %s: %d values, want %d", name, len(w), hidden*nExpert)
	}
	return w, hidden, nExpert, hit, nil
}

// decodeFetchExperts is the shard-aware counterpart of
// decodeFetchExperts: raw-fetch (cache-warm) the chosen experts of one
// layer in parallel, each slice from its owning shard.
func (s *shardSet) decodeFetchExperts(layer int, choices []ExpertChoice) (fetchStats, error) {
	var stats fetchStats
	type job struct {
		name   string
		expert int
	}
	var jobs []job
	for _, st := range s.Tensors {
		match := expertRe.FindStringSubmatch(st.Tensor.Name)
		if match == nil || fmt.Sprint(layer) != match[1] {
			continue
		}
		for _, c := range choices {
			jobs = append(jobs, job{st.Tensor.Name, c.Expert})
		}
	}
	if len(jobs) == 0 {
		return stats, fmt.Errorf("no expert tensors for layer %d in %d shard(s) of %s", layer, len(s.Files), s.Model.File)
	}
	per := make([]fetchStats, len(jobs))
	errs := make([]error, len(jobs))
	var wg sync.WaitGroup
	for i, j := range jobs {
		wg.Add(1)
		go func(i int, j job) {
			defer wg.Done()
			data, hit, err := s.fetchExpertSlice(j.name, j.expert)
			per[i].Bytes = int64(len(data))
			per[i].Slices = 1
			if hit {
				per[i].CacheHits = 1
			} else if err == nil {
				per[i].CacheMisses = 1
			}
			if err != nil {
				errs[i] = fmt.Errorf("%s expert %d: %w", j.name, j.expert, err)
			}
		}(i, j)
	}
	wg.Wait()
	for i := range jobs {
		stats.add(per[i])
		if errs[i] != nil {
			return stats, errs[i]
		}
	}
	return stats, nil
}
