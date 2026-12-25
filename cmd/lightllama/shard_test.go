package main

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"
	"testing"
)

// Catalog shapes under test: Qwen4 UD-IQ1_S = 2 shards, DeepSeek-V4.1
// Flash UD-IQ1_S = 5 shards, Muse-Glimmer = single file.
const (
	shardTestQwenFile     = "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
	shardTestDeepSeekFile = "UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf"
	shardTestGlimmerFile  = "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"
)

func TestExpandShardFilesCatalog(t *testing.T) {
	qwen, err := expandShardFiles(shardTestQwenFile)
	if err != nil {
		t.Fatal(err)
	}
	wantQwen := []string{
		"UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
		"UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf",
	}
	if !slices.Equal(qwen, wantQwen) {
		t.Fatalf("qwen shards=%v want %v", qwen, wantQwen)
	}
	// Expansion works from any shard, not only the first.
	again, err := expandShardFiles(wantQwen[1])
	if err != nil || !slices.Equal(again, wantQwen) {
		t.Fatalf("expand from shard 2: %v err=%v", again, err)
	}

	deep, err := expandShardFiles(shardTestDeepSeekFile)
	if err != nil {
		t.Fatal(err)
	}
	if len(deep) != 5 || deep[0] != shardTestDeepSeekFile ||
		deep[4] != "UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00005-of-00005.gguf" {
		t.Fatalf("deepseek shards=%v", deep)
	}

	glimmer, err := expandShardFiles(shardTestGlimmerFile)
	if err != nil || !slices.Equal(glimmer, []string{shardTestGlimmerFile}) {
		t.Fatalf("glimmer shards=%v err=%v", glimmer, err)
	}
	if !isSplitGGUF(shardTestQwenFile) || !isSplitGGUF(shardTestDeepSeekFile) || isSplitGGUF(shardTestGlimmerFile) {
		t.Fatal("isSplitGGUF wrong for catalog files")
	}

	// shardModels rewrites only File.
	models, err := shardModels(Model{Name: "qwen4:35b-a3b", Repo: "unsloth/Qwen4-35B-A3B-GGUF", File: shardTestQwenFile})
	if err != nil || len(models) != 2 || models[1].File != wantQwen[1] || models[1].Repo != "unsloth/Qwen4-35B-A3B-GGUF" {
		t.Fatalf("shardModels=%+v err=%v", models, err)
	}
}

func TestExpandShardFilesMalformed(t *testing.T) {
	for _, file := range []string{
		"model-00000-of-00002.gguf", // index 0 in the name (split.no is 0-based, names are 1-based)
		"model-00003-of-00002.gguf", // index past count
		"model-00001-of-00000.gguf", // count 0
		"model-00001-of-2.gguf",     // mismatched padding widths
		"model-00001-of-99999.gguf", // absurd count, must not fan out
		"",                          // empty
	} {
		if _, err := expandShardFiles(file); err == nil {
			t.Errorf("expandShardFiles(%q) must error", file)
		}
	}
	// Not split names at all: single file, unchanged.
	for _, file := range []string{"model.gguf", "model-00001-of-00002.bin", "model-of-00002.gguf"} {
		got, err := expandShardFiles(file)
		if err != nil || !slices.Equal(got, []string{file}) {
			t.Errorf("expandShardFiles(%q)=%v err=%v, want itself", file, got, err)
		}
	}
}

// shardTestQwenSet builds a synthetic 2-shard Qwen-like set: full
// metadata + tokenizer + layer 0 in shard 0, only split keys + layer 1
// in shard 1, with different DataStarts per shard.
func shardTestQwenInfos() (Model, []*GGUFInfo) {
	m := Model{Name: "qwen4:35b-a3b", Repo: "unsloth/Qwen4-35B-A3B-GGUF", File: shardTestQwenFile}
	shard0 := &GGUFInfo{
		Version: 3, TensorCount: 2, DataStart: 4096, HeaderBytes: 4096,
		Metadata: map[string]string{
			"general.architecture":  "qwen4moe",
			"general.alignment":     "32",
			"split.no":              "0",
			"split.count":           "2",
			"split.tensors.count":   "4",
			"tokenizer.ggml.model":  "gpt2",
			"tokenizer.ggml.tokens": "array[2]",
		},
		TokenizerTokens: []string{"<unk>", "hola"},
		TokenizerMerges: []string{"h o"},
		TokenizerTypes:  []int32{1, 1},
		TokenizerScores: []float32{0, -1},
		Tensors: []TensorInfo{
			{Name: "token_embd.weight", Dims: []uint64{2, 2}, Type: 0, Offset: 0},
			{Name: "blk.0.ffn_gate_exps.weight", Dims: []uint64{2, 2, 2}, Type: 0, Offset: 16},
		},
	}
	shard1 := &GGUFInfo{
		Version: 3, TensorCount: 2, DataStart: 1024, HeaderBytes: 1024,
		Metadata: map[string]string{
			"split.no":            "1",
			"split.count":         "2",
			"split.tensors.count": "4",
		},
		Tensors: []TensorInfo{
			{Name: "blk.1.ffn_gate_exps.weight", Dims: []uint64{2, 2, 2}, Type: 0, Offset: 0},
			{Name: "output.weight", Dims: []uint64{2, 2}, Type: 0, Offset: 32},
		},
	}
	return m, []*GGUFInfo{shard0, shard1}
}

func TestMergeShardInfos(t *testing.T) {
	m, infos := shardTestQwenInfos()
	set, err := mergeShardInfos(m, infos)
	if err != nil {
		t.Fatal(err)
	}
	if set.shardCount() != 2 || len(set.Tensors) != 4 {
		t.Fatalf("shards=%d tensors=%d", set.shardCount(), len(set.Tensors))
	}
	merged := set.Merged
	if merged.TensorCount != 4 || merged.ExpertTensors != 2 || merged.Version != 3 {
		t.Fatalf("merged counts: tensors=%d experts=%d version=%d", merged.TensorCount, merged.ExpertTensors, merged.Version)
	}
	if merged.Metadata["general.architecture"] != "qwen4moe" || merged.Metadata["tokenizer.ggml.model"] != "gpt2" {
		t.Fatalf("merged metadata lost shard-0 keys: %v", merged.Metadata)
	}
	if _, ok := merged.Metadata["split.no"]; ok {
		t.Fatal("merged metadata must not carry a single split.no")
	}
	if merged.Metadata["split.count"] != "2" || merged.Metadata["split.tensors.count"] != "4" {
		t.Fatalf("merged split metadata=%v", merged.Metadata)
	}
	if !slices.Equal(merged.TokenizerTokens, []string{"<unk>", "hola"}) || len(merged.TokenizerMerges) != 1 {
		t.Fatalf("merged tokenizer tokens=%v merges=%v", merged.TokenizerTokens, merged.TokenizerMerges)
	}
	// Tensor ownership and per-shard DataStart survive the merge.
	st, ok := set.tensor("blk.1.ffn_gate_exps.weight")
	if !ok || st.Shard != 1 || st.DataStart != 1024 || st.absOffset() != 1024 ||
		!strings.HasSuffix(st.File, "-00002-of-00002.gguf") {
		t.Fatalf("blk.1 ownership=%+v ok=%v", st, ok)
	}
	st, ok = set.tensor("token_embd.weight")
	if !ok || st.Shard != 0 || st.absOffset() != 4096 {
		t.Fatalf("token_embd ownership=%+v ok=%v", st, ok)
	}
	if _, ok := set.tensor("blk.9.ffn_gate_exps.weight"); ok {
		t.Fatal("phantom tensor in merged directory")
	}
	// Merged tensor dims are copies, not aliases of the shard headers.
	merged.Tensors[0].Dims[0] = 99
	if infos[0].Tensors[0].Dims[0] == 99 {
		t.Fatal("merged dims alias shard header dims")
	}
}

func TestMergeShardInfosErrors(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(infos []*GGUFInfo) []*GGUFInfo
		want   string
	}{
		{"duplicate tensor", func(infos []*GGUFInfo) []*GGUFInfo {
			infos[1].Tensors[1].Name = "token_embd.weight"
			return infos
		}, "appears in both shard"},
		{"metadata conflict", func(infos []*GGUFInfo) []*GGUFInfo {
			infos[1].Metadata["general.architecture"] = "llama"
			return infos
		}, "conflicts"},
		{"split.no misordered", func(infos []*GGUFInfo) []*GGUFInfo {
			infos[1].Metadata["split.no"] = "0"
			return infos
		}, "split.no=0"},
		{"split.count mismatch", func(infos []*GGUFInfo) []*GGUFInfo {
			infos[1].Metadata["split.count"] = "3"
			return infos
		}, "split.count=3"},
		{"split.tensors.count mismatch", func(infos []*GGUFInfo) []*GGUFInfo {
			infos[0].Metadata["split.tensors.count"] = "5"
			infos[1].Metadata["split.tensors.count"] = "5"
			return infos
		}, "split.tensors.count=5"},
		{"version mismatch", func(infos []*GGUFInfo) []*GGUFInfo {
			infos[1].Version = 2
			return infos
		}, "version 2"},
		{"truncated tensor table", func(infos []*GGUFInfo) []*GGUFInfo {
			infos[1].TensorCount = 7
			return infos
		}, "truncated"},
		{"tokenizer conflict", func(infos []*GGUFInfo) []*GGUFInfo {
			infos[1].TokenizerTokens = []string{"other"}
			return infos
		}, "tokenizer.ggml.tokens conflicts"},
		{"missing shard header", func(infos []*GGUFInfo) []*GGUFInfo {
			return infos[:1]
		}, "1 shard headers for 2 shard files"},
		{"nil shard header", func(infos []*GGUFInfo) []*GGUFInfo {
			infos[1] = nil
			return infos
		}, "nil GGUF header"},
	}
	for _, tc := range cases {
		m, infos := shardTestQwenInfos()
		if _, err := mergeShardInfos(m, tc.mutate(infos)); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: err=%v, want substring %q", tc.name, err, tc.want)
		}
	}
}

// Offline inspect: a fake header fetcher keyed by file name proves the
// 5-shard DeepSeek expansion is fetched and merged in order, and that
// Glimmer stays a single fetch.
func TestInspectShardModelWithFakeHeaders(t *testing.T) {
	deep := Model{Name: "deepseek-v4.1:flash", Repo: "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", File: shardTestDeepSeekFile}
	files, err := expandShardFiles(deep.File)
	if err != nil {
		t.Fatal(err)
	}
	byFile := map[string]*GGUFInfo{}
	for i, f := range files {
		md := map[string]string{
			"split.no":            fmt.Sprint(i),
			"split.count":         "5",
			"split.tensors.count": "5",
		}
		if i == 0 {
			md["general.architecture"] = "deepseek4"
		}
		byFile[f] = &GGUFInfo{
			Version: 3, TensorCount: 1, DataStart: int64(2048 * (i + 1)), Metadata: md,
			Tensors: []TensorInfo{{Name: fmt.Sprintf("blk.%d.attn_q.weight", i), Dims: []uint64{2, 2}, Type: 0, Offset: 0}},
		}
	}
	var mu sync.Mutex
	var fetched []string
	set, err := inspectShardModelWith(deep, func(sm Model) (*GGUFInfo, error) {
		mu.Lock()
		fetched = append(fetched, sm.File)
		mu.Unlock()
		info, ok := byFile[sm.File]
		if !ok {
			return nil, fmt.Errorf("unexpected file %s", sm.File)
		}
		return info, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(fetched) != 5 {
		t.Fatalf("fetched %d shard headers, want 5: %v", len(fetched), fetched)
	}
	if set.shardCount() != 5 || len(set.Tensors) != 5 || set.Merged.Metadata["general.architecture"] != "deepseek4" {
		t.Fatalf("set shards=%d tensors=%d metadata=%v", set.shardCount(), len(set.Tensors), set.Merged.Metadata)
	}
	st, ok := set.tensor("blk.4.attn_q.weight")
	if !ok || st.Shard != 4 || st.DataStart != 2048*5 {
		t.Fatalf("blk.4 ownership=%+v ok=%v", st, ok)
	}

	// Glimmer: one file, no split metadata needed, no split keys invented.
	glimmer := Model{Name: "muse-glimmer:30b", Repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF", File: shardTestGlimmerFile}
	calls := 0
	set, err = inspectShardModelWith(glimmer, func(sm Model) (*GGUFInfo, error) {
		calls++
		if sm.File != shardTestGlimmerFile {
			return nil, fmt.Errorf("unexpected file %s", sm.File)
		}
		return &GGUFInfo{
			Version: 3, TensorCount: 1, DataStart: 8192,
			Metadata: map[string]string{"general.architecture": "glimmer"},
			Tensors:  []TensorInfo{{Name: "token_embd.weight", Dims: []uint64{2, 2}, Type: 0}},
		}, nil
	})
	if err != nil || calls != 1 || set.shardCount() != 1 {
		t.Fatalf("glimmer calls=%d shards=%d err=%v", calls, set.shardCount(), err)
	}
	if _, ok := set.Merged.Metadata["split.count"]; ok {
		t.Fatal("single-file model gained split.count metadata")
	}

	// A failing shard is reported with its file name.
	_, err = inspectShardModelWith(deep, func(sm Model) (*GGUFInfo, error) {
		if strings.Contains(sm.File, "-00003-of-") {
			return nil, fmt.Errorf("boom")
		}
		return byFile[sm.File], nil
	})
	if err == nil || !strings.Contains(err.Error(), "-00003-of-00005.gguf") {
		t.Fatalf("shard failure err=%v", err)
	}
}

// End to end offline: router + expert tensors live in shard 1; seed the
// SSD cache under shard 1's file name and prove loadTensor,
// loadRouterWeight, expertSource (through moeForward) and
// decodeFetchExperts all hit shard 1, never shard 0 / the network.
func TestShardLoaderFromSeededCache(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	m := Model{Name: "test-split", Repo: "test/repo", File: "model-00001-of-00002.gguf"}
	infos := []*GGUFInfo{
		{
			Version: 3, TensorCount: 1, DataStart: 4096,
			Metadata: map[string]string{"split.no": "0", "split.count": "2", "split.tensors.count": "5"},
			Tensors:  []TensorInfo{{Name: "token_embd.weight", Dims: []uint64{2, 2}, Type: 0, Offset: 0}},
		},
		{
			Version: 3, TensorCount: 4, DataStart: 2048,
			Metadata: map[string]string{"split.no": "1", "split.count": "2", "split.tensors.count": "5"},
			Tensors: []TensorInfo{
				{Name: "blk.7.ffn_gate_inp.weight", Dims: []uint64{2, 2}, Type: 0, Offset: 0},
				{Name: "blk.7.ffn_gate_exps.weight", Dims: []uint64{2, 2, 2}, Type: 0, Offset: 16},
				{Name: "blk.7.ffn_up_exps.weight", Dims: []uint64{2, 2, 2}, Type: 0, Offset: 48},
				{Name: "blk.7.ffn_down_exps.weight", Dims: []uint64{2, 2, 2}, Type: 0, Offset: 80},
			},
		},
	}
	set, err := mergeShardInfos(m, infos)
	if err != nil {
		t.Fatal(err)
	}
	ident := make([]byte, 16)
	for i, v := range []float32{1, 0, 0, 1} {
		binary.LittleEndian.PutUint32(ident[i*4:], math.Float32bits(v))
	}
	shard1 := set.shardModel(1)
	// Router tensor chunk, keyed exactly as loadTensorRemote keys it but
	// with shard 1's file and DataStart.
	routerKey := fmt.Sprintf("%s/%s:%s:%d:%d", shard1.Repo, shard1.File, "blk.7.ffn_gate_inp.weight", 2048, 16)
	if _, _, err := cacheChunkSized(routerKey, 16, func() ([]byte, error) { return ident, nil }); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"blk.7.ffn_gate_exps.weight", "blk.7.ffn_up_exps.weight", "blk.7.ffn_down_exps.weight"} {
		st, _ := set.tensor(name)
		for expert := 0; expert < 2; expert++ {
			start := st.absOffset() + int64(expert*16)
			key := expertCacheKey(shard1, st.Tensor, expert, start, 16)
			if _, _, err := cacheChunkSized(key, 16, func() ([]byte, error) { return ident, nil }); err != nil {
				t.Fatal(err)
			}
		}
	}

	vals, hit, err := set.loadTensor("blk.7.ffn_gate_inp.weight")
	if err != nil || !hit || !slices.Equal(vals, []float32{1, 0, 0, 1}) {
		t.Fatalf("loadTensor vals=%v hit=%v err=%v", vals, hit, err)
	}
	raw, hit, err := set.fetchTensorRaw("blk.7.ffn_gate_inp.weight")
	if err != nil || !hit || !slices.Equal(raw, ident) {
		t.Fatalf("fetchTensorRaw hit=%v err=%v", hit, err)
	}
	w, hidden, nExpert, hit, err := set.loadRouterWeight(7)
	if err != nil || !hit || hidden != 2 || nExpert != 2 || len(w) != 4 {
		t.Fatalf("loadRouterWeight hidden=%d nExpert=%d hit=%v err=%v", hidden, nExpert, hit, err)
	}
	data, hit, err := set.fetchExpertSlice("blk.7.ffn_gate_exps.weight", 1)
	if err != nil || !hit || !slices.Equal(data, ident) {
		t.Fatalf("fetchExpertSlice hit=%v err=%v", hit, err)
	}
	if _, _, err := set.fetchExpertSlice("blk.7.ffn_gate_exps.weight", 2); err == nil {
		t.Fatal("expert 2 of 2 must error")
	}
	if _, _, err := set.loadTensor("blk.7.nope.weight"); err == nil || !strings.Contains(err.Error(), "not in any of 2 shard") {
		t.Fatalf("missing tensor err=%v", err)
	}

	// Router -> shard expertSource -> MoE FFN, all cache hits.
	x := []float32{1, -1}
	router := []float32{2, 0, 0, 0.5}
	out, choices, stats, err := moeForward(x, router, 2, 2, 7, routerConfig{}, set.expertSource())
	if err != nil {
		t.Fatal(err)
	}
	if len(choices) != 2 || stats.CacheHits != 6 || stats.CacheMisses != 0 || stats.Bytes != 96 {
		t.Fatalf("choices=%v stats=%+v", choices, stats)
	}
	silu := func(v float64) float64 { return v / (1 + math.Exp(-v)) }
	if math.Abs(float64(out[0])-silu(1)) > 1e-5 || math.Abs(float64(out[1])+silu(-1)) > 1e-5 {
		t.Fatalf("out=%v", out)
	}

	stats, err = set.decodeFetchExperts(7, []ExpertChoice{{Expert: 0}, {Expert: 1}})
	if err != nil || stats.Slices != 6 || stats.CacheHits != 6 || stats.Bytes != 96 {
		t.Fatalf("decodeFetchExperts stats=%+v err=%v", stats, err)
	}
	if _, err := set.decodeFetchExperts(3, []ExpertChoice{{Expert: 0}}); err == nil {
		t.Fatal("layer without expert tensors must error")
	}
}
