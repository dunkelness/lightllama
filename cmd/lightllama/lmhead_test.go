package main

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"testing"
)

// The Glimmer finding, exact numbers: output.weight stored with
// 1-padded dims [6656 202048 1 1], IQ3_S (type 21, 110 B per 256
// values => 2860 B/row), 577857280 bytes at file offset 13138208.
// Prewarm used to plan ONE whole-tensor item; decode streams 198
// row chunks. Both must now plan the same 198 chunks, same keys.
func TestLMHeadChunksGlimmerPaddedDims(t *testing.T) {
	m := Model{Name: "muse-glimmer:30b", Repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF",
		File: "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"}
	head := TensorInfo{Name: "output.weight", Dims: []uint64{6656, 202048, 1, 1}, Type: 21}
	if got := tensorBytes(head); got != 577857280 {
		t.Fatalf("tensorBytes=%d want 577857280", got)
	}
	chunks, ok := lmHeadChunks(m, head, 13138208, lmHeadChunkRows)
	if !ok {
		t.Fatal("padded Glimmer head must chunk, not fall back whole")
	}
	if len(chunks) != 198 { // ceil(202048/1024)
		t.Fatalf("chunks=%d want 198", len(chunks))
	}
	var total int64
	for i, c := range chunks {
		total += c.Bytes
		if c.RowStart != i*1024 {
			t.Fatalf("chunk %d row_start=%d", i, c.RowStart)
		}
		wantKey := fmt.Sprintf("%s/%s:output.weight:rows:%d:%d:%d:%d",
			m.Repo, m.File, c.RowStart, c.RowCount, c.ByteStart, c.Bytes)
		if c.Key != wantKey {
			t.Fatalf("chunk %d key=%q want %q", i, c.Key, wantKey)
		}
		if c.ByteStart != 13138208+int64(c.RowStart)*2860 || c.Bytes != int64(c.RowCount)*2860 {
			t.Fatalf("chunk %d geometry=%+v", i, c)
		}
	}
	if total != 577857280 {
		t.Fatalf("chunk bytes sum=%d want 577857280", total)
	}
	last := chunks[len(chunks)-1]
	if last.RowStart != 201728 || last.RowCount != 320 {
		t.Fatalf("last chunk=%+v want rows [201728,202048)", last)
	}
	// Unpadded spelling of the same tensor chunks identically.
	head.Dims = []uint64{6656, 202048}
	again, ok := lmHeadChunks(m, head, 13138208, lmHeadChunkRows)
	if !ok || len(again) != len(chunks) || again[0].Key != chunks[0].Key ||
		again[len(again)-1].Key != last.Key {
		t.Fatal("padded and unpadded dims must plan identical chunks")
	}
}

// Prewarm plan and decode fetch sequence must be the same chunks for
// any padded-dims model: plan items (keys, row ranges) equal the
// ranges chunkedLMHead requests and the keys the row fetchers build.
func TestPrewarmDecodeShareLMHeadChunkingPaddedDims(t *testing.T) {
	for _, tc := range []struct {
		name string
		head string // head tensor name in the fixture
	}{
		{"untied output.weight", "output.weight"},
		{"tied token_embd.weight", "token_embd.weight"},
		{"lm_head.weight", "lm_head.weight"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := Model{Name: "padded:1b", Repo: "owner/padded-GGUF", File: "padded.gguf"}
			tensors := []TensorInfo{
				{Name: "token_embd.weight", Dims: []uint64{256, 3000, 1, 1}, Type: 8, Offset: 0},
				{Name: "output_norm.weight", Dims: []uint64{256, 1, 1, 1}, Type: 0, Offset: 900000},
				{Name: "blk.0.attn_norm.weight", Dims: []uint64{256, 1, 1, 1}, Type: 0, Offset: 910000},
			}
			if tc.head != "token_embd.weight" {
				tensors = append(tensors, TensorInfo{
					Name: tc.head, Dims: []uint64{256, 3000, 1, 1}, Type: 14, Offset: 1000000})
			}
			info := &GGUFInfo{Version: 3, DataStart: 4096,
				Metadata:    map[string]string{"general.architecture": "padded"},
				TensorCount: uint64(len(tensors)), Tensors: tensors}
			set, err := mergeShardInfos(m, []*GGUFInfo{info})
			if err != nil {
				t.Fatal(err)
			}
			plan, err := buildPrewarmPlan(set, prewarmOptions{Only: "lm-head", LayerLo: -1, LayerHi: -1})
			if err != nil {
				t.Fatal(err)
			}
			if plan.HeadItems != 3 { // 3000 rows / 1024
				t.Fatalf("head items=%d want 3 chunks, not 1 whole tensor", plan.HeadItems)
			}
			// Decode side: the ranges chunkedLMHead actually fetches
			// (parallel workers: collect under mutex, compare sorted).
			var mu sync.Mutex
			var fetched []rowRange
			h := make([]float32, 256)
			if _, err := chunkedLMHead(h, 3000, 256, lmHeadChunkRows,
				func(start, count int) ([]float32, error) {
					mu.Lock()
					fetched = append(fetched, rowRange{start, count})
					mu.Unlock()
					return make([]float32, count*256), nil
				}); err != nil {
				t.Fatal(err)
			}
			sort.Slice(fetched, func(i, j int) bool { return fetched[i].start < fetched[j].start })
			if len(fetched) != len(plan.Items) {
				t.Fatalf("decode fetched %d chunks, prewarm planned %d", len(fetched), len(plan.Items))
			}
			st, _ := set.tensor(tc.head)
			for i, it := range plan.Items {
				if it.Name != tc.head || it.RowStart != fetched[i].start ||
					it.RowCount != fetched[i].count {
					t.Fatalf("item %d=%+v decode range=%+v", i, it, fetched[i])
				}
				// The key the shard row fetchers build for that range.
				rowBytes, aligned := tensorRowBytes(st.Tensor, 256)
				if !aligned {
					t.Fatal("fixture head must be block-aligned")
				}
				byteStart := st.absOffset() + int64(it.RowStart)*rowBytes
				wantKey := rowChunkCacheKey(set.shardModel(st.Shard), tc.head,
					it.RowStart, it.RowCount, byteStart, int64(it.RowCount)*rowBytes)
				if it.Key != wantKey || it.Start != byteStart {
					t.Fatalf("item %d key=%q want decode key %q", i, it.Key, wantKey)
				}
			}
		})
	}
}

// Heads whose rows are not independently fetchable keep the
// whole-tensor fallback on BOTH sides (prewarm item key = the
// whole-tensor key tensorRowFetcher loads through), never chunks
// decode would not request.
func TestLMHeadWholeFallbackMatchesDecode(t *testing.T) {
	m := Model{Name: "x", Repo: "owner/x-GGUF", File: "x.gguf"}
	for _, tc := range []struct {
		name string
		head TensorInfo
	}{
		// hidden 100 is not a whole number of Q8_0 blocks (32).
		{"unaligned hidden", TensorInfo{Name: "output.weight", Dims: []uint64{100, 3000, 1, 1}, Type: 8}},
		// A real third dim is not padding.
		{"real 3d", TensorInfo{Name: "output.weight", Dims: []uint64{256, 3000, 2}, Type: 14}},
		{"1d", TensorInfo{Name: "output.weight", Dims: []uint64{3000}, Type: 0}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, ok := lmHeadChunks(m, tc.head, 4096, lmHeadChunkRows); ok {
				t.Fatal("lmHeadChunks must refuse non-row-addressable head")
			}
			items, err := lmHeadItems(m, shardTensor{Tensor: tc.head, File: m.File, DataStart: 4096},
				lmHeadChunkRows)
			if err != nil {
				t.Fatal(err)
			}
			size := int64(tensorBytes(tc.head))
			wantKey := fmt.Sprintf("%s/%s:%s:%d:%d", m.Repo, m.File, tc.head.Name, 4096, size)
			if len(items) != 1 || items[0].Key != wantKey || items[0].Bytes != size ||
				items[0].RowCount != 0 {
				t.Fatalf("fallback items=%+v want one whole item key %q", items, wantKey)
			}
		})
	}
	// Vocab 1 is still a matrix: one row chunk, not whole fallback.
	chunks, ok := lmHeadChunks(m,
		TensorInfo{Name: "output.weight", Dims: []uint64{256, 1, 1, 1}, Type: 14},
		4096, lmHeadChunkRows)
	if !ok || len(chunks) != 1 || chunks[0].RowCount != 1 {
		t.Fatalf("vocab-1 chunks=%+v ok=%v", chunks, ok)
	}
}

func TestLMHeadChunkRangesEdges(t *testing.T) {
	if got := lmHeadChunkRanges(0, lmHeadChunkRows); len(got) != 0 {
		t.Fatalf("vocab 0 ranges=%v", got)
	}
	if got := lmHeadChunkRanges(2048, 0); len(got) != 2 ||
		got[0] != (rowRange{0, 1024}) || got[1] != (rowRange{1024, 1024}) {
		t.Fatalf("default chunk ranges=%v", got)
	}
	if got := lmHeadChunkRanges(5, 2); len(got) != 3 || got[2] != (rowRange{4, 1}) {
		t.Fatalf("ranges=%v", got)
	}
}

// A v1 manifest may hold the whole-tensor Glimmer head item; it must
// be rejected so the plan is rebuilt with shared chunking instead of
// resuming the wrong key forever. v2 (current) loads.
func TestPrewarmManifestV1StaleHeadRejected(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) string {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	item := `{"key":"r/f.gguf:output.weight:13138208:577857280","name":"output.weight",` +
		`"kind":"lm-head","file":"f.gguf","start":13138208,"bytes":577857280}`
	v1 := write("v1.json", `{"version":1,"fingerprint":"0123456789abcdef","items":[`+item+`]}`)
	if _, err := loadPrewarmManifest(v1); err == nil {
		t.Fatal("v1 manifest with whole-tensor head must be rejected for rebuild")
	}
	v2 := write("v2.json", fmt.Sprintf(
		`{"version":%d,"fingerprint":"0123456789abcdef","items":[%s]}`,
		prewarmManifestVersion, item))
	if _, err := loadPrewarmManifest(v2); err != nil {
		t.Fatalf("current manifest rejected: %v", err)
	}
}

// Analyze must read the same padded embedding geometry: hidden/vocab
// and the per-token embedding row, not zeros/whole-matrix.
func TestAnalyzePlanPaddedEmbeddingDims(t *testing.T) {
	info := planInfo("muse-glimmer", map[string]string{"muse-glimmer.block_count": "1"},
		planTensor("token_embd.weight", 8, 16, 1, 1), // 512 B, row 32 B
		planTensor("output_norm.weight", 8, 1, 1, 1),
		planTensor("output.weight", 8, 16, 1, 1),
	)
	info.Tensors = append(info.Tensors, denseLayerTensors(0)...)
	plan := buildAnalyzePlanFromTensors(info, analyzePlanOptions{})
	if plan.Hidden != 8 || plan.Vocab != 16 {
		t.Fatalf("hidden/vocab=%d/%d want 8/16", plan.Hidden, plan.Vocab)
	}
	if plan.EmbedBytes != 512 || plan.LMHeadBytes != 512 {
		t.Fatalf("embed/head bytes=%d/%d want 512/512", plan.EmbedBytes, plan.LMHeadBytes)
	}
}
