package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// modelIndexFixtureSet is a synthetic 2-shard MoE: embed + layer 0
// (attention, router, stacked gate/up/down experts, norm) in shard 0,
// a per-expert-layout tensor + LM head + final norm in shard 1, with
// different DataStarts per shard. Offsets are hand-placed; lengths
// come from ggml geometry (Q4_K 256->144, Q8_0 32->34, F32 1->4).
func modelIndexFixtureSet(t *testing.T) *shardSet {
	t.Helper()
	m := Model{Name: "test-moe", Repo: "owner/repo",
		File: "model-00001-of-00002.gguf", Architecture: "testmoe"}
	shard0 := &GGUFInfo{
		Version: 3, HeaderBytes: 90000, DataStart: 100000,
		Metadata: map[string]string{
			"general.architecture": "testmoe",
			"testmoe.block_count":  "2",
		},
		Tensors: []TensorInfo{
			{Name: "token_embd.weight", Dims: []uint64{256, 1000}, Type: 12, Offset: 0},
			{Name: "blk.0.attn_q.weight", Dims: []uint64{256, 256}, Type: 8, Offset: 144000},
			{Name: "blk.0.ffn_gate_inp.weight", Dims: []uint64{256, 4}, Type: 0, Offset: 213632},
			{Name: "blk.0.ffn_gate_exps.weight", Dims: []uint64{256, 512, 4}, Type: 8, Offset: 217728},
			{Name: "blk.0.ffn_up_exps.weight", Dims: []uint64{256, 512, 4}, Type: 8, Offset: 774784},
			{Name: "blk.0.ffn_down_exps.weight", Dims: []uint64{512, 256, 4}, Type: 8, Offset: 1331840},
			{Name: "blk.0.attn_norm.weight", Dims: []uint64{256}, Type: 0, Offset: 1888896},
		},
	}
	shard1 := &GGUFInfo{
		Version: 3, HeaderBytes: 1000, DataStart: 50000,
		Metadata: map[string]string{},
		Tensors: []TensorInfo{
			{Name: "blk.1.ffn_gate.2.weight", Dims: []uint64{256, 512}, Type: 8, Offset: 0},
			{Name: "output.weight", Dims: []uint64{256, 1000}, Type: 12, Offset: 200000},
			{Name: "output_norm.weight", Dims: []uint64{256}, Type: 0, Offset: 400000},
		},
	}
	shard0.TensorCount = uint64(len(shard0.Tensors))
	shard1.TensorCount = uint64(len(shard1.Tensors))
	set, err := mergeShardInfos(m, []*GGUFInfo{shard0, shard1})
	if err != nil {
		t.Fatal(err)
	}
	return set
}

func TestBuildModelIndexGeometry(t *testing.T) {
	set := modelIndexFixtureSet(t)
	idx := buildModelIndex(set, map[string]string{
		"model-00001-of-00002.gguf": `"etag-shard0"`,
	})
	if idx == nil {
		t.Fatal("nil index")
	}
	if idx.Version != modelIndexVersion || idx.Repo != "owner/repo" ||
		idx.Revision != "main" || idx.Architecture != "testmoe" ||
		idx.HeaderBytes != 91000 || len(idx.Shards) != 2 {
		t.Fatalf("header: %+v", idx)
	}
	if idx.Shards[0].ETag != `"etag-shard0"` || idx.Shards[1].ETag != "" ||
		idx.Shards[0].DataStart != 100000 || idx.Shards[1].TensorCount != 3 {
		t.Fatalf("shards: %+v", idx.Shards)
	}
	// 10 tensor entries + 3 stacked expert tensors x 4 experts.
	if len(idx.Entries) != 22 {
		t.Fatalf("entries=%d want 22", len(idx.Entries))
	}

	emb, ok := idx.tensorEntry("token_embd.weight")
	if !ok || emb.Start != 100000 || emb.Length != 144000 ||
		!emb.RowAddressable || emb.Rows != 1000 || emb.RowBytes != 144 ||
		emb.Class != tensorClassEmbed || emb.Heat != indexHeatCritical ||
		emb.Expert != -1 || emb.BlockElems != 256 || emb.BlockBytes != 144 ||
		emb.File == "" || !strings.Contains(emb.URL, "model-00001-of-00002.gguf") {
		t.Fatalf("embed entry: %+v ok=%v", emb, ok)
	}
	head, ok := idx.tensorEntry("output.weight")
	if !ok || head.Shard != 1 || head.Start != 250000 || !head.RowAddressable ||
		head.Heat != indexHeatCritical || head.Class != tensorClassLMHead {
		t.Fatalf("head entry: %+v ok=%v", head, ok)
	}
	attn, _ := idx.tensorEntry("blk.0.attn_q.weight")
	if attn.Heat != indexHeatHot || attn.RowAddressable || attn.Rows != 256 {
		t.Fatalf("attn entry: %+v", attn)
	}
	router, _ := idx.tensorEntry("blk.0.ffn_gate_inp.weight")
	if router.Class != tensorClassRouter || router.Heat != indexHeatCritical {
		t.Fatalf("router entry: %+v", router)
	}

	// Expert sub-entries: exact gate/up/down ranges per expert.
	// Slice = 256*512 elems Q8_0 = 139264 bytes; gate tensor starts
	// at DataStart 100000 + offset 217728 = 317728.
	gate, _ := idx.tensorEntry("blk.0.ffn_gate_exps.weight")
	if gate.Start != 317728 || gate.Length != 4*139264 || gate.Expert != -1 ||
		gate.Part != "gate" || gate.Heat != indexHeatCold {
		t.Fatalf("gate tensor entry: %+v", gate)
	}
	subs := idx.entriesByExpert(0, 2)
	if len(subs) != 3 {
		t.Fatalf("expert 2 entries=%d want 3 (gate/up/down)", len(subs))
	}
	parts := map[string]indexEntry{}
	for _, e := range subs {
		parts[e.Part] = e
		if e.Length != 139264 || e.Expert != 2 || e.Layer != 0 ||
			e.Heat != indexHeatCold || e.File != "" || e.URL != "" {
			t.Fatalf("expert sub-entry: %+v", e)
		}
		if f, u := idx.entryFileURL(e); f != "model-00001-of-00002.gguf" || u == "" {
			t.Fatalf("entryFileURL=%q %q", f, u)
		}
	}
	if parts["gate"].Start != 317728+2*139264 ||
		parts["up"].Start != 100000+774784+2*139264 ||
		parts["down"].Start != 100000+1331840+2*139264 {
		t.Fatalf("expert starts: %+v", parts)
	}
	if parts["gate"].Rows != 512 || parts["down"].Rows != 256 {
		t.Fatalf("expert rows gate=%d down=%d", parts["gate"].Rows, parts["down"].Rows)
	}
	// Sub-entries tile the tensor exactly: no gaps, no overlap.
	var covered int64
	for e := 0; e < 4; e++ {
		for _, sub := range idx.entriesByExpert(0, e) {
			if sub.Part == "gate" {
				if want := gate.Start + int64(e)*139264; sub.Start != want {
					t.Fatalf("gate expert %d start=%d want %d", e, sub.Start, want)
				}
				covered += sub.Length
			}
		}
	}
	if covered != gate.Length {
		t.Fatalf("gate coverage=%d want %d", covered, gate.Length)
	}
	// Per-expert layout: tensor entry itself is the expert entry.
	per := idx.entriesByExpert(1, 2)
	if len(per) != 1 || per[0].Name != "blk.1.ffn_gate.2.weight" ||
		per[0].Start != 50000 || per[0].Part != "gate" || per[0].File == "" {
		t.Fatalf("per-expert entries: %+v", per)
	}
	// Query helpers.
	if n := len(idx.entriesByClass(tensorClassExpertRoute)); n != 3+12+1 {
		t.Fatalf("expert class entries=%d want 16", n)
	}
	if n := len(idx.entriesByLayer(-1)); n != 3 {
		t.Fatalf("global entries=%d want 3", n)
	}
	if buildModelIndex(nil, nil) != nil {
		t.Fatal("nil set must build nil index")
	}
}

func TestModelIndexPersistenceAndStale(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	set := modelIndexFixtureSet(t)
	idx := buildModelIndex(set, nil)
	if err := saveModelIndex(idx); err != nil {
		t.Fatal(err)
	}
	path := modelIndexPath(set.Model)
	if filepath.Dir(path) != filepath.Join(home(), "index") {
		t.Fatalf("path=%s not under home()/index", path)
	}
	// Atomic save leaves no temp files behind.
	left, _ := filepath.Glob(filepath.Join(filepath.Dir(path), ".index-*.tmp"))
	if len(left) != 0 {
		t.Fatalf("temp leftovers: %v", left)
	}
	got, err := loadModelIndex(set.Model)
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Entries) != len(idx.Entries) || got.BuiltUnix != idx.BuiltUnix ||
		got.Shards[1].File != "model-00002-of-00002.gguf" {
		t.Fatalf("roundtrip mismatch: %+v", got)
	}
	// No weights in the file: JSON is orders of magnitude smaller
	// than the tensor bytes it maps (~1.9 MB here).
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	var tensorTotal int64
	for _, e := range idx.Entries {
		if e.Expert == -1 {
			tensorTotal += e.Length
		}
	}
	if info.Size()*10 > tensorTotal {
		t.Fatalf("index file %d bytes vs %d tensor bytes: weights leaked?", info.Size(), tensorTotal)
	}

	// Stale identity: same file planted at another model's path.
	other := set.Model
	other.Revision = "deadbeef"
	if err := saveModelIndexAt(modelIndexPath(other), idx); err != nil {
		t.Fatal(err)
	}
	if _, err := loadModelIndex(other); err == nil ||
		!strings.Contains(err.Error(), "identity mismatch") {
		t.Fatalf("stale identity err=%v", err)
	}
	// Stale schema version.
	bad := *idx
	bad.Version = modelIndexVersion + 1
	if err := saveModelIndexAt(path, &bad); err != nil {
		t.Fatal(err)
	}
	if _, err := loadModelIndex(set.Model); err == nil ||
		!strings.Contains(err.Error(), "version") {
		t.Fatalf("stale version err=%v", err)
	}
	// Corrupt JSON.
	if err := os.WriteFile(path, []byte("{nope"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := loadModelIndex(set.Model); err == nil {
		t.Fatal("corrupt index must error")
	}
}

func TestModelIndexPathIdentity(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	base := Model{Repo: "owner/repo", File: "m.gguf"}
	main := base
	main.Revision = "main"
	if modelIndexPath(base) != modelIndexPath(main) {
		t.Fatal(`"" and "main" revision must share one index`)
	}
	pinned := base
	pinned.Revision = "abc123"
	otherFile := base
	otherFile.File = "other.gguf"
	urlModel := Model{File: "m.gguf", URL: "https://cdn.example/m.gguf?sig=1"}
	seen := map[string]bool{}
	for _, m := range []Model{base, pinned, otherFile, urlModel} {
		p := modelIndexPath(m)
		if seen[p] {
			t.Fatalf("path collision at %s", p)
		}
		seen[p] = true
		if !strings.HasSuffix(p, ".json") {
			t.Fatalf("path=%s want .json", p)
		}
	}
}

func TestLoadOrBuildModelIndex(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	inspects := 0
	oldInspect, oldProbe := modelIndexInspect, modelIndexProbe
	defer func() { modelIndexInspect, modelIndexProbe = oldInspect, oldProbe }()
	modelIndexInspect = func(m Model) (*shardSet, error) {
		inspects++
		return modelIndexFixtureSet(t), nil
	}
	modelIndexProbe = func(models []Model) map[string]shardProbe {
		out := map[string]shardProbe{}
		for _, sm := range models {
			out[sm.File] = shardProbe{ETag: `"e"`, ContentLength: 3000000}
		}
		return out
	}
	m := Model{Name: "test-moe", Repo: "owner/repo", File: "model-00001-of-00002.gguf"}

	idx, built, err := loadOrBuildModelIndex(m, false)
	if err != nil || !built || inspects != 1 {
		t.Fatalf("first: built=%v inspects=%d err=%v", built, inspects, err)
	}
	if idx.Shards[0].ETag != `"e"` || idx.Shards[0].ContentLength != 3000000 {
		t.Fatalf("probe not recorded: %+v", idx.Shards[0])
	}
	// Second call: SSD hit, zero network (no inspect, no probe).
	idx2, built, err := loadOrBuildModelIndex(m, false)
	if err != nil || built || inspects != 1 || len(idx2.Entries) != len(idx.Entries) {
		t.Fatalf("cached: built=%v inspects=%d err=%v", built, inspects, err)
	}
	// Refresh forces a rebuild.
	if _, built, err = loadOrBuildModelIndex(m, true); err != nil || !built || inspects != 2 {
		t.Fatalf("refresh: built=%v inspects=%d err=%v", built, inspects, err)
	}
	// Corrupt cache is rebuilt, not an error.
	if err := os.WriteFile(modelIndexPath(m), []byte("junk"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, built, err = loadOrBuildModelIndex(m, false); err != nil || !built || inspects != 3 {
		t.Fatalf("corrupt rebuild: built=%v inspects=%d err=%v", built, inspects, err)
	}
}

func TestModelIndexExpertLearnedLayer(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	idx := buildModelIndex(modelIndexFixtureSet(t), nil)

	if n := idx.setExpertProb(0, 2, 0.9); n != 3 {
		t.Fatalf("setExpertProb updated %d parts want 3", n)
	}
	idx.setExpertProb(0, 1, 0.5)
	idx.setExpertProb(0, 3, 1.7) // clamped to 1
	idx.recordExpertUse(0, []int{2, 1}, "codigo", 1700000000)
	idx.recordExpertUse(0, []int{2, 3}, "codigo", 1700000100)
	idx.recordExpertUse(0, []int{2, 1}, "mates", 1700000200)

	top := idx.topExpertCandidates(0, 2)
	if len(top) != 2 || top[0].Expert != 3 || top[1].Expert != 2 {
		t.Fatalf("top candidates: %+v", top)
	}
	if top[1].Prob != 0.9 || top[1].UseCount != 3 || top[1].Topic != "mates" ||
		top[1].LastUsedUnix != 1700000200 || top[1].Bytes != 3*139264 ||
		len(top[1].Entries) != 3 {
		t.Fatalf("candidate 2: %+v", top[1])
	}
	// Coactivation: expert 2 fired with 1 twice and 3 once.
	for _, e := range idx.entriesByExpert(0, 2) {
		if len(e.Coactive) != 2 || e.Coactive[0] != 1 || e.CoCounts[0] != 2 ||
			e.Coactive[1] != 3 || e.CoCounts[1] != 1 {
			t.Fatalf("coactive: %+v", e)
		}
	}
	// Learned layer persists.
	if err := saveModelIndex(idx); err != nil {
		t.Fatal(err)
	}
	m := Model{Name: "test-moe", Repo: "owner/repo", File: "model-00001-of-00002.gguf"}
	got, err := loadModelIndex(m)
	if err != nil {
		t.Fatal(err)
	}
	top = got.topExpertCandidates(0, 1)
	if len(top) != 1 || top[0].Expert != 3 || top[0].Prob != 1 {
		t.Fatalf("persisted top: %+v", top)
	}
	if e := got.entriesByExpert(0, 2)[0]; e.UseCount != 3 || e.Topic != "mates" {
		t.Fatalf("persisted history: %+v", e)
	}
}

// TestModelIndexExpertExpansionScale checks the Qwen-shape math:
// 256 experts x gate/up/down in one layer = 768 sub-entries, and the
// compact JSON stays a few hundred bytes per entry, so 40 layers
// (30,720 entries) land in single-digit MB on SSD.
func TestModelIndexExpertExpansionScale(t *testing.T) {
	m := Model{Name: "big-moe", Repo: "owner/big", File: "big.gguf"}
	info := &GGUFInfo{Version: 3, HeaderBytes: 1000, DataStart: 2000,
		Metadata: map[string]string{"general.architecture": "bigmoe"}}
	for i, part := range []string{"gate", "up", "down"} {
		info.Tensors = append(info.Tensors, TensorInfo{
			Name: "blk.0.ffn_" + part + "_exps.weight",
			Dims: []uint64{256, 512, 256}, Type: 8,
			Offset: uint64(i) * 256 * 139264,
		})
	}
	info.TensorCount = uint64(len(info.Tensors))
	set, err := mergeShardInfos(m, []*GGUFInfo{info})
	if err != nil {
		t.Fatal(err)
	}
	idx := buildModelIndex(set, nil)
	if len(idx.Entries) != 3+768 {
		t.Fatalf("entries=%d want 771", len(idx.Entries))
	}
	data, err := json.Marshal(idx)
	if err != nil {
		t.Fatal(err)
	}
	per := len(data) / len(idx.Entries)
	if per > 350 {
		t.Fatalf("json %d bytes/entry, want <=350 (40 layers would be %d MB)",
			per, per*30720/(1<<20))
	}
	t.Logf("one 256-expert layer: %d entries, %d json bytes (%d/entry); 40 layers ~%d MB",
		len(idx.Entries), len(data), per, per*30720/(1<<20))
}
