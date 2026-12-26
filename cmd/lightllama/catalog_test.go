package main

// Generic catalog tests: resolver specs, pull CDN-map registration and
// capability derivation, generic prewarm layouts, HF search formatting
// and /api/show. All offline: pull takes a fake shard inspector, no test
// downloads a model (or even a header).

import (
	"bytes"
	"encoding/json"
	"net/http"
	"strings"
	"testing"
)

func TestResolveGenericSpecs(t *testing.T) {
	cliTestEnv(t)
	cases := []struct {
		spec, repo, file, revision, name string
	}{
		{"bartowski/Qwen2.5-0.5B-Instruct-GGUF:Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
			"bartowski/Qwen2.5-0.5B-Instruct-GGUF", "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", "",
			"bartowski/Qwen2.5-0.5B-Instruct-GGUF:Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"},
		{"unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf",
			"unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf", "",
			"unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"},
		{"owner/repo@refs/pr/7:dir/model-Q4_K_M.gguf",
			"owner/repo", "dir/model-Q4_K_M.gguf", "refs/pr/7",
			"owner/repo@refs/pr/7:dir/model-Q4_K_M.gguf"},
		{"hf:owner/repo:model.gguf", "owner/repo", "model.gguf", "", "owner/repo:model.gguf"},
		{"owner/repo/dir/model.gguf", "owner/repo", "dir/model.gguf", "", "owner/repo:dir/model.gguf"},
		{"hf.co/owner/repo/model.gguf", "owner/repo", "model.gguf", "", "owner/repo:model.gguf"},
		{"https://huggingface.co/owner/repo/resolve/main/dir/model.gguf?download=true",
			"owner/repo", "dir/model.gguf", "", "owner/repo:dir/model.gguf"},
		{"https://huggingface.co/owner/repo/blob/v1.0/model.gguf",
			"owner/repo", "model.gguf", "v1.0", "owner/repo@v1.0:model.gguf"},
		{"https://hf.co/owner/repo/resolve/abc123/model%20Q4.gguf",
			"owner/repo", "model Q4.gguf", "abc123", "owner/repo@abc123:model Q4.gguf"},
	}
	for _, c := range cases {
		m, err := resolve(c.spec)
		if err != nil {
			t.Fatalf("resolve(%q): %v", c.spec, err)
		}
		if m.Repo != c.repo || m.File != c.file || m.Revision != c.revision || m.Name != c.name {
			t.Fatalf("resolve(%q) = %+v, want repo=%q file=%q rev=%q name=%q",
				c.spec, m, c.repo, c.file, c.revision, c.name)
		}
		if m.Source != "huggingface" || m.Kind != "gguf" || m.Runnable {
			t.Fatalf("resolve(%q) source/kind/runnable = %q/%q/%v", c.spec, m.Source, m.Kind, m.Runnable)
		}
		// Canonical name round-trips to the same model.
		again, err := resolve(m.Name)
		if err != nil || again.Repo != m.Repo || again.File != m.File || again.Revision != m.Revision {
			t.Fatalf("round-trip %q -> %+v err=%v", m.Name, again, err)
		}
	}
	// Alias still wins over generic parsing, unknown alias still errors
	// with the known list plus the generic hint.
	if m, err := resolve("qwen2.5:0.5b"); err != nil || m.Source != "alias" {
		t.Fatalf("alias resolve = %+v err=%v", m, err)
	}
	if _, err := resolve("no-existe:9b"); err == nil ||
		!strings.Contains(err.Error(), "known models:") ||
		!strings.Contains(err.Error(), "owner/repo:file.gguf") {
		t.Fatalf("unknown alias err=%v", err)
	}
}

func TestResolveGenericSpecErrors(t *testing.T) {
	cliTestEnv(t)
	for _, spec := range []string{
		"owner/repo:model.bin",                 // not GGUF
		"owner/repo:../model.gguf",             // traversal
		"owner/repo:/abs/model.gguf",           // absolute
		"owner/repo:dir//model.gguf",           // empty segment
		"owner/repo:model-00003-of-00002.gguf", // shard index > count
		"own er/repo:model.gguf",               // bad repo part
		"owner/repo@:model.gguf",               // empty revision
		"https://huggingface.co/owner/repo",    // no file
		"https://huggingface.co/owner/repo/resolve/main/model.bin",
		"ftp://example.com/model.gguf",             // scheme
		"https://user:pass@example.com/model.gguf", // embedded credentials
		"https://example.com/model.bin",            // direct non-GGUF
		"hf:owner/repo",                            // missing file
	} {
		if m, err := resolve(spec); err == nil {
			t.Fatalf("resolve(%q) = %+v, want error", spec, m)
		}
	}
}

func TestDirectURLModelAndShardURL(t *testing.T) {
	cliTestEnv(t)
	spec := "https://cdn.example.com/models/model-00001-of-00002.gguf?sig=abc"
	m, err := resolve(spec)
	if err != nil {
		t.Fatal(err)
	}
	if m.Source != "url" || m.File != "model-00001-of-00002.gguf" || m.Name != spec {
		t.Fatalf("direct URL model = %+v", m)
	}
	shards, err := shardModels(m)
	if err != nil || len(shards) != 2 {
		t.Fatalf("shardModels = %v err=%v", shards, err)
	}
	if got := hfURL(shards[1]); got != "https://cdn.example.com/models/model-00002-of-00002.gguf?sig=abc" {
		t.Fatalf("shard URL = %q", got)
	}
	// Cache identity: main keeps the historical bare repo; a pinned
	// revision and a direct URL get their own namespaces.
	main, _ := resolve("owner/repo:model.gguf")
	pinned, _ := resolve("owner/repo@v2:model.gguf")
	if main.cacheID() != "owner/repo" {
		t.Fatalf("main cacheID = %q, want historical repo", main.cacheID())
	}
	if pinned.cacheID() == main.cacheID() || m.cacheID() == main.cacheID() {
		t.Fatalf("cacheID collision: main=%q pinned=%q url=%q",
			main.cacheID(), pinned.cacheID(), m.cacheID())
	}
	if shards[0].cacheID() != shards[1].cacheID() {
		t.Fatal("shards of one URL set must share the cache prefix")
	}
}

func TestHFURLCanonical(t *testing.T) {
	m, err := resolve("owner/repo@refs/pr/7:dir/model Q4.gguf")
	if err != nil {
		t.Fatal(err)
	}
	want := "https://huggingface.co/owner/repo/resolve/refs/pr/7/dir/model%20Q4.gguf?download=true"
	if got := hfURL(m); got != want {
		t.Fatalf("hfURL = %q want %q", got, want)
	}
	alias, _ := resolve("qwen4:35b-a3b")
	want = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf?download=true"
	if got := hfURL(alias); got != want {
		t.Fatalf("alias hfURL = %q want %q", got, want)
	}
}

// catalogTestSet builds a synthetic dense llama-like GGUF directory.
func catalogTestSet(t *testing.T, m Model, extra []TensorInfo) *shardSet {
	t.Helper()
	tensors := []TensorInfo{
		{Name: "token_embd.weight", Dims: []uint64{64, 128}, Type: 8, Offset: 0},
		{Name: "blk.0.attn_norm.weight", Dims: []uint64{64}, Type: 0, Offset: 10000},
		{Name: "blk.0.attn_q.weight", Dims: []uint64{64, 64}, Type: 8, Offset: 11000},
		{Name: "blk.0.attn_k.weight", Dims: []uint64{64, 64}, Type: 8, Offset: 16000},
		{Name: "blk.0.attn_v.weight", Dims: []uint64{64, 64}, Type: 8, Offset: 21000},
		{Name: "blk.0.attn_output.weight", Dims: []uint64{64, 64}, Type: 8, Offset: 26000},
		{Name: "blk.0.ffn_norm.weight", Dims: []uint64{64}, Type: 0, Offset: 31000},
		{Name: "blk.0.ffn_gate.weight", Dims: []uint64{64, 128}, Type: 8, Offset: 32000},
		{Name: "blk.0.ffn_up.weight", Dims: []uint64{64, 128}, Type: 8, Offset: 41000},
		{Name: "blk.0.ffn_down.weight", Dims: []uint64{128, 64}, Type: 8, Offset: 50000},
		{Name: "output_norm.weight", Dims: []uint64{64}, Type: 0, Offset: 59000},
		{Name: "output.weight", Dims: []uint64{64, 128}, Type: 8, Offset: 60000},
	}
	tensors = append(tensors, extra...)
	info := &GGUFInfo{
		Version: 3, DataStart: 4096, HeaderBytes: 4096,
		TensorCount: uint64(len(tensors)), Tensors: tensors,
		Metadata: map[string]string{
			"general.architecture":          "llama",
			"llama.block_count":             "1",
			"llama.attention.head_count":    "4",
			"llama.attention.head_count_kv": "4",
			"llama.attention.key_length":    "16",
			"tokenizer.ggml.model":          "llama",
			"tokenizer.chat_template":       "{% for m in messages %}{{ m.content }}{% endfor %}",
		},
	}
	set, err := mergeShardInfos(m, []*GGUFInfo{info})
	if err != nil {
		t.Fatal(err)
	}
	return set
}

func TestPullGenericMapsAndRegisters(t *testing.T) {
	cliTestEnv(t)
	spec := "https://huggingface.co/acme/tiny-llama-GGUF/resolve/main/tiny-Q4_K_M.gguf"
	inspect := func(m Model) (*shardSet, error) {
		if m.Repo != "acme/tiny-llama-GGUF" || m.File != "tiny-Q4_K_M.gguf" {
			t.Fatalf("inspect model = %+v", m)
		}
		return catalogTestSet(t, m, nil), nil
	}
	var out bytes.Buffer
	if err := runPullCommand([]string{spec}, &out, inspect); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"shards=1", "architecture=llama", "kind=dense",
		"capabilities=completion,chat,tools,thinking,native-run,run,serve,cdn-map,inspect,prewarm", "success"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("pull output missing %q:\n%s", want, out.String())
		}
	}
	// Registered under the typed URL and the canonical repo:file name,
	// with derived size/kind/architecture/capabilities persisted.
	for _, name := range []string{spec, "acme/tiny-llama-GGUF:tiny-Q4_K_M.gguf"} {
		m, err := resolve(name)
		if err != nil {
			t.Fatalf("resolve(%q) after pull: %v", name, err)
		}
		if m.Kind != "dense" || m.Architecture != "llama" || m.SizeGB <= 0 ||
			len(m.Capabilities) == 0 {
			t.Fatalf("pulled model %q = %+v", name, m)
		}
	}
	// A failed header map registers nothing.
	cliTestEnv(t)
	bad := func(Model) (*shardSet, error) { return nil, errTestPull }
	if err := runPullCommand([]string{"acme/nope:model.gguf"}, &bytes.Buffer{}, bad); err == nil {
		t.Fatal("pull with failing inspect succeeded")
	}
	if _, ok := loadRegistry()["acme/nope:model.gguf"]; ok {
		t.Fatal("failed pull registered the model")
	}
}

var errTestPull = &pullTestError{}

type pullTestError struct{}

func (*pullTestError) Error() string { return "cdn 404" }

func TestCapabilitiesUnsupportedArchHonest(t *testing.T) {
	cliTestEnv(t)
	m, _ := resolve("acme/mla:model.gguf")
	set := catalogTestSet(t, m, []TensorInfo{
		{Name: "blk.0.attn_q_a.weight", Dims: []uint64{64, 32}, Type: 8, Offset: 70000},
	})
	caps := deriveCapabilities(m, set)
	joined := strings.Join(caps, ",")
	if strings.Contains(joined, "native-run") || strings.Contains(joined, "completion") {
		t.Fatalf("MLA layout claimed generation: %s", joined)
	}
	for _, want := range []string{"cdn-map", "inspect", "prewarm"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("capabilities %s missing %s", joined, want)
		}
	}
	// Unpulled generic: no generation claims before the header map.
	if got := strings.Join(modelCapabilities(m), ","); got != "cdn-map,inspect,prewarm" {
		t.Fatalf("unpulled capabilities = %s", got)
	}
	// Runnable alias baseline includes run/serve/completion.
	alias, _ := resolve("qwen2.5:0.5b")
	if got := strings.Join(modelCapabilities(alias), ","); !strings.Contains(got, "completion") ||
		!strings.Contains(got, "serve") {
		t.Fatalf("alias capabilities = %s", got)
	}
}

func TestPrewarmGenericLayouts(t *testing.T) {
	m := Model{Name: "acme/moe:model.gguf", Repo: "acme/moe", File: "model.gguf", Revision: "v9"}
	tensors := []TensorInfo{
		{Name: "embed_tokens.weight", Dims: []uint64{64, 128}, Type: 8, Offset: 0},
		{Name: "blk.0.attn_q.weight", Dims: []uint64{64, 64}, Type: 8, Offset: 10000},
		{Name: "blk.0.ffn_gate_up_exps.weight", Dims: []uint64{64, 256, 4}, Type: 8, Offset: 20000},
		{Name: "blk.0.ffn_down_exps.weight", Dims: []uint64{128, 64, 4}, Type: 8, Offset: 90000},
		{Name: "blk.0.ffn_gate.0.weight", Dims: []uint64{64, 128}, Type: 8, Offset: 120000},
		{Name: "blk.0.ffn_gate_shexp.weight", Dims: []uint64{64, 128}, Type: 8, Offset: 130000},
		{Name: "blk.0.exotic.weight", Dims: []uint64{64}, Type: 999, Offset: 140000},
		{Name: "lm_head.weight", Dims: []uint64{64, 128}, Type: 8, Offset: 150000},
	}
	info := &GGUFInfo{Version: 3, DataStart: 1024, TensorCount: uint64(len(tensors)),
		Tensors: tensors, Metadata: map[string]string{"general.architecture": "acme"}}
	set, err := mergeShardInfos(m, []*GGUFInfo{info})
	if err != nil {
		t.Fatal(err)
	}
	plan, err := buildPrewarmPlan(set, prewarmOptions{LayerLo: -1, LayerHi: -1})
	if err != nil {
		t.Fatal(err)
	}
	// Routed: fused gate_up_exps, down_exps, per-expert gate.0.
	// Row-addressed: embed_tokens. Unknown type: exotic (skipped, not fatal).
	if plan.SkippedExpN != 3 || plan.SkippedRowN != 1 || plan.SkippedUnknownN != 1 {
		t.Fatalf("skipped exp=%d row=%d unknown=%d", plan.SkippedExpN, plan.SkippedRowN, plan.SkippedUnknownN)
	}
	names := map[string]bool{}
	for _, it := range plan.Items {
		names[it.Name] = true
		if !strings.HasPrefix(it.Key, "acme/moe@v9/model.gguf:") {
			t.Fatalf("prewarm key %q lacks revision identity", it.Key)
		}
	}
	if !names["blk.0.ffn_gate_shexp.weight"] || !names["blk.0.attn_q.weight"] ||
		!names["lm_head.weight"] {
		t.Fatalf("plan items = %v", names)
	}
	// No-head file (mmproj-like): deterministic trunk only, still a plan.
	mm := Model{Name: "acme/mmproj:mmproj.gguf", Repo: "acme/mmproj", File: "mmproj.gguf"}
	mmInfo := &GGUFInfo{Version: 3, DataStart: 512, TensorCount: 1,
		Tensors:  []TensorInfo{{Name: "v.blk.0.attn_q.weight", Dims: []uint64{64, 64}, Type: 8}},
		Metadata: map[string]string{"general.architecture": "clip"}}
	mmSet, err := mergeShardInfos(mm, []*GGUFInfo{mmInfo})
	if err != nil {
		t.Fatal(err)
	}
	mmPlan, err := buildPrewarmPlan(mmSet, prewarmOptions{LayerLo: -1, LayerHi: -1})
	if err != nil || len(mmPlan.Items) != 1 || mmPlan.HeadItems != 0 {
		t.Fatalf("mmproj plan = %+v err=%v", mmPlan, err)
	}
}

func TestPrewarmManifestPreservesRevisionAndURL(t *testing.T) {
	cliTestEnv(t)
	m, _ := resolve("https://cdn.example.com/x/model.gguf?sig=1")
	man := &prewarmManifest{
		Version: 1, Model: m.Name, Repo: m.Repo, File: m.File, URL: m.URL,
		Scope: "only=all layers=all rows=1024", Fingerprint: "0123456789abcdef",
		Items: []prewarmItem{{Key: "k", Name: "output.weight", Kind: prewarmKindLMHead,
			File: m.File, Bytes: 10}},
	}
	plan := planFromManifest(man)
	if plan.Model.URL != m.URL || plan.Items[0].model.URL != m.URL {
		t.Fatalf("manifest plan lost URL: %+v / %+v", plan.Model, plan.Items[0].model)
	}
	if hfURL(plan.Items[0].model) != m.URL {
		t.Fatalf("manifest item URL = %q want %q", hfURL(plan.Items[0].model), m.URL)
	}
	// Different revisions/URLs get different manifest paths; main keeps
	// the historical repo/file path.
	main, _ := resolve("owner/repo:model.gguf")
	pinned, _ := resolve("owner/repo@v2:model.gguf")
	if prewarmManifestPath(main, "s") == prewarmManifestPath(pinned, "s") {
		t.Fatal("manifest path collision across revisions")
	}
}

func TestFormatHFSearchPullableSpecs(t *testing.T) {
	models := []hfSearchModel{{ID: "acme/tiny-GGUF", Downloads: 42}}
	for _, f := range []string{"README.md", "tiny-Q8_0.gguf", "tiny-Q4_K_M-00002-of-00002.gguf", "tiny-Q4_K_M-00001-of-00002.gguf", "mmproj-tiny-f16.gguf"} {
		models[0].Siblings = append(models[0].Siblings, struct {
			Filename string `json:"rfilename"`
			Size     int64  `json:"size"`
			LFS      struct {
				Size int64 `json:"size"`
			} `json:"lfs"`
		}{Filename: f})
	}
	out := formatHFSearch(models, 5)
	for _, want := range []string{
		"acme/tiny-GGUF downloads=42 gguf_files=3",
		"lightllama pull acme/tiny-GGUF:tiny-Q4_K_M-00001-of-00002.gguf",
		"lightllama pull acme/tiny-GGUF:mmproj-tiny-f16.gguf",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("search output missing %q:\n%s", want, out)
		}
	}
	if strings.Index(out, "Q4_K_M") > strings.Index(out, "mmproj") {
		t.Fatalf("mmproj should sort last:\n%s", out)
	}
}

func TestServeShowCapabilities(t *testing.T) {
	cliTestEnv(t)
	mux := newServeMux((&fakeRunner{}).run)
	rec := serveReq(mux, http.MethodPost, "/api/show", `{"name":"acme/tiny:model-Q4_K_M.gguf"}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("/api/show generic = %d %s", rec.Code, rec.Body)
	}
	var show struct {
		Spec         string   `json:"spec"`
		URL          string   `json:"url"`
		Capabilities []string `json:"capabilities"`
		Details      struct {
			Quantization string `json:"quantization_level"`
		} `json:"details"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &show); err != nil {
		t.Fatal(err)
	}
	if show.Spec != "acme/tiny:model-Q4_K_M.gguf" || show.Details.Quantization != "Q4_K_M" ||
		!strings.Contains(show.URL, "huggingface.co/acme/tiny/resolve/main/model-Q4_K_M.gguf") {
		t.Fatalf("show = %+v", show)
	}
	if strings.Join(show.Capabilities, ",") != "cdn-map,inspect,prewarm" {
		t.Fatalf("show capabilities = %v", show.Capabilities)
	}
	rec = serveReq(mux, http.MethodPost, "/api/show", `{"model":"no-existe"}`)
	if rec.Code != http.StatusNotFound {
		t.Fatalf("/api/show unknown = %d %s", rec.Code, rec.Body)
	}
	_ = saveRegistry(map[string]Model{"qwen2.5:0.5b": aliases["qwen2.5:0.5b"]})
	rec = serveReq(mux, http.MethodGet, "/api/tags", "")
	if !strings.Contains(rec.Body.String(), `"capabilities"`) {
		t.Fatalf("/api/tags lacks capabilities: %s", rec.Body)
	}
}
