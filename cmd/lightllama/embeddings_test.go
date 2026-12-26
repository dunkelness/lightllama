package main

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"strings"
	"testing"
	"time"
)

func TestGGUFPoolingMetadata(t *testing.T) {
	for _, tc := range []struct {
		val      string
		pooling  string
		declared bool
		wantErr  bool
	}{
		{"", "", false, false},
		{"1", "mean", true, false},
		{"2", "cls", true, false},
		{"3", "last", true, false},
		{"0", "", true, true},
		{"4", "", true, true},
		{"9", "", true, true},
		{"mean", "mean", true, false},
		{"rank", "", true, true},
		{"banana", "", true, true},
	} {
		meta := map[string]string{"general.architecture": "qwen3"}
		if tc.val != "" {
			meta["qwen3.pooling_type"] = tc.val
		}
		pooling, declared, err := ggufPooling(&GGUFInfo{Metadata: meta})
		if pooling != tc.pooling || declared != tc.declared || (err != nil) != tc.wantErr {
			t.Errorf("pooling_type=%q -> %q,%v,%v want %q,%v,err=%v",
				tc.val, pooling, declared, err, tc.pooling, tc.declared, tc.wantErr)
		}
		if err != nil && !errors.Is(err, errEmbedUnavailable) {
			t.Errorf("pooling_type=%q err %v not errEmbedUnavailable", tc.val, err)
		}
	}
}

func TestPoolStatesAndTruncateDims(t *testing.T) {
	states := [][]float32{{3, 4}, {1, 0}}
	// mean = [2,2] -> normalised [√½, √½]; cls = [3,4]/5; last = [1,0].
	if got := poolStates(states, "mean"); math.Abs(got[0]-math.Sqrt(0.5)) > 1e-12 || math.Abs(got[1]-math.Sqrt(0.5)) > 1e-12 {
		t.Errorf("mean pool = %v", got)
	}
	if got := poolStates(states, "cls"); got[0] != 0.6 || got[1] != 0.8 {
		t.Errorf("cls pool = %v", got)
	}
	if got := poolStates(states, "last"); got[0] != 1 || got[1] != 0 {
		t.Errorf("last pool = %v", got)
	}
	if got := poolStates([][]float32{{0, 0}}, "mean"); got[0] != 0 || got[1] != 0 {
		t.Errorf("zero pool = %v, want zero not NaN", got)
	}
	vec := []float64{0.6, 0.8, 0}
	got, err := truncateDims(vec, 2)
	if err != nil || len(got) != 2 || math.Abs(got[0]-0.6) > 1e-12 {
		t.Errorf("truncateDims = %v, %v", got, err)
	}
	got, err = truncateDims([]float64{1, 1, 1}, 1)
	if err != nil || got[0] != 1 {
		t.Errorf("truncateDims renormalise = %v, %v", got, err)
	}
	if _, err := truncateDims(vec, 99); err == nil {
		t.Error("dimensions > native accepted")
	}
}

// embedTestSession: denseQwenFixture (hidden=4, vocab=6) with a
// 6-token byte vocab a..f, BOS=4, EOS=5, pooling from metadata.
func embedTestSession(t *testing.T, extraMeta map[string]string) *nativeSession {
	t.Helper()
	f := denseQwenFixture()
	for k, v := range extraMeta {
		f.info.Metadata[k] = v
	}
	f.info.Metadata["tokenizer.ggml.model"] = "gpt2"
	f.info.Metadata["tokenizer.ggml.pre"] = "qwen2"
	f.info.Metadata["tokenizer.ggml.bos_token_id"] = "4"
	f.info.Metadata["tokenizer.ggml.eos_token_id"] = "5"
	f.info.TokenizerTokens = []string{"a", "b", "c", "d", "e", "f"}
	arch, err := archModelFromTensors(f.info, f.tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizerFromGGUF(f.info)
	if err != nil {
		t.Fatal(err)
	}
	return &nativeSession{m: Model{Name: "test-embed"}, info: f.info, tok: tok, arch: arch}
}

func TestSessionEmbedPoolingModes(t *testing.T) {
	for _, tc := range []struct {
		poolingMeta string
		wantMode    string
		wantTokens  int // "ab" + "a", anchors included
	}{
		{"", "model-mean", 3}, // undeclared: mean default
		{"1", "model-mean", 3},
		{"2", "model-cls", 5},  // BOS prepended
		{"3", "model-last", 5}, // EOS appended
	} {
		meta := map[string]string{}
		if tc.poolingMeta != "" {
			meta["qwen3.pooling_type"] = tc.poolingMeta
		}
		s := embedTestSession(t, meta)
		vecs, info, err := s.embedInputs(context.Background(), []string{"ab", "a"}, true, 0)
		if err != nil {
			t.Fatalf("pooling %q: %v", tc.poolingMeta, err)
		}
		if info.Mode != tc.wantMode || info.Dims != 4 || info.PromptTokens != tc.wantTokens {
			t.Errorf("pooling %q info=%+v want mode=%s dims=4 tokens=%d",
				tc.poolingMeta, info, tc.wantMode, tc.wantTokens)
		}
		for i, v := range vecs {
			if len(v) != 4 {
				t.Fatalf("pooling %q vec %d dims %d", tc.poolingMeta, i, len(v))
			}
			var norm float64
			for _, x := range v {
				norm += x * x
			}
			if math.Abs(math.Sqrt(norm)-1) > 1e-9 {
				t.Errorf("pooling %q vec %d norm %v", tc.poolingMeta, i, math.Sqrt(norm))
			}
		}
		// CLS pools position 0 only, so "ab"/"a" (same BOS) match by
		// construction on a causal trunk; mean/last must differ.
		same := vecs[0][0] == vecs[1][0] && vecs[0][1] == vecs[1][1]
		if tc.wantMode == "model-cls" && !same {
			t.Errorf("cls: position-0 pooling differed: %v vs %v", vecs[0], vecs[1])
		}
		if tc.wantMode != "model-cls" && same {
			t.Errorf("pooling %q: different inputs, same vector %v", tc.poolingMeta, vecs[0])
		}
		// Deterministic: same input, same vector.
		again, _, err := s.embedInputs(context.Background(), []string{"ab"}, true, 0)
		if err != nil {
			t.Fatal(err)
		}
		for i := range again[0] {
			if again[0][i] != vecs[0][i] {
				t.Errorf("pooling %q not deterministic: %v vs %v", tc.poolingMeta, again[0], vecs[0])
			}
		}
	}
}

// Mean/last pooling via the layer-major states pass must equal
// pooling the token-by-token final-norm hidden states.
func TestSessionEmbedLastMatchesForward(t *testing.T) {
	s := embedTestSession(t, map[string]string{"qwen3.pooling_type": "3"})
	vecs, _, err := s.embedInputs(context.Background(), []string{"abc"}, true, 0)
	if err != nil {
		t.Fatal(err)
	}
	ids := []int{0, 1, 2, 5} // a b c EOS
	kv := s.arch.NewKV()
	var step archStep
	for pos, id := range ids {
		if step, err = s.arch.forward(id, pos, kv, false); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.arch.ensureFinalNorm(); err != nil {
		t.Fatal(err)
	}
	want := poolStates([][]float32{rmsNorm(step.Hidden, s.arch.finalNorm, s.arch.Cfg.Eps)}, "last")
	for i := range want {
		if math.Abs(want[i]-vecs[0][i]) > 1e-6 {
			t.Fatalf("last pool %v, token-by-token %v", vecs[0], want)
		}
	}
	// Mean over "abc" (no anchor) vs manual per-token states.
	mean := embedTestSession(t, map[string]string{"qwen3.pooling_type": "1"})
	mvecs, _, err := mean.embedInputs(context.Background(), []string{"abc"}, true, 0)
	if err != nil {
		t.Fatal(err)
	}
	kv = mean.arch.NewKV()
	var states [][]float32
	for pos, id := range []int{0, 1, 2} {
		if step, err = mean.arch.forward(id, pos, kv, false); err != nil {
			t.Fatal(err)
		}
		states = append(states, rmsNorm(step.Hidden, mean.arch.finalNorm, mean.arch.Cfg.Eps))
	}
	want = poolStates(states, "mean")
	for i := range want {
		if math.Abs(want[i]-mvecs[0][i]) > 1e-6 {
			t.Fatalf("mean pool %v, token-by-token %v", mvecs[0], want)
		}
	}
}

func TestSessionEmbedBlockers(t *testing.T) {
	for _, tc := range []struct {
		name string
		meta map[string]string
	}{
		{"pooling none", map[string]string{"qwen3.pooling_type": "0"}},
		{"pooling rank", map[string]string{"qwen3.pooling_type": "4"}},
		{"bidirectional", map[string]string{"qwen3.pooling_type": "1", "qwen3.attention.causal": "false"}},
	} {
		s := embedTestSession(t, tc.meta)
		if _, _, err := s.embedInputs(context.Background(), []string{"ab"}, true, 0); !errors.Is(err, errEmbedUnavailable) {
			t.Errorf("%s: err=%v, want errEmbedUnavailable", tc.name, err)
		}
	}
	// Dense projection head after pooling: not faked.
	s := embedTestSession(t, map[string]string{"qwen3.pooling_type": "1"})
	s.info.Tensors = append(s.info.Tensors, TensorInfo{Name: "dense_2.weight", Dims: []uint64{4, 4}})
	if _, _, err := s.embedInputs(context.Background(), []string{"ab"}, true, 0); !errors.Is(err, errEmbedUnavailable) {
		t.Errorf("dense head: err=%v, want errEmbedUnavailable", err)
	}
	// Dedicated-trunk session (qwen4exp/deepseek41 shape: arch nil).
	bare := &nativeSession{info: &GGUFInfo{Metadata: map[string]string{"general.architecture": "qwen4exp"}}}
	if _, _, err := bare.embedInputs(context.Background(), []string{"ab"}, true, 0); !errors.Is(err, errEmbedUnavailable) {
		t.Errorf("arch nil: err=%v, want errEmbedUnavailable", err)
	}
}

func TestSessionEmbedTruncate(t *testing.T) {
	t.Setenv("LIGHTLLAMA_EMBED_MAX_TOKENS", "2")
	s := embedTestSession(t, map[string]string{"qwen3.pooling_type": "1"})
	_, info, err := s.embedInputs(context.Background(), []string{"abcd"}, true, 0)
	if err != nil || info.PromptTokens != 2 {
		t.Fatalf("truncate=true: info=%+v err=%v", info, err)
	}
	if _, _, err := s.embedInputs(context.Background(), []string{"abcd"}, false, 0); !errors.Is(err, errEmbedTooLong) {
		t.Fatalf("truncate=false: err=%v, want errEmbedTooLong", err)
	}
}

// --- serve layer -----------------------------------------------------------

type fakeEmbedBackend struct {
	scriptedBackend
	vecs  [][]float64
	info  embedInfo
	err   error
	calls int
}

func (b *fakeEmbedBackend) Embed(_ context.Context, _ Model, inputs []string, _ bool, _ int) ([][]float64, embedInfo, error) {
	b.calls++
	if b.err != nil {
		return nil, embedInfo{}, b.err
	}
	out := make([][]float64, len(inputs))
	for i := range inputs {
		out[i] = append([]float64(nil), b.vecs[i%len(b.vecs)]...)
	}
	info := b.info
	info.PromptTokens = 7 * len(inputs)
	return out, info, nil
}

func embedMux(b serveBackend) (*serveMux, http.Handler) {
	s := &serveMux{backend: b, loaded: map[string]*loadedModel{}, defaultKeep: 300, now: time.Now}
	return s, s.handler()
}

func TestServeEmbedModelVectors(t *testing.T) {
	cliTestEnv(t)
	t.Setenv("LIGHTLLAMA_EMBEDDINGS", "")
	fake := &fakeEmbedBackend{
		vecs: [][]float64{{0.6, 0.8, 0, 0}},
		info: embedInfo{Mode: "model-last", Pooling: "last", Dims: 4},
	}
	s, mux := embedMux(fake)
	// Native dims by default (not the 384 hashing default), real
	// token usage, model space named, session registered resident.
	rec := serveReq(mux, http.MethodPost, "/v1/embeddings",
		`{"model":"qwen2.5:0.5b","input":["hola","mundo"]}`)
	if rec.Code != 200 || rec.Header().Get("X-LightLlama-Embedding") != "model-last" {
		t.Fatalf("model embed: %d header=%q %s", rec.Code, rec.Header().Get("X-LightLlama-Embedding"), rec.Body)
	}
	var resp struct {
		Embeddings [][]float64 `json:"embeddings"`
		Usage      struct {
			PromptTokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if len(resp.Embeddings) != 2 || len(resp.Embeddings[0]) != 4 || resp.Usage.PromptTokens != 14 {
		t.Fatalf("model embed shape: %s", rec.Body)
	}
	if !s.isLoaded("qwen2.5:0.5b") {
		t.Fatal("model embed did not register keep_alive residency")
	}
	// dimensions truncates + renormalises; beyond native is a 400.
	rec = serveReq(mux, http.MethodPost, "/api/embed",
		`{"model":"qwen2.5:0.5b","input":"hola","dimensions":2}`)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "0.6") {
		t.Fatalf("dimensions=2: %d %s", rec.Code, rec.Body)
	}
	if rec := serveReq(mux, http.MethodPost, "/v1/embeddings",
		`{"model":"qwen2.5:0.5b","input":"hola","dimensions":99}`); rec.Code != 400 {
		t.Fatalf("dimensions>native: %d %s", rec.Code, rec.Body)
	}
	// base64 encoding_format: float32-LE in data[].embedding.
	rec = serveReq(mux, http.MethodPost, "/v1/embeddings",
		`{"model":"qwen2.5:0.5b","input":"hola","encoding_format":"base64"}`)
	var b64resp struct {
		Data []struct {
			Embedding string `json:"embedding"`
		} `json:"data"`
	}
	if rec.Code != 200 || json.Unmarshal(rec.Body.Bytes(), &b64resp) != nil || len(b64resp.Data) != 1 {
		t.Fatalf("base64 embed: %d %s", rec.Code, rec.Body)
	}
	raw, err := base64.StdEncoding.DecodeString(b64resp.Data[0].Embedding)
	if err != nil || len(raw) != 16 ||
		math.Abs(float64(math.Float32frombits(binary.LittleEndian.Uint32(raw)))-0.6) > 1e-6 {
		t.Fatalf("base64 payload: %v %v", raw, err)
	}
}

func TestServeEmbedFallbackAndModes(t *testing.T) {
	cliTestEnv(t)
	unavailable := embedUnavailable("architecture bert has no pooled embedding path")
	fake := &fakeEmbedBackend{err: unavailable}
	_, mux := embedMux(fake)
	// DEFAULT (unset): model-or-error. Hashing must not answer
	// silently for a model that cannot embed semantically.
	t.Setenv("LIGHTLLAMA_EMBEDDINGS", "")
	rec := serveReq(mux, http.MethodPost, "/api/embed",
		`{"model":"qwen2.5:0.5b","input":"hola","dimensions":16}`)
	if rec.Code != http.StatusUnprocessableEntity ||
		rec.Header().Get("X-LightLlama-Embedding") == "feature-hashing" ||
		!strings.Contains(rec.Body.String(), "never answers by default") {
		t.Fatalf("default embed fallback: %d headers=%v %s", rec.Code, rec.Header(), rec.Body)
	}
	// off: disabled error, never hashing in disguise.
	t.Setenv("LIGHTLLAMA_EMBEDDINGS", "off")
	if rec := serveReq(mux, http.MethodPost, "/api/embed",
		`{"model":"qwen2.5:0.5b","input":"hola"}`); rec.Code != http.StatusUnprocessableEntity ||
		!strings.Contains(rec.Body.String(), "disabled") {
		t.Fatalf("off embed: %d %s", rec.Code, rec.Body)
	}
	// Unknown value: config error, no guessed vector space.
	t.Setenv("LIGHTLLAMA_EMBEDDINGS", "banana")
	if rec := serveReq(mux, http.MethodPost, "/api/embed",
		`{"model":"qwen2.5:0.5b","input":"hola"}`); rec.Code != http.StatusInternalServerError {
		t.Fatalf("unknown embed mode: %d %s", rec.Code, rec.Body)
	}
	// auto (explicit opt-in): hashing fallback with reason,
	// session unloaded.
	t.Setenv("LIGHTLLAMA_EMBEDDINGS", "auto")
	unloadsBefore := fake.unloadCount()
	rec = serveReq(mux, http.MethodPost, "/api/embed",
		`{"model":"qwen2.5:0.5b","input":"hola","dimensions":16}`)
	if rec.Code != 200 || rec.Header().Get("X-LightLlama-Embedding") != "feature-hashing" ||
		!strings.Contains(rec.Header().Get("X-LightLlama-Embedding-Fallback"), "bert") {
		t.Fatalf("auto fallback: %d headers=%v %s", rec.Code, rec.Header(), rec.Body)
	}
	var resp struct {
		Embeddings [][]float64 `json:"embeddings"`
	}
	if json.Unmarshal(rec.Body.Bytes(), &resp) != nil || len(resp.Embeddings[0]) != 16 {
		t.Fatalf("fallback dims: %s", rec.Body)
	}
	if fake.unloadCount() != unloadsBefore+1 {
		t.Fatalf("fallback left model resident: unloads=%d", fake.unloadCount())
	}
	// model: fallback is an error, never a silent space change.
	t.Setenv("LIGHTLLAMA_EMBEDDINGS", "model")
	rec = serveReq(mux, http.MethodPost, "/api/embed", `{"model":"qwen2.5:0.5b","input":"hola"}`)
	if rec.Code != http.StatusUnprocessableEntity {
		t.Fatalf("model mode unavailable: %d %s", rec.Code, rec.Body)
	}
	// hashing: backend Embed never called.
	t.Setenv("LIGHTLLAMA_EMBEDDINGS", "hashing")
	calls := fake.calls
	rec = serveReq(mux, http.MethodPost, "/api/embed", `{"model":"qwen2.5:0.5b","input":"hola"}`)
	if rec.Code != 200 || fake.calls != calls ||
		rec.Header().Get("X-LightLlama-Embedding") != "feature-hashing" {
		t.Fatalf("hashing mode: %d calls %d->%d", rec.Code, calls, fake.calls)
	}
	// Backend without an embedding path + model mode: 422.
	t.Setenv("LIGHTLLAMA_EMBEDDINGS", "model")
	_, mux2 := embedMux(&scriptedBackend{})
	if rec := serveReq(mux2, http.MethodPost, "/api/embed",
		`{"model":"qwen2.5:0.5b","input":"hola"}`); rec.Code != http.StatusUnprocessableEntity {
		t.Fatalf("no-embed backend model mode: %d %s", rec.Code, rec.Body)
	}
	// truncate=false overflow: 400 even in auto mode.
	t.Setenv("LIGHTLLAMA_EMBEDDINGS", "auto")
	fake2 := &fakeEmbedBackend{err: errEmbedTooLong}
	_, mux3 := embedMux(fake2)
	if rec := serveReq(mux3, http.MethodPost, "/api/embed",
		`{"model":"qwen2.5:0.5b","input":"hola","truncate":false}`); rec.Code != 400 {
		t.Fatalf("too long: %d %s", rec.Code, rec.Body)
	}
}

func TestDeriveCapabilitiesEmbedding(t *testing.T) {
	cliTestEnv(t)
	m := Model{Name: "acme/qwen3-embed:model.gguf", Repo: "acme/qwen3-embed", File: "model.gguf"}
	for _, tc := range []struct {
		pooling string
		want    bool
	}{
		{"3", true},
		{"", false},  // plain chat model: embed answers, capability unclaimed
		{"0", false}, // per-token only
		{"4", false}, // reranker
	} {
		f := denseQwenFixture()
		if tc.pooling != "" {
			f.info.Metadata["qwen3.pooling_type"] = tc.pooling
		}
		f.info.TokenizerTokens = []string{"a", "b", "c", "d", "e", "f"}
		set, err := mergeShardInfos(m, []*GGUFInfo{f.info})
		if err != nil {
			t.Fatal(err)
		}
		caps := strings.Join(deriveCapabilities(m, set), ",")
		if got := strings.Contains(caps, "embedding"); got != tc.want {
			t.Errorf("pooling=%q caps=%s embedding=%v want %v", tc.pooling, caps, got, tc.want)
		}
	}
}
