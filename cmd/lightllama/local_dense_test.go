package main

// Local-GGUF reuse + small-dense residency: the native engine must
// not re-download (CDN) or re-read (chunk cache / per-token unload)
// weights that are already on disk or already resident.

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

func writeFakeGGUF(t *testing.T, path string, payload []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	data := append([]byte("GGUF"), payload...)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestLocalModelPathCandidatesAndSymlink(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)
	m := Model{Name: "qwen2.5:0.5b", Repo: "bartowski/Qwen2.5-0.5B-Instruct-GGUF",
		File: "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"}

	if _, ok := localModelPath(m); ok {
		t.Fatal("local path found in empty home")
	}
	// Legacy flat layout, via symlink (isolated HOME shape).
	real := filepath.Join(t.TempDir(), "real.gguf")
	writeFakeGGUF(t, real, []byte{1, 2, 3, 4, 5})
	flat := filepath.Join(homeDir, "models", m.File)
	if err := os.MkdirAll(filepath.Dir(flat), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(real, flat); err != nil {
		t.Fatal(err)
	}
	if got, ok := localModelPath(m); !ok || got != flat {
		t.Fatalf("symlinked flat layout: got %q ok=%v, want %q", got, ok, flat)
	}
	// Repo-identity directory wins over the flat name.
	ident := filepath.Join(homeDir, "models", fallbackModelDir(m), m.File)
	writeFakeGGUF(t, ident, []byte{9, 9, 9, 9})
	if got, ok := localModelPath(m); !ok || got != ident {
		t.Fatalf("identity dir: got %q ok=%v, want %q", got, ok, ident)
	}
	// Corrupt identity file falls through to the valid flat file.
	if err := os.WriteFile(ident, []byte("NOPE...."), 0o644); err != nil {
		t.Fatal(err)
	}
	if got, ok := localModelPath(m); !ok || got != flat {
		t.Fatalf("corrupt identity: got %q ok=%v, want flat %q", got, ok, flat)
	}
}

func TestFetchModelChunkLocalZeroCDNZeroChunkCache(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)
	// Unreachable repo: any CDN attempt would fail/slow, so success
	// proves the local file served the range.
	m := Model{Name: "local-test", Repo: "invalid.invalid/nope", File: "tiny.gguf"}
	payload := []byte{10, 11, 12, 13, 14, 15, 16, 17}
	writeFakeGGUF(t, filepath.Join(homeDir, "models", "tiny.gguf"), payload)

	data, hit, err := fetchModelChunk(m, "any-key", 4, 8)
	if err != nil || !hit || !bytes.Equal(data, payload) {
		t.Fatalf("fetchModelChunk local: data=%v hit=%v err=%v", data, hit, err)
	}
	data, err = fetchModelRange(m, 0, 4)
	if err != nil || string(data) != "GGUF" {
		t.Fatalf("fetchModelRange local: data=%q err=%v", data, err)
	}
	// No SSD chunk-cache copies of weights that already exist as a file.
	if _, err := os.Stat(filepath.Join(homeDir, "cache")); !os.IsNotExist(err) {
		t.Fatalf("chunk cache created for local model (stat err=%v)", err)
	}
	// Truncated local range is a clear error, not short weights.
	if _, _, err := fetchModelChunk(m, "k", 4, 100); err == nil {
		t.Fatal("oversized local range accepted")
	}
}

func TestInspectModelLocalHeader(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)
	m := Model{Name: "hdr", Repo: "invalid.invalid/nope", File: "hdr.gguf"}
	path := filepath.Join(homeDir, "models", "hdr.gguf")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, ggufArrayTestBytes(t, false), 0o644); err != nil {
		t.Fatal(err)
	}
	info, err := inspectModel(m)
	if err != nil {
		t.Fatal(err)
	}
	if info.Metadata["general.architecture"] != "qwen4exp" {
		t.Fatalf("arch=%q", info.Metadata["general.architecture"])
	}
}

func TestKeepDenseResidentGating(t *testing.T) {
	info := &GGUFInfo{Tensors: []TensorInfo{
		{Name: "token_embd.weight", Dims: []uint64{4, 6}, Type: 0},
		{Name: "blk.0.attn_q.weight", Dims: []uint64{4, 4}, Type: 0},
	}}
	dense := archConfig{}
	if !keepDenseResident(info, dense, true) {
		t.Fatal("tiny dense raw model not resident")
	}
	if keepDenseResident(info, dense, false) {
		t.Fatal("float32-source model resident (estimate would multiply)")
	}
	if keepDenseResident(info, archConfig{ExpertCount: 8}, true) {
		t.Fatal("MoE model resident (experts must stream)")
	}
	t.Setenv("LIGHTLLAMA_RESIDENT_MAX_MB", "0")
	if keepDenseResident(info, dense, true) {
		t.Fatal("residency despite LIGHTLLAMA_RESIDENT_MAX_MB=0")
	}
	t.Setenv("LIGHTLLAMA_RESIDENT_MAX_MB", "1024")
	big := &GGUFInfo{Tensors: []TensorInfo{
		{Name: "blk.0.ffn_gate.weight", Dims: []uint64{8192, 8192}, Type: 0},   // 256 MiB f32
		{Name: "blk.1.ffn_gate.weight", Dims: []uint64{16384, 16384}, Type: 0}, // 1 GiB f32
	}}
	if keepDenseResident(big, dense, true) {
		t.Fatal("over-budget dense model resident")
	}
	unknown := &GGUFInfo{Tensors: []TensorInfo{{Name: "x", Dims: []uint64{4}, Type: 9999}}}
	if keepDenseResident(unknown, dense, true) {
		t.Fatal("unknown tensor type resident (size guessed)")
	}
}

// A resident small dense model loads its trunk once across tokens:
// the second Forward must perform zero weight gets (previously every
// token unloaded and reloaded all >8 layers).
func TestResidentDenseForwardLoadsTrunkOnce(t *testing.T) {
	f := deepDenseFixture() // 10 layers: old rule unloaded per token
	cfg, err := parseArchConfig(f.info)
	if err != nil {
		t.Fatal(err)
	}
	idx := tensorIndex(f.info)
	var gets atomic.Int64
	get := func(name string) ([]float32, error) {
		gets.Add(1)
		vals, ok := f.tensors[name]
		if !ok {
			return nil, fmt.Errorf("tensor %s not in fixture", name)
		}
		return append([]float32(nil), vals...), nil
	}
	getRaw := func(name string) (TensorInfo, []byte, error) {
		gets.Add(1)
		vals, ok := f.tensors[name]
		if !ok {
			return TensorInfo{}, nil, fmt.Errorf("tensor %s not in fixture", name)
		}
		data := make([]byte, len(vals)*4)
		for i, v := range vals {
			binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(v))
		}
		ti := idx[name]
		ti.Type = 0
		return ti, data, nil
	}
	embd := f.tensors["token_embd.weight"]
	m, err := assembleArch(f.info, cfg, get, getRaw, nil,
		func(token int) ([]float32, error) {
			return append([]float32(nil), embd[token*4:(token+1)*4]...), nil
		},
		func(h []float32) ([]float32, error) { return matvecParallel(embd, h, 6, 4), nil })
	if err != nil {
		t.Fatal(err)
	}
	if !m.keepResident {
		t.Fatal("tiny dense fixture not marked resident")
	}
	kv := m.NewKV()
	if _, err := m.Forward(1, 0, kv); err != nil {
		t.Fatal(err)
	}
	afterFirst := gets.Load()
	if afterFirst == 0 {
		t.Fatal("first forward loaded nothing")
	}
	if _, err := m.Forward(2, 1, kv); err != nil {
		t.Fatal(err)
	}
	if gets.Load() != afterFirst {
		t.Fatalf("second forward reloaded weights: gets %d -> %d", afterFirst, gets.Load())
	}
}

func TestResidentLMHeadLoadsOnceAndFallsBack(t *testing.T) {
	// vocab=3 hidden=2 f32 head.
	vals := []float32{1, 0, 0, 1, 1, 1}
	data := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(v))
	}
	var loads, fallbacks atomic.Int64
	head := residentLMHead(
		func(name string) (TensorInfo, []byte, error) {
			loads.Add(1)
			return TensorInfo{Name: name, Type: 0}, data, nil
		}, "token_embd.weight", 3, 2,
		func(h []float32) ([]float32, error) { fallbacks.Add(1); return []float32{9, 9, 9}, nil })
	for i := 0; i < 3; i++ {
		logits, err := head([]float32{2, 3})
		if err != nil || fmt.Sprint(logits) != "[2 3 5]" {
			t.Fatalf("logits=%v err=%v", logits, err)
		}
	}
	if loads.Load() != 1 || fallbacks.Load() != 0 {
		t.Fatalf("loads=%d fallbacks=%d, want 1/0", loads.Load(), fallbacks.Load())
	}
	// Load failure: chunked fallback serves, still correct.
	head = residentLMHead(
		func(name string) (TensorInfo, []byte, error) { return TensorInfo{}, nil, errors.New("boom") },
		"output.weight", 3, 2,
		func(h []float32) ([]float32, error) { fallbacks.Add(1); return []float32{7, 7, 7}, nil })
	logits, err := head([]float32{1, 1})
	if err != nil || fmt.Sprint(logits) != "[7 7 7]" || fallbacks.Load() != 1 {
		t.Fatalf("fallback logits=%v err=%v fallbacks=%d", logits, err, fallbacks.Load())
	}
}

// Auto routing to llama.cpp must not be a dead end when llama-cli
// cannot be downloaded: native takes over. Explicit llama mode is
// covered by existing tests and stays strict (autoLlama=false).
func TestRunChatAutoLlamaFailureFallsBackToNative(t *testing.T) {
	cliTestEnv(t)
	native := &fakeChatEngine{chunks: []string{"nativo"}}
	fallback := &fakeChatEngine{err: errors.New("llama-cli download failed")}
	depsFor := func(m Model) (chatDeps, error) {
		return chatDeps{mode: "llama", autoLlama: true, native: native.turn, fallback: fallback.turn}, nil
	}
	var out, errOut bytes.Buffer
	err := runChat([]string{"qwen2.5:0.5b", "hola"}, strings.NewReader(""), &out, &errOut, false, depsFor)
	if err != nil {
		t.Fatal(err)
	}
	if out.String() != "nativo\n" || native.calls != 1 || fallback.calls != 1 {
		t.Fatalf("out=%q native=%d fallback=%d errOut=%q", out.String(), native.calls, fallback.calls, errOut.String())
	}
	if !strings.Contains(errOut.String(), "falling back to LightLlama native") {
		t.Fatalf("errOut=%q", errOut.String())
	}
}

func TestDownloadKeepsCachedArchive(t *testing.T) {
	dest := filepath.Join(t.TempDir(), "llama-b1-bin-ubuntu-x64.tar.gz")
	if err := os.WriteFile(dest, []byte("not-a-gguf-archive"), 0o644); err != nil {
		t.Fatal(err)
	}
	// Invalid URL: success proves no network and no deletion.
	if err := download("http://invalid.invalid/x.tar.gz", dest); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(dest); err != nil {
		t.Fatalf("cached archive deleted: %v", err)
	}
	if got := cachedLlamaArchive(filepath.Dir(dest)); got != dest {
		t.Fatalf("cachedLlamaArchive=%q want %q", got, dest)
	}
}
