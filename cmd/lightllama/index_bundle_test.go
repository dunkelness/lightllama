package main

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// The embedded manifest is the download trust anchor: it must parse,
// its checksum seal must verify, and it must carry the three
// pre-generated indexes with pinned shard ETags.
func TestIndexBundleEmbeddedManifest(t *testing.T) {
	manifest, err := embeddedIndexBundle()
	if err != nil {
		t.Fatalf("embedded manifest: %v", err)
	}
	want := map[string]int{ // model -> entries
		"qwen4:35b-a3b":       32400,
		"deepseek-v4.1:flash": 47123,
		"muse-glimmer:30b":    731,
	}
	if len(manifest.Entries) != len(want) {
		t.Fatalf("embedded entries = %d, want %d", len(manifest.Entries), len(want))
	}
	for _, e := range manifest.Entries {
		entries, ok := want[e.Model]
		if !ok {
			t.Fatalf("unexpected embedded entry %q", e.Model)
		}
		if e.Entries != entries {
			t.Errorf("%s entries = %d, want %d", e.Model, e.Entries, entries)
		}
		if e.Revision == "" || len(e.IndexSHA256) != 64 || len(e.RawSHA256) != 64 {
			t.Errorf("%s incomplete identity/hashes: %+v", e.Model, e)
		}
		if len(e.Shards) == 0 {
			t.Errorf("%s has no shards", e.Model)
		}
		for i, sh := range e.Shards {
			if sh.ETag == "" || sh.ContentLength <= 0 {
				t.Errorf("%s shard %d missing ETag/content-length: %+v", e.Model, i, sh)
			}
		}
	}
}

// The repo indices/ directory must verify against its own manifest
// and match the embedded anchor (they are committed together).
func TestIndexBundleRepoIndicesVerify(t *testing.T) {
	lines, err := verifyIndexBundleDir(filepath.Join("..", "..", "indices"))
	if err != nil {
		t.Fatalf("verify repo indices: %v", err)
	}
	if len(lines) != 3 {
		t.Fatalf("verify lines = %d, want 3: %v", len(lines), lines)
	}
	for _, line := range lines {
		if !strings.Contains(line, "embedded-manifest-match") {
			t.Errorf("line does not confirm embedded match: %s", line)
		}
	}
}

func TestIndexBundlePayloadTamperRejected(t *testing.T) {
	manifest, err := embeddedIndexBundle()
	if err != nil {
		t.Fatal(err)
	}
	entry := manifest.Entries[0]
	gz, err := os.ReadFile(filepath.Join("..", "..", "indices", entry.IndexFile))
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := verifyIndexBundlePayload(entry, gz); err != nil {
		t.Fatalf("clean payload rejected: %v", err)
	}
	tampered := append([]byte(nil), gz...)
	tampered[len(tampered)/2] ^= 0xff
	if _, _, err := verifyIndexBundlePayload(entry, tampered); err == nil {
		t.Fatal("tampered payload accepted")
	}
	if _, _, err := verifyIndexBundlePayload(entry, gz[:len(gz)-1]); err == nil {
		t.Fatal("truncated payload accepted")
	}
	// A manifest edited after sealing must not verify.
	edited := *manifest
	edited.Entries = append([]indexBundleEntry(nil), manifest.Entries...)
	edited.Entries[0].IndexSHA256 = strings.Repeat("0", 64)
	if err := verifyIndexBundleSeal(&edited); err == nil {
		t.Fatal("edited manifest seal accepted")
	}
}

// End-to-end fetch against a loopback server standing in for the repo:
// download, verify against the embedded manifest, install, load.
func TestIndexBundleFetchInstallsVerified(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	srv := httptest.NewServer(http.FileServer(http.Dir(filepath.Join("..", "..", "indices"))))
	defer srv.Close()
	model, err := resolve("muse-glimmer:30b")
	if err != nil {
		t.Fatal(err)
	}
	status, err := fetchIndexBundle(context.Background(), model, srv.URL, false)
	if err != nil {
		t.Fatalf("fetch: %v", err)
	}
	if !strings.Contains(status, "verified against embedded manifest") {
		t.Errorf("status = %q", status)
	}
	idx, err := loadModelIndex(model)
	if err != nil {
		t.Fatalf("installed index does not load: %v", err)
	}
	if len(idx.Entries) != 731 || len(idx.Shards) != 1 || idx.Shards[0].ETag == "" {
		t.Errorf("installed index wrong shape: entries=%d shards=%+v", len(idx.Entries), idx.Shards)
	}
	// Second fetch is a no-op report, not a re-download.
	status, err = fetchIndexBundle(context.Background(), model, srv.URL, false)
	if err != nil || !strings.Contains(status, "already installed") {
		t.Errorf("second fetch = %q, %v", status, err)
	}
}

func TestIndexBundleFetchRejectsTamperedDownload(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	manifest, err := embeddedIndexBundle()
	if err != nil {
		t.Fatal(err)
	}
	var entry indexBundleEntry
	for _, e := range manifest.Entries {
		if e.Model == "muse-glimmer:30b" {
			entry = e
		}
	}
	gz, err := os.ReadFile(filepath.Join("..", "..", "indices", entry.IndexFile))
	if err != nil {
		t.Fatal(err)
	}
	gz[len(gz)/2] ^= 0xff // same size, wrong hash
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write(gz)
	}))
	defer srv.Close()
	model, _ := resolve("muse-glimmer:30b")
	if _, err := fetchIndexBundle(context.Background(), model, srv.URL, false); err == nil {
		t.Fatal("tampered download accepted")
	}
	if _, err := os.Stat(modelIndexPath(model)); !os.IsNotExist(err) {
		t.Fatalf("tampered download left an installed index (stat err=%v)", err)
	}
}

func TestIndexBundleFetchUnknownModelHintsContribute(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	model, err := resolve("qwen2.5:0.5b")
	if err != nil {
		t.Fatal(err)
	}
	_, err = fetchIndexBundle(context.Background(), model, defaultIndexBundleBase, false)
	if err == nil || !strings.Contains(err.Error(), "index-bundle contribute") {
		t.Fatalf("err = %v, want contribution hint", err)
	}
}

func TestIndexBundleURLPolicy(t *testing.T) {
	for raw, want := range map[string]bool{
		"https://raw.githubusercontent.com/x/indices": true,
		"http://127.0.0.1:8080/indices":               true,
		"http://localhost:8080/indices":               true,
		"http://example.com/indices":                  false,
		"ftp://example.com/indices":                   false,
		"file:///etc/passwd":                          false,
	} {
		u, err := url.Parse(raw)
		if err != nil {
			t.Fatal(err)
		}
		if got := indexBundleURLAllowed(u); got != want {
			t.Errorf("indexBundleURLAllowed(%q) = %v, want %v", raw, got, want)
		}
	}
	// And the downloader refuses before dialing.
	entry := indexBundleEntry{Model: "x", IndexFile: "x.index.json.gz", IndexBytes: 10}
	if _, err := downloadIndexBundle(context.Background(), "http://example.com/indices", entry); err == nil ||
		!strings.Contains(err.Error(), "refusing") {
		t.Fatalf("plain-http download err = %v", err)
	}
}

func bundleTestIndex(model Model) *modelIndex {
	return &modelIndex{
		Version:      modelIndexVersion,
		ModelName:    model.Name,
		Repo:         model.Repo,
		File:         model.File,
		Revision:     normalizeIndexRevision(model),
		URL:          hfURL(model),
		Architecture: "testarch",
		BuiltUnix:    1700000000,
		HeaderBytes:  10,
		Shards: []indexShard{{
			File: model.File, URL: hfURL(model), ETag: `"deadbeef"`,
			ContentLength: 123456, HeaderBytes: 10, DataStart: 10, TensorCount: 1,
		}},
		Entries: []indexEntry{{
			Name: "token_embd.weight", Shard: 0, File: model.File, URL: hfURL(model),
			Start: 10, Length: 100, Dims: []uint64{5, 5}, Type: 0, Layer: -1,
			BlockElems: 1, BlockBytes: 4, // 5x5 F32 = 100 bytes exactly
			Class: tensorClassEmbed, Heat: indexHeatCritical, Expert: -1,
			// Learned layer: must be stripped from the bundle.
			UseCount: 7, Prob: 0.5, LastUsedUnix: 1700000001, Topic: "secret-topic",
			Coactive: []int{1, 2}, CoCounts: []int{3, 4},
		}},
	}
}

func TestIndexBundleExportRoundTripSanitizes(t *testing.T) {
	model := Model{Name: "test:model", Repo: "owner/repo", File: "model.gguf", Source: "alias"}
	outDir := t.TempDir()
	embeddedOut := filepath.Join(t.TempDir(), "index_bundle_data.go")
	manifest, entry, err := exportIndexBundle(model, bundleTestIndex(model), outDir, embeddedOut, time.Unix(1700000100, 0))
	if err != nil {
		t.Fatalf("export: %v", err)
	}
	if err := verifyIndexBundleSeal(manifest); err != nil {
		t.Fatalf("exported manifest seal: %v", err)
	}
	gz, err := os.ReadFile(filepath.Join(outDir, entry.IndexFile))
	if err != nil {
		t.Fatal(err)
	}
	raw, idx, err := verifyIndexBundlePayload(entry, gz)
	if err != nil {
		t.Fatalf("exported payload does not verify: %v", err)
	}
	if bytes.Contains(raw, []byte("secret-topic")) || idx.Entries[0].UseCount != 0 || idx.Entries[0].Prob != 0 {
		t.Fatal("usage statistics leaked into the bundle")
	}
	for _, name := range []string{"manifest.json", "SHA256SUMS"} {
		if _, err := os.Stat(filepath.Join(outDir, name)); err != nil {
			t.Errorf("missing %s: %v", name, err)
		}
	}
	src, err := os.ReadFile(embeddedOut)
	if err != nil || !strings.Contains(string(src), manifest.Checksum) {
		t.Errorf("embedded-out does not carry the manifest checksum: %v", err)
	}
	// Re-export merges (same identity replaced, still one entry).
	manifest2, _, err := exportIndexBundle(model, bundleTestIndex(model), outDir, "", time.Unix(1700000200, 0))
	if err != nil || len(manifest2.Entries) != 1 {
		t.Fatalf("re-export merge: entries=%d err=%v", len(manifest2.Entries), err)
	}
}

func TestIndexBundleExportRefusesWeakIdentity(t *testing.T) {
	model := Model{Name: "test:model", Repo: "owner/repo", File: "model.gguf"}
	idx := bundleTestIndex(model)
	idx.Shards[0].ETag = ""
	if _, _, err := exportIndexBundle(model, idx, t.TempDir(), "", time.Now()); err == nil ||
		!strings.Contains(err.Error(), "ETag") {
		t.Fatalf("export without ETag err = %v", err)
	}
}

// Contribute exports locally and prints manual PR steps; it must say
// plainly that nothing was uploaded.
func TestIndexBundleContributeNoAutoUpload(t *testing.T) {
	t.Setenv("LIGHTLLAMA_HOME", t.TempDir())
	model, err := resolve("muse-glimmer:30b")
	if err != nil {
		t.Fatal(err)
	}
	if err := saveModelIndexAt(modelIndexPath(model), bundleTestIndex(model)); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := runIndexBundleCommand([]string{"contribute", "muse-glimmer:30b", "--out", t.TempDir()}, &out); err != nil {
		t.Fatalf("contribute: %v", err)
	}
	for _, want := range []string{"Nothing was uploaded", "pull request", "index-bundle verify"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("contribute output missing %q:\n%s", want, out.String())
		}
	}
}

func TestIndexBundleListCLI(t *testing.T) {
	var out bytes.Buffer
	if err := runIndexBundleCommand([]string{"list"}, &out); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"qwen4:35b-a3b", "deepseek-v4.1:flash", "muse-glimmer:30b", "sha256:"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("list output missing %q:\n%s", want, out.String())
		}
	}
	if err := runIndexBundleCommand([]string{"bogus"}, &out); err == nil {
		t.Fatal("unknown subcommand accepted")
	}
}

// Verifier gate: export/contribute must refuse a signed direct URL
// (query credential) before writing anything, and the error must
// redact the credential. Same for a signed shard/entry URL smuggled
// into an otherwise canonical index.
func TestVerifierIndexBundleExportRejectsSignedURL(t *testing.T) {
	signed := "https://example.com/path/m.gguf?sig=SECRET"
	model := Model{Name: signed, Repo: "example.com/path", File: "m.gguf", URL: signed, Source: "url"}
	outDir := t.TempDir()
	if _, _, err := exportIndexBundle(model, bundleTestIndex(model), outDir, "", time.Now()); err == nil ||
		strings.Contains(err.Error(), "SECRET") || !strings.Contains(err.Error(), "redacted") {
		t.Fatalf("signed direct-URL export err = %v", err)
	}
	if names, _ := os.ReadDir(outDir); len(names) != 0 {
		t.Fatalf("signed export wrote files: %v", names)
	}
	// The CLI contribute path refuses before building/loading an
	// index (no network) and never prints the credential.
	var out bytes.Buffer
	err := runIndexBundleCommand([]string{"contribute", signed, "--out", t.TempDir()}, &out)
	if err == nil || strings.Contains(err.Error()+out.String(), "SECRET") {
		t.Fatalf("signed contribute err = %v out = %q", err, out.String())
	}
	// Signed shard URL inside a Hugging Face index.
	hf := Model{Name: "test:model", Repo: "owner/repo", File: "model.gguf", Source: "alias"}
	idx := bundleTestIndex(hf)
	idx.Shards[0].URL += "&sig=SECRET"
	idx.Entries[0].URL = idx.Shards[0].URL
	outDir = t.TempDir()
	if _, _, err := exportIndexBundle(hf, idx, outDir, "", time.Now()); err == nil ||
		strings.Contains(err.Error(), "SECRET") {
		t.Fatalf("signed shard-URL export err = %v", err)
	}
	if names, _ := os.ReadDir(outDir); len(names) != 0 {
		t.Fatalf("signed shard export wrote files: %v", names)
	}
}

// An unsigned public direct URL is a legitimate bundle identity: it
// exports, verifies, and matches only that exact URL (not another
// host serving a file with the same name).
func TestVerifierIndexBundleUnsignedDirectURLRoundTrip(t *testing.T) {
	rawURL := "https://example.com/path/m.gguf"
	model := Model{Name: rawURL, Repo: "example.com/path", File: "m.gguf", URL: rawURL, Source: "url"}
	outDir := t.TempDir()
	manifest, entry, err := exportIndexBundle(model, bundleTestIndex(model), outDir, "", time.Unix(1700000300, 0))
	if err != nil {
		t.Fatalf("unsigned direct-URL export: %v", err)
	}
	if entry.URL != rawURL {
		t.Fatalf("entry URL = %q, want %q", entry.URL, rawURL)
	}
	gz, err := os.ReadFile(filepath.Join(outDir, entry.IndexFile))
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := verifyIndexBundlePayload(entry, gz); err != nil {
		t.Fatalf("unsigned direct-URL payload does not verify: %v", err)
	}
	if _, err := verifyIndexBundleDir(outDir); err != nil {
		t.Fatalf("unsigned direct-URL dir does not verify: %v", err)
	}
	if _, ok := manifest.findIndexBundleEntry(model); !ok {
		t.Fatal("manifest does not match its direct-URL model")
	}
	other := Model{Name: "https://other.example/path/m.gguf", Repo: "other.example/path",
		File: "m.gguf", URL: "https://other.example/path/m.gguf", Source: "url"}
	if _, ok := manifest.findIndexBundleEntry(other); ok {
		t.Fatal("manifest matched a different direct URL with the same file name")
	}
}

// craftBundlePayload re-renders a (possibly mutated) index and
// re-pins the entry hashes/sizes, simulating a contributor who
// reseals the manifest after lying about geometry: verify must
// catch the lie from geometry/ranges, not from hash mismatch.
func craftBundlePayload(t *testing.T, model Model, idx *modelIndex, entry indexBundleEntry) (indexBundleEntry, []byte) {
	t.Helper()
	clean := sanitizeIndexForBundle(idx)
	clean.ModelName = model.Name
	raw, err := json.Marshal(clean)
	if err != nil {
		t.Fatal(err)
	}
	raw = append(raw, '\n')
	var buf bytes.Buffer
	zw := gzip.NewWriter(&buf)
	if _, err := zw.Write(raw); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	entry.IndexSHA256, entry.IndexBytes = sha256Hex(buf.Bytes()), int64(buf.Len())
	entry.RawSHA256, entry.RawBytes = sha256Hex(raw), int64(len(raw))
	return entry, buf.Bytes()
}

func TestVerifierIndexBundleVerifyRevalidatesGeometry(t *testing.T) {
	model := Model{Name: "test:model", Repo: "owner/repo", File: "model.gguf", Source: "alias"}
	baseEntry, baseGZ, err := buildIndexBundleEntry(model, bundleTestIndex(model))
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := verifyIndexBundlePayload(baseEntry, baseGZ); err != nil {
		t.Fatalf("valid bundle rejected: %v", err)
	}
	mutations := map[string]func(*modelIndex, *indexBundleEntry){
		"range past content length": func(idx *modelIndex, e *indexBundleEntry) {
			idx.Entries[0].Start = idx.Shards[0].ContentLength - 50
		},
		"range before data start": func(idx *modelIndex, e *indexBundleEntry) {
			idx.Entries[0].Start = 0
		},
		"length vs dims geometry": func(idx *modelIndex, e *indexBundleEntry) {
			idx.Entries[0].Length = 96 // 5x5 F32 is 100 bytes
		},
		"unknown ggml type": func(idx *modelIndex, e *indexBundleEntry) {
			idx.Entries[0].Type, idx.Entries[0].BlockElems, idx.Entries[0].BlockBytes = 99, 0, 0
		},
		"row geometry lie": func(idx *modelIndex, e *indexBundleEntry) {
			idx.Entries[0].Rows, idx.Entries[0].RowBytes = 4, 25 // tiles 100, dims imply 5x20
		},
		"overlapping tensor ranges": func(idx *modelIndex, e *indexBundleEntry) {
			other := idx.Entries[0]
			other.Name = "other.weight"
			idx.Entries = append(idx.Entries, other)
			idx.Shards[0].TensorCount = 2
			e.Entries, e.Tensors, e.Shards[0].Tensors = 2, 2, 2
		},
		"shard tensor count lie": func(idx *modelIndex, e *indexBundleEntry) {
			idx.Shards[0].TensorCount, e.Shards[0].Tensors = 7, 7
		},
		"header bytes lie": func(idx *modelIndex, e *indexBundleEntry) {
			idx.HeaderBytes, e.HeaderBytes = 999, 999 // shards sum to 10
		},
		"manifest data_start lie": func(idx *modelIndex, e *indexBundleEntry) {
			e.Shards[0].DataStart = 999
		},
		"manifest tensors lie": func(idx *modelIndex, e *indexBundleEntry) {
			e.Tensors = 5
		},
		"manifest architecture lie": func(idx *modelIndex, e *indexBundleEntry) {
			e.Architecture = "otherarch"
		},
		"expert slice does not tile parent": func(idx *modelIndex, e *indexBundleEntry) {
			parent := idx.Entries[0]
			parent.Name, parent.Class, parent.Part = "blk.0.ffn_gate_exps.weight", tensorClassExpertRoute, "gate"
			parent.Dims, parent.Length = []uint64{5, 5, 4}, 400
			sub := parent
			sub.File, sub.URL = "", ""
			sub.Dims, sub.Length, sub.Expert = []uint64{5, 5}, 100, 0
			sub.Start = parent.Start + 100 // expert 0 must start at the parent start
			idx.Entries = []indexEntry{parent, sub}
			e.Entries = 2
		},
	}
	for name, mut := range mutations {
		idx := bundleTestIndex(model)
		entry := baseEntry
		entry.Shards = append([]indexBundleShard(nil), baseEntry.Shards...)
		mut(idx, &entry)
		entry, gz := craftBundlePayload(t, model, idx, entry)
		if _, _, err := verifyIndexBundlePayload(entry, gz); err == nil {
			t.Errorf("%s: resealed geometry lie accepted", name)
		}
	}
	// Signed URL inside a resealed payload: refused, credential
	// never echoed.
	idx := bundleTestIndex(model)
	idx.URL = "https://example.com/model.gguf?sig=SECRET"
	idx.Shards[0].URL, idx.Entries[0].URL = idx.URL, idx.URL
	entry, gz := craftBundlePayload(t, model, idx, baseEntry)
	if _, _, err := verifyIndexBundlePayload(entry, gz); err == nil ||
		strings.Contains(err.Error(), "SECRET") {
		t.Fatalf("signed payload err = %v", err)
	}
}

// Verify of a contributed directory: a resealed manifest carrying a
// signed shard URL, and a stale/tampered SHA256SUMS, are both
// refused (the seal alone proves neither).
func TestVerifierIndexBundleVerifyDirRejectsSignedAndStaleSums(t *testing.T) {
	model := Model{Name: "test:model", Repo: "owner/repo", File: "model.gguf", Source: "alias"}
	outDir := t.TempDir()
	manifest, _, err := exportIndexBundle(model, bundleTestIndex(model), outDir, "", time.Unix(1700000400, 0))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := verifyIndexBundleDir(outDir); err != nil {
		t.Fatalf("fresh export does not verify: %v", err)
	}
	// Tamper SHA256SUMS.
	sumsPath := filepath.Join(outDir, "SHA256SUMS")
	sums, err := os.ReadFile(sumsPath)
	if err != nil {
		t.Fatal(err)
	}
	tampered := append([]byte(nil), sums...)
	tampered[0] ^= 1
	if err := os.WriteFile(sumsPath, tampered, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := verifyIndexBundleDir(outDir); err == nil ||
		!strings.Contains(err.Error(), "SHA256SUMS") {
		t.Fatalf("tampered SHA256SUMS err = %v", err)
	}
	if err := os.WriteFile(sumsPath, sums, 0o644); err != nil {
		t.Fatal(err)
	}
	// Reseal a manifest with a signed shard URL.
	manifest.Entries[0].Shards[0].URL += "&sig=SECRET"
	if err := sealIndexBundleManifest(manifest); err != nil {
		t.Fatal(err)
	}
	data, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(outDir, "manifest.json"), append(data, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := verifyIndexBundleDir(outDir); err == nil ||
		strings.Contains(err.Error(), "SECRET") {
		t.Fatalf("signed manifest err = %v", err)
	}
	// Export must refuse to merge into that directory, too.
	if _, _, err := exportIndexBundle(model, bundleTestIndex(model), outDir, "", time.Now()); err == nil ||
		strings.Contains(err.Error(), "SECRET") {
		t.Fatalf("export merge into signed dir err = %v", err)
	}
}
