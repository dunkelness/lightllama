package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

// modelStoreTestClock is a manually advanced store clock.
type modelStoreTestClock struct{ t time.Time }

func (c *modelStoreTestClock) now() time.Time { return c.t }

func modelStoreTestStore(t *testing.T) (*modelStore, *modelStoreTestClock, string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "nested", "model-manifest.json")
	clock := &modelStoreTestClock{t: time.Date(2026, 12, 26, 10, 0, 0, 0, time.UTC)}
	store := newModelStore(path)
	store.now = clock.now
	return store, clock, path
}

func modelStoreTestEntry() modelManifestEntry {
	return modelManifestEntry{
		Name: "qwen2.5:0.5b",
		Spec: "bartowski/Qwen2.5-0.5B-Instruct-GGUF:Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
		Model: Model{
			Name: "qwen2.5:0.5b", Repo: "bartowski/Qwen2.5-0.5B-Instruct-GGUF",
			File: "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", SizeGB: 0.398,
			Kind: "dense-tiny", Runnable: true, Source: "alias", Architecture: "qwen2",
		},
		Size:         397_808_192,
		IndexPath:    "/home/user/.lightllama/index/abc.json",
		CacheRefs:    []modelCacheRef{{Kind: modelCacheRefChunkPrefix, Key: "bartowski/Qwen2.5-0.5B-Instruct-GGUF/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"}},
		Capabilities: []string{"chat", "completion", "chat", " cdn-map "},
	}
}

func TestModelStoreUpsertListLoadRoundTrip(t *testing.T) {
	store, clock, path := modelStoreTestStore(t)

	// Missing manifest: empty list, not-found load/remove, no error.
	if entries, err := store.list(); err != nil || entries == nil || len(entries) != 0 {
		t.Fatalf("list on missing manifest = %v, %v", entries, err)
	}
	if _, found, err := store.load("qwen2.5:0.5b"); err != nil || found {
		t.Fatalf("load on missing manifest found=%v err=%v", found, err)
	}
	if _, found, err := store.remove("qwen2.5:0.5b"); err != nil || found {
		t.Fatalf("remove on missing manifest found=%v err=%v", found, err)
	}

	stored, err := store.upsert(modelStoreTestEntry())
	if err != nil {
		t.Fatal(err)
	}
	if !stored.CreatedAt.Equal(clock.t) || !stored.ModifiedAt.Equal(clock.t) {
		t.Fatalf("timestamps created=%v modified=%v, want %v", stored.CreatedAt, stored.ModifiedAt, clock.t)
	}
	if !strings.HasPrefix(stored.Digest, "sha256:") || len(stored.Digest) != len("sha256:")+64 {
		t.Fatalf("derived digest = %q, want sha256:<64 hex>", stored.Digest)
	}
	// Capabilities deduplicated, trimmed and canonically ordered.
	if want := []string{"completion", "chat", "cdn-map"}; !reflect.DeepEqual(stored.Capabilities, want) {
		t.Fatalf("capabilities = %v, want %v", stored.Capabilities, want)
	}
	if !reflect.DeepEqual(stored.Model.Capabilities, stored.Capabilities) {
		t.Fatalf("model capabilities %v not synced with entry %v", stored.Model.Capabilities, stored.Capabilities)
	}

	// On disk: versioned envelope, 0600, no temp file left behind.
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var file modelManifestFile
	if err := json.Unmarshal(data, &file); err != nil {
		t.Fatalf("manifest on disk is not valid JSON: %v", err)
	}
	if file.Version != modelManifestVersion || len(file.Models) != 1 {
		t.Fatalf("manifest envelope = %+v", file)
	}
	if runtime.GOOS != "windows" {
		if info, err := os.Stat(path); err != nil || info.Mode().Perm() != 0o600 {
			t.Fatalf("manifest perm = %v, %v; want 0600", info.Mode().Perm(), err)
		}
	}
	if leftovers, _ := filepath.Glob(filepath.Join(filepath.Dir(path), ".model-manifest-*.tmp")); len(leftovers) != 0 {
		t.Fatalf("temp files left behind: %v", leftovers)
	}

	// A fresh store over the same file sees the same entry, by name
	// and by spec.
	fresh := newModelStore(path)
	for _, key := range []string{"qwen2.5:0.5b", stored.Spec} {
		got, found, err := fresh.load(key)
		if err != nil || !found {
			t.Fatalf("load(%q) found=%v err=%v", key, found, err)
		}
		if got.Name != stored.Name || got.Digest != stored.Digest || got.Size != stored.Size ||
			got.IndexPath != stored.IndexPath || len(got.CacheRefs) != 1 ||
			!got.CreatedAt.Equal(stored.CreatedAt) || !got.ModifiedAt.Equal(stored.ModifiedAt) {
			t.Fatalf("load(%q) = %+v, want %+v", key, got, stored)
		}
	}
	if entries, err := fresh.list(); err != nil || len(entries) != 1 {
		t.Fatalf("list = %v, %v", entries, err)
	}
}

func TestModelStoreUpsertUpdatePreservesCreatedAndDigest(t *testing.T) {
	store, clock, _ := modelStoreTestStore(t)
	first, err := store.upsert(modelStoreTestEntry())
	if err != nil {
		t.Fatal(err)
	}

	clock.t = clock.t.Add(48 * time.Hour)
	update := modelStoreTestEntry()
	update.Size = 400_000_000
	update.Capabilities = []string{"completion", "embedding"}
	second, err := store.upsert(update)
	if err != nil {
		t.Fatal(err)
	}
	if !second.CreatedAt.Equal(first.CreatedAt) {
		t.Fatalf("created_at moved on update: %v -> %v", first.CreatedAt, second.CreatedAt)
	}
	if !second.ModifiedAt.Equal(clock.t) {
		t.Fatalf("modified_at = %v, want %v", second.ModifiedAt, clock.t)
	}
	if second.Digest != first.Digest {
		t.Fatalf("digest changed on digest-less update: %q -> %q", first.Digest, second.Digest)
	}
	if second.Size != 400_000_000 {
		t.Fatalf("size = %d, want updated value", second.Size)
	}
	if entries, _ := store.list(); len(entries) != 1 {
		t.Fatalf("update duplicated the entry: %v", entries)
	}

	// An explicit digest (bare hex) is normalized and then preserved.
	clock.t = clock.t.Add(time.Hour)
	withDigest := modelStoreTestEntry()
	withDigest.Digest = strings.Repeat("AB", 32)
	third, err := store.upsert(withDigest)
	if err != nil {
		t.Fatal(err)
	}
	if want := "sha256:" + strings.Repeat("ab", 32); third.Digest != want {
		t.Fatalf("explicit digest = %q, want %q", third.Digest, want)
	}
	fourth, err := store.upsert(modelStoreTestEntry())
	if err != nil {
		t.Fatal(err)
	}
	if fourth.Digest != third.Digest {
		t.Fatalf("explicit digest not preserved: %q -> %q", third.Digest, fourth.Digest)
	}
}

func TestModelStoreRemoveByNameAndSpec(t *testing.T) {
	store, _, _ := modelStoreTestStore(t)
	alpha := modelStoreTestEntry()
	beta := modelStoreTestEntry()
	beta.Name, beta.Model.Name = "beta:latest", "beta:latest"
	beta.Spec = "owner/beta:beta-Q8_0.gguf"
	for _, e := range []modelManifestEntry{beta, alpha} { // insert unsorted
		if _, err := store.upsert(e); err != nil {
			t.Fatal(err)
		}
	}
	entries, err := store.list()
	if err != nil || len(entries) != 2 || entries[0].Name != "beta:latest" || entries[1].Name != "qwen2.5:0.5b" {
		t.Fatalf("list not sorted by name: %v, %v", entries, err)
	}

	removed, found, err := store.remove(alpha.Spec)
	if err != nil || !found || removed.Name != alpha.Name || len(removed.CacheRefs) != 1 {
		t.Fatalf("remove by spec = %+v, found=%v, err=%v", removed, found, err)
	}
	if _, found, err := store.load(alpha.Name); err != nil || found {
		t.Fatalf("removed entry still loads: found=%v err=%v", found, err)
	}
	if _, found, err := store.remove(alpha.Name); err != nil || found {
		t.Fatalf("second remove found=%v err=%v, want clean not-found", found, err)
	}
	if _, found, err := store.remove("beta:latest"); err != nil || !found {
		t.Fatalf("remove by name found=%v err=%v", found, err)
	}
	if entries, err := store.list(); err != nil || entries == nil || len(entries) != 0 {
		t.Fatalf("list after removing all = %v, %v", entries, err)
	}
}

func TestModelStoreLoadPrefersNameOverSpec(t *testing.T) {
	store, _, _ := modelStoreTestStore(t)
	a := modelManifestEntry{Name: "a", Spec: "shared"}
	b := modelManifestEntry{Name: "shared", Spec: "owner/b:b.gguf"}
	for _, e := range []modelManifestEntry{a, b} {
		if _, err := store.upsert(e); err != nil {
			t.Fatal(err)
		}
	}
	got, found, err := store.load("shared")
	if err != nil || !found || got.Name != "shared" {
		t.Fatalf("load(shared) = %+v, found=%v, err=%v; want the entry named shared", got, found, err)
	}
}

func TestModelStoreRefusesCorruptManifest(t *testing.T) {
	cases := map[string]string{
		"corrupt json":    "{junk",
		"newer version":   `{"version":99,"models":[]}`,
		"nameless entry":  `{"version":1,"models":[{"name":""}]}`,
		"duplicate names": `{"version":1,"models":[{"name":"a"},{"name":"a"}]}`,
	}
	for name, content := range cases {
		t.Run(name, func(t *testing.T) {
			store, _, path := modelStoreTestStore(t)
			if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
				t.Fatal(err)
			}
			if _, err := store.list(); err == nil {
				t.Fatal("list accepted a bad manifest")
			}
			if _, err := store.upsert(modelStoreTestEntry()); err == nil {
				t.Fatal("upsert accepted a bad manifest")
			}
			if _, _, err := store.remove("a"); err == nil {
				t.Fatal("remove accepted a bad manifest")
			}
			after, err := os.ReadFile(path)
			if err != nil || string(after) != content {
				t.Fatalf("bad manifest was overwritten: %q, %v", after, err)
			}
		})
	}
}

func TestModelStoreValidation(t *testing.T) {
	store, _, _ := modelStoreTestStore(t)
	bad := map[string]modelManifestEntry{
		"no name":           {},
		"negative size":     {Name: "x", Size: -1},
		"short digest":      {Name: "x", Digest: "sha256:abc"},
		"non-hex digest":    {Name: "x", Digest: "sha256:" + strings.Repeat("zz", 32)},
		"other-algo digest": {Name: "x", Digest: "md5:" + strings.Repeat("ab", 16)},
		"negative ref size": {Name: "x", CacheRefs: []modelCacheRef{{Kind: "index", Path: "/tmp/i.json", Size: -5}}},
	}
	for name, entry := range bad {
		if _, err := store.upsert(entry); err == nil {
			t.Fatalf("upsert accepted %s: %+v", name, entry)
		}
	}
	if entries, err := store.list(); err != nil || len(entries) != 0 {
		t.Fatalf("rejected upserts left entries behind: %v, %v", entries, err)
	}
}

func TestNewModelManifestEntryFromModel(t *testing.T) {
	homeDir := t.TempDir()
	t.Setenv("LIGHTLLAMA_HOME", homeDir)
	m := Model{
		Name: "owner/repo:model-Q4_K_M.gguf", Repo: "owner/repo", File: "model-Q4_K_M.gguf",
		SizeGB: 1.5, Kind: "dense", Source: "huggingface", Architecture: "llama",
		Capabilities: []string{"completion", "chat", "cdn-map"},
	}
	e := newModelManifestEntry(m, "")
	if e.Spec != "owner/repo:model-Q4_K_M.gguf" {
		t.Fatalf("spec = %q, want canonical spec", e.Spec)
	}
	if e.Size != 1_500_000_000 {
		t.Fatalf("size = %d, want catalog size in bytes", e.Size)
	}
	if e.IndexPath != modelIndexPath(m) || !strings.HasPrefix(e.IndexPath, homeDir) {
		t.Fatalf("index path = %q, want %q under LIGHTLLAMA_HOME", e.IndexPath, modelIndexPath(m))
	}
	wantRefs := []modelCacheRef{
		{Kind: modelCacheRefChunkPrefix, Key: "owner/repo/model-Q4_K_M.gguf"},
		{Kind: modelCacheRefIndex, Path: e.IndexPath},
	}
	if !reflect.DeepEqual(e.CacheRefs, wantRefs) {
		t.Fatalf("cache refs = %v, want %v", e.CacheRefs, wantRefs)
	}
	if len(e.Capabilities) == 0 {
		t.Fatal("capabilities not derived from the model")
	}
	// A typed spec is kept as given (pull registers what the user typed).
	if got := newModelManifestEntry(m, "hf:owner/repo:model-Q4_K_M.gguf"); got.Spec != "hf:owner/repo:model-Q4_K_M.gguf" {
		t.Fatalf("typed spec = %q", got.Spec)
	}
}

func TestModelDigestIdentityStable(t *testing.T) {
	base := modelStoreTestEntry()
	if deriveModelDigest(base) != deriveModelDigest(base) {
		t.Fatal("derived digest is not deterministic")
	}
	// "" and "main" revisions are one identity.
	mainRev := base
	mainRev.Model.Revision = "main"
	if deriveModelDigest(base) != deriveModelDigest(mainRev) {
		t.Fatal("derived digest differs between empty and main revision")
	}
	pinned := base
	pinned.Model.Revision = "abc123"
	if deriveModelDigest(base) == deriveModelDigest(pinned) {
		t.Fatal("derived digest ignores the pinned revision")
	}
}

func TestModelStoreConcurrentUpserts(t *testing.T) {
	store, _, _ := modelStoreTestStore(t)
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			entry := modelManifestEntry{Name: fmt.Sprintf("model-%02d", i), Size: int64(i)}
			if _, err := store.upsert(entry); err != nil {
				t.Error(err)
			}
		}(i)
	}
	wg.Wait()
	entries, err := store.list()
	if err != nil || len(entries) != 16 {
		t.Fatalf("list after concurrent upserts = %d entries, %v; want 16", len(entries), err)
	}
}

func TestOllamaTagsShape(t *testing.T) {
	store, clock, _ := modelStoreTestStore(t)

	empty, err := store.tags()
	if err != nil {
		t.Fatal(err)
	}
	if raw, _ := json.Marshal(empty); string(raw) != `{"models":[]}` {
		t.Fatalf("empty tags = %s, want {\"models\":[]}", raw)
	}

	stored, err := store.upsert(modelStoreTestEntry())
	if err != nil {
		t.Fatal(err)
	}
	tags, err := store.tags()
	if err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(tags)
	if err != nil {
		t.Fatal(err)
	}
	var payload struct {
		Models []map[string]any `json:"models"`
	}
	if err := json.Unmarshal(raw, &payload); err != nil {
		t.Fatal(err)
	}
	if len(payload.Models) != 1 {
		t.Fatalf("tags payload = %s", raw)
	}
	tag := payload.Models[0]
	for _, key := range []string{"name", "model", "modified_at", "size", "digest", "capabilities", "details"} {
		if _, ok := tag[key]; !ok {
			t.Fatalf("tag missing Ollama field %q: %s", key, raw)
		}
	}
	if tag["name"] != "qwen2.5:0.5b" || tag["model"] != "qwen2.5:0.5b" {
		t.Fatalf("tag name/model = %v/%v", tag["name"], tag["model"])
	}
	if tag["modified_at"] != clock.t.Format(time.RFC3339Nano) {
		t.Fatalf("modified_at = %v, want %v", tag["modified_at"], clock.t.Format(time.RFC3339Nano))
	}
	if tag["size"] != float64(stored.Size) || tag["digest"] != stored.Digest {
		t.Fatalf("tag size/digest = %v/%v, want %d/%q", tag["size"], tag["digest"], stored.Size, stored.Digest)
	}
	details, ok := tag["details"].(map[string]any)
	if !ok {
		t.Fatalf("details = %v", tag["details"])
	}
	for _, key := range []string{"parent_model", "format", "family", "families", "parameter_size", "quantization_level"} {
		if _, ok := details[key]; !ok {
			t.Fatalf("details missing Ollama field %q: %s", key, raw)
		}
	}
	if details["format"] != "gguf" || details["family"] != "qwen2" || details["quantization_level"] != "Q4_K_M" {
		t.Fatalf("details = %v", details)
	}
	if families, ok := details["families"].([]any); !ok || len(families) != 1 || families[0] != "qwen2" {
		t.Fatalf("families = %v", details["families"])
	}
}
