package main

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
)

func TestStoredModelsOnlyPulledManifestTags(t *testing.T) {
	cliTestEnv(t)
	if got := storedModels(); len(got) != 0 {
		t.Fatalf("unpulled aliases listed as installed: %+v", got)
	}
	m := aliases["qwen4:35b-a3b"]
	m.Capabilities = []string{"completion", "chat", "moe"}
	if _, err := defaultModelStore().upsert(newModelManifestEntry(m, "qwen4:35b-a3b")); err != nil {
		t.Fatal(err)
	}
	entries := storedModelEntries()
	if len(entries) != 1 || entries[0].Name != "qwen4:35b-a3b" || entries[0].Digest == "" || entries[0].IndexPath == "" {
		t.Fatalf("entries=%+v", entries)
	}
	mux := newServeMux((&fakeRunner{}).run)
	rec := serveReq(mux, http.MethodGet, "/api/tags", "")
	var tags struct {
		Models []struct {
			Name       string `json:"name"`
			Digest     string `json:"digest"`
			ModifiedAt string `json:"modified_at"`
			Size       int64  `json:"size"`
		} `json:"models"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &tags); err != nil || len(tags.Models) != 1 ||
		tags.Models[0].Digest == "" || strings.HasPrefix(tags.Models[0].ModifiedAt, "0001") || tags.Models[0].Size == 0 {
		t.Fatalf("tags=%s err=%v", rec.Body, err)
	}
	rec = serveReq(mux, http.MethodGet, "/v1/models", "")
	if !strings.Contains(rec.Body.String(), `"id":"qwen4:35b-a3b"`) || strings.Contains(rec.Body.String(), `"created":0`) {
		t.Fatalf("v1 models=%s", rec.Body)
	}
}

func TestLegacyRegistryMigratesToManifestOnce(t *testing.T) {
	cliTestEnv(t)
	m := aliases["qwen2.5:0.5b"]
	if err := saveRegistry(map[string]Model{
		"qwen2.5:0.5b":   m,
		canonicalSpec(m): m,
	}); err != nil {
		t.Fatal(err)
	}
	if got := storedModelEntries(); len(got) != 1 {
		t.Fatalf("legacy dedupe/migration=%+v", got)
	}
	if got, err := defaultModelStore().list(); err != nil || len(got) != 1 {
		t.Fatalf("manifest=%+v err=%v", got, err)
	}
}

func TestResizeMemEvictsImmediately(t *testing.T) {
	c := newExpertFetchCache(fetchCacheConfig{Dir: t.TempDir(), BudgetBytes: 1 << 20, MemBudgetBytes: 100, TouchInterval: -1})
	for _, k := range []string{"a", "b"} {
		if _, _, err := c.Get(k, 40, func() ([]byte, error) { return make([]byte, 40), nil }); err != nil {
			t.Fatal(err)
		}
	}
	m := c.ResizeMem(40)
	if m.MemBudgetBytes != 40 || m.MemStoredBytes > 40 {
		t.Fatalf("resize mem=%+v", m)
	}
}
