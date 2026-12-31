package main

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestTokenRoutePersistence(t *testing.T) {
	t.Setenv("LIGHTLLAMA_TOKEN_ROUTE_HINT", "1")
	t.Setenv("LIGHTLLAMA_TOKEN_ROUTE_PERSIST", "1")
	t.Setenv("LIGHTLLAMA_PREFETCH", "1")
	file := filepath.Join(t.TempDir(), "routes.json")
	p := new(tokenRouteHints)
	p.attachStore(file, 100, 16, 8, 2)
	k := makeTokenRouteKey(5, []int{6})
	for i := 0; i < 2; i++ {
		p.observe(k, [][]ExpertChoice{{{Expert: 3}, {Expert: 4}}})
	}
	p.flushStore()
	q := new(tokenRouteHints)
	q.attachStore(file, 100, 16, 8, 2)
	if !reflect.DeepEqual(p.predictBackoff(k), q.predictBackoff(k)) || len(q.predict(k)[0]) != 2 {
		t.Fatal("lost routes")
	}
	if !reflect.DeepEqual(q.predictBackoff(makeTokenRouteKey(5, []int{9}))[0], []int{3}) {
		t.Fatal("lost backoff")
	}
	info, err := os.Stat(file)
	if err != nil || info.Mode().Perm() != 0600 {
		t.Fatal(info, err)
	}
	other := new(tokenRouteHints)
	other.attachStore(file, 100, 32, 8, 2)
	if len(other.predict(k)[0]) != 0 {
		t.Fatal("incompatible geometry loaded")
	}
	if err = os.WriteFile(file, []byte("{bad"), 0600); err != nil {
		t.Fatal(err)
	}
	corrupt := new(tokenRouteHints)
	corrupt.attachStore(file, 100, 16, 8, 2)
	if len(corrupt.predict(k)[0]) != 0 {
		t.Fatal("corrupt routes loaded")
	}
	t.Setenv("LIGHTLLAMA_TOKEN_ROUTE_PERSIST", "0")
	disabled := new(tokenRouteHints)
	disabled.attachStore(file, 100, 16, 8, 2)
	if disabled.storePath != "" {
		t.Fatal("opt-out ignored")
	}
}
func TestTokenRouteModelIdentity(t *testing.T) {
	a := &shardSet{Model: Model{Name: "a", Repo: "owner/model", File: "a.gguf", Revision: "1"}}
	b := &shardSet{Model: Model{Name: "a", Repo: "owner/model", File: "a.gguf", Revision: "2"}}
	cfg := qwen4Config{Vocab: 100, ExpertCount: 16, Layers: 8, ExpertTopK: 2}
	if tokenRouteStorePath(a, cfg) == tokenRouteStorePath(b, cfg) {
		t.Fatal("revision collision")
	}
}
