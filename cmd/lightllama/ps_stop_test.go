package main

// ps/stop are real client commands against a serve instance:
// no server, not-loaded and busy are errors, never fake success.
// Version is honest: unstamped builds say dev, never a release
// number. Embeddings hashing is opt-in only (mode table here;
// HTTP behaviour in embeddings_test.go/serve_test.go).

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestFormatBuildVersionHonest(t *testing.T) {
	for _, tc := range []struct {
		stamp, rev string
		modified   bool
		want       string
	}{
		{"1.9.0", "abc1234def", true, "1.9.0"}, // release stamp wins
		{"", "", false, "dev"},
		{"", "abc1234def5678", false, "dev+abc1234"},
		{"", "abc1234def5678", true, "dev+abc1234-dirty"},
		{"  ", "", true, "dev"},
	} {
		if got := formatBuildVersion(tc.stamp, tc.rev, tc.modified); got != tc.want {
			t.Fatalf("formatBuildVersion(%q,%q,%v)=%q want %q", tc.stamp, tc.rev, tc.modified, got, tc.want)
		}
	}
	// This test binary is not a release build: it must not claim
	// the next release's number.
	if v := buildVersion(); v != "dev" && !strings.HasPrefix(v, "dev+") {
		t.Fatalf("unstamped buildVersion()=%q, want dev[+rev[-dirty]]", v)
	}
}

func TestEmbeddingModeDefaultIsModelOrError(t *testing.T) {
	for _, tc := range []struct {
		env     string
		want    string
		wantErr bool
	}{
		{"", "model", false}, // default: hashing never answers
		{"model", "model", false},
		{"hashing", "hashing", false}, // explicit opt-in only
		{"hash", "hashing", false},
		{"auto", "auto", false}, // explicit opt-in to fallback
		{"off", "off", false},   // disabled, not hashing in disguise
		{"none", "off", false},
		{"banana", "", true}, // typo: config error, no silent space
	} {
		t.Setenv("LIGHTLLAMA_EMBEDDINGS", tc.env)
		got, err := embeddingMode()
		if tc.wantErr && err == nil {
			t.Fatalf("LIGHTLLAMA_EMBEDDINGS=%q: want error, got %q", tc.env, got)
		}
		if !tc.wantErr && (err != nil || got != tc.want) {
			t.Fatalf("LIGHTLLAMA_EMBEDDINGS=%q: got %q err %v, want %q", tc.env, got, err, tc.want)
		}
	}
}

func TestServeBaseURL(t *testing.T) {
	env := func(m map[string]string) func(string) string {
		return func(k string) string { return m[k] }
	}
	for _, tc := range []struct {
		m       map[string]string
		want    string
		wantErr bool
	}{
		{map[string]string{}, "http://127.0.0.1:11434", false},
		{map[string]string{"LIGHTLLAMA_HOST": "0.0.0.0:11434"}, "http://127.0.0.1:11434", false},
		{map[string]string{"OLLAMA_HOST": "127.0.0.1:9999"}, "http://127.0.0.1:9999", false},
		{map[string]string{"LIGHTLLAMA_HOST": "127.0.0.1:0"}, "", true},
		{map[string]string{"LIGHTLLAMA_HOST": "http://x:1"}, "", true},
	} {
		got, err := serveBaseURL(env(tc.m))
		if tc.wantErr && err == nil {
			t.Fatalf("%v: want error, got %q", tc.m, got)
		}
		if !tc.wantErr && (err != nil || got != tc.want) {
			t.Fatalf("%v: got %q err %v, want %q", tc.m, got, err, tc.want)
		}
	}
}

// psStopServer is a fake serve instance with mutable residency.
type psStopServer struct {
	loaded  map[string]bool
	pending bool // unload reports unload_pending and keeps model
}

func (f *psStopServer) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/ps", func(w http.ResponseWriter, r *http.Request) {
		models := []map[string]any{}
		for name := range f.loaded {
			models = append(models, map[string]any{
				"name": name, "model": name, "size": int64(398_000_000),
				"size_vram": 0, "expires_at": "2026-12-26T09:00:00Z",
			})
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"models": models})
	})
	mux.HandleFunc("/api/generate", func(w http.ResponseWriter, r *http.Request) {
		var p struct {
			Model     string `json:"model"`
			KeepAlive *int64 `json:"keep_alive"`
		}
		_ = json.NewDecoder(r.Body).Decode(&p)
		reason := "unload"
		if f.pending {
			reason = "unload_pending"
		} else {
			delete(f.loaded, p.Model)
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"done": true, "done_reason": reason})
	})
	return mux
}

func TestPSStopRealAgainstServer(t *testing.T) {
	cliTestEnv(t)
	fake := &psStopServer{loaded: map[string]bool{"qwen2.5:0.5b": true}}
	srv := httptest.NewServer(fake.handler())
	defer srv.Close()
	client := &http.Client{Timeout: 5 * time.Second}

	var out bytes.Buffer
	if err := runPS(&out, client, srv.URL); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "qwen2.5:0.5b") || !strings.Contains(out.String(), "100% CPU") ||
		strings.Contains(out.String(), "none") {
		t.Fatalf("ps output:\n%s", out.String())
	}
	// Stop a model that is not loaded: error, no fake "stopped".
	out.Reset()
	if err := runStop(&out, client, srv.URL, "no-existe"); err == nil ||
		!strings.Contains(err.Error(), "not loaded") || strings.Contains(out.String(), "stopped") {
		t.Fatalf("stop not-loaded: err=%v out=%q", err, out.String())
	}
	// Busy model: pending is reported, not claimed stopped.
	fake.pending = true
	if err := runStop(&out, client, srv.URL, "qwen2.5:0.5b"); err == nil ||
		!strings.Contains(err.Error(), "not stopped yet") {
		t.Fatalf("stop pending: err=%v", err)
	}
	// Real stop: unloads, verifies via /api/ps, then claims it.
	fake.pending = false
	out.Reset()
	if err := runStop(&out, client, srv.URL, "qwen2.5:0.5b"); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "stopped 'qwen2.5:0.5b'") || fake.loaded["qwen2.5:0.5b"] {
		t.Fatalf("stop: out=%q loaded=%v", out.String(), fake.loaded)
	}
	// ps with nothing loaded: header only, no fake "none" row.
	out.Reset()
	if err := runPS(&out, client, srv.URL); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(out.String(), "none") || !strings.Contains(out.String(), "NAME") {
		t.Fatalf("empty ps:\n%s", out.String())
	}
}

func TestPSStopNoServerIsError(t *testing.T) {
	cliTestEnv(t)
	srv := httptest.NewServer(http.NotFoundHandler())
	url := srv.URL
	srv.Close() // nothing listening now
	client := &http.Client{Timeout: 2 * time.Second}
	var out bytes.Buffer
	if err := runPS(&out, client, url); err == nil ||
		!strings.Contains(err.Error(), "is `lightllama serve` running?") {
		t.Fatalf("ps no server: err=%v out=%q", err, out.String())
	}
	if err := runStop(&out, client, url, "qwen2.5:0.5b"); err == nil ||
		strings.Contains(out.String(), "stopped") {
		t.Fatalf("stop no server: err=%v out=%q", err, out.String())
	}
	// A non-LightLlama endpoint answering junk is also an error.
	junk := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("<html>hello</html>"))
	}))
	defer junk.Close()
	if err := runPS(&out, client, junk.URL); err == nil ||
		!strings.Contains(err.Error(), "unexpected response") {
		t.Fatalf("ps junk endpoint: err=%v", err)
	}
}
