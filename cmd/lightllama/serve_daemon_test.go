package main

import (
	"bytes"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func TestOccupantParsers(t *testing.T) {
	if occ := parseLsofOccupant("p1234\ncollama\nn127.0.0.1:11434\n"); occ.PID != 1234 || occ.Process != "ollama" {
		t.Fatalf("lsof=%+v", occ)
	}
	ss := "LISTEN 0 4096 127.0.0.1:11434 0.0.0.0:* users:((\"ollama\",pid=4321,fd=3))"
	if occ := parseSSOccupant(ss, 11434); occ.PID != 4321 || occ.Process != "ollama" {
		t.Fatalf("ss=%+v", occ)
	}
	ns := "  TCP    127.0.0.1:11434    0.0.0.0:0    LISTENING    9876"
	if occ := parseNetstatOccupant(ns, 11434); occ.PID != 9876 {
		t.Fatalf("netstat=%+v", occ)
	}
	if got := parseTasklistProcess(`"ollama.exe","9876","Console","1","10,000 K"`, 9876); got != "ollama.exe" {
		t.Fatalf("tasklist=%q", got)
	}
}

func TestParseServeOptionsFallbackRules(t *testing.T) {
	noEnv := func(string) string { return "" }
	opts, err := parseServeOptions(nil, noEnv)
	if err != nil || !opts.Fallback || opts.ExplicitPort {
		t.Fatalf("default=%+v err=%v", opts, err)
	}
	opts, err = parseServeOptions([]string{"--port", "11434"}, noEnv)
	if err != nil || opts.Fallback || !opts.ExplicitPort {
		t.Fatalf("explicit=%+v err=%v", opts, err)
	}
	opts, err = parseServeOptions([]string{"--port=11434", "--fallback-port=11440"}, noEnv)
	if err != nil || !opts.Fallback || opts.FallbackPort != "11440" {
		t.Fatalf("fallback-port=%+v err=%v", opts, err)
	}
	if _, err := parseServeOptions([]string{"--bogus"}, noEnv); err == nil {
		t.Fatal("bogus accepted")
	}
}

func fakeDaemon(t *testing.T, kind string) (*httptest.Server, int) {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if kind == "lightllama" {
			w.Header().Set("X-LightLlama-Version", "dev-test")
			fmt.Fprint(w, `{"status":"LightLlama is running"}`)
		} else {
			fmt.Fprint(w, "Ollama is running")
		}
	})
	mux.HandleFunc("/api/version", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"version":"1.2.3"}`)
	})
	mux.HandleFunc("/api/tags", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"models":[{"name":"qwen4:35b-a3b","model":"qwen4:35b-a3b"}]}`)
	})
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"object":"list","data":[{"id":"qwen4:35b-a3b"}]}`)
	})
	mux.HandleFunc("/api/ps", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"models":[]}`)
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	_, port, _ := net.SplitHostPort(strings.TrimPrefix(srv.URL, "http://"))
	n, _ := strconv.Atoi(port)
	return srv, n
}

func TestListenServeFallbackPastOllama(t *testing.T) {
	cliTestEnv(t)
	_, port := fakeDaemon(t, "ollama")
	res, err := listenServe(serveOptions{Host: "127.0.0.1", Port: strconv.Itoa(port), Fallback: true})
	if err != nil {
		t.Fatal(err)
	}
	defer res.Listener.Close()
	if res.Port == port || res.Probe.Kind != "ollama" ||
		!strings.Contains(res.Warning, "DSH must use") ||
		!strings.Contains(res.Warning, "Nothing was killed") {
		t.Fatalf("res=%+v warning=%q", res, res.Warning)
	}
}

func TestListenServeExplicitBusyAndAlreadyLightLlama(t *testing.T) {
	cliTestEnv(t)
	_, port := fakeDaemon(t, "ollama")
	_, err := listenServe(serveOptions{Host: "127.0.0.1", Port: strconv.Itoa(port), ExplicitPort: true})
	if err == nil || !strings.Contains(err.Error(), "will see that daemon's models") ||
		!strings.Contains(err.Error(), "--port") {
		t.Fatalf("explicit busy err=%v", err)
	}
	_, port = fakeDaemon(t, "lightllama")
	res, err := listenServe(serveOptions{Host: "127.0.0.1", Port: strconv.Itoa(port), Fallback: true})
	if err != nil || !res.AlreadyRunning || res.Listener != nil {
		t.Fatalf("already=%+v err=%v", res, err)
	}
}

func TestPSShowsDaemonLoadedAndInstalled(t *testing.T) {
	cliTestEnv(t)
	saveRegistry(map[string]Model{
		"qwen4:35b-a3b": {Name: "qwen4:35b-a3b", Repo: "r", File: "f.gguf", SizeGB: 21.27, Kind: "moe"},
	})
	srv, port := fakeDaemon(t, "lightllama")
	_ = srv
	var out bytes.Buffer
	if err := runPSArgsCommand([]string{"--port", strconv.Itoa(port)}, &out); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"SERVER", "LOADED", "no model loaded yet", "INSTALLED", "qwen4:35b-a3b"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("ps missing %q:\n%s", want, out.String())
		}
	}
}

func TestPSRefusesOllamaIdentity(t *testing.T) {
	cliTestEnv(t)
	_, port := fakeDaemon(t, "ollama")
	var out bytes.Buffer
	if err := runPSArgsCommand([]string{"--port", strconv.Itoa(port)}, &out); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "kind=ollama") ||
		!strings.Contains(out.String(), "not LightLlama") {
		t.Fatalf("ps ollama:\n%s", out.String())
	}
	if err := runStopArgsCommand([]string{"--port", strconv.Itoa(port), "qwen4:35b-a3b"}, &out); err == nil ||
		!strings.Contains(err.Error(), "not LightLlama") {
		t.Fatalf("stop ollama err=%v", err)
	}
}

func TestServeStateDiscoveryAndDoctorDSH(t *testing.T) {
	cliTestEnv(t)
	t.Setenv("LIGHTLLAMA_HOST", "")
	t.Setenv("OLLAMA_HOST", "")
	saveRegistry(map[string]Model{
		"qwen4:35b-a3b": {Name: "qwen4:35b-a3b", Repo: "r", File: "f.gguf", SizeGB: 21.27, Kind: "moe"},
	})
	_, port := fakeDaemon(t, "lightllama")
	if _, err := writeServeState("127.0.0.1", port); err != nil {
		t.Fatal(err)
	}
	found, state, _ := discoverLightLlama(nil)
	if found.Kind != "lightllama" || state == nil || state.Port != port {
		t.Fatalf("found=%+v state=%+v", found, state)
	}
	report := dshDoctorReport()
	for _, want := range []string{"dsh_installed_models=1", "dsh_tags_match_list=true",
		"dsh_openai_match_list=true", "DSH Ollama provider:", "/v1"} {
		if !strings.Contains(report, want) {
			t.Fatalf("doctor missing %q:\n%s", want, report)
		}
	}
}

func TestTagsModelsExactListAndCorruptManifest500(t *testing.T) {
	cliTestEnv(t)
	saveRegistry(map[string]Model{
		"b-model": {Name: "b-model", Repo: "r", File: "b.gguf", SizeGB: 2, Kind: "dense"},
		"a-model": {Name: "a-model", Repo: "r", File: "a.gguf", SizeGB: 1, Kind: "dense"},
	})
	mux := newServeMux((&fakeRunner{}).run)
	for _, path := range []string{"/api/tags", "/v1/models"} {
		rec := serveReq(mux, http.MethodGet, path, "")
		if rec.Code != 200 || !strings.Contains(rec.Body.String(), "a-model") ||
			!strings.Contains(rec.Body.String(), "b-model") ||
			rec.Header().Get("X-LightLlama-Version") == "" {
			t.Fatalf("%s=%d %s headers=%v", path, rec.Code, rec.Body, rec.Header())
		}
	}
	if err := os.WriteFile(filepath.Join(home(), "model-manifest.json"), []byte("{corrupt"), 0o600); err != nil {
		t.Fatal(err)
	}
	rec := serveReq(mux, http.MethodGet, "/api/tags", "")
	if rec.Code != http.StatusInternalServerError ||
		!strings.Contains(rec.Body.String(), "corrupt JSON") {
		t.Fatalf("corrupt tags=%d %s", rec.Code, rec.Body)
	}
}

func TestTauriOriginAllowed(t *testing.T) {
	secEnv(t)
	for _, origin := range []string{"tauri://localhost", "http://tauri.localhost", "https://tauri.localhost"} {
		rec, hits := secReq(t, http.MethodGet, "127.0.0.1:11434", map[string]string{"Origin": origin})
		if rec.Code != 200 || *hits != 1 {
			t.Fatalf("origin %s=%d hits=%d body=%s", origin, rec.Code, *hits, rec.Body)
		}
	}
}

func TestRemovePulledAliasDoesNotResurrect(t *testing.T) {
	cliTestEnv(t)
	m := aliases["qwen4:35b-a3b"]
	saveRegistry(map[string]Model{
		"qwen4:35b-a3b":  m,
		canonicalSpec(m): m,
		"copia":          func() Model { c := m; c.Name = "copia"; return c }(),
	})
	if _, err := defaultModelStore().upsert(newModelManifestEntry(m, canonicalSpec(m))); err != nil {
		t.Fatal(err)
	}
	if err := removeModel("qwen4:35b-a3b"); err != nil {
		t.Fatal(err)
	}
	entries, err := storedModelEntriesErr()
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if e.Name == "qwen4:35b-a3b" {
			t.Fatalf("removed model resurrected: %+v", entries)
		}
	}
}

func TestManifestOnlyModelResolvesAndAppOrigins(t *testing.T) {
	cliTestEnv(t)
	m := Model{Name: "solo-manifest", Repo: "r", File: "f.gguf", SizeGB: 1, Kind: "dense", Architecture: "llama"}
	if _, err := defaultModelStore().upsert(newModelManifestEntry(m, "solo-manifest")); err != nil {
		t.Fatal(err)
	}
	got, err := resolveServeModel("solo-manifest")
	if err != nil || got.Architecture != "llama" {
		t.Fatalf("resolve manifest-only=%+v err=%v", got, err)
	}
	secEnv(t)
	for _, origin := range []string{"app://dsh", "file://", "vscode-webview://abc"} {
		rec, hits := secReq(t, http.MethodGet, "127.0.0.1:11434", map[string]string{"Origin": origin})
		if rec.Code != 200 || *hits != 1 {
			t.Fatalf("origin %s=%d hits=%d", origin, rec.Code, *hits)
		}
	}
	t.Setenv("LIGHTLLAMA_SERVE_ORIGINS", "chrome-extension://*")
	rec, hits := secReq(t, http.MethodGet, "127.0.0.1:11434", map[string]string{"Origin": "chrome-extension://abc"})
	if rec.Code != 200 || *hits != 1 {
		t.Fatalf("extension wildcard=%d hits=%d", rec.Code, *hits)
	}
}
