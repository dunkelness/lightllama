package main

// Verifier tests for serve_security.go: CORS / Private Network
// Access / Host (DNS rebinding) / SSRF model URLs. Policy under
// test: secure by default, every widening is an explicit env
// opt-in, non-browser agent clients (no Origin) keep working.

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"strings"
	"testing"
)

func secEnv(t *testing.T) {
	t.Helper()
	cliTestEnv(t)
	for _, name := range []string{
		"LIGHTLLAMA_SERVE_ORIGINS", "OLLAMA_ORIGINS",
		"LIGHTLLAMA_SERVE_ALLOW_PRIVATE_NETWORK",
		"LIGHTLLAMA_SERVE_ALLOWED_HOSTS",
		"LIGHTLLAMA_SERVE_ALLOW_PRIVATE_URLS",
	} {
		t.Setenv(name, "")
	}
}

// secReq runs one request through the security middleware in front
// of a counting handler; hits==0 proves rejection before handling.
func secReq(t *testing.T, method, host string, headers map[string]string) (*httptest.ResponseRecorder, *int) {
	t.Helper()
	hits := 0
	h := serveSecurityMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits++
		w.WriteHeader(http.StatusOK)
	}))
	req := httptest.NewRequest(method, "/v1/chat/completions", strings.NewReader("{}"))
	if host != "" {
		req.Host = host
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec, &hits
}

func TestServeSecurityCORSDefaultLoopbackOnly(t *testing.T) {
	secEnv(t)
	// No Origin: agent/curl client, passes, no CORS headers.
	rec, hits := secReq(t, http.MethodPost, "127.0.0.1:11434", nil)
	if rec.Code != 200 || *hits != 1 || rec.Header().Get("Access-Control-Allow-Origin") != "" {
		t.Fatalf("no-origin: %d hits=%d acao=%q", rec.Code, *hits, rec.Header().Get("Access-Control-Allow-Origin"))
	}
	// Loopback web UI origins (any port) are reflected exactly.
	for _, origin := range []string{
		"http://localhost:3000", "http://127.0.0.1:8080",
		"http://[::1]:3000", "https://app.localhost:8443", "http://127.0.0.2:3000",
	} {
		rec, hits = secReq(t, http.MethodPost, "127.0.0.1:11434", map[string]string{"Origin": origin})
		if rec.Code != 200 || *hits != 1 || rec.Header().Get("Access-Control-Allow-Origin") != origin {
			t.Fatalf("loopback origin %s: %d hits=%d acao=%q", origin, rec.Code, *hits, rec.Header().Get("Access-Control-Allow-Origin"))
		}
		if !strings.Contains(rec.Header().Get("Vary"), "Origin") {
			t.Fatalf("loopback origin %s: missing Vary: Origin", origin)
		}
	}
	// Public / LAN / null / malformed origins: 403 before handler,
	// no ACAO — a simple cross-site POST must not run generation.
	for _, origin := range []string{
		"https://evil.example", "http://192.168.1.10:3000", "null",
		"file://", "https://evil.example/path", "not a url",
		"https://user@evil.example",
	} {
		rec, hits = secReq(t, http.MethodPost, "127.0.0.1:11434", map[string]string{"Origin": origin})
		if rec.Code != http.StatusForbidden || *hits != 0 ||
			rec.Header().Get("Access-Control-Allow-Origin") != "" ||
			!strings.Contains(rec.Body.String(), "LIGHTLLAMA_SERVE_ORIGINS") {
			t.Fatalf("origin %q: %d hits=%d acao=%q body=%s", origin, rec.Code, *hits,
				rec.Header().Get("Access-Control-Allow-Origin"), rec.Body)
		}
	}
	// Multiple Origin headers are never legitimate.
	hits2 := 0
	h := serveSecurityMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { hits2++ }))
	req := httptest.NewRequest(http.MethodPost, "/api/chat", nil)
	req.Host = "127.0.0.1:11434"
	req.Header.Add("Origin", "http://localhost:3000")
	req.Header.Add("Origin", "https://evil.example")
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden || hits2 != 0 {
		t.Fatalf("double origin: %d hits=%d", rec.Code, hits2)
	}
}

func TestServeSecurityPreflightAndPrivateNetwork(t *testing.T) {
	secEnv(t)
	preflight := map[string]string{
		"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST",
		"Access-Control-Request-Headers":         "authorization, content-type, x-custom",
		"Access-Control-Request-Private-Network": "true",
	}
	// Loopback preflight works, but PNA is NOT granted by default.
	rec, hits := secReq(t, http.MethodOptions, "127.0.0.1:11434", preflight)
	if rec.Code != http.StatusNoContent || *hits != 0 ||
		rec.Header().Get("Access-Control-Allow-Origin") != "http://localhost:3000" ||
		rec.Header().Get("Access-Control-Allow-Private-Network") != "" {
		t.Fatalf("preflight default: %d hits=%d headers=%v", rec.Code, *hits, rec.Header())
	}
	if !strings.Contains(rec.Header().Get("Access-Control-Allow-Headers"), "x-custom") {
		t.Fatalf("preflight headers not echoed: %q", rec.Header().Get("Access-Control-Allow-Headers"))
	}
	// Explicit PNA opt-in grants it to an allowed origin.
	t.Setenv("LIGHTLLAMA_SERVE_ALLOW_PRIVATE_NETWORK", "1")
	rec, _ = secReq(t, http.MethodOptions, "127.0.0.1:11434", preflight)
	if rec.Header().Get("Access-Control-Allow-Private-Network") != "true" {
		t.Fatalf("preflight PNA opt-in: headers=%v", rec.Header())
	}
	// …but never to a disallowed origin (public site → loopback).
	evil := map[string]string{
		"Origin": "https://evil.example", "Access-Control-Request-Method": "POST",
		"Access-Control-Request-Private-Network": "true",
	}
	rec, hits = secReq(t, http.MethodOptions, "127.0.0.1:11434", evil)
	if rec.Code != http.StatusForbidden || *hits != 0 ||
		rec.Header().Get("Access-Control-Allow-Private-Network") != "" ||
		rec.Header().Get("Access-Control-Allow-Origin") != "" {
		t.Fatalf("evil preflight: %d hits=%d headers=%v", rec.Code, *hits, rec.Header())
	}
	// Garbage opt-in values fail closed.
	t.Setenv("LIGHTLLAMA_SERVE_ALLOW_PRIVATE_NETWORK", "maybe")
	rec, _ = secReq(t, http.MethodOptions, "127.0.0.1:11434", preflight)
	if rec.Header().Get("Access-Control-Allow-Private-Network") != "" {
		t.Fatalf("PNA garbage opt-in granted: %v", rec.Header())
	}
}

func TestServeSecurityOriginsOptIn(t *testing.T) {
	secEnv(t)
	// Exact public origin opt-in (default-port normalised).
	t.Setenv("LIGHTLLAMA_SERVE_ORIGINS", "https://ui.example, https://other.example:8443")
	for origin, want := range map[string]int{
		"https://ui.example":         200,
		"https://ui.example:443":     200,
		"https://other.example:8443": 200,
		"https://other.example":      403, // different port, not listed
		"http://ui.example":          403, // different scheme, not listed
		"https://sub.ui.example":     403,
	} {
		rec, _ := secReq(t, http.MethodPost, "127.0.0.1:11434", map[string]string{"Origin": origin})
		if rec.Code != want {
			t.Fatalf("origin %s: %d want %d", origin, rec.Code, want)
		}
	}
	// OLLAMA_ORIGINS is the fallback; LIGHTLLAMA_* wins when set.
	t.Setenv("LIGHTLLAMA_SERVE_ORIGINS", "")
	t.Setenv("OLLAMA_ORIGINS", "https://ollama-ui.example")
	rec, _ := secReq(t, http.MethodPost, "127.0.0.1:11434", map[string]string{"Origin": "https://ollama-ui.example"})
	if rec.Code != 200 {
		t.Fatalf("OLLAMA_ORIGINS fallback: %d", rec.Code)
	}
	t.Setenv("LIGHTLLAMA_SERVE_ORIGINS", "https://ui.example")
	rec, _ = secReq(t, http.MethodPost, "127.0.0.1:11434", map[string]string{"Origin": "https://ollama-ui.example"})
	if rec.Code != 403 {
		t.Fatalf("LIGHTLLAMA_SERVE_ORIGINS should override OLLAMA_ORIGINS: %d", rec.Code)
	}
	// "*" is explicit-only and still does not grant PNA.
	t.Setenv("LIGHTLLAMA_SERVE_ORIGINS", "*")
	rec, _ = secReq(t, http.MethodOptions, "127.0.0.1:11434", map[string]string{
		"Origin": "https://anything.example", "Access-Control-Request-Method": "POST",
		"Access-Control-Request-Private-Network": "true",
	})
	if rec.Code != 204 || rec.Header().Get("Access-Control-Allow-Origin") != "https://anything.example" ||
		rec.Header().Get("Access-Control-Allow-Private-Network") != "" {
		t.Fatalf("origins=*: %d headers=%v", rec.Code, rec.Header())
	}
	// "null" only when listed explicitly.
	t.Setenv("LIGHTLLAMA_SERVE_ORIGINS", "null")
	rec, _ = secReq(t, http.MethodPost, "127.0.0.1:11434", map[string]string{"Origin": "null"})
	if rec.Code != 200 {
		t.Fatalf("listed null origin: %d", rec.Code)
	}
}

func TestServeSecurityHostRebindingGuard(t *testing.T) {
	secEnv(t)
	// Rebound attacker hostname: rejected even with a loopback
	// Origin claim, and with its real (evil) Origin.
	for _, headers := range []map[string]string{
		{"Origin": "http://localhost:3000"},
		{"Origin": "https://evil.example"},
		{"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"},
	} {
		rec, hits := secReq(t, http.MethodPost, "evil.example:11434", headers)
		if rec.Code != http.StatusForbidden || *hits != 0 ||
			!strings.Contains(rec.Body.String(), "LIGHTLLAMA_SERVE_ALLOWED_HOSTS") {
			t.Fatalf("rebound host %v: %d hits=%d body=%s", headers, rec.Code, *hits, rec.Body)
		}
	}
	// Loopback Host spellings pass for browser requests.
	for _, host := range []string{"localhost:11434", "127.0.0.1:11434", "[::1]:11434", "app.localhost:11434", "localhost"} {
		rec, hits := secReq(t, http.MethodGet, host, map[string]string{"Origin": "http://localhost:3000"})
		if rec.Code != 200 || *hits != 1 {
			t.Fatalf("loopback host %s: %d hits=%d", host, rec.Code, *hits)
		}
	}
	// Operator allowlist (LAN exposure): enforced for ALL requests
	// once set, loopback still included, *.suffix and host:port work.
	t.Setenv("LIGHTLLAMA_SERVE_ALLOWED_HOSTS", "192.168.1.10, nas.lan:11434, *.home.lan")
	for host, want := range map[string]int{
		"192.168.1.10:11434": 200,
		"nas.lan:11434":      200,
		"nas.lan:9999":       403, // port pinned by the entry
		"printer.home.lan":   200,
		"home.lan":           403, // wildcard needs a label
		"evil.example":       403,
		"127.0.0.1:11434":    200,
	} {
		rec, _ := secReq(t, http.MethodGet, host, nil)
		if rec.Code != want {
			t.Fatalf("allowed-hosts %s: %d want %d", host, rec.Code, want)
		}
	}
	// Full LAN web-UI opt-in: origin + host both named explicitly.
	t.Setenv("LIGHTLLAMA_SERVE_ORIGINS", "http://192.168.1.10:3000")
	rec, hits := secReq(t, http.MethodPost, "192.168.1.10:11434",
		map[string]string{"Origin": "http://192.168.1.10:3000"})
	if rec.Code != 200 || *hits != 1 {
		t.Fatalf("LAN UI opt-in: %d hits=%d", rec.Code, *hits)
	}
	// "*" host opt-in disables only the Host check, not Origin.
	t.Setenv("LIGHTLLAMA_SERVE_ALLOWED_HOSTS", "*")
	t.Setenv("LIGHTLLAMA_SERVE_ORIGINS", "")
	rec, _ = secReq(t, http.MethodPost, "anything.example", map[string]string{"Origin": "https://evil.example"})
	if rec.Code != 403 {
		t.Fatalf("host=* must not allow evil origin: %d", rec.Code)
	}
}

func stubServeDNS(t *testing.T, table map[string][]string) {
	t.Helper()
	orig := serveLookupIP
	t.Cleanup(func() { serveLookupIP = orig })
	serveLookupIP = func(_ context.Context, host string) ([]netip.Addr, error) {
		ips, ok := table[host]
		if !ok {
			return nil, errors.New("no such host")
		}
		var out []netip.Addr
		for _, s := range ips {
			out = append(out, netip.MustParseAddr(s))
		}
		return out, nil
	}
}

func TestServeSecurityModelURLSSRFGuard(t *testing.T) {
	secEnv(t)
	stubServeDNS(t, map[string][]string{
		"cdn.example":     {"93.184.216.34"},
		"mixed.example":   {"93.184.216.34", "10.0.0.5"},
		"private.example": {"192.168.1.20"},
		"v6.example":      {"2606:4700:4700::1111"},
	})
	blocked := []string{
		"http://127.0.0.1:11434/x.gguf",         // loopback + http + port
		"https://127.0.0.1/x.gguf",              // loopback
		"https://10.0.0.5/x.gguf",               // RFC1918
		"https://172.16.0.9/x.gguf",             // RFC1918
		"https://192.168.1.1/x.gguf",            // RFC1918
		"https://169.254.169.254/latest/x.gguf", // cloud metadata
		"https://[::1]/x.gguf",                  // IPv6 loopback
		"https://[::ffff:127.0.0.1]/x.gguf",     // v4-mapped loopback
		"https://[fe80::1]/x.gguf",              // link-local
		"https://[fd00::1]/x.gguf",              // ULA
		"https://0.0.0.0/x.gguf",                // unspecified
		"https://100.64.0.1/x.gguf",             // CGNAT
		"https://192.0.2.1/x.gguf",              // TEST-NET
		"https://198.18.0.1/x.gguf",             // benchmarking
		"https://localhost/x.gguf",              // loopback name
		"https://foo.localhost/x.gguf",          //
		"https://nas.local/x.gguf",              // mDNS internal
		"https://db.internal/x.gguf",            //
		"https://intranet/x.gguf",               // single label
		"https://2130706433/x.gguf",             // inet_aton loopback
		"https://0x7f000001/x.gguf",             // hex loopback
		"https://0177.0.0.1/x.gguf",             // octal loopback
		"http://cdn.example/x.gguf",             // plain http
		"https://cdn.example:8443/x.gguf",       // non-443 port
		"https://cdn.example:2375/x.gguf",       // docker-ish port
		"https://mixed.example/x.gguf",          // public+private DNS
		"https://private.example/x.gguf",        // private DNS answer
		"https://unresolvable.example/x.gguf",   // DNS failure: closed
		"https://[64:ff9b::a9fe:a9fe]/x.gguf",   // NAT64-embedded metadata
	}
	for _, raw := range blocked {
		if err := guardServeModelURL(raw); err == nil ||
			!strings.Contains(err.Error(), "LIGHTLLAMA_SERVE_ALLOW_PRIVATE_URLS") {
			t.Fatalf("guard(%s) = %v, want rejection naming the opt-in", raw, err)
		}
	}
	allowed := []string{
		"https://cdn.example/x.gguf",
		"https://cdn.example:443/x.gguf",
		"https://8.8.8.8/x.gguf",
		"https://v6.example/x.gguf",
		"https://[2606:4700:4700::1111]/x.gguf",
	}
	for _, raw := range allowed {
		if err := guardServeModelURL(raw); err != nil {
			t.Fatalf("guard(%s) = %v, want allowed", raw, err)
		}
	}
	// Explicit opt-in: internal/http model URLs are the operator's call.
	t.Setenv("LIGHTLLAMA_SERVE_ALLOW_PRIVATE_URLS", "1")
	for _, raw := range []string{
		"http://127.0.0.1:11434/x.gguf", "http://192.168.1.20:8080/x.gguf",
		"https://169.254.169.254/x.gguf",
	} {
		if err := guardServeModelURL(raw); err != nil {
			t.Fatalf("guard opt-in(%s) = %v", raw, err)
		}
	}
}

func TestServeSecurityModelURLEndToEnd(t *testing.T) {
	secEnv(t)
	stubServeDNS(t, map[string][]string{"cdn.example": {"93.184.216.34"}})
	fake := &scriptedBackend{replies: []string{"ok"}}
	mux := newServeMuxBackend(fake)
	chat := func(model string) *httptest.ResponseRecorder {
		return serveReq(mux, http.MethodPost, "/v1/chat/completions",
			`{"model":"`+model+`","messages":[{"role":"user","content":"hola"}]}`)
	}
	// Internal URL model: blocked before the backend ever runs.
	for _, model := range []string{
		"http://127.0.0.1:11434/x.gguf", "https://169.254.169.254/x.gguf",
		"https://192.168.1.1/x.gguf",
	} {
		if rec := chat(model); rec.Code == 200 ||
			!strings.Contains(rec.Body.String(), "LIGHTLLAMA_SERVE_ALLOW_PRIVATE_URLS") {
			t.Fatalf("chat model %s: %d %s", model, rec.Code, rec.Body)
		}
	}
	if fake.calls() != 0 {
		t.Fatalf("backend ran for blocked model URL: calls=%d", fake.calls())
	}
	// Same guard on show/embed resolution paths.
	if rec := serveReq(mux, http.MethodPost, "/api/show",
		`{"model":"https://10.0.0.5/x.gguf"}`); rec.Code == 200 {
		t.Fatalf("show internal URL: %d %s", rec.Code, rec.Body)
	}
	if rec := serveReq(mux, http.MethodPost, "/api/embed",
		`{"model":"https://10.0.0.5/x.gguf","input":"hola"}`); rec.Code == 200 {
		t.Fatalf("embed internal URL: %d %s", rec.Code, rec.Body)
	}
	// Public https URL model and plain alias still work.
	if rec := chat("https://cdn.example/x.gguf"); rec.Code != 200 {
		t.Fatalf("chat public URL model: %d %s", rec.Code, rec.Body)
	}
	if rec := chat("qwen2.5:0.5b"); rec.Code != 200 {
		t.Fatalf("chat alias: %d %s", rec.Code, rec.Body)
	}
	// A model the operator registered themselves (internal URL and
	// all) is their opt-in already: not re-judged per request.
	if err := saveRegistry(map[string]Model{
		"lan-model": {Name: "lan-model", Repo: "192.168.1.20:8080", File: "x.gguf",
			Kind: "gguf", Source: "url", URL: "http://192.168.1.20:8080/x.gguf"},
	}); err != nil {
		t.Fatal(err)
	}
	if rec := chat("lan-model"); rec.Code != 200 {
		t.Fatalf("chat registered internal model: %d %s", rec.Code, rec.Body)
	}
	// Ad-hoc internal URL works only with the explicit opt-in.
	t.Setenv("LIGHTLLAMA_SERVE_ALLOW_PRIVATE_URLS", "1")
	if rec := chat("http://192.168.1.20:8080/x.gguf"); rec.Code != 200 {
		t.Fatalf("chat internal URL with opt-in: %d %s", rec.Code, rec.Body)
	}
}
