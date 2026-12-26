package main

import (
	"bufio"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func keepaliveServer(t *testing.T, delay time.Duration) *httptest.Server {
	t.Helper()
	cliTestEnv(t)
	fake := &scriptedBackend{replies: []string{"Respuesta final"}, delay: delay}
	s := &serveMux{backend: fake, loaded: map[string]*loadedModel{},
		defaultKeep: 300, heartbeat: 20 * time.Millisecond, now: time.Now}
	srv := httptest.NewServer(s.handler())
	t.Cleanup(srv.Close)
	return srv
}

func TestServeKeepaliveImmediateFirstChunkClientTimeout(t *testing.T) {
	srv := keepaliveServer(t, 350*time.Millisecond)
	client := &http.Client{Transport: &http.Transport{
		ResponseHeaderTimeout: 100 * time.Millisecond,
		DialContext:           (&net.Dialer{Timeout: time.Second}).DialContext,
	}}
	for _, tc := range []struct{ path, body, first string }{
		{"/api/chat", `{"model":"qwen2.5:0.5b","stream":true,"messages":[{"role":"user","content":"hola"}]}`, `"keepalive":true`},
		{"/v1/chat/completions", `{"model":"qwen2.5:0.5b","stream":true,"messages":[{"role":"user","content":"hola"}]}`, `"role":"assistant"`},
	} {
		start := time.Now()
		resp, err := client.Post(srv.URL+tc.path, "application/json", strings.NewReader(tc.body))
		if err != nil {
			t.Fatalf("%s headers not immediate: %v", tc.path, err)
		}
		if elapsed := time.Since(start); elapsed > 150*time.Millisecond {
			t.Fatalf("%s first headers took %s", tc.path, elapsed)
		}
		reader := bufio.NewReader(resp.Body)
		first, err := reader.ReadString('\n')
		if err != nil || !strings.Contains(first, tc.first) {
			t.Fatalf("%s first chunk=%q err=%v", tc.path, first, err)
		}
		rest, _ := io.ReadAll(reader)
		resp.Body.Close()
		all := first + string(rest)
		if !(strings.Contains(all, "Respuesta final") || (strings.Contains(all, "Respuesta ") && strings.Contains(all, "final"))) || strings.Contains(all, "keepalive Respuesta") {
			t.Fatalf("%s final contaminated/missing:\n%s", tc.path, all)
		}
		if tc.path == "/api/chat" && !strings.Contains(all, `"phase":`) {
			t.Fatalf("ollama progress missing:\n%s", all)
		}
		if strings.HasPrefix(tc.path, "/v1/") && !strings.Contains(all, ": lightllama keepalive phase=") {
			t.Fatalf("sse comment missing:\n%s", all)
		}
	}
}

func TestServeKeepaliveNonStreamJSONWhitespace(t *testing.T) {
	srv := keepaliveServer(t, 180*time.Millisecond)
	resp, err := http.Post(srv.URL+"/api/chat", "application/json",
		strings.NewReader(`{"model":"qwen2.5:0.5b","stream":false,"messages":[{"role":"user","content":"hola"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if !strings.HasPrefix(string(body), "\n") {
		t.Fatalf("no keepalive whitespace: %q", body)
	}
	var decoded struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	}
	if err := json.Unmarshal(body, &decoded); err != nil || decoded.Message.Content != "Respuesta final" {
		t.Fatalf("json=%q err=%v", body, err)
	}
}
