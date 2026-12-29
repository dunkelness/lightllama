package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

// scriptedBackend replays canned replies (one per Generate call,
// last one repeats), streaming them in small chunks like a real
// token stream, and records requests/loads/unloads.
type scriptedBackend struct {
	mu      sync.Mutex
	replies []string
	err     error
	delay   time.Duration
	reqs    []serveGenRequest
	loads   int
	unloads int
}

func (b *scriptedBackend) Load(context.Context, Model) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.loads++
	return nil
}

func (b *scriptedBackend) Unload(Model) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.unloads++
}

func (b *scriptedBackend) Generate(ctx context.Context, req serveGenRequest, emit func(string) error) (serveGenResult, error) {
	b.mu.Lock()
	b.replies = append([]string(nil), b.replies...)
	reply := ""
	if len(b.replies) > 0 {
		reply = b.replies[0]
		if len(b.replies) > 1 {
			b.replies = b.replies[1:]
		}
	}
	b.reqs = append(b.reqs, req)
	err, delay := b.err, b.delay
	b.mu.Unlock()
	if delay > 0 {
		select {
		case <-time.After(delay):
		case <-ctx.Done():
			return serveGenResult{}, ctx.Err()
		}
	}
	if emit != nil {
		for _, chunk := range splitStreamChunks(reply) {
			if err := emit(chunk); err != nil {
				return serveGenResult{Text: reply}, err
			}
		}
	}
	if err != nil {
		return serveGenResult{Text: reply}, err
	}
	return serveGenResult{
		Text: reply, FinishReason: "stop",
		PromptTokens: 11, CompletionTokens: 7, EvalDuration: time.Millisecond,
	}, nil
}

func (b *scriptedBackend) unloadCount() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.unloads
}

func (b *scriptedBackend) calls() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return len(b.reqs)
}

const weatherTool = `{"type":"function","function":{"name":"get_weather","description":"weather by city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}}`

func TestServeOpenAIToolCall(t *testing.T) {
	cliTestEnv(t)
	fake := &scriptedBackend{replies: []string{`<tool_call>{"name":"get_weather","arguments":{"city":"Valencia"}}</tool_call>`}}
	mux := newServeMuxBackend(fake)
	rec := serveReq(mux, http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","messages":[{"role":"user","content":"weather?"}],"tools":[`+weatherTool+`]}`)
	if rec.Code != 200 {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body)
	}
	var resp struct {
		Choices []struct {
			Message struct {
				Content   any `json:"content"`
				ToolCalls []struct {
					ID       string `json:"id"`
					Type     string `json:"type"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
			TotalTokens  int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	c := resp.Choices[0]
	if c.FinishReason != "tool_calls" || len(c.Message.ToolCalls) != 1 ||
		c.Message.ToolCalls[0].Function.Name != "get_weather" ||
		c.Message.ToolCalls[0].Function.Arguments != `{"city":"Valencia"}` ||
		!strings.HasPrefix(c.Message.ToolCalls[0].ID, "call_") {
		t.Fatalf("bad tool call response: %s", rec.Body)
	}
	if resp.Usage.PromptTokens != 11 || resp.Usage.TotalTokens != 18 {
		t.Fatalf("usage=%+v", resp.Usage)
	}
	// The tool instruction must reach the model as a system prompt.
	if len(fake.reqs) != 1 || len(fake.reqs[0].Messages) == 0 ||
		fake.reqs[0].Messages[0].Role != "system" ||
		!strings.Contains(fake.reqs[0].Messages[0].Content, "get_weather") {
		t.Fatalf("tool instruction not injected: %+v", fake.reqs)
	}
}

func TestServeToolHistoryAndOllamaShape(t *testing.T) {
	cliTestEnv(t)
	fake := &scriptedBackend{replies: []string{"Soleado en Valencia."}}
	mux := newServeMuxBackend(fake)
	body := `{"model":"qwen2.5:0.5b","stream":false,"tools":[` + weatherTool + `],"messages":[
		{"role":"user","content":"weather?"},
		{"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Valencia\"}"}}]},
		{"role":"tool","tool_call_id":"call_1","name":"get_weather","content":"{\"temp\":24}"}]}`
	rec := serveReq(mux, http.MethodPost, "/api/chat", body)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "Soleado") {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body)
	}
	joined := ""
	for _, m := range fake.reqs[0].Messages {
		joined += m.Role + ": " + m.Content + "\n"
	}
	if !strings.Contains(joined, "<tool_call>") || !strings.Contains(joined, "Tool result (get_weather)") {
		t.Fatalf("tool history not rendered for model:\n%s", joined)
	}

	// Ollama tool_calls carry arguments as an object, not a string.
	fake2 := &scriptedBackend{replies: []string{`<tool_call>{"name":"get_weather","arguments":{"city":"Serra"}}</tool_call>`}}
	rec = serveReq(newServeMuxBackend(fake2), http.MethodPost, "/api/chat",
		`{"model":"qwen2.5:0.5b","stream":false,"tools":[`+weatherTool+`],"messages":[{"role":"user","content":"weather?"}]}`)
	if !strings.Contains(rec.Body.String(), `"arguments":{"city":"Serra"}`) {
		t.Fatalf("ollama tool call shape: %s", rec.Body)
	}
}

func TestServeToolChoiceRequiredRepairAndFailure(t *testing.T) {
	cliTestEnv(t)
	// First reply ignores the tool, repair reply calls it.
	fake := &scriptedBackend{replies: []string{
		"No sé.",
		`<tool_call>{"name":"get_weather","arguments":{"city":"Valencia"}}</tool_call>`,
	}}
	rec := serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","tool_choice":"required","tools":[`+weatherTool+`],"messages":[{"role":"user","content":"weather?"}]}`)
	if rec.Code != 200 || fake.calls() != 2 || !strings.Contains(rec.Body.String(), "get_weather") {
		t.Fatalf("repair: status=%d calls=%d body=%s", rec.Code, fake.calls(), rec.Body)
	}
	// Invalid arguments twice -> explicit 502, never a bogus call.
	fake = &scriptedBackend{replies: []string{
		`<tool_call>{"name":"get_weather","arguments":{"ciudad":"Valencia"}}</tool_call>`,
		`<tool_call>{"name":"get_weather","arguments":{}}</tool_call>`,
	}}
	rec = serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","tools":[`+weatherTool+`],"messages":[{"role":"user","content":"weather?"}]}`)
	if rec.Code != http.StatusBadGateway || !strings.Contains(rec.Body.String(), "invalid_tool_call") {
		t.Fatalf("invalid tool call: status=%d body=%s", rec.Code, rec.Body)
	}
	// tool_choice none: tools are not offered, prose passes through.
	fake = &scriptedBackend{replies: []string{"respuesta directa"}}
	rec = serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","tool_choice":"none","tools":[`+weatherTool+`],"messages":[{"role":"user","content":"hola"}]}`)
	if rec.Code != 200 || strings.Contains(fake.reqs[0].Messages[0].Content, "get_weather") {
		t.Fatalf("tool_choice none leaked tools: %s req=%+v", rec.Body, fake.reqs[0].Messages)
	}
}

func TestServeStructuredOutput(t *testing.T) {
	cliTestEnv(t)
	schema := `{"type":"object","properties":{"city":{"type":"string"},"temp":{"type":"number"}},"required":["city","temp"],"additionalProperties":false}`
	// OpenAI json_schema, fenced reply canonicalised.
	fake := &scriptedBackend{replies: []string{"```json\n{\"city\":\"Valencia\",\"temp\":24}\n```"}}
	rec := serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","response_format":{"type":"json_schema","json_schema":{"name":"w","schema":`+schema+`}},"messages":[{"role":"user","content":"weather json"}]}`)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `\"city\":\"Valencia\"`) {
		t.Fatalf("json_schema: %d %s", rec.Code, rec.Body)
	}
	// Ollama format as schema object; first reply invalid, repair ok.
	fake = &scriptedBackend{replies: []string{
		`{"city":"Valencia"}`,
		`{"city":"Valencia","temp":24}`,
	}}
	rec = serveReq(newServeMuxBackend(fake), http.MethodPost, "/api/chat",
		`{"model":"qwen2.5:0.5b","stream":false,"format":`+schema+`,"messages":[{"role":"user","content":"weather json"}]}`)
	if rec.Code != 200 || fake.calls() != 2 {
		t.Fatalf("ollama format repair: %d calls=%d %s", rec.Code, fake.calls(), rec.Body)
	}
	// format:"json" with non-JSON twice -> 502.
	fake = &scriptedBackend{replies: []string{"no json", "tampoco"}}
	rec = serveReq(newServeMuxBackend(fake), http.MethodPost, "/api/generate",
		`{"model":"qwen2.5:0.5b","stream":false,"format":"json","prompt":"json"}`)
	if rec.Code != http.StatusBadGateway || !strings.Contains(rec.Body.String(), "not valid JSON") {
		t.Fatalf("invalid structured: %d %s", rec.Code, rec.Body)
	}
}

func TestValidateJSONSchemaSubset(t *testing.T) {
	schema := json.RawMessage(`{"$defs":{"pos":{"type":"integer","minimum":1}},"type":"object","properties":{"n":{"$ref":"#/$defs/pos"},"tags":{"type":"array","items":{"type":"string"},"minItems":1},"mode":{"enum":["a","b"]}},"required":["n"]}`)
	for _, ok := range []string{`{"n":2}`, `{"n":2,"tags":["x"],"mode":"a"}`} {
		if err := validateJSONSchema(json.RawMessage(ok), schema); err != nil {
			t.Fatalf("%s rejected: %v", ok, err)
		}
	}
	for _, bad := range []string{`{}`, `{"n":0}`, `{"n":1.5}`, `{"n":2,"tags":[]}`, `{"n":2,"mode":"c"}`} {
		if err := validateJSONSchema(json.RawMessage(bad), schema); err == nil {
			t.Fatalf("%s accepted", bad)
		}
	}
}

func TestServeStreamingOpenAIThinkingUsage(t *testing.T) {
	cliTestEnv(t)
	fake := &scriptedBackend{replies: []string{"<think>pensando</think>Hola mundo"}}
	rec := serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hola"}]}`)
	body := rec.Body.String()
	if rec.Code != 200 || !strings.Contains(body, `"role":"assistant"`) ||
		!strings.Contains(body, `"reasoning_content":"pensando"`) ||
		!strings.Contains(body, `"content":"Hola "`) ||
		!strings.Contains(body, `"finish_reason":"stop"`) ||
		!strings.Contains(body, `"total_tokens":18`) ||
		!strings.HasSuffix(strings.TrimSpace(body), "data: [DONE]") {
		t.Fatalf("SSE stream:\n%s", body)
	}
	if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("content-type %q", ct)
	}
}

func TestServeStreamingOllamaDefaultAndMetrics(t *testing.T) {
	cliTestEnv(t)
	fake := &scriptedBackend{replies: []string{"<think>vale</think>Respuesta"}}
	// No stream field: Ollama defaults to NDJSON streaming.
	rec := serveReq(newServeMuxBackend(fake), http.MethodPost, "/api/chat",
		`{"model":"qwen2.5:0.5b","messages":[{"role":"user","content":"hola"}]}`)
	var content, thinking string
	done := false
	for _, line := range strings.Split(strings.TrimSpace(rec.Body.String()), "\n") {
		var chunk struct {
			Message struct {
				Content  string `json:"content"`
				Thinking string `json:"thinking"`
			} `json:"message"`
			Done          bool `json:"done"`
			PromptEvalCnt int  `json:"prompt_eval_count"`
			EvalCount     int  `json:"eval_count"`
		}
		if err := json.Unmarshal([]byte(line), &chunk); err != nil {
			t.Fatalf("ndjson %q: %v", line, err)
		}
		content += chunk.Message.Content
		thinking += chunk.Message.Thinking
		if chunk.Done {
			done = true
			if chunk.PromptEvalCnt != 11 || chunk.EvalCount != 7 {
				t.Fatalf("metrics in final chunk: %s", line)
			}
		}
	}
	if content != "Respuesta" || thinking != "vale" || !done {
		t.Fatalf("content=%q thinking=%q done=%v body=%s", content, thinking, done, rec.Body)
	}
}

func TestServeStreamingHeartbeat(t *testing.T) {
	cliTestEnv(t)
	fake := &scriptedBackend{replies: []string{"tarde"}, delay: 120 * time.Millisecond}
	s := &serveMux{backend: fake, loaded: map[string]*loadedModel{},
		defaultKeep: 300, heartbeat: 20 * time.Millisecond, now: time.Now}
	rec := serveReq(s.handler(), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","stream":true,"messages":[{"role":"user","content":"hola"}]}`)
	if strings.Count(rec.Body.String(), "\"content\":\"\"") < 2 {
		t.Fatalf("no heartbeat during slow generation:\n%s", rec.Body)
	}
}

func TestServeKeepAliveLoadPsUnload(t *testing.T) {
	cliTestEnv(t)
	fake := &scriptedBackend{replies: []string{"hola"}}
	mux := newServeMuxBackend(fake)
	// Load-only request (model, no prompt) + /api/ps.
	rec := serveReq(mux, http.MethodPost, "/api/generate", `{"model":"qwen2.5:0.5b","keep_alive":"5m"}`)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"done_reason":"load"`) || fake.loads != 1 {
		t.Fatalf("load-only: %d %s loads=%d", rec.Code, rec.Body, fake.loads)
	}
	rec = serveReq(mux, http.MethodGet, "/api/ps", "")
	if !strings.Contains(rec.Body.String(), "qwen2.5:0.5b") || !strings.Contains(rec.Body.String(), "expires_at") {
		t.Fatalf("ps after load: %s", rec.Body)
	}
	// Generate reuses the loaded model (no second load).
	rec = serveReq(mux, http.MethodPost, "/api/generate",
		`{"model":"qwen2.5:0.5b","stream":false,"prompt":"hola"}`)
	if rec.Code != 200 || fake.loads != 1 {
		t.Fatalf("generate after load: %d loads=%d", rec.Code, fake.loads)
	}
	// keep_alive=0 on a generation unloads right after it.
	rec = serveReq(mux, http.MethodPost, "/api/generate",
		`{"model":"qwen2.5:0.5b","stream":false,"prompt":"hola","keep_alive":0}`)
	if rec.Code != 200 || fake.unloads != 1 {
		t.Fatalf("keep_alive=0: %d unloads=%d", rec.Code, fake.unloads)
	}
	rec = serveReq(mux, http.MethodGet, "/api/ps", "")
	if strings.Contains(rec.Body.String(), "qwen2.5:0.5b") {
		t.Fatalf("ps after unload still lists model: %s", rec.Body)
	}
	// Load then explicit unload idiom.
	serveReq(mux, http.MethodPost, "/api/chat", `{"model":"qwen2.5:0.5b","messages":[]}`)
	rec = serveReq(mux, http.MethodPost, "/api/generate", `{"model":"qwen2.5:0.5b","keep_alive":0}`)
	if !strings.Contains(rec.Body.String(), `"done_reason":"unload"`) || fake.unloads != 2 {
		t.Fatalf("unload idiom: %s unloads=%d", rec.Body, fake.unloads)
	}
}

func TestServeKeepAliveExpiry(t *testing.T) {
	cliTestEnv(t)
	fake := &scriptedBackend{replies: []string{"hola"}}
	s := &serveMux{backend: fake, loaded: map[string]*loadedModel{},
		defaultKeep: 1, heartbeat: 0, now: time.Now}
	mux := s.handler()
	serveReq(mux, http.MethodPost, "/api/generate", `{"model":"qwen2.5:0.5b"}`)
	if fake.loads != 1 {
		t.Fatalf("loads=%d", fake.loads)
	}
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) && fake.unloadCount() == 0 {
		time.Sleep(50 * time.Millisecond)
	}
	if fake.unloadCount() != 1 {
		t.Fatal("model not unloaded after keep_alive expiry")
	}
}

func TestServeOptionValidationAndPassthrough(t *testing.T) {
	cliTestEnv(t)
	fake := &scriptedBackend{replies: []string{"ok"}}
	mux := newServeMuxBackend(fake)
	for _, body := range []string{
		`{"model":"qwen2.5:0.5b","temperature":3,"messages":[{"role":"user","content":"hola"}]}`,
		`{"model":"qwen2.5:0.5b","n":2,"messages":[{"role":"user","content":"hola"}]}`,
		`{"model":"qwen2.5:0.5b","logprobs":true,"messages":[{"role":"user","content":"hola"}]}`,
		`{"model":"qwen2.5:0.5b","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}`,
		`{"model":"qwen2.5:0.5b","max_tokens":0,"messages":[{"role":"user","content":"hola"}]}`,
		`{"model":"qwen2.5:0.5b","keep_alive":"banana","messages":[{"role":"user","content":"hola"}]}`,
		`{"model":"qwen2.5:0.5b","tool_choice":"required","messages":[{"role":"user","content":"hola"}]}`,
	} {
		if rec := serveReq(mux, http.MethodPost, "/v1/chat/completions", body); rec.Code != 400 {
			t.Fatalf("%s -> %d %s, want 400", body, rec.Code, rec.Body)
		}
	}
	if fake.calls() != 0 {
		t.Fatal("generation ran for invalid options")
	}
	rec := serveReq(mux, http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","temperature":0,"seed":42,"max_tokens":17,"stop":["FIN"],"messages":[{"role":"user","content":"hola"}]}`)
	if rec.Code != 200 {
		t.Fatalf("valid options: %d %s", rec.Code, rec.Body)
	}
	req := fake.reqs[0]
	if req.Sampler.Temperature != 0 || req.Sampler.Seed != 42 || req.MaxTokens != 17 ||
		len(req.Stop) != 1 || req.Stop[0] != "FIN" {
		t.Fatalf("options not passed through: %+v", req)
	}
	// Ollama nested options + num_predict=-1.
	rec = serveReq(mux, http.MethodPost, "/api/generate",
		`{"model":"qwen2.5:0.5b","stream":false,"prompt":"hola","options":{"temperature":0.5,"num_predict":-1,"num_ctx":4096,"seed":7}}`)
	if rec.Code != 200 {
		t.Fatalf("ollama options: %d %s", rec.Code, rec.Body)
	}
	req = fake.reqs[1]
	if req.Sampler.Temperature != 0.5 || req.NumCtx != 4096 || req.MaxTokens <= 4096 {
		t.Fatalf("ollama options not passed: %+v", req)
	}
}

func TestServeStreamErrorShapes(t *testing.T) {
	cliTestEnv(t)
	// DSH keepalive commits headers + first empty chunk immediately,
	// so even an early engine error is a protocol error frame.
	fake := &scriptedBackend{err: fmt.Errorf("boom")}
	rec := serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","stream":true,"messages":[{"role":"user","content":"hola"}]}`)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"role":"assistant"`) ||
		!strings.Contains(rec.Body.String(), "generation_failed") {
		t.Fatalf("pre-stream error: %d %s", rec.Code, rec.Body)
	}
	// Error after deltas: SSE error frame, then [DONE].
	fake = &scriptedBackend{replies: []string{"parcial "}, err: fmt.Errorf("boom")}
	rec = serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","stream":true,"messages":[{"role":"user","content":"hola"}]}`)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"error"`) ||
		!strings.HasSuffix(strings.TrimSpace(rec.Body.String()), "data: [DONE]") {
		t.Fatalf("mid-stream error: %d %s", rec.Code, rec.Body)
	}
}

func TestServeVersionModelByIDCORS(t *testing.T) {
	cliTestEnv(t)
	mux := newServeMuxBackend(&scriptedBackend{})
	if rec := serveReq(mux, http.MethodGet, "/api/version", ""); rec.Code != 200 ||
		!strings.Contains(rec.Body.String(), buildVersion()) {
		t.Fatalf("version: %d %s", rec.Code, rec.Body)
	}
	if rec := serveReq(mux, http.MethodGet, "/v1/models/qwen2.5:0.5b", ""); rec.Code != 200 {
		t.Fatalf("model by id: %d %s", rec.Code, rec.Body)
	}
	if rec := serveReq(mux, http.MethodGet, "/v1/models/no-existe", ""); rec.Code != 404 {
		t.Fatalf("unknown model by id: %d", rec.Code)
	}
	// Browser preflight from a loopback web UI: allowed, reflected.
	// (Full origin/host/PNA/SSRF policy: serve_security_test.go.)
	req := httptest.NewRequest(http.MethodOptions, "/v1/chat/completions", nil)
	req.Host = "127.0.0.1:11434"
	req.Header.Set("Origin", "http://localhost:3000")
	req.Header.Set("Access-Control-Request-Method", "POST")
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)
	if rec.Code != 204 || rec.Header().Get("Access-Control-Allow-Origin") != "http://localhost:3000" {
		t.Fatalf("CORS preflight: %d %q", rec.Code, rec.Header().Get("Access-Control-Allow-Origin"))
	}
}

func TestStopFilterAndThinkParser(t *testing.T) {
	f := newStopFilter([]string{"FIN", "STOP"})
	if got := f.push("hola FI"); got != "hola " {
		t.Fatalf("holdback: %q", got)
	}
	if got := f.push("N y mas"); got != "" || !f.stopped {
		t.Fatalf("stop truncation: %q stopped=%v", got, f.stopped)
	}
	f = newStopFilter([]string{"FIN"})
	if got := f.push("sin parada FI") + f.flush(); got != "sin parada FI" {
		t.Fatalf("flush: %q", got)
	}

	p := &thinkStreamParser{}
	var thinking, content string
	for _, chunk := range []string{"<thi", "nk>pen", "sando</thi", "nk>Hola"} {
		for _, d := range p.push(chunk) {
			thinking += d.Thinking
			content += d.Content
		}
	}
	for _, d := range p.flush() {
		thinking += d.Thinking
		content += d.Content
	}
	if thinking != "pensando" || content != "Hola" {
		t.Fatalf("thinking=%q content=%q", thinking, content)
	}

	for raw, want := range map[string]int64{`0`: 0, `-1`: -1, `30`: 30, `"5m"`: 300, `"30s"`: 30} {
		got, err := parseKeepAlive(json.RawMessage(raw))
		if err != nil || got == nil || *got != want {
			t.Fatalf("parseKeepAlive(%s)=%v err=%v want %d", raw, got, err, want)
		}
	}
	if _, err := parseKeepAlive(json.RawMessage(`"banana"`)); err == nil {
		t.Fatal("bad keep_alive accepted")
	}
}

// blockingBackend holds generation open until released, for queue
// and concurrency tests.
type blockingBackend struct {
	started chan struct{}
	release chan struct{}
	once    sync.Once
	mu      sync.Mutex
	loads   int
	unloads int
}

func (b *blockingBackend) Load(context.Context, Model) error {
	b.mu.Lock()
	b.loads++
	b.mu.Unlock()
	return nil
}
func (b *blockingBackend) Unload(Model) {
	b.mu.Lock()
	b.unloads++
	b.mu.Unlock()
}
func (b *blockingBackend) Generate(ctx context.Context, _ serveGenRequest, _ func(string) error) (serveGenResult, error) {
	b.once.Do(func() { close(b.started) })
	select {
	case <-b.release:
		return serveGenResult{Text: "ok", FinishReason: "stop"}, nil
	case <-ctx.Done():
		return serveGenResult{}, ctx.Err()
	}
}

func TestServeQueueFull429AndQueuedCancel(t *testing.T) {
	cliTestEnv(t)
	fake := &blockingBackend{started: make(chan struct{}), release: make(chan struct{})}
	s := &serveMux{backend: fake, loaded: map[string]*loadedModel{},
		defaultKeep: 300, heartbeat: 0, now: time.Now, maxQueue: 1}
	mux := s.handler()
	body := `{"model":"qwen2.5:0.5b","messages":[{"role":"user","content":"hola"}]}`
	first := make(chan int, 1)
	go func() { first <- serveReq(mux, http.MethodPost, "/v1/chat/completions", body).Code }()
	<-fake.started // engine busy

	// Second request queues; cancelling it must free the queue slot
	// without waiting for the running turn.
	ctx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)).WithContext(ctx)
	second := make(chan struct{})
	go func() { mux.ServeHTTP(httptest.NewRecorder(), req); close(second) }()
	deadline := time.Now().Add(2 * time.Second)
	for {
		s.queueMu.Lock()
		q := s.queued
		s.queueMu.Unlock()
		if q >= 1 || time.Now().After(deadline) {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	// Third request: queue full -> actionable 429, not a hang.
	rec := serveReq(mux, http.MethodPost, "/v1/chat/completions", body)
	if rec.Code != http.StatusTooManyRequests || !strings.Contains(rec.Body.String(), "rate_limit_exceeded") ||
		rec.Header().Get("Retry-After") == "" {
		t.Fatalf("queue full: %d %s", rec.Code, rec.Body)
	}
	cancel()
	select {
	case <-second:
	case <-time.After(2 * time.Second):
		t.Fatal("queued request did not leave on client cancel")
	}
	close(fake.release)
	if code := <-first; code != 200 {
		t.Fatalf("first request code=%d", code)
	}
}

func TestServeConcurrentLoadDedupedAndStaleExpireIgnored(t *testing.T) {
	cliTestEnv(t)
	fake := &scriptedBackend{replies: []string{"hola"}}
	mux := newServeMuxBackend(fake)
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			serveReq(mux, http.MethodPost, "/api/generate", `{"model":"qwen2.5:0.5b","keep_alive":"5m"}`)
		}()
	}
	wg.Wait()
	fake.mu.Lock()
	loads := fake.loads
	fake.mu.Unlock()
	if loads != 1 {
		t.Fatalf("concurrent load-only loads=%d, want 1 shared Load", loads)
	}
	// A stale timer callback (deadline before the current expiry,
	// e.g. keep_alive was extended while it waited) must not unload.
	s := &serveMux{backend: fake, loaded: map[string]*loadedModel{},
		defaultKeep: 300, heartbeat: 0, now: time.Now}
	_ = s.handler()
	m, err := resolve("qwen2.5:0.5b")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.acquire(context.Background(), m, nil); err != nil {
		t.Fatal(err)
	}
	s.release(m)
	s.expire(m.Name, time.Now().Add(-time.Hour))
	if !s.isLoaded(m.Name) || fake.unloadCount() != 0 {
		t.Fatal("stale expire unloaded a model with extended keep_alive")
	}
	s.expire(m.Name, time.Now().Add(time.Hour))
	if s.isLoaded(m.Name) || fake.unloadCount() != 1 {
		t.Fatal("real expire did not unload")
	}
}

func TestServeEmbeddingsFeatureHashing(t *testing.T) {
	cliTestEnv(t)
	mux := newServeMuxBackend(&scriptedBackend{})
	// Default (no env): hashing must NOT answer for a backend
	// with no model embedding path — 422, no vector space header
	// claiming a space, opt-in named in the error.
	t.Setenv("LIGHTLLAMA_EMBEDDINGS", "")
	if rec := serveReq(mux, http.MethodPost, "/v1/embeddings",
		`{"model":"qwen2.5:0.5b","input":"hola"}`); rec.Code != http.StatusUnprocessableEntity ||
		!strings.Contains(rec.Body.String(), "LIGHTLLAMA_EMBEDDINGS=hashing") {
		t.Fatalf("default embed must not hash: %d %s", rec.Code, rec.Body)
	}
	// Explicit opt-in: lexical hashing answers, labelled.
	t.Setenv("LIGHTLLAMA_EMBEDDINGS", "hashing")
	rec := serveReq(mux, http.MethodPost, "/v1/embeddings",
		`{"model":"qwen2.5:0.5b","dimensions":64,"input":["el gato duerme en casa","el gato duerme en el tejado","bolsa valores mercado financiero"]}`)
	if rec.Code != 200 {
		t.Fatalf("embed: %d %s", rec.Code, rec.Body)
	}
	if rec.Header().Get("X-LightLlama-Embedding") != "feature-hashing" {
		t.Fatalf("embedding honesty header missing: %v", rec.Header())
	}
	var resp struct {
		Data []struct {
			Embedding []float64 `json:"embedding"`
		} `json:"data"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if len(resp.Data) != 3 || len(resp.Data[0].Embedding) != 64 {
		t.Fatalf("dimensions not honoured: %s", rec.Body)
	}
	cosine := func(a, b []float64) float64 {
		dot, na, nb := 0.0, 0.0, 0.0
		for i := range a {
			dot += a[i] * b[i]
			na += a[i] * a[i]
			nb += b[i] * b[i]
		}
		if math.Abs(math.Sqrt(na)-1) > 1e-9 {
			t.Fatalf("vector not L2-normalised: norm=%v", math.Sqrt(na))
		}
		return dot / (math.Sqrt(na) * math.Sqrt(nb))
	}
	similar := cosine(resp.Data[0].Embedding, resp.Data[1].Embedding)
	dissimilar := cosine(resp.Data[0].Embedding, resp.Data[2].Embedding)
	if similar <= dissimilar {
		t.Fatalf("lexically similar texts not closer: similar=%v dissimilar=%v", similar, dissimilar)
	}
	for _, body := range []string{
		`{"model":"qwen2.5:0.5b","dimensions":0,"input":"hola"}`,
		`{"model":"qwen2.5:0.5b","dimensions":99999,"input":"hola"}`,
		`{"model":"qwen2.5:0.5b","input":"   "}`,
	} {
		if rec := serveReq(mux, http.MethodPost, "/v1/embeddings", body); rec.Code != 400 {
			t.Fatalf("embed %s -> %d, want 400", body, rec.Code)
		}
	}
	// Default dimensionality is stable and documented in code.
	rec = serveReq(mux, http.MethodPost, "/api/embed", `{"model":"qwen2.5:0.5b","input":"hola"}`)
	if !strings.Contains(rec.Body.String(), `"embeddings"`) {
		t.Fatalf("ollama embed shape: %s", rec.Body)
	}
	var def struct {
		Embeddings [][]float64 `json:"embeddings"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &def); err != nil || len(def.Embeddings[0]) != defaultEmbeddingDims {
		t.Fatalf("default dims: err=%v body=%.200s", err, rec.Body)
	}
}

func TestServeLegacyAndInvalidAgentFieldsRejected(t *testing.T) {
	cliTestEnv(t)
	fake := &scriptedBackend{replies: []string{"ok"}}
	mux := newServeMuxBackend(fake)
	for _, body := range []string{
		`{"model":"qwen2.5:0.5b","functions":[{"name":"f"}],"messages":[{"role":"user","content":"hola"}]}`,
		`{"model":"qwen2.5:0.5b","function_call":{"name":"f"},"messages":[{"role":"user","content":"hola"}]}`,
		`{"model":"qwen2.5:0.5b","logit_bias":{"1":5},"messages":[{"role":"user","content":"hola"}]}`,
		`{"model":"qwen2.5:0.5b","modalities":["text","audio"],"messages":[{"role":"user","content":"hola"}]}`,
		`{"model":"qwen2.5:0.5b","options":{"mirostat":2},"messages":[{"role":"user","content":"hola"}]}`,
		`{"model":"qwen2.5:0.5b","tools":[{"type":"function","function":{"name":"bad name!","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"hola"}]}`,
		`{"model":"qwen2.5:0.5b","tools":[{"type":"function","function":{"name":"f","parameters":["not","object"]}}],"messages":[{"role":"user","content":"hola"}]}`,
		`{"model":"qwen2.5:0.5b","response_format":{"type":"json_schema","json_schema":{"name":"x","schema":"nope"}},"messages":[{"role":"user","content":"hola"}]}`,
	} {
		if rec := serveReq(mux, http.MethodPost, "/v1/chat/completions", body); rec.Code != 400 {
			t.Fatalf("%s -> %d %s, want 400", body, rec.Code, rec.Body)
		}
	}
	if fake.calls() != 0 {
		t.Fatal("generation ran for rejected agent fields")
	}
	// Dotted MCP-style tool names are accepted.
	rec := serveReq(mux, http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","tool_choice":"none","tools":[{"type":"function","function":{"name":"mcp.server.tool","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"hola"}]}`)
	if rec.Code != 200 {
		t.Fatalf("dotted tool name: %d %s", rec.Code, rec.Body)
	}
}

func TestServeParallelFalseNamedChoiceAndToolsPlusFormat(t *testing.T) {
	cliTestEnv(t)
	twoCalls := `<tool_call>{"name":"get_weather","arguments":{"city":"Valencia"}}</tool_call><tool_call>{"name":"get_weather","arguments":{"city":"Serra"}}</tool_call>`
	oneCall := `<tool_call>{"name":"get_weather","arguments":{"city":"Valencia"}}</tool_call>`
	// parallel_tool_calls=false: two calls -> repair -> one call.
	fake := &scriptedBackend{replies: []string{twoCalls, oneCall}}
	rec := serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","parallel_tool_calls":false,"tools":[`+weatherTool+`],"messages":[{"role":"user","content":"weather?"}]}`)
	if rec.Code != 200 || fake.calls() != 2 || strings.Count(rec.Body.String(), "get_weather") != 1 {
		t.Fatalf("parallel=false repair: %d calls=%d %s", rec.Code, fake.calls(), rec.Body)
	}
	if !strings.Contains(fake.reqs[0].Messages[0].Content, "at most ONE tool") {
		t.Fatalf("parallel=false not instructed: %s", fake.reqs[0].Messages[0].Content)
	}
	// Tools + response_format: a tool call is a valid turn.
	fake = &scriptedBackend{replies: []string{oneCall}}
	rec = serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","response_format":{"type":"json_object"},"tools":[`+weatherTool+`],"messages":[{"role":"user","content":"weather?"}]}`)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"finish_reason":"tool_calls"`) {
		t.Fatalf("tools+format: %d %s", rec.Code, rec.Body)
	}
	// json_object with an array reply -> repair -> object.
	fake = &scriptedBackend{replies: []string{`[1,2]`, `{"ok":true}`}}
	rec = serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","response_format":{"type":"json_object"},"messages":[{"role":"user","content":"json"}]}`)
	if rec.Code != 200 || fake.calls() != 2 {
		t.Fatalf("json_object repair: %d calls=%d %s", rec.Code, fake.calls(), rec.Body)
	}
}

func TestServeUnterminatedToolCallIsNotProse(t *testing.T) {
	cliTestEnv(t)
	fake := &scriptedBackend{replies: []string{
		`<tool_call>{"name":"get_weather","arguments":{"city":"Valen`,
		`<tool_call>{"name":"get_weather","arguments":{"city":"Valen`,
	}}
	rec := serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","tools":[`+weatherTool+`],"messages":[{"role":"user","content":"weather?"}]}`)
	if rec.Code != http.StatusBadGateway || !strings.Contains(rec.Body.String(), "unterminated") {
		t.Fatalf("unterminated tool call: %d %s", rec.Code, rec.Body)
	}
}

func TestServeBufferedThinkingStreamedOnce(t *testing.T) {
	cliTestEnv(t)
	fake := &scriptedBackend{replies: []string{`<think>pensando</think><tool_call>{"name":"get_weather","arguments":{"city":"Valencia"}}</tool_call>`}}
	rec := serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","stream":true,"tools":[`+weatherTool+`],"messages":[{"role":"user","content":"weather?"}]}`)
	body := rec.Body.String()
	if rec.Code != 200 || strings.Count(body, "pensando") != 1 ||
		!strings.Contains(body, `"tool_calls"`) || !strings.Contains(body, `"finish_reason":"tool_calls"`) {
		t.Fatalf("buffered stream thinking duplicated or missing:\n%s", body)
	}
}

func TestServeUnsupportedModelErrorActionable(t *testing.T) {
	cliTestEnv(t)
	fake := &scriptedBackend{err: fmt.Errorf("native architecture assembly: unsupported MLA layout")}
	rec := serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","messages":[{"role":"user","content":"hola"}]}`)
	if rec.Code != http.StatusUnprocessableEntity ||
		!strings.Contains(rec.Body.String(), "model_not_supported") ||
		!strings.Contains(rec.Body.String(), "lightllama analyze qwen2.5:0.5b") {
		t.Fatalf("unsupported model: %d %s", rec.Code, rec.Body)
	}
	// Show must not duplicate capabilities.
	rec = serveReq(newServeMuxBackend(&scriptedBackend{}), http.MethodPost, "/api/show", `{"model":"qwen2.5:0.5b"}`)
	var show struct {
		Capabilities []string `json:"capabilities"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &show); err != nil {
		t.Fatal(err)
	}
	seen := map[string]int{}
	for _, c := range show.Capabilities {
		seen[c]++
		if seen[c] > 1 {
			t.Fatalf("duplicate capability %q in %v", c, show.Capabilities)
		}
	}
}

func TestValidateJSONSchemaNotContainsPrefix(t *testing.T) {
	cases := []struct {
		schema, ok, bad string
	}{
		{`{"not":{"type":"string"}}`, `42`, `"x"`},
		{`{"type":"array","contains":{"type":"string"}}`, `[1,"a"]`, `[1,2]`},
		{`{"type":"array","prefixItems":[{"type":"string"}],"items":{"type":"integer"}}`, `["a",1,2]`, `["a","b"]`},
		{`{"type":"object","minProperties":2}`, `{"a":1,"b":2}`, `{"a":1}`},
	}
	for _, c := range cases {
		if err := validateJSONSchema(json.RawMessage(c.ok), json.RawMessage(c.schema)); err != nil {
			t.Fatalf("%s vs %s rejected: %v", c.ok, c.schema, err)
		}
		if err := validateJSONSchema(json.RawMessage(c.bad), json.RawMessage(c.schema)); err == nil {
			t.Fatalf("%s vs %s accepted", c.bad, c.schema)
		}
	}
}

func TestNativeRoutingUsesLegacy(t *testing.T) {
	cliTestEnv(t)
	t.Setenv("LIGHTLLAMA_FALLBACK", "")
	t.Setenv("COLI_BIN", "")
	t.Setenv("COLI_MODEL", "")
	t.Setenv("COLI_MODEL_NAME", "")
	auto := &nativeServeBackend{engine: "auto"}
	small := Model{Name: "small", Kind: "dense", SizeGB: 0.5, Runnable: true}
	moe := Model{Name: "huge-moe", Kind: "moe", SizeGB: 400}
	if !auto.usesLegacy(serveGenRequest{Model: small}) {
		t.Fatal("plain chat on small dense should use fast legacy path")
	}
	if auto.usesLegacy(serveGenRequest{Model: small, PreferNative: true}) {
		t.Fatal("tools/structured request on small dense must prefer native")
	}
	if auto.usesLegacy(serveGenRequest{Model: moe}) {
		t.Fatal("huge MoE must run native, never legacy")
	}
	// Colibri configured for a different model must not hijack this one.
	t.Setenv("COLI_BIN", "/bin/coli")
	t.Setenv("COLI_MODEL", "other.gguf")
	t.Setenv("COLI_MODEL_NAME", "someone-else")
	if auto.usesLegacy(serveGenRequest{Model: moe}) {
		t.Fatal("Colibri for another model hijacked huge MoE routing")
	}
	t.Setenv("COLI_MODEL_NAME", "huge-moe")
	if !auto.usesLegacy(serveGenRequest{Model: moe}) {
		t.Fatal("Colibri configured for this model should delegate")
	}
	if (&nativeServeBackend{engine: "native"}).usesLegacy(serveGenRequest{Model: small}) {
		t.Fatal("engine=native must never use legacy")
	}
	if !(&nativeServeBackend{engine: "llama"}).usesLegacy(serveGenRequest{Model: moe, PreferNative: true}) {
		t.Fatal("engine=llama is the explicit operator choice")
	}
}

func TestServeToolRepairsDisableThinkingAndRespectChoice(t *testing.T) {
	cliTestEnv(t)
	valid := `<tool_call>{"name":"get_weather","arguments":{"city":"Valencia"}}</tool_call>`
	fake := &scriptedBackend{replies: []string{
		"<think>pensando</think>",
		`<tool_call>{"name":"get_weather","arguments":{}}</tool_call>`,
		valid,
	}}
	rec := serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","tool_choice":"required","parallel_tool_calls":false,"tools":[`+weatherTool+`],"messages":[{"role":"user","content":"weather?"}]}`)
	if rec.Code != 200 || fake.calls() != 3 || !strings.Contains(rec.Body.String(),"get_weather") {
		t.Fatalf("bounded repair failed: status=%d calls=%d %s",rec.Code,fake.calls(),rec.Body)
	}
	for _, req := range fake.reqs[1:] {
		if req.Think != "off" || !strings.Contains(req.Messages[len(req.Messages)-1].Content,"parallel_tool_calls=false") {
			t.Fatalf("repair lost constraints: %+v",req)
		}
	}
	fake = &scriptedBackend{replies: []string{valid,"respuesta directa"}}
	rec = serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","tool_choice":"none","tools":[`+weatherTool+`],"messages":[{"role":"user","content":"hola"}]}`)
	if rec.Code != 200 || fake.calls() != 2 || !strings.Contains(rec.Body.String(),"respuesta directa") || strings.Contains(rec.Body.String(),"tool_calls") {
		t.Fatalf("tool_choice none not enforced: %d %s",rec.Code,rec.Body)
	}
}

func TestToolPayloadSurvivesReasoningAndAgentCleaning(t *testing.T) {
	raw := `<tool_call>{"name":"write_file","arguments":{"path":"example.html","content":"<think>literal</think></tool_call> You can call tools."}}</tool_call>`
	thinking, content := splitThinking("<think>plan</think>"+raw)
	if thinking != "plan" || content != raw || cleanAgentReply(content) != raw {
		t.Fatalf("tool data was altered: think=%q content=%q",thinking,content)
	}
}
