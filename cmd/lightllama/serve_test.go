package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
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
	// Error before any delta: real HTTP 500 even when streaming.
	fake := &scriptedBackend{err: fmt.Errorf("boom")}
	rec := serveReq(newServeMuxBackend(fake), http.MethodPost, "/v1/chat/completions",
		`{"model":"qwen2.5:0.5b","stream":true,"messages":[{"role":"user","content":"hola"}]}`)
	if rec.Code != 500 || !strings.Contains(rec.Body.String(), "generation_failed") {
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
		!strings.Contains(rec.Body.String(), version) {
		t.Fatalf("version: %d %s", rec.Code, rec.Body)
	}
	if rec := serveReq(mux, http.MethodGet, "/v1/models/qwen2.5:0.5b", ""); rec.Code != 200 {
		t.Fatalf("model by id: %d %s", rec.Code, rec.Body)
	}
	if rec := serveReq(mux, http.MethodGet, "/v1/models/no-existe", ""); rec.Code != 404 {
		t.Fatalf("unknown model by id: %d", rec.Code)
	}
	if rec := serveReq(mux, http.MethodOptions, "/v1/chat/completions", ""); rec.Code != 204 ||
		rec.Header().Get("Access-Control-Allow-Origin") == "" {
		t.Fatalf("CORS preflight: %d", rec.Code)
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
