package main

// serve: Ollama + OpenAI compatible APIs for DSH/OpenCode/agents.
//
// Generation is native (serve_native.go): the same engine as
// native-run, streamed token by token, for every model it can
// assemble — including the huge MoE aliases that `run` only maps.
// llama.cpp remains an explicit fallback (LIGHTLLAMA_SERVE_ENGINE).
//
// Compatibility surface beyond the basics:
//   - tools/tool_choice (OpenAI + Ollama shapes), tool results in
//     history, finish_reason=tool_calls (serve_tools.go)
//   - structured output: Ollama format ("json" or a JSON schema),
//     OpenAI response_format json_object/json_schema, validated
//   - keep_alive (seconds/duration/0/-1) with real load/unload of
//     the native session, /api/ps, load-only and unload requests
//   - sampling options (temperature/top_p/top_k/min_p/penalties/
//     seed/stop/max_tokens/num_predict/num_ctx), think/reasoning
//   - streaming heartbeat during long prefills so agent clients do
//     not time out while a cold MoE model is still fetching weights
//   - usage counts, durations, created_at, stream_options usage
//
// Errors are explicit: unsupported content (images/audio), n>1,
// logprobs, legacy context arrays and invalid option values are 400s
// naming the problem, never silently ignored generations.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// --- backend contract ---------------------------------------------------

type serveMessage struct {
	Role       string
	Content    string
	Name       string // tool/function name, when role=tool
	ToolCallID string
	ToolCalls  []serveToolCall
}

type serveGenRequest struct {
	Model    Model
	Mode     string // "chat" | "generate" | "completion"
	Messages []serveMessage
	Prompt   string // generate/completion
	System   string // generate
	Raw      bool   // no chat template
	Sampler  SamplerConfig
	// MaxTokens is the generation cap (context may cap it further).
	MaxTokens int
	Stop      []string
	NumCtx    int    // 0 = auto context plan
	Think     string // "" | "off" | "low" | "medium" | "high" | "xhigh"
}

type serveGenResult struct {
	Text             string // raw model text (may contain <think> tags)
	FinishReason     string // "stop" | "length"
	PromptTokens     int
	CompletionTokens int
	LoadDuration     time.Duration
	EvalDuration     time.Duration
}

// serveBackend generates text. emit receives raw text deltas as
// tokens are sampled; returning an error aborts generation.
// Load/Unload back keep_alive: Load prepares the model (native
// session assembly), Unload drops it.
type serveBackend interface {
	Generate(ctx context.Context, req serveGenRequest, emit func(string) error) (serveGenResult, error)
	Load(ctx context.Context, m Model) error
	Unload(m Model)
}

// legacyBackend adapts the old runModel signature (tests, and the
// llama.cpp/Colibri path). It cannot stream tokens or honour
// sampling options; the answer is chunked after the fact and stop
// sequences are applied by truncation.
type legacyBackend struct{ run serveRunner }

func (b legacyBackend) Load(context.Context, Model) error { return nil }
func (b legacyBackend) Unload(Model)                      {}

func (b legacyBackend) Generate(_ context.Context, req serveGenRequest, emit func(string) error) (serveGenResult, error) {
	prompt := req.Prompt
	if len(req.Messages) > 0 {
		parts := make([]string, 0, len(req.Messages))
		for _, msg := range req.Messages {
			parts = append(parts, msg.Role+": "+msg.Content)
		}
		prompt = strings.Join(parts, "\n")
	} else if req.System != "" && !req.Raw {
		prompt = req.System + "\n\n" + prompt
	}
	start := time.Now()
	answer, err := b.run(req.Model, prompt)
	if err != nil {
		return serveGenResult{}, err
	}
	finish := "stop"
	for _, s := range req.Stop {
		if s != "" {
			if i := strings.Index(answer, s); i >= 0 {
				answer = answer[:i]
			}
		}
	}
	if emit != nil {
		for _, chunk := range splitStreamChunks(answer) {
			if err := emit(chunk); err != nil {
				return serveGenResult{Text: answer, FinishReason: finish}, err
			}
		}
	}
	return serveGenResult{
		Text: answer, FinishReason: finish,
		PromptTokens: estimateTokens(prompt), CompletionTokens: estimateTokens(answer),
		EvalDuration: time.Since(start),
	}, nil
}

// --- keep-alive / loaded-model registry ---------------------------------

type loadedModel struct {
	model     Model
	expiresAt time.Time
	forever   bool
	busy      int
	expired   bool // timer fired while busy; unload when idle
	timer     *time.Timer
	keepSecs  int64
}

type serveMux struct {
	backend     serveBackend
	runMu       sync.Mutex // serialize generation (one engine)
	mu          sync.Mutex
	loaded      map[string]*loadedModel
	defaultKeep int64 // seconds; -1 forever, 0 unload immediately
	heartbeat   time.Duration
	now         func() time.Time
}

func newServeMuxBackend(backend serveBackend) http.Handler {
	s := &serveMux{
		backend:     backend,
		loaded:      map[string]*loadedModel{},
		defaultKeep: defaultKeepAliveSeconds(),
		heartbeat:   streamHeartbeat(),
		now:         time.Now,
	}
	return s.handler()
}

func (s *serveMux) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/", s.root)
	mux.HandleFunc("/api/tags", s.tags)
	mux.HandleFunc("/api/version", s.version)
	mux.HandleFunc("/api/ps", s.ps)
	mux.HandleFunc("/api/show", s.show)
	mux.HandleFunc("/v1/models", s.models)
	mux.HandleFunc("/v1/models/", s.modelByID)
	mux.HandleFunc("/api/embed", s.embed)
	mux.HandleFunc("/api/embeddings", s.embed)
	mux.HandleFunc("/v1/embeddings", s.embed)
	for _, path := range []string{"/api/generate", "/api/chat", "/v1/chat/completions", "/v1/completions"} {
		mux.HandleFunc(path, s.generate)
	}
	return corsMiddleware(mux)
}

// newServeMux keeps the old testable signature (fake runner).
func newServeMux(run serveRunner) http.Handler {
	return newServeMuxBackend(legacyBackend{run: run})
}

func defaultKeepAliveSeconds() int64 {
	for _, env := range []string{"LIGHTLLAMA_KEEP_ALIVE", "OLLAMA_KEEP_ALIVE"} {
		if v := os.Getenv(env); v != "" {
			if n, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64); err == nil {
				return n
			}
			if d, err := parseDurationLoose(v); err == nil {
				return int64(d.Seconds())
			}
		}
	}
	return 300 // Ollama's 5m default
}

func parseDurationLoose(s string) (time.Duration, error) {
	return time.ParseDuration(strings.TrimSpace(s))
}

// streamHeartbeat: SSE comments / empty NDJSON chunks while a cold
// prefill runs for minutes, so agent HTTP clients stay connected.
func streamHeartbeat() time.Duration {
	if v := os.Getenv("LIGHTLLAMA_STREAM_KEEPALIVE_MS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			return time.Duration(n) * time.Millisecond
		}
	}
	return 5 * time.Second
}

func corsMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		origin := r.Header.Get("Origin")
		if origin == "" {
			origin = "*"
		}
		w.Header().Set("Access-Control-Allow-Origin", origin)
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
		headers := r.Header.Get("Access-Control-Request-Headers")
		if headers == "" {
			headers = "Authorization, Content-Type"
		}
		w.Header().Set("Access-Control-Allow-Headers", headers)
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

// acquire marks the model busy, loading it first if needed, and
// applies the keep_alive policy. Caller must call release.
func (s *serveMux) acquire(ctx context.Context, m Model, keepAlive *int64) (loadDuration time.Duration, err error) {
	s.mu.Lock()
	entry, ok := s.loaded[m.Name]
	if ok {
		entry.busy++
		entry.expired = false
		s.applyKeepAliveLocked(entry, keepAlive)
		s.mu.Unlock()
		return 0, nil
	}
	s.mu.Unlock()
	start := time.Now()
	if err := s.backend.Load(ctx, m); err != nil {
		return 0, err
	}
	loadDuration = time.Since(start)
	s.mu.Lock()
	defer s.mu.Unlock()
	if entry, ok = s.loaded[m.Name]; ok { // loaded concurrently
		entry.busy++
		entry.expired = false
		s.applyKeepAliveLocked(entry, keepAlive)
		return loadDuration, nil
	}
	entry = &loadedModel{model: m, busy: 1}
	s.loaded[m.Name] = entry
	s.applyKeepAliveLocked(entry, keepAlive)
	return loadDuration, nil
}

func (s *serveMux) applyKeepAliveLocked(entry *loadedModel, keepAlive *int64) {
	secs := s.defaultKeep
	if keepAlive != nil {
		secs = *keepAlive
	}
	entry.keepSecs = secs
	if entry.timer != nil {
		entry.timer.Stop()
		entry.timer = nil
	}
	switch {
	case secs < 0:
		entry.forever = true
		entry.expiresAt = time.Time{}
	case secs == 0:
		// Unload as soon as this request releases the model.
		entry.forever = false
		entry.expiresAt = s.now()
		entry.expired = true
	default:
		entry.forever = false
		entry.expiresAt = s.now().Add(time.Duration(secs) * time.Second)
		name := entry.model.Name
		entry.timer = time.AfterFunc(time.Duration(secs)*time.Second, func() { s.expire(name) })
	}
}

func (s *serveMux) expire(name string) {
	s.mu.Lock()
	entry, ok := s.loaded[name]
	if !ok {
		s.mu.Unlock()
		return
	}
	if entry.busy > 0 {
		entry.expired = true
		s.mu.Unlock()
		return
	}
	delete(s.loaded, name)
	model := entry.model
	s.mu.Unlock()
	s.backend.Unload(model)
}

func (s *serveMux) release(m Model) {
	s.mu.Lock()
	entry, ok := s.loaded[m.Name]
	if !ok {
		s.mu.Unlock()
		return
	}
	entry.busy--
	if entry.busy <= 0 && !entry.expired && !entry.forever && entry.keepSecs > 0 {
		// keep_alive counts from last use, not request start.
		s.applyKeepAliveLocked(entry, &entry.keepSecs)
	}
	unload := entry.busy <= 0 && entry.expired
	if unload {
		if entry.timer != nil {
			entry.timer.Stop()
		}
		delete(s.loaded, m.Name)
	}
	s.mu.Unlock()
	if unload {
		s.backend.Unload(m)
	}
}

// unloadNow drops a model immediately (keep_alive=0 load-only
// request, Ollama's unload idiom). Reports whether it was loaded.
func (s *serveMux) unloadNow(m Model) bool {
	s.mu.Lock()
	entry, ok := s.loaded[m.Name]
	if ok && entry.busy <= 0 {
		if entry.timer != nil {
			entry.timer.Stop()
		}
		delete(s.loaded, m.Name)
	} else if ok {
		entry.expired = true
		ok = false
	}
	s.mu.Unlock()
	if ok {
		s.backend.Unload(m)
	}
	return ok
}

func (s *serveMux) loadedModels() []*loadedModel {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]*loadedModel, 0, len(s.loaded))
	for _, e := range s.loaded {
		cp := *e
		out = append(out, &cp)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].model.Name < out[j].model.Name })
	return out
}

// --- simple endpoints ---------------------------------------------------

func (s *serveMux) root(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		writeAPIError(w, r, http.StatusNotFound, "not_found", "unknown endpoint "+r.URL.Path)
		return
	}
	if !requireMethod(w, r, http.MethodGet, http.MethodHead) {
		return
	}
	writeJSON(w, map[string]any{"status": "LightLlama is running"})
}

func (s *serveMux) tags(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet, http.MethodHead) {
		return
	}
	models := []map[string]any{}
	for _, m := range serveModels() {
		models = append(models, map[string]any{
			"name": m.Name, "model": m.Name, "size": int64(m.SizeGB * 1e9),
			"digest": "", "modified_at": time.Time{}.Format(time.RFC3339),
			"capabilities": modelCapabilities(m),
			"details":      map[string]any{"format": "gguf", "family": m.Architecture, "parameter_size": "", "quantization_level": quantizationOf(m.File)},
		})
	}
	writeJSON(w, map[string]any{"models": models})
}

func (s *serveMux) version(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet, http.MethodHead) {
		return
	}
	writeJSON(w, map[string]any{"version": version})
}

// ps lists models currently loaded (keep_alive), Ollama-shaped.
func (s *serveMux) ps(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet, http.MethodHead) {
		return
	}
	models := []map[string]any{}
	for _, e := range s.loadedModels() {
		expires := ""
		if !e.forever && !e.expiresAt.IsZero() {
			expires = e.expiresAt.UTC().Format(time.RFC3339Nano)
		}
		models = append(models, map[string]any{
			"name": e.model.Name, "model": e.model.Name,
			"size": int64(e.model.SizeGB * 1e9), "digest": "",
			"details": map[string]any{"format": "gguf", "family": e.model.Architecture,
				"parameter_size": "", "quantization_level": quantizationOf(e.model.File)},
			"expires_at": expires, "size_vram": 0,
		})
	}
	writeJSON(w, map[string]any{"models": models})
}

func (s *serveMux) show(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	var payload struct {
		Model string `json:"model"`
		Name  string `json:"name"`
	}
	if !decodeJSONBody(w, r, &payload) {
		return
	}
	name := payload.Model
	if name == "" {
		name = payload.Name
	}
	if name == "" {
		writeAPIError(w, r, http.StatusBadRequest, "invalid_request", "model required")
		return
	}
	m, err := resolve(name)
	if err != nil {
		writeAPIError(w, r, http.StatusNotFound, "model_not_found", err.Error())
		return
	}
	// Catalog capabilities (catalog.go) are the honest base: an
	// unpulled generic GGUF claims no generation. The serve layer adds
	// tools/thinking only for models that can actually complete.
	caps := modelCapabilities(m)
	for _, c := range caps {
		if c == "completion" {
			caps = append(caps, "tools", "thinking")
			break
		}
	}
	out := showModel(m)
	out["capabilities"] = caps
	out["model_info"] = map[string]any{
		"general.architecture": m.Architecture,
		"lightllama.repo":      m.Repo, "lightllama.file": m.File,
		"lightllama.kind": m.Kind, "lightllama.runnable": m.Runnable,
	}
	writeJSON(w, out)
}

func (s *serveMux) models(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet, http.MethodHead) {
		return
	}
	data := []map[string]any{}
	for _, m := range serveModels() {
		data = append(data, map[string]any{"id": m.Name, "object": "model", "created": 0, "owned_by": "lightllama"})
	}
	writeJSON(w, map[string]any{"object": "list", "data": data})
}

func (s *serveMux) modelByID(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet, http.MethodHead) {
		return
	}
	id := strings.TrimPrefix(r.URL.Path, "/v1/models/")
	m, err := resolve(id)
	if err != nil {
		writeAPIError(w, r, http.StatusNotFound, "model_not_found", err.Error())
		return
	}
	writeJSON(w, map[string]any{"id": m.Name, "object": "model", "created": 0, "owned_by": "lightllama"})
}

func (s *serveMux) embed(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	var payload struct {
		Model          string           `json:"model"`
		Input          flexibleTextList `json:"input"`
		Prompt         string           `json:"prompt"`
		EncodingFormat string           `json:"encoding_format"`
		Dimensions     *int             `json:"dimensions"`
	}
	if !decodeJSONBody(w, r, &payload) {
		return
	}
	if payload.EncodingFormat != "" && payload.EncodingFormat != "float" {
		writeAPIError(w, r, http.StatusBadRequest, "invalid_request",
			"encoding_format "+strconv.Quote(payload.EncodingFormat)+" not supported, want \"float\"")
		return
	}
	if payload.Model == "" {
		payload.Model = "qwen2.5:0.5b"
	}
	m, err := resolve(payload.Model)
	if err != nil {
		writeAPIError(w, r, http.StatusNotFound, "model_not_found", err.Error())
		return
	}
	inputs := []string(payload.Input)
	if len(inputs) == 0 && payload.Prompt != "" {
		inputs = []string{payload.Prompt}
	}
	if len(inputs) == 0 {
		writeAPIError(w, r, http.StatusBadRequest, "invalid_request", "input or prompt required")
		return
	}
	embeddings := make([][]float64, len(inputs))
	data := make([]map[string]any, len(inputs))
	promptTokens := 0
	for i, in := range inputs {
		if in == "" {
			writeAPIError(w, r, http.StatusBadRequest, "invalid_request", "input must not be empty")
			return
		}
		promptTokens += estimateTokens(in)
		embeddings[i] = embedding(in)
		data[i] = map[string]any{"object": "embedding", "index": i, "embedding": embeddings[i]}
	}
	writeJSON(w, map[string]any{
		"model": m.Name, "object": "list", "embeddings": embeddings,
		"embedding": embeddings[0], "data": data,
		"usage": map[string]any{"prompt_tokens": promptTokens, "total_tokens": promptTokens},
	})
}

// --- generation request parsing -----------------------------------------

type rawToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function *struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	} `json:"function"`
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
}

type rawMessage struct {
	Role       string          `json:"role"`
	Content    json.RawMessage `json:"content"`
	Name       string          `json:"name"`
	ToolCallID string          `json:"tool_call_id"`
	ToolCalls  []rawToolCall   `json:"tool_calls"`
	Images     []string        `json:"images"`
}

type rawTool struct {
	Type     string `json:"type"`
	Function *struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
	} `json:"function"`
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
}

type ollamaOptions struct {
	Temperature      *float64        `json:"temperature"`
	TopP             *float64        `json:"top_p"`
	TopK             *int            `json:"top_k"`
	MinP             *float64        `json:"min_p"`
	RepeatPenalty    *float64        `json:"repeat_penalty"`
	RepeatLastN      *int            `json:"repeat_last_n"`
	PresencePenalty  *float64        `json:"presence_penalty"`
	FrequencyPenalty *float64        `json:"frequency_penalty"`
	Seed             *int64          `json:"seed"`
	NumPredict       *int            `json:"num_predict"`
	NumCtx           *int            `json:"num_ctx"`
	Stop             json.RawMessage `json:"stop"`
}

type genPayload struct {
	Model    string       `json:"model"`
	Prompt   flexibleText `json:"prompt"`
	Suffix   string       `json:"suffix"`
	System   string       `json:"system"`
	Template string       `json:"template"`
	Raw      bool         `json:"raw"`
	Stream   *bool        `json:"stream"`
	Messages []rawMessage `json:"messages"`
	Tools    []rawTool    `json:"tools"`

	ToolChoice     json.RawMessage `json:"tool_choice"`
	Format         json.RawMessage `json:"format"` // Ollama: "json" | schema object
	ResponseFormat *struct {
		Type       string `json:"type"`
		JSONSchema *struct {
			Name   string          `json:"name"`
			Schema json.RawMessage `json:"schema"`
			Strict bool            `json:"strict"`
		} `json:"json_schema"`
	} `json:"response_format"`
	Options   *ollamaOptions  `json:"options"`
	KeepAlive json.RawMessage `json:"keep_alive"`
	Think     json.RawMessage `json:"think"` // Ollama: bool | "low"|"medium"|"high"
	Context   []int           `json:"context"`

	// OpenAI sampling fields (also accepted on Ollama endpoints).
	Temperature         *float64        `json:"temperature"`
	TopP                *float64        `json:"top_p"`
	TopK                *int            `json:"top_k"`
	MinP                *float64        `json:"min_p"`
	RepeatPenalty       *float64        `json:"repeat_penalty"`
	PresencePenalty     *float64        `json:"presence_penalty"`
	FrequencyPenalty    *float64        `json:"frequency_penalty"`
	Seed                *int64          `json:"seed"`
	MaxTokens           *int            `json:"max_tokens"`
	MaxCompletionTokens *int            `json:"max_completion_tokens"`
	Stop                json.RawMessage `json:"stop"`
	N                   *int            `json:"n"`
	Logprobs            *bool           `json:"logprobs"`
	TopLogprobs         *int            `json:"top_logprobs"`
	ReasoningEffort     string          `json:"reasoning_effort"`
	ParallelToolCalls   *bool           `json:"parallel_tool_calls"`
	StreamOptions       *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
}

// parsedGen is the validated, API-neutral generation request.
type parsedGen struct {
	req          serveGenRequest
	stream       bool
	includeUsage bool
	tools        []serveTool
	toolChoice   string // "auto" | "none" | "required" | tool name
	format       *serveFormat
	keepAlive    *int64
	loadOnly     bool
}

func badRequest(w http.ResponseWriter, r *http.Request, format string, args ...any) {
	writeAPIError(w, r, http.StatusBadRequest, "invalid_request", fmt.Sprintf(format, args...))
}

// parseContent accepts a string or OpenAI content parts. Non-text
// parts (images/audio/files) are an explicit error, not dropped.
func parseContent(raw json.RawMessage) (string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "", nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s, nil
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", fmt.Errorf("content must be a string or an array of content parts")
	}
	var texts []string
	for _, p := range parts {
		switch p.Type {
		case "text", "input_text", "output_text", "refusal", "":
			if p.Text != "" {
				texts = append(texts, p.Text)
			}
		default:
			return "", fmt.Errorf("content part type %q not supported (text only; no vision/audio models here)", p.Type)
		}
	}
	return strings.Join(texts, "\n"), nil
}

func parseStop(raw json.RawMessage) ([]string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		if s == "" {
			return nil, nil
		}
		return []string{s}, nil
	}
	var arr []string
	if json.Unmarshal(raw, &arr) == nil {
		return arr, nil
	}
	return nil, fmt.Errorf("stop must be a string or an array of strings")
}

func parseThink(raw json.RawMessage, reasoningEffort string) (string, error) {
	if reasoningEffort != "" {
		switch reasoningEffort {
		case "none", "minimal", "low", "medium", "high", "xhigh", "max":
			if reasoningEffort == "none" || reasoningEffort == "minimal" {
				return "off", nil
			}
			if reasoningEffort == "max" {
				return "xhigh", nil
			}
			return reasoningEffort, nil
		}
		return "", fmt.Errorf("reasoning_effort %q not in none/minimal/low/medium/high/xhigh/max", reasoningEffort)
	}
	if len(raw) == 0 || string(raw) == "null" {
		return "", nil
	}
	var b bool
	if json.Unmarshal(raw, &b) == nil {
		if b {
			return "medium", nil
		}
		return "off", nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		switch s {
		case "low", "medium", "high", "xhigh":
			return s, nil
		case "none", "off":
			return "off", nil
		}
	}
	return "", fmt.Errorf("think must be a boolean or \"low\"/\"medium\"/\"high\"")
}

func parseToolChoice(raw json.RawMessage, tools []serveTool) (string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "auto", nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		switch s {
		case "auto", "none", "required":
			return s, nil
		}
		return "", fmt.Errorf("tool_choice %q not in auto/none/required", s)
	}
	var obj struct {
		Type     string `json:"type"`
		Function *struct {
			Name string `json:"name"`
		} `json:"function"`
		Name string `json:"name"`
	}
	if err := json.Unmarshal(raw, &obj); err != nil {
		return "", fmt.Errorf("tool_choice must be a string or an object")
	}
	name := obj.Name
	if obj.Function != nil && obj.Function.Name != "" {
		name = obj.Function.Name
	}
	if name == "" {
		return "", fmt.Errorf("tool_choice object needs function.name")
	}
	for _, t := range tools {
		if t.Name == name {
			return name, nil
		}
	}
	return "", fmt.Errorf("tool_choice names unknown tool %q", name)
}

func parseFormat(p *genPayload) (*serveFormat, error) {
	if p.ResponseFormat != nil {
		switch p.ResponseFormat.Type {
		case "", "text":
			return nil, nil
		case "json_object":
			return &serveFormat{Kind: "json"}, nil
		case "json_schema":
			if p.ResponseFormat.JSONSchema == nil || len(p.ResponseFormat.JSONSchema.Schema) == 0 {
				return nil, fmt.Errorf("response_format.json_schema.schema required")
			}
			return &serveFormat{Kind: "schema", Name: p.ResponseFormat.JSONSchema.Name,
				Schema: p.ResponseFormat.JSONSchema.Schema, Strict: p.ResponseFormat.JSONSchema.Strict}, nil
		}
		return nil, fmt.Errorf("response_format.type %q not in text/json_object/json_schema", p.ResponseFormat.Type)
	}
	if len(p.Format) == 0 || string(p.Format) == "null" {
		return nil, nil
	}
	var s string
	if json.Unmarshal(p.Format, &s) == nil {
		if s == "json" {
			return &serveFormat{Kind: "json"}, nil
		}
		return nil, fmt.Errorf("format %q not supported, want \"json\" or a JSON schema object", s)
	}
	var obj map[string]any
	if json.Unmarshal(p.Format, &obj) == nil {
		return &serveFormat{Kind: "schema", Schema: p.Format}, nil
	}
	return nil, fmt.Errorf("format must be \"json\" or a JSON schema object")
}

// defaultMaxTokens: agents need room for tool arguments; context
// still caps generation. LIGHTLLAMA_SERVE_MAX_TOKENS overrides.
func defaultMaxTokens() int {
	if v := os.Getenv("LIGHTLLAMA_SERVE_MAX_TOKENS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	return 1024
}

// parseGenPayload validates one generation request for path. On
// failure it writes the API error and returns ok=false; generation
// never runs for an invalid request.
func (s *serveMux) parseGenPayload(w http.ResponseWriter, r *http.Request) (*parsedGen, bool) {
	var p genPayload
	if !decodeJSONBody(w, r, &p) {
		return nil, false
	}
	isOllama := strings.HasPrefix(r.URL.Path, "/api/")
	mode := "chat"
	switch r.URL.Path {
	case "/api/generate":
		mode = "generate"
	case "/v1/completions":
		mode = "completion"
	}
	if p.N != nil && *p.N != 1 {
		badRequest(w, r, "n=%d not supported, want 1", *p.N)
		return nil, false
	}
	if (p.Logprobs != nil && *p.Logprobs) || (p.TopLogprobs != nil && *p.TopLogprobs > 0) {
		badRequest(w, r, "logprobs not supported by the native engine yet")
		return nil, false
	}
	if len(p.Context) > 0 {
		badRequest(w, r, "legacy context token arrays not supported; send the full messages/prompt instead")
		return nil, false
	}
	if p.Template != "" {
		badRequest(w, r, "custom template not supported; the model's own chat template is used (raw=true for verbatim prompts)")
		return nil, false
	}
	if p.Suffix != "" {
		badRequest(w, r, "suffix (fill-in-the-middle) not supported")
		return nil, false
	}
	modelName := p.Model
	explicitModel := modelName != ""
	if modelName == "" {
		modelName = "qwen2.5:0.5b"
	}
	m, err := resolve(modelName)
	if err != nil {
		writeAPIError(w, r, http.StatusNotFound, "model_not_found", err.Error())
		return nil, false
	}
	keepAlive, err := parseKeepAlive(p.KeepAlive)
	if err != nil {
		badRequest(w, r, "%v", err)
		return nil, false
	}
	think, err := parseThink(p.Think, p.ReasoningEffort)
	if err != nil {
		badRequest(w, r, "%v", err)
		return nil, false
	}
	format, err := parseFormat(&p)
	if err != nil {
		badRequest(w, r, "%v", err)
		return nil, false
	}
	// Tools.
	var tools []serveTool
	seenTools := map[string]bool{}
	for _, rt := range p.Tools {
		tool := serveTool{Name: rt.Name, Description: rt.Description, Parameters: rt.Parameters}
		if rt.Function != nil {
			tool = serveTool{Name: rt.Function.Name, Description: rt.Function.Description, Parameters: rt.Function.Parameters}
		}
		if rt.Type != "" && rt.Type != "function" {
			badRequest(w, r, "tool type %q not supported, want \"function\"", rt.Type)
			return nil, false
		}
		if tool.Name == "" {
			badRequest(w, r, "each tool needs function.name")
			return nil, false
		}
		if seenTools[tool.Name] {
			badRequest(w, r, "duplicate tool %q", tool.Name)
			return nil, false
		}
		seenTools[tool.Name] = true
		if len(tool.Parameters) > 0 && !json.Valid(tool.Parameters) {
			badRequest(w, r, "tool %s parameters is not valid JSON", tool.Name)
			return nil, false
		}
		tools = append(tools, tool)
	}
	toolChoice, err := parseToolChoice(p.ToolChoice, tools)
	if err != nil {
		badRequest(w, r, "%v", err)
		return nil, false
	}
	if toolChoice != "auto" && toolChoice != "none" && len(tools) == 0 {
		badRequest(w, r, "tool_choice=%s but no tools provided", toolChoice)
		return nil, false
	}
	// Messages.
	var messages []serveMessage
	anyContent := false
	for _, rm := range p.Messages {
		if rm.Role == "" {
			badRequest(w, r, "each message needs a role")
			return nil, false
		}
		if len(rm.Images) > 0 {
			badRequest(w, r, "message images not supported (text only; no vision models here)")
			return nil, false
		}
		content, err := parseContent(rm.Content)
		if err != nil {
			badRequest(w, r, "%v", err)
			return nil, false
		}
		msg := serveMessage{Role: rm.Role, Content: content, Name: rm.Name, ToolCallID: rm.ToolCallID}
		switch rm.Role {
		case "system", "developer", "user", "assistant", "tool", "function":
		default:
			badRequest(w, r, "unsupported message role %q", rm.Role)
			return nil, false
		}
		if msg.Role == "function" {
			msg.Role = "tool"
		}
		for _, tc := range rm.ToolCalls {
			call := serveToolCall{ID: tc.ID, Name: tc.Name, Arguments: tc.Arguments}
			if tc.Function != nil {
				call.Name = tc.Function.Name
				call.Arguments = tc.Function.Arguments
			}
			if call.Name == "" {
				badRequest(w, r, "assistant tool_calls need function.name")
				return nil, false
			}
			args, err := normalizeArguments(call.Arguments)
			if err != nil {
				badRequest(w, r, "assistant tool_call %s: %v", call.Name, err)
				return nil, false
			}
			call.Arguments = args
			if call.ID == "" {
				call.ID = serveID("call_")
			}
			msg.ToolCalls = append(msg.ToolCalls, call)
		}
		if content != "" || len(msg.ToolCalls) > 0 {
			anyContent = true
		}
		messages = append(messages, msg)
	}
	prompt := string(p.Prompt)
	loadOnly := false
	if mode == "chat" {
		if len(messages) == 0 || !anyContent {
			if explicitModel && isOllama {
				loadOnly = true // Ollama load/unload idiom
			} else {
				badRequest(w, r, "messages with content required")
				return nil, false
			}
		}
	} else {
		if prompt == "" && len(messages) > 0 && anyContent {
			// Tolerate messages on generate/completions by flattening.
			parts := []string{}
			for _, msg := range messages {
				parts = append(parts, msg.Role+": "+msg.Content)
			}
			prompt = strings.Join(parts, "\n")
			messages = nil
		}
		if prompt == "" {
			if explicitModel && isOllama && mode == "generate" {
				loadOnly = true
			} else {
				badRequest(w, r, "prompt required")
				return nil, false
			}
		}
	}
	// Sampling: env/defaults, then Ollama options, then OpenAI fields.
	sampler := samplerFromEnv()
	seedSet := os.Getenv("LIGHTLLAMA_SEED") != ""
	maxTokens := defaultMaxTokens()
	numCtx := 0
	var stop []string
	applyFloat := func(dst *float64, v *float64) {
		if v != nil {
			*dst = *v
		}
	}
	applyInt := func(dst *int, v *int) {
		if v != nil {
			*dst = *v
		}
	}
	if p.Options != nil {
		o := p.Options
		applyFloat(&sampler.Temperature, o.Temperature)
		applyFloat(&sampler.TopP, o.TopP)
		applyInt(&sampler.TopK, o.TopK)
		applyFloat(&sampler.MinP, o.MinP)
		applyFloat(&sampler.RepeatPenalty, o.RepeatPenalty)
		applyInt(&sampler.RepeatLastN, o.RepeatLastN)
		applyFloat(&sampler.PresencePenalty, o.PresencePenalty)
		applyFloat(&sampler.FrequencyPenalty, o.FrequencyPenalty)
		if o.Seed != nil {
			sampler.Seed = *o.Seed
			seedSet = true
		}
		if o.NumPredict != nil {
			maxTokens = *o.NumPredict
		}
		if o.NumCtx != nil {
			numCtx = *o.NumCtx
		}
		if stop, err = parseStop(o.Stop); err != nil {
			badRequest(w, r, "options.%v", err)
			return nil, false
		}
	}
	applyFloat(&sampler.Temperature, p.Temperature)
	applyFloat(&sampler.TopP, p.TopP)
	applyInt(&sampler.TopK, p.TopK)
	applyFloat(&sampler.MinP, p.MinP)
	applyFloat(&sampler.RepeatPenalty, p.RepeatPenalty)
	applyFloat(&sampler.PresencePenalty, p.PresencePenalty)
	applyFloat(&sampler.FrequencyPenalty, p.FrequencyPenalty)
	if p.Seed != nil {
		sampler.Seed = *p.Seed
		seedSet = true
	}
	if p.MaxTokens != nil {
		maxTokens = *p.MaxTokens
	}
	if p.MaxCompletionTokens != nil {
		maxTokens = *p.MaxCompletionTokens
	}
	if s2, err := parseStop(p.Stop); err != nil {
		badRequest(w, r, "%v", err)
		return nil, false
	} else if s2 != nil {
		stop = s2
	}
	// Validate ranges instead of silently sanitising agent bugs.
	if sampler.Temperature < 0 || sampler.Temperature > 2 {
		badRequest(w, r, "temperature %v out of range 0-2", sampler.Temperature)
		return nil, false
	}
	if sampler.TopP <= 0 || sampler.TopP > 1 {
		badRequest(w, r, "top_p %v out of range (0,1]", sampler.TopP)
		return nil, false
	}
	if sampler.TopK < 0 || sampler.MinP < 0 || sampler.MinP > 1 {
		badRequest(w, r, "top_k/min_p out of range")
		return nil, false
	}
	if sampler.RepeatPenalty <= 0 || sampler.PresencePenalty < -2 || sampler.PresencePenalty > 2 ||
		sampler.FrequencyPenalty < -2 || sampler.FrequencyPenalty > 2 {
		badRequest(w, r, "repeat_penalty must be > 0; presence/frequency_penalty in [-2,2]")
		return nil, false
	}
	if maxTokens == 0 || maxTokens < -1 {
		badRequest(w, r, "max_tokens/num_predict %d invalid, want >= 1 or -1 (unlimited)", maxTokens)
		return nil, false
	}
	if maxTokens == -1 {
		maxTokens = 1 << 20 // context budget caps it in the engine
	}
	if numCtx < 0 {
		badRequest(w, r, "num_ctx %d invalid", numCtx)
		return nil, false
	}
	if !seedSet {
		// Vary per request; an explicit seed stays reproducible.
		sampler.Seed = time.Now().UnixNano()
	}
	stream := isOllama // Ollama defaults to streaming; OpenAI does not
	if p.Stream != nil {
		stream = *p.Stream
	}
	return &parsedGen{
		req: serveGenRequest{
			Model: m, Mode: mode, Messages: messages, Prompt: prompt,
			System: p.System, Raw: p.Raw, Sampler: sampler,
			MaxTokens: maxTokens, Stop: stop, NumCtx: numCtx, Think: think,
		},
		stream:       stream,
		includeUsage: p.StreamOptions != nil && p.StreamOptions.IncludeUsage,
		tools:        tools, toolChoice: toolChoice, format: format,
		keepAlive: keepAlive, loadOnly: loadOnly,
	}, true
}

// effectiveMessages injects tool/format instructions into the system
// prompt and renders tool history (assistant tool_calls, tool
// results) as text the chat template can carry for every family.
func (pg *parsedGen) effectiveRequest() serveGenRequest {
	req := pg.req
	var instruction string
	if len(pg.tools) > 0 && pg.toolChoice != "none" {
		instruction += toolInstruction(pg.tools, pg.toolChoice)
	}
	instruction += formatInstruction(pg.format)
	if req.Mode != "chat" {
		if instruction != "" && !req.Raw {
			req.System += instruction
		} else if instruction != "" {
			req.Prompt = strings.TrimSpace(instruction) + "\n\n" + req.Prompt
		}
		return req
	}
	msgs := make([]serveMessage, 0, len(req.Messages)+1)
	for _, msg := range req.Messages {
		switch {
		case msg.Role == "tool":
			label := msg.Name
			if label == "" {
				label = msg.ToolCallID
			}
			content := msg.Content
			if label != "" {
				content = fmt.Sprintf("Tool result (%s): %s", label, content)
			} else {
				content = "Tool result: " + content
			}
			msgs = append(msgs, serveMessage{Role: "user", Content: content})
		case msg.Role == "assistant" && len(msg.ToolCalls) > 0:
			var b strings.Builder
			b.WriteString(msg.Content)
			for _, call := range msg.ToolCalls {
				fmt.Fprintf(&b, "\n<tool_call>{\"name\":%s,\"arguments\":%s}</tool_call>",
					strconv.Quote(call.Name), string(call.Arguments))
			}
			msgs = append(msgs, serveMessage{Role: "assistant", Content: strings.TrimSpace(b.String())})
		default:
			msgs = append(msgs, msg)
		}
	}
	if instruction != "" {
		if len(msgs) > 0 && (msgs[0].Role == "system" || msgs[0].Role == "developer") {
			msgs[0].Content += instruction
		} else {
			msgs = append([]serveMessage{{Role: "system", Content: strings.TrimSpace(instruction)}}, msgs...)
		}
	}
	req.Messages = msgs
	return req
}

func (pg *parsedGen) buffered() bool {
	return pg.format != nil || (len(pg.tools) > 0 && pg.toolChoice != "none")
}

// --- generation execution ------------------------------------------------

type serveError struct {
	status int
	code   string
	msg    string
}

func (e *serveError) Error() string { return e.msg }

type genOutcome struct {
	content          string
	thinking         string
	toolCalls        []serveToolCall
	finishReason     string
	promptTokens     int
	completionTokens int
	loadDuration     time.Duration
	evalDuration     time.Duration
	totalDuration    time.Duration
}

// runGeneration executes one parsed request (plus one repair round
// for invalid tool/structured output). emitDelta, when non-nil,
// receives thinking/content deltas live; in buffered mode
// (tools/format) nothing is emitted until the outcome is final, so
// the caller emits the validated result as one delta.
func (s *serveMux) runGeneration(ctx context.Context, pg *parsedGen, emitDelta func(thinkDelta) error) (*genOutcome, error) {
	start := time.Now()
	loadDuration, err := s.acquire(ctx, pg.req.Model, pg.keepAlive)
	if err != nil {
		return nil, &serveError{http.StatusInternalServerError, "model_load_failed", err.Error()}
	}
	defer s.release(pg.req.Model)

	out := &genOutcome{finishReason: "stop", loadDuration: loadDuration}
	attempt := func(req serveGenRequest) (serveGenResult, error) {
		parser := &thinkStreamParser{}
		emit := func(chunk string) error {
			if pg.buffered() || emitDelta == nil {
				return nil
			}
			for _, d := range parser.push(chunk) {
				if err := emitDelta(d); err != nil {
					return err
				}
			}
			return nil
		}
		res, err := s.backend.Generate(ctx, req, emit)
		if err == nil && !pg.buffered() && emitDelta != nil {
			for _, d := range parser.flush() {
				if err := emitDelta(d); err != nil {
					return res, err
				}
			}
		}
		out.promptTokens += res.PromptTokens
		out.completionTokens += res.CompletionTokens
		out.evalDuration += res.EvalDuration
		out.loadDuration += res.LoadDuration
		return res, err
	}

	req := pg.effectiveRequest()
	res, err := attempt(req)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if strings.Contains(err.Error(), "exceeds context") {
			return nil, &serveError{http.StatusBadRequest, "context_length_exceeded", err.Error()}
		}
		return nil, &serveError{http.StatusInternalServerError, "generation_failed", err.Error()}
	}
	out.finishReason = res.FinishReason
	if out.finishReason == "" {
		out.finishReason = "stop"
	}

	// Interpret the raw text; on invalid tool/structured output,
	// repair once with the validation error fed back to the model.
	for round := 0; ; round++ {
		thinking, content := splitThinking(res.Text)
		out.thinking = thinking
		out.content = content
		out.toolCalls = nil
		var invalid error
		var invalidCode string
		if pg.format != nil {
			canonical, perr := parseStructured(content, pg.format)
			if perr != nil {
				invalid, invalidCode = perr, "invalid_structured_output"
			} else {
				out.content = canonical
			}
		}
		if invalid == nil && len(pg.tools) > 0 && pg.toolChoice != "none" {
			calls, rest, attempted, perr := parseToolCalls(content, pg.tools)
			switch {
			case perr != nil && attempted:
				invalid, invalidCode = perr, "invalid_tool_call"
			case len(calls) > 0:
				if pg.toolChoice != "auto" && pg.toolChoice != "required" && pg.toolChoice != "none" {
					found := false
					for _, c := range calls {
						if c.Name == pg.toolChoice {
							found = true
						}
					}
					if !found {
						invalid = fmt.Errorf("tool_choice requires calling %q", pg.toolChoice)
						invalidCode = "invalid_tool_call"
					}
				}
				if invalid == nil {
					out.toolCalls = calls
					out.content = rest
					out.finishReason = "tool_calls"
				}
			case pg.toolChoice == "required" || (pg.toolChoice != "auto" && pg.toolChoice != "none"):
				invalid = fmt.Errorf("tool_choice=%s but the model answered with text instead of a tool call", pg.toolChoice)
				invalidCode = "invalid_tool_call"
			}
		}
		if invalid == nil {
			break
		}
		if round >= 1 {
			return nil, &serveError{http.StatusBadGateway, invalidCode,
				fmt.Sprintf("%v (after one repair attempt; raw reply: %.500s)", invalid, content)}
		}
		repair := req
		correction := fmt.Sprintf("Your previous reply was invalid: %v. Reply again correctly, following the instructions exactly, with no extra commentary.", invalid)
		if repair.Mode == "chat" {
			repair.Messages = append(append([]serveMessage{}, req.Messages...),
				serveMessage{Role: "assistant", Content: content},
				serveMessage{Role: "user", Content: correction})
		} else {
			repair.Prompt = req.Prompt + "\n\nAssistant: " + content + "\n\nUser: " + correction + "\n\nAssistant:"
		}
		res, err = attempt(repair)
		if err != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			return nil, &serveError{http.StatusInternalServerError, "generation_failed", err.Error()}
		}
		out.finishReason = res.FinishReason
		if out.finishReason == "" {
			out.finishReason = "stop"
		}
	}
	out.totalDuration = time.Since(start)
	return out, nil
}

func openAIToolCalls(calls []serveToolCall, stream bool) []map[string]any {
	out := make([]map[string]any, len(calls))
	for i, c := range calls {
		entry := map[string]any{
			"id": c.ID, "type": "function",
			"function": map[string]any{"name": c.Name, "arguments": string(c.Arguments)},
		}
		if stream {
			entry["index"] = i
		}
		out[i] = entry
	}
	return out
}

func ollamaToolCalls(calls []serveToolCall) []map[string]any {
	out := make([]map[string]any, len(calls))
	for i, c := range calls {
		var args any
		_ = json.Unmarshal(c.Arguments, &args)
		out[i] = map[string]any{"function": map[string]any{"name": c.Name, "arguments": args}}
	}
	return out
}

func (s *serveMux) generate(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	pg, ok := s.parseGenPayload(w, r)
	if !ok {
		return
	}
	if pg.loadOnly {
		s.loadOnly(w, r, pg)
		return
	}
	ctx := r.Context()
	deltas := make(chan thinkDelta, 64)
	done := make(chan genRunResult, 1)
	go func() {
		s.runMu.Lock()
		defer s.runMu.Unlock()
		if ctx.Err() != nil {
			done <- genRunResult{nil, ctx.Err()}
			return
		}
		emit := func(d thinkDelta) error {
			if d.Content == "" && d.Thinking == "" {
				return nil
			}
			select {
			case deltas <- d:
				return nil
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		out, err := s.runGeneration(ctx, pg, emit)
		done <- genRunResult{out, err}
	}()

	if !pg.stream {
		select {
		case <-ctx.Done():
			return
		case res := <-done:
			if res.err != nil {
				writeGenError(w, r, res.err)
				return
			}
			s.writeFinalJSON(w, r, pg, res.out)
		}
		return
	}
	s.streamGeneration(w, r, pg, deltas, done)
}

func writeGenError(w http.ResponseWriter, r *http.Request, err error) {
	var se *serveError
	if errors.As(err, &se) {
		writeAPIError(w, r, se.status, se.code, se.msg)
		return
	}
	writeAPIError(w, r, http.StatusInternalServerError, "generation_failed", err.Error())
}

// loadOnly implements Ollama's load/unload idiom: a request with a
// model and no prompt/messages loads it (honouring keep_alive);
// keep_alive=0 unloads it.
func (s *serveMux) loadOnly(w http.ResponseWriter, r *http.Request, pg *parsedGen) {
	reason := "load"
	if pg.keepAlive != nil && *pg.keepAlive == 0 {
		s.unloadNow(pg.req.Model)
		reason = "unload"
	} else {
		s.runMu.Lock()
		_, err := s.acquire(r.Context(), pg.req.Model, pg.keepAlive)
		if err == nil {
			s.release(pg.req.Model)
		}
		s.runMu.Unlock()
		if err != nil {
			writeAPIError(w, r, http.StatusInternalServerError, "model_load_failed", err.Error())
			return
		}
	}
	created := time.Now().UTC().Format(time.RFC3339Nano)
	if pg.req.Mode == "chat" {
		writeJSON(w, map[string]any{
			"model": pg.req.Model.Name, "created_at": created,
			"message": map[string]any{"role": "assistant", "content": ""},
			"done":    true, "done_reason": reason,
		})
		return
	}
	writeJSON(w, map[string]any{
		"model": pg.req.Model.Name, "created_at": created,
		"response": "", "done": true, "done_reason": reason,
	})
}

func (s *serveMux) writeFinalJSON(w http.ResponseWriter, r *http.Request, pg *parsedGen, out *genOutcome) {
	created := time.Now().Unix()
	createdAt := time.Now().UTC().Format(time.RFC3339Nano)
	usage := map[string]any{
		"prompt_tokens": out.promptTokens, "completion_tokens": out.completionTokens,
		"total_tokens": out.promptTokens + out.completionTokens,
	}
	switch r.URL.Path {
	case "/v1/chat/completions":
		msg := map[string]any{"role": "assistant", "content": out.content}
		if out.thinking != "" {
			msg["reasoning_content"] = out.thinking
		}
		if len(out.toolCalls) > 0 {
			msg["tool_calls"] = openAIToolCalls(out.toolCalls, false)
			if out.content == "" {
				msg["content"] = nil
			}
		}
		writeJSON(w, map[string]any{
			"id": serveID("chatcmpl-"), "object": "chat.completion", "created": created,
			"model": pg.req.Model.Name, "system_fingerprint": "lightllama-" + version,
			"choices": []map[string]any{{"index": 0, "message": msg, "finish_reason": out.finishReason}},
			"usage":   usage,
		})
	case "/v1/completions":
		writeJSON(w, map[string]any{
			"id": serveID("cmpl-"), "object": "text_completion", "created": created,
			"model":   pg.req.Model.Name,
			"choices": []map[string]any{{"index": 0, "text": out.content, "finish_reason": out.finishReason}},
			"usage":   usage,
		})
	case "/api/chat":
		msg := map[string]any{"role": "assistant", "content": out.content}
		if out.thinking != "" {
			msg["thinking"] = out.thinking
		}
		if len(out.toolCalls) > 0 {
			msg["tool_calls"] = ollamaToolCalls(out.toolCalls)
		}
		body := ollamaMetrics(pg, out, createdAt)
		body["message"] = msg
		writeJSON(w, body)
	default: // /api/generate
		body := ollamaMetrics(pg, out, createdAt)
		body["response"] = out.content
		if out.thinking != "" {
			body["thinking"] = out.thinking
		}
		if len(out.toolCalls) > 0 {
			body["tool_calls"] = ollamaToolCalls(out.toolCalls)
		}
		writeJSON(w, body)
	}
}

func ollamaMetrics(pg *parsedGen, out *genOutcome, createdAt string) map[string]any {
	reason := out.finishReason
	if reason == "tool_calls" {
		reason = "stop" // Ollama's done_reason vocabulary
	}
	return map[string]any{
		"model": pg.req.Model.Name, "created_at": createdAt,
		"done": true, "done_reason": reason,
		"total_duration":       out.totalDuration.Nanoseconds(),
		"load_duration":        out.loadDuration.Nanoseconds(),
		"prompt_eval_count":    out.promptTokens,
		"prompt_eval_duration": 0,
		"eval_count":           out.completionTokens,
		"eval_duration":        out.evalDuration.Nanoseconds(),
	}
}

// streamGeneration writes SSE (OpenAI) or NDJSON (Ollama) deltas as
// tokens arrive, with heartbeat frames during long prefills/queues
// so agent clients do not hit idle timeouts on cold MoE models.
type genRunResult struct {
	out *genOutcome
	err error
}

func (s *serveMux) streamGeneration(w http.ResponseWriter, r *http.Request, pg *parsedGen,
	deltas <-chan thinkDelta, done <-chan genRunResult) {
	isOpenAI := strings.HasPrefix(r.URL.Path, "/v1/")
	isChat := r.URL.Path == "/v1/chat/completions" || r.URL.Path == "/api/chat"
	created := time.Now().Unix()
	id := serveID("chatcmpl-")
	if r.URL.Path == "/v1/completions" {
		id = serveID("cmpl-")
	}
	flusher, _ := w.(http.Flusher)
	flush := func() {
		if flusher != nil {
			flusher.Flush()
		}
	}
	// Headers are delayed until the first delta, heartbeat or
	// outcome: a fast failure (bad model load, engine error) is a
	// real HTTP error, while a slow prefill commits via heartbeat.
	committed := false
	roleSent := false
	commit := func() {
		if committed {
			return
		}
		committed = true
		if isOpenAI {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.Header().Set("X-Accel-Buffering", "no")
		} else {
			w.Header().Set("Content-Type", "application/x-ndjson")
		}
		w.WriteHeader(http.StatusOK)
	}

	writeOpenAI := func(delta map[string]any, finish any) {
		obj := "chat.completion.chunk"
		choice := map[string]any{"index": 0, "finish_reason": finish}
		if isChat {
			choice["delta"] = delta
		} else {
			obj = "text_completion"
			choice["text"] = delta["content"]
		}
		data, _ := json.Marshal(map[string]any{
			"id": id, "object": obj, "created": created, "model": pg.req.Model.Name,
			"choices": []map[string]any{choice},
		})
		fmt.Fprintf(w, "data: %s\n\n", data)
		flush()
	}
	writeOllama := func(content, thinking string, calls []serveToolCall) {
		chunk := map[string]any{
			"model": pg.req.Model.Name, "created_at": time.Now().UTC().Format(time.RFC3339Nano),
			"done": false,
		}
		if isChat {
			msg := map[string]any{"role": "assistant", "content": content}
			if thinking != "" {
				msg["thinking"] = thinking
			}
			if len(calls) > 0 {
				msg["tool_calls"] = ollamaToolCalls(calls)
			}
			chunk["message"] = msg
		} else {
			chunk["response"] = content
			if thinking != "" {
				chunk["thinking"] = thinking
			}
		}
		data, _ := json.Marshal(chunk)
		fmt.Fprintln(w, string(data))
		flush()
	}
	sendRole := func() {
		if isOpenAI && isChat && !roleSent {
			roleSent = true
			commit()
			writeOpenAI(map[string]any{"role": "assistant", "content": ""}, nil)
		}
	}
	writeDelta := func(d thinkDelta) {
		sendRole()
		commit()
		if isOpenAI {
			delta := map[string]any{}
			if d.Content != "" {
				delta["content"] = d.Content
			}
			if d.Thinking != "" {
				delta["reasoning_content"] = d.Thinking
			}
			writeOpenAI(delta, nil)
		} else {
			writeOllama(d.Content, d.Thinking, nil)
		}
	}
	heartbeat := func() {
		sendRole()
		commit()
		if isOpenAI {
			writeOpenAI(map[string]any{"content": ""}, nil)
			flush()
		} else {
			writeOllama("", "", nil)
		}
	}

	var ticker *time.Ticker
	var tick <-chan time.Time
	if s.heartbeat > 0 {
		ticker = time.NewTicker(s.heartbeat)
		tick = ticker.C
		defer ticker.Stop()
	}
	ctx := r.Context()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick:
			heartbeat()
		case d := <-deltas:
			writeDelta(d)
		case res := <-done:
			// Drain any deltas queued before completion.
			for {
				select {
				case d := <-deltas:
					writeDelta(d)
					continue
				default:
				}
				break
			}
			if res.err != nil {
				if ctx.Err() != nil {
					return
				}
				if !committed {
					writeGenError(w, r, res.err)
					return
				}
				code, msg := "generation_failed", res.err.Error()
				var se *serveError
				if errors.As(res.err, &se) {
					code, msg = se.code, se.msg
				}
				if isOpenAI {
					data, _ := json.Marshal(map[string]any{"error": map[string]any{
						"message": msg, "type": "server_error", "param": nil, "code": code,
					}})
					fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", data)
				} else {
					data, _ := json.Marshal(map[string]any{"error": msg})
					fmt.Fprintln(w, string(data))
				}
				flush()
				return
			}
			out := res.out
			sendRole()
			commit()
			if pg.buffered() {
				// Validated result arrives as one delta.
				if isOpenAI {
					delta := map[string]any{}
					if out.thinking != "" {
						delta["reasoning_content"] = out.thinking
					}
					if out.content != "" {
						delta["content"] = out.content
					}
					if len(out.toolCalls) > 0 {
						delta["tool_calls"] = openAIToolCalls(out.toolCalls, true)
					}
					if len(delta) > 0 {
						writeOpenAI(delta, nil)
					}
				} else {
					writeOllama(out.content, out.thinking, out.toolCalls)
				}
			}
			if isOpenAI {
				writeOpenAI(map[string]any{}, out.finishReason)
				if pg.includeUsage {
					data, _ := json.Marshal(map[string]any{
						"id": id, "object": "chat.completion.chunk", "created": created,
						"model": pg.req.Model.Name, "choices": []map[string]any{},
						"usage": map[string]any{
							"prompt_tokens": out.promptTokens, "completion_tokens": out.completionTokens,
							"total_tokens": out.promptTokens + out.completionTokens,
						},
					})
					fmt.Fprintf(w, "data: %s\n\n", data)
				}
				fmt.Fprint(w, "data: [DONE]\n\n")
				flush()
			} else {
				body := ollamaMetrics(pg, out, time.Now().UTC().Format(time.RFC3339Nano))
				if isChat {
					body["message"] = map[string]any{"role": "assistant", "content": ""}
				} else {
					body["response"] = ""
				}
				data, _ := json.Marshal(body)
				fmt.Fprintln(w, string(data))
				flush()
			}
			return
		}
	}
}
