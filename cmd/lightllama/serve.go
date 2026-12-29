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
//   - bounded generation queue (LIGHTLLAMA_SERVE_QUEUE, default 8
//     waiting): one engine generates at a time, excess agent requests
//     get an actionable 429 instead of queueing for a whole MoE turn,
//     and a queued request whose client disconnects leaves the queue
//   - embeddings are semantic model vectors when the named GGUF
//     assembles on the native engine (pooled final-norm hidden
//     state, pooling from <arch>.pooling_type; embeddings.go),
//     or an explicit error when it cannot: lexical feature
//     hashing NEVER answers by default (a client ingesting it as
//     semantic silently corrupts its vector store). Hashing is
//     explicit operator opt-in only
//     (LIGHTLLAMA_EMBEDDINGS=hashing|auto); X-LightLlama-Embedding
//     names the vector space on every response
//
// Browser/SSRF security is secure by default with explicit
// operator opt-ins (serve_security.go): loopback-only CORS origins,
// no Private Network Access, loopback Host for browser requests
// (DNS-rebinding guard), and ad-hoc model URLs must be public
// https — LIGHTLLAMA_SERVE_ORIGINS / _ALLOW_PRIVATE_NETWORK /
// _ALLOWED_HOSTS / _ALLOW_PRIVATE_URLS widen it deliberately.
//
// Errors are explicit: unsupported content (images/audio), n>1,
// logprobs, legacy context arrays/functions and invalid option
// values are 400s naming the problem, never silently ignored
// generations. Unsupported-model and cold-fetch failures are
// classified (422/502) with the next command to run, never fake text.

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"math"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"

	"github.com/dunkelness/lightllama/cmd/lightllama/toolcall"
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
	// PreferNative marks requests the llama.cpp legacy path cannot
	// honour (tools/structured output, stop sequences, think level,
	// explicit max_tokens beyond its fixed cap): in auto mode those
	// go native first even for small dense models, with legacy only
	// as a pre-first-token fallback. Plain chat stays on the fast
	// legacy path for small dense aliases.
	PreferNative bool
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
	defer telemetryBeginGeneration(req.Model, "llama.cpp/colibri (external)", estimateTokens(prompt), req.MaxTokens, 0)()
	telemetrySetPhase("generating")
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
	// A stray </think> means the chat template opened the think
	// block (llama.cpp path): synthesise the opener like the native
	// path does, so streaming and non-streaming split thinking the
	// same way instead of leaking reasoning as content when streamed.
	if close := strings.Index(answer, "</think>"); close >= 0 {
		if open := strings.Index(answer, "<think>"); open < 0 || close < open {
			answer = "<think>" + answer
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
	backend serveBackend
	// genSem (cap 1) serializes generation: one engine, one turn at
	// a time, MoE or dense. queueMu/queued bound how many requests
	// may wait for it; beyond maxQueue the answer is 429, not an
	// unbounded pile-up behind a minutes-long cold MoE turn.
	genSem      chan struct{}
	queueMu     sync.Mutex
	queued      int
	inSystem    int // reserved: 1 running + waiting; admission bound
	maxQueue    int
	queueInit   bool
	loadMu      sync.Mutex // serializes backend Load vs Unload (no stale unload of a fresh session)
	mu          sync.Mutex
	loaded      map[string]*loadedModel
	defaultKeep int64 // seconds; -1 forever, 0 unload immediately
	heartbeat   time.Duration
	now         func() time.Time
}

// serveQueueLimit: LIGHTLLAMA_SERVE_QUEUE waiting requests (0 = no
// waiting, reject while busy). Default 8: agent tool loops are
// sequential, parallel sub-agents get a bounded, honest queue.
func serveQueueLimit() int {
	if v := os.Getenv("LIGHTLLAMA_SERVE_QUEUE"); v != "" {
		if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && n >= 0 {
			return n
		}
	}
	return 8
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
	s.queueMu.Lock()
	if s.genSem == nil {
		s.genSem = make(chan struct{}, 1)
	}
	if !s.queueInit {
		s.queueInit = true
		if s.maxQueue == 0 {
			s.maxQueue = serveQueueLimit()
		}
	}
	s.queueMu.Unlock()
	if s.loaded == nil {
		s.loaded = map[string]*loadedModel{}
	}
	if s.now == nil {
		s.now = time.Now
	}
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
	return serveSecurityMiddleware(mux)
}

// newServeMux keeps the old testable signature (fake runner).
func newServeMux(run serveRunner) http.Handler {
	return newServeMuxBackend(legacyBackend{run: run})
}

// maxKeepAliveSeconds caps keep_alive at one year: beyond that the
// time.Duration(secs)*time.Second timer arithmetic overflows and a
// huge positive value silently became "forever" (or fired at once).
const maxKeepAliveSeconds = 365 * 24 * 3600

func clampKeepAlive(secs int64) int64 {
	if secs < 0 {
		return -1
	}
	if secs > maxKeepAliveSeconds {
		return maxKeepAliveSeconds
	}
	return secs
}

func defaultKeepAliveSeconds() int64 {
	for _, env := range []string{"LIGHTLLAMA_KEEP_ALIVE", "OLLAMA_KEEP_ALIVE"} {
		if v := os.Getenv(env); v != "" {
			if n, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64); err == nil {
				return clampKeepAlive(n)
			}
			if d, err := parseDurationLoose(v); err == nil {
				if d < 0 {
					return -1
				}
				secs := int64(d.Seconds())
				if d > 0 && secs == 0 {
					secs = 1
				}
				return clampKeepAlive(secs)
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

// committedResponseWriter suppresses superfluous WriteHeader calls
// after keepalive whitespace has committed a non-stream response.
type committedResponseWriter struct {
	http.ResponseWriter
	committed bool
}

func (w *committedResponseWriter) WriteHeader(status int) {
	if w.committed {
		return
	}
	w.committed = true
	w.ResponseWriter.WriteHeader(status)
}
func (w *committedResponseWriter) Write(p []byte) (int, error) {
	if !w.committed {
		w.WriteHeader(http.StatusOK)
	}
	return w.ResponseWriter.Write(p)
}
func (w *committedResponseWriter) Flush() {
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

type serveProgress struct {
	Phase     string   `json:"phase"`
	ElapsedS  float64  `json:"elapsed_s"`
	ETAS      *float64 `json:"eta_s,omitempty"`
	Layer     int      `json:"layer,omitempty"`
	Layers    int      `json:"layers,omitempty"`
	Generated int      `json:"generated_tokens,omitempty"`
}

func currentServeProgress(start time.Time) serveProgress {
	now := time.Now()
	telState.mu.Lock()
	defer telState.mu.Unlock()
	phase := telState.phase
	if phase == "" || phase == "idle" || phase == "starting" {
		phase = "queued_or_prefill"
	}
	prog := serveProgress{Phase: phase, ElapsedS: now.Sub(start).Seconds(),
		Layer: telState.layer, Layers: telState.layers, Generated: telState.generated}
	if eta, ok := telState.etaLocked(now); ok && eta >= 0 {
		prog.ETAS = &eta
	}
	return prog
}

// acquire marks the model busy, loading it first if needed, and
// applies the keep_alive policy. Caller must call release.
// Concurrent acquires of an unloaded model share one backend Load
// (loadMu), and a Load never races a stale Unload of the previous
// session: both hold loadMu, so unload-then-reload cannot delete
// the fresh session from the backend.
func (s *serveMux) acquire(ctx context.Context, m Model, keepAlive *int64) (loadDuration time.Duration, err error) {
	s.mu.Lock()
	if entry, ok := s.loaded[m.Name]; ok {
		entry.busy++
		entry.expired = false
		s.applyKeepAliveLocked(entry, keepAlive)
		s.mu.Unlock()
		return 0, nil
	}
	s.mu.Unlock()

	s.loadMu.Lock()
	defer s.loadMu.Unlock()
	s.mu.Lock()
	if entry, ok := s.loaded[m.Name]; ok { // loaded while we waited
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
	entry := &loadedModel{model: m, busy: 1}
	s.loaded[m.Name] = entry
	s.applyKeepAliveLocked(entry, keepAlive)
	return loadDuration, nil
}

func (s *serveMux) applyKeepAliveLocked(entry *loadedModel, keepAlive *int64) {
	secs := s.defaultKeep
	if keepAlive != nil {
		secs = *keepAlive
	}
	secs = clampKeepAlive(secs)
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
		name, deadline := entry.model.Name, entry.expiresAt
		entry.timer = time.AfterFunc(time.Duration(secs)*time.Second, func() { s.expire(name, deadline) })
	}
}

// expire unloads a model whose keep_alive deadline passed. The
// deadline is the one the timer was armed for: if a newer request
// extended keep_alive while this callback waited for the lock, the
// entry's expiry is later than deadline and it must NOT be unloaded
// (the old code unloaded it anyway, then /api/ps lied by omission
// and the next turn paid a cold reload).
func (s *serveMux) expire(name string, deadline time.Time) {
	s.loadMu.Lock()
	defer s.loadMu.Unlock()
	s.mu.Lock()
	entry, ok := s.loaded[name]
	if !ok || entry.forever || entry.expiresAt.After(deadline) {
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
		// loadMu: a concurrent acquire must not Load a fresh session
		// that this stale Unload would then delete from the backend.
		s.loadMu.Lock()
		s.backend.Unload(m)
		s.loadMu.Unlock()
	}
}

// unloadNow drops a model immediately (keep_alive=0 load-only
// request, Ollama's unload idiom). Reports whether it was loaded.
func (s *serveMux) unloadNow(m Model) bool {
	// loadMu first: if a cold Load of this model is still in flight
	// (entry not inserted yet), wait for it, then mark that entry
	// expired — otherwise the load would finish after the unload
	// request and the model would stay loaded despite keep_alive=0.
	s.loadMu.Lock()
	defer s.loadMu.Unlock()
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

func (s *serveMux) isLoaded(name string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.loaded[name]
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
	entries, err := storedModelEntriesErr()
	if err != nil {
		writeAPIError(w, r, http.StatusInternalServerError, "model_store_error", err.Error())
		return
	}
	writeJSON(w, ollamaTags(entries))
}

func (s *serveMux) version(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet, http.MethodHead) {
		return
	}
	writeJSON(w, map[string]any{"version": buildVersion()})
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
	m, err := resolveServeModel(name)
	if err != nil {
		writeAPIError(w, r, http.StatusNotFound, "model_not_found", err.Error())
		return
	}
	// Catalog capabilities (catalog.go) are the honest base: an
	// unpulled generic GGUF claims no generation. The serve layer adds
	// tools/thinking only for models that can actually complete.
	caps := modelCapabilities(m)
	has := map[string]bool{}
	for _, c := range caps {
		has[c] = true
	}
	if has["completion"] {
		for _, c := range []string{"tools", "thinking"} {
			if !has[c] { // catalog already lists them for aliases; no duplicates
				caps = append(caps, c)
			}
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
	entries, err := storedModelEntriesErr()
	if err != nil {
		writeAPIError(w, r, http.StatusInternalServerError, "model_store_error", err.Error())
		return
	}
	data := []map[string]any{}
	for _, e := range entries {
		data = append(data, map[string]any{"id": e.Name, "object": "model", "created": e.CreatedAt.Unix(), "owned_by": "lightllama"})
	}
	writeJSON(w, map[string]any{"object": "list", "data": data})
}

func (s *serveMux) modelByID(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet, http.MethodHead) {
		return
	}
	id := strings.TrimPrefix(r.URL.Path, "/v1/models/")
	m, err := resolveServeModel(id)
	if err != nil {
		writeAPIError(w, r, http.StatusNotFound, "model_not_found", err.Error())
		return
	}
	writeJSON(w, map[string]any{"id": m.Name, "object": "model", "created": 0, "owned_by": "lightllama"})
}

// embed serves /api/embed, /api/embeddings and /v1/embeddings.
//
// Vector space (LIGHTLLAMA_EMBEDDINGS, embeddings.go): the
// DEFAULT is model-or-error — semantic model embeddings when the
// named GGUF assembles on the native engine (pooled final-norm
// hidden state, pooling from <arch>.pooling_type), an explicit
// 422/502 when it cannot. Local feature hashing (word +
// character n-grams, signed hashing, L2-normalised, lexical
// only, NOT semantic) answers only on explicit operator opt-in:
// =hashing (hashing only, never loads a model) or =auto (model
// with hashing fallback, reason in
// X-LightLlama-Embedding-Fallback). =off disables embeddings; an
// unknown value is a 500 config error, never a silent space
// change. Every response carries X-LightLlama-Embedding:
// model-mean|model-cls|model-last|feature-hashing.
//
// Model vectors are native hidden size unless dimensions asks for
// fewer (truncated + renormalised); more than native is a 400.
// Hashing honours dimensions exactly (default 384). keep_alive is
// real for model embeddings (the session registers in /api/ps);
// truncate (Ollama, default true) caps over-long inputs at the
// model's context instead of erroring. encoding_format=base64
// returns OpenAI's float32-LE base64 in data[].embedding.
const defaultEmbeddingDims = 384

func featureEmbedding(text string, dims int) []float64 {
	if dims <= 0 {
		return nil
	}
	out := make([]float64, dims)
	add := func(feature string, weight float64) {
		h := fnv.New64a()
		_, _ = h.Write([]byte(feature))
		sum := h.Sum64()
		sign := 1.0
		if sum>>63 == 1 {
			sign = -1
		}
		out[sum%uint64(dims)] += sign * weight
	}
	words := strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})
	for i, word := range words {
		add("w:"+word, 1)
		if i+1 < len(words) {
			add("b:"+word+" "+words[i+1], 0.5)
		}
		runes := []rune("^" + word + "$")
		for n := 3; n <= 5; n++ {
			for j := 0; j+n <= len(runes); j++ {
				add("c:"+string(runes[j:j+n]), 0.25)
			}
		}
	}
	if len(words) == 0 { // punctuation-only input still gets a vector
		add("raw:"+text, 1)
	}
	norm := 0.0
	for _, v := range out {
		norm += v * v
	}
	if norm > 0 {
		norm = math.Sqrt(norm)
		for i := range out {
			out[i] /= norm
		}
	}
	return out
}

// waitEngine takes the single-engine slot (genSem) through the
// bounded queue shared by generation and model embeddings: one
// forward at a time, at most maxQueue waiting, a client that
// disconnects while queued leaves immediately. full=true means
// the queue is saturated (caller answers 429); err is ctx.Err().
func (s *serveMux) queueReserve() (full bool) {
	s.queueMu.Lock()
	defer s.queueMu.Unlock()
	// Admission counts in-system requests (one running + maxQueue
	// waiting), not the semaphore state: under a burst, many
	// handlers reserve before any waiter takes genSem, and a
	// semaphore-state check admitted all of them unbounded.
	if s.inSystem > s.maxQueue {
		return true
	}
	s.inSystem++
	s.queued++
	return false
}

// queueWait blocks on a queueReserve slot until the engine is free
// or the client disconnects (leaving the queue immediately).
func (s *serveMux) queueWait(ctx context.Context) (release func(), err error) {
	leave := func() {
		s.queueMu.Lock()
		s.queued--
		s.inSystem--
		s.queueMu.Unlock()
	}
	select {
	case s.genSem <- struct{}{}:
	case <-ctx.Done():
		leave()
		return nil, ctx.Err()
	}
	s.queueMu.Lock()
	s.queued--
	s.queueMu.Unlock()
	if ctx.Err() != nil {
		<-s.genSem
		s.queueMu.Lock()
		s.inSystem--
		s.queueMu.Unlock()
		return nil, ctx.Err()
	}
	var once sync.Once
	return func() {
		once.Do(func() {
			<-s.genSem
			s.queueMu.Lock()
			s.inSystem--
			s.queueMu.Unlock()
		})
	}, nil
}

func (s *serveMux) waitEngine(ctx context.Context) (release func(), full bool, err error) {
	if s.queueReserve() {
		return nil, true, nil
	}
	release, err = s.queueWait(ctx)
	return release, false, err
}

func (s *serveMux) embed(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	start := time.Now()
	var payload struct {
		Model          string           `json:"model"`
		Input          flexibleTextList `json:"input"`
		Prompt         string           `json:"prompt"`
		EncodingFormat string           `json:"encoding_format"`
		Dimensions     *int             `json:"dimensions"`
		Truncate       *bool            `json:"truncate"`
		KeepAlive      json.RawMessage  `json:"keep_alive"`
		Options        *ollamaOptions   `json:"options"`
	}
	if !decodeJSONBody(w, r, &payload) {
		return
	}
	if payload.EncodingFormat != "" && payload.EncodingFormat != "float" && payload.EncodingFormat != "base64" {
		writeAPIError(w, r, http.StatusBadRequest, "invalid_request",
			"encoding_format "+strconv.Quote(payload.EncodingFormat)+" not supported, want \"float\" or \"base64\"")
		return
	}
	if payload.Dimensions != nil && (*payload.Dimensions < 1 || *payload.Dimensions > 16384) {
		writeAPIError(w, r, http.StatusBadRequest, "invalid_request",
			fmt.Sprintf("dimensions %d out of range 1-16384", *payload.Dimensions))
		return
	}
	keepAlive, err := parseKeepAlive(payload.KeepAlive)
	if err != nil {
		writeAPIError(w, r, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	embedNumCtx := 0
	if payload.Options != nil && payload.Options.NumCtx != nil {
		embedNumCtx = *payload.Options.NumCtx
		if embedNumCtx < 1 || embedNumCtx > 1048576 {
			writeAPIError(w, r, http.StatusBadRequest, "invalid_request",
				fmt.Sprintf("options.num_ctx %d out of range 1-1048576", embedNumCtx))
			return
		}
	}
	if payload.Model == "" {
		payload.Model = "qwen2.5:0.5b"
	}
	m, err := resolveServeModel(payload.Model)
	if err != nil {
		writeAPIError(w, r, http.StatusNotFound, "model_not_found", err.Error())
		return
	}
	inputs := []string(payload.Input)
	if len(inputs) == 0 && payload.Prompt != "" {
		inputs = []string{payload.Prompt}
	}
	if len(inputs) == 0 {
		writeAPIError(w, r, http.StatusBadRequest, "invalid_request", "input or prompt required (token-id array inputs are not supported; send text)")
		return
	}
	if len(inputs) > 1024 {
		writeAPIError(w, r, http.StatusBadRequest, "invalid_request",
			fmt.Sprintf("input has %d items, want at most 1024 per request", len(inputs)))
		return
	}
	for _, in := range inputs {
		if strings.TrimSpace(in) == "" {
			writeAPIError(w, r, http.StatusBadRequest, "invalid_request", "input must not be empty")
			return
		}
	}
	truncate := payload.Truncate == nil || *payload.Truncate
	mode, merr := embeddingMode()
	if merr != nil {
		// Operator config error: never guess a vector space.
		writeAPIError(w, r, http.StatusInternalServerError, "embedding_config", merr.Error())
		return
	}
	if mode == "off" {
		writeAPIError(w, r, http.StatusUnprocessableEntity, "embedding_not_supported",
			"embeddings are disabled on this server (LIGHTLLAMA_EMBEDDINGS=off)")
		return
	}

	var embeddings [][]float64
	var info embedInfo
	space := "feature-hashing"
	fallbackReason := ""
	if mode != "hashing" {
		if eb, ok := s.backend.(embedBackend); ok {
			// Model embeddings run a real forward: same bounded
			// single-engine queue as generation, never concurrent
			// with a chat turn on the shared session.
			release, full, qerr := s.waitEngine(r.Context())
			if full {
				w.Header().Set("Retry-After", "30")
				writeAPIError(w, r, http.StatusTooManyRequests, "rate_limit_exceeded",
					fmt.Sprintf("generation queue full (%d waiting, one engine); retry later or raise LIGHTLLAMA_SERVE_QUEUE", s.maxQueue))
				return
			}
			if qerr != nil {
				return // client disconnected while queued
			}
			wasLoaded := s.isLoaded(m.Name)
			vecs, einfo, eerr := eb.Embed(r.Context(), m, inputs, truncate, embedNumCtx)
			if eerr == nil && payload.Dimensions != nil {
				for i := range vecs {
					if vecs[i], eerr = truncateDims(vecs[i], *payload.Dimensions); eerr != nil {
						break
					}
				}
				if eerr != nil {
					// dimensions > native is a client error, not a
					// fallback trigger: hashing at that size would
					// silently change the vector space.
					release()
					writeAPIError(w, r, http.StatusBadRequest, "invalid_request", eerr.Error())
					return
				}
			}
			if eerr == nil {
				embeddings, info, space = vecs, einfo, einfo.Mode
				// Register keep_alive (/api/ps) now the session is
				// really resident; acquire's Load is a cache hit.
				if _, aerr := s.acquire(r.Context(), m, keepAlive); aerr == nil {
					s.release(m)
				}
			} else if r.Context().Err() != nil {
				release()
				return
			} else if errors.Is(eerr, errEmbedTooLong) {
				// truncate=false overflow is a client error in
				// every mode, never a hashing fallback.
				release()
				writeAPIError(w, r, http.StatusBadRequest, "invalid_request", eerr.Error())
				return
			} else if mode == "model" {
				release()
				if !wasLoaded && !s.isLoaded(m.Name) {
					// Not registered meanwhile by a concurrent
					// load-only request: only then is the
					// session ours to drop.
					s.backend.Unload(m)
				}
				if errors.Is(eerr, errEmbedUnavailable) {
					writeAPIError(w, r, http.StatusUnprocessableEntity, "embedding_not_supported", eerr.Error()+hashingOptInHint)
				} else if ce := classifyGenError(m, eerr, true); ce != nil {
					var se *serveError
					if errors.As(ce, &se) {
						writeAPIError(w, r, se.status, se.code, se.msg)
					} else {
						writeAPIError(w, r, http.StatusInternalServerError, "embedding_failed", eerr.Error())
					}
				}
				return
			} else {
				fallbackReason = eerr.Error()
				if !wasLoaded && !s.isLoaded(m.Name) {
					// The failed attempt may have assembled a
					// session; hashing must not leave the model
					// resident or claim it in /api/ps.
					s.backend.Unload(m)
				}
				fmt.Fprintf(os.Stderr, "serve: embeddings for %s fell back to feature-hashing (LIGHTLLAMA_EMBEDDINGS=auto opt-in): %v\n", m.Name, eerr)
			}
			release()
		} else if mode == "model" {
			writeAPIError(w, r, http.StatusUnprocessableEntity, "embedding_not_supported",
				"this backend has no model embedding path"+hashingOptInHint)
			return
		} else {
			fallbackReason = "backend has no model embedding path"
		}
	}

	promptTokens := info.PromptTokens
	if embeddings == nil {
		dims := defaultEmbeddingDims
		if payload.Dimensions != nil {
			dims = *payload.Dimensions
		}
		embeddings = make([][]float64, len(inputs))
		promptTokens = 0
		for i, in := range inputs {
			promptTokens += estimateTokens(in)
			embeddings[i] = featureEmbedding(in, dims)
		}
	}
	data := make([]map[string]any, len(inputs))
	for i := range inputs {
		var emb any = embeddings[i]
		if payload.EncodingFormat == "base64" {
			emb = base64Embedding(embeddings[i])
		}
		data[i] = map[string]any{"object": "embedding", "index": i, "embedding": emb}
	}
	w.Header().Set("X-LightLlama-Embedding", space)
	if fallbackReason != "" {
		w.Header().Set("X-LightLlama-Embedding-Fallback", headerSafe(fallbackReason))
	}
	writeJSON(w, map[string]any{
		"model": m.Name, "object": "list", "embeddings": embeddings,
		"embedding": embeddings[0], "data": data,
		"usage":             map[string]any{"prompt_tokens": promptTokens, "total_tokens": promptTokens},
		"prompt_eval_count": promptTokens,
		"load_duration":     info.LoadDuration.Nanoseconds(),
		"total_duration":    time.Since(start).Nanoseconds(),
	})
}

// base64Embedding is OpenAI's encoding_format=base64: the vector as
// little-endian float32 bytes, base64-encoded.
func base64Embedding(vec []float64) string {
	buf := make([]byte, 4*len(vec))
	for i, v := range vec {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(float32(v)))
	}
	return base64.StdEncoding.EncodeToString(buf)
}

// headerSafe flattens an error into a single-line header value.
func headerSafe(s string) string {
	s = strings.Map(func(r rune) rune {
		if r < 0x20 || r == 0x7f {
			return ' '
		}
		return r
	}, s)
	if len(s) > 240 {
		s = s[:240]
	}
	return strings.ToValidUTF8(s, "")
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
	Mirostat         *int            `json:"mirostat"`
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
	// Legacy/unsupported OpenAI fields: rejected explicitly below
	// instead of silently generating prose the agent cannot use.
	Functions     json.RawMessage `json:"functions"`
	FunctionCall  json.RawMessage `json:"function_call"`
	LogitBias     json.RawMessage `json:"logit_bias"`
	Modalities    []string        `json:"modalities"`
	Audio         json.RawMessage `json:"audio"`
	StreamOptions *struct {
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
	parallel     bool   // parallel_tool_calls (default true)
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

// validToolName allows the names agent frameworks actually send,
// including dotted MCP-style names (server.tool), and rejects names
// that would break the <tool_call>/<function=name> wire formats.
func validToolName(name string) bool {
	if name == "" || len(name) > 128 {
		return false
	}
	for _, c := range name {
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' ||
			c == '_' || c == '-' || c == '.') {
			return false
		}
	}
	return true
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
			// OpenAI json_object means a JSON *object*; an array or
			// scalar reply is invalid and gets the repair round.
			return &serveFormat{Kind: "json_object"}, nil
		case "json_schema":
			if p.ResponseFormat.JSONSchema == nil || len(p.ResponseFormat.JSONSchema.Schema) == 0 {
				return nil, fmt.Errorf("response_format.json_schema.schema required")
			}
			var schemaObj map[string]any
			if json.Unmarshal(p.ResponseFormat.JSONSchema.Schema, &schemaObj) != nil {
				return nil, fmt.Errorf("response_format.json_schema.schema must be a JSON schema object")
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
	if len(p.Functions) > 0 && string(p.Functions) != "null" {
		badRequest(w, r, "legacy functions not supported; send tools + tool_choice instead")
		return nil, false
	}
	if len(p.FunctionCall) > 0 && string(p.FunctionCall) != "null" {
		badRequest(w, r, "legacy function_call not supported; send tool_choice instead")
		return nil, false
	}
	if len(p.LogitBias) > 0 && string(p.LogitBias) != "null" && string(p.LogitBias) != "{}" {
		badRequest(w, r, "logit_bias not supported by the native sampler yet")
		return nil, false
	}
	for _, modality := range p.Modalities {
		if modality != "text" {
			badRequest(w, r, "modality %q not supported (text only)", modality)
			return nil, false
		}
	}
	if len(p.Audio) > 0 && string(p.Audio) != "null" {
		badRequest(w, r, "audio output not supported (text only)")
		return nil, false
	}
	if p.Options != nil && p.Options.Mirostat != nil && *p.Options.Mirostat != 0 {
		badRequest(w, r, "options.mirostat=%d not supported; use temperature/top_p/top_k", *p.Options.Mirostat)
		return nil, false
	}
	modelName := p.Model
	explicitModel := modelName != ""
	if modelName == "" {
		modelName = "qwen2.5:0.5b"
	}
	m, err := resolveServeModel(modelName)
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
		if !validToolName(tool.Name) {
			badRequest(w, r, "tool name %q invalid, want [A-Za-z0-9_.-]{1,128}", tool.Name)
			return nil, false
		}
		if seenTools[tool.Name] {
			badRequest(w, r, "duplicate tool %q", tool.Name)
			return nil, false
		}
		seenTools[tool.Name] = true
		if len(tool.Parameters) > 0 {
			// A non-object parameters schema would silently disable
			// argument validation; reject it as the client bug it is.
			var schemaObj map[string]any
			if json.Unmarshal(tool.Parameters, &schemaObj) != nil {
				badRequest(w, r, "tool %s parameters must be a JSON schema object", tool.Name)
				return nil, false
			}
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
	if numCtx < 0 || numCtx > 1048576 {
		badRequest(w, r, "num_ctx %d out of range 0-1048576 (0 = auto)", numCtx)
		return nil, false
	}
	if sampler.RepeatLastN < 0 {
		badRequest(w, r, "repeat_last_n %d invalid, want >= 0", sampler.RepeatLastN)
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
	parallel := p.ParallelToolCalls == nil || *p.ParallelToolCalls
	explicitMax := p.MaxTokens != nil || p.MaxCompletionTokens != nil ||
		(p.Options != nil && p.Options.NumPredict != nil)
	// The llama.cpp legacy path caps output at a fixed 128 tokens,
	// ignores stop/think and cannot do tools/structured reliably:
	// any request needing those semantics prefers the native engine
	// (serve_native.go routing), even for small dense models.
	preferNative := format != nil || len(stop) > 0 || think != "" ||
		(len(tools) > 0 && toolChoice != "none") ||
		(explicitMax && maxTokens > 128)
	return &parsedGen{
		req: serveGenRequest{
			Model: m, Mode: mode, Messages: messages, Prompt: prompt,
			System: p.System, Raw: p.Raw, Sampler: sampler,
			MaxTokens: maxTokens, Stop: stop, NumCtx: numCtx, Think: think,
			PreferNative: preferNative,
		},
		stream:       stream,
		includeUsage: p.StreamOptions != nil && p.StreamOptions.IncludeUsage,
		tools:        tools, toolChoice: toolChoice, parallel: parallel, format: format,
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
		instruction += toolInstructionFor(pg.req.Model, pg.tools, pg.toolChoice, pg.parallel)
		if req.Think == "" {
			req.Think = "low"
			if pg.toolChoice != "auto" {
				req.Think = "off" // explicitly required action
			}
		}
	} else if len(pg.tools) > 0 && req.Think == "" {
		req.Think = "off"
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
	return pg.format != nil || len(pg.tools) > 0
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

// classifyGenError maps engine failures onto actionable API errors:
// a giant/unsupported model is 422 with the command that explains
// why, a cold CDN fetch failure is 502 (retry/prewarm), context
// overflow is 400. Never a fake answer, never a bare 500 when the
// cause is known.
func classifyGenError(m Model, err error, load bool) error {
	msg := err.Error()
	lower := strings.ToLower(msg)
	switch {
	case strings.Contains(lower, "exceeds context") || strings.Contains(lower, "context budget"):
		return &serveError{http.StatusBadRequest, "context_length_exceeded",
			msg + " (shorten the history/prompt, raise options.num_ctx, or lower max_tokens)"}
	case strings.Contains(lower, "unsupported") || strings.Contains(lower, "not supported") ||
		strings.Contains(lower, "no native") || strings.Contains(lower, "assembly") ||
		strings.Contains(lower, "above automatic llama.cpp download budget") ||
		strings.Contains(lower, "size of") && strings.Contains(lower, "unknown"):
		return &serveError{http.StatusUnprocessableEntity, "model_not_supported",
			fmt.Sprintf("%s (inspect: lightllama analyze %s ; capabilities: lightllama capabilities %s ; prewarm: lightllama prewarm %s)", msg, m.Name, m.Name, m.Name)}
	case strings.Contains(lower, "dial") || strings.Contains(lower, "connection") ||
		strings.Contains(lower, "timeout") || strings.Contains(lower, "deadline") ||
		strings.Contains(lower, "http 4") || strings.Contains(lower, "http 5") ||
		strings.Contains(lower, "status 4") || strings.Contains(lower, "status 5") ||
		strings.Contains(lower, "no such host") || strings.Contains(lower, "eof"):
		return &serveError{http.StatusBadGateway, "model_fetch_failed",
			fmt.Sprintf("%s (cold weight fetch failed; retry, or prewarm first: lightllama prewarm %s)", msg, m.Name)}
	}
	if load {
		return &serveError{http.StatusInternalServerError, "model_load_failed", msg}
	}
	return &serveError{http.StatusInternalServerError, "generation_failed", msg}
}

// runGeneration executes one parsed request (plus one repair round
// for invalid tool/structured output). emitDelta, when non-nil,
// receives thinking/content deltas live; in buffered mode
// (tools/format) content is held until validated (a half-streamed
// tool call is worse than none) but thinking still streams live, so
// an agent watching a cold MoE turn sees progress beyond heartbeats.
func (s *serveMux) runGeneration(ctx context.Context, pg *parsedGen, emitDelta func(thinkDelta) error) (*genOutcome, error) {
	start := time.Now()
	loadDuration, err := s.acquire(ctx, pg.req.Model, pg.keepAlive)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, classifyGenError(pg.req.Model, err, true)
	}
	defer s.release(pg.req.Model)

	out := &genOutcome{finishReason: "stop", loadDuration: loadDuration}
	attempt := func(req serveGenRequest) (serveGenResult, error) {
		parser := &thinkStreamParser{}
		contentStarted := false
		emit := func(chunk string) error {
			if emitDelta == nil {
				return nil
			}
			for _, d := range parser.push(chunk) {
				if pg.buffered() {
					contentStarted = contentStarted || d.Content != ""
					d.Content = "" // validated content ships whole, later
					if contentStarted {
						// A tag inside a quoted code argument is not
						// new reasoning to stream as a separate field.
						d.Thinking = ""
					}
				}
				if d.Thinking == "" && d.Content == "" {
					continue
				}
				if err := emitDelta(d); err != nil {
					return err
				}
			}
			return nil
		}
		res, err := s.backend.Generate(ctx, req, emit)
		if err == nil && emitDelta != nil {
			for _, d := range parser.flush() {
				if pg.buffered() {
					contentStarted = contentStarted || d.Content != ""
					d.Content = ""
					if contentStarted {
						d.Thinking = ""
					}
				}
				if d.Thinking == "" && d.Content == "" {
					continue
				}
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
		return nil, classifyGenError(pg.req.Model, err, false)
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
		// Tools first: when a client sends both tools and a format,
		// a tool call is a valid turn and the format constrains only
		// text answers (validating the <tool_call> block as JSON
		// first made the combination unusable).
		if len(pg.tools) > 0 {
			calls, rest, attempted, perr := parseToolCallsFor(pg.req.Model, content, pg.tools, pg.toolChoice, pg.parallel)
			switch {
			case perr != nil && attempted:
				invalid, invalidCode = perr, "invalid_tool_call"
			case len(calls) > 0:
				if !pg.parallel && len(calls) > 1 {
					invalid = fmt.Errorf("parallel_tool_calls=false but the model called %d tools; call exactly one", len(calls))
					invalidCode = "invalid_tool_call"
				}
				if invalid == nil && pg.toolChoice != "auto" && pg.toolChoice != "required" && pg.toolChoice != "none" {
					for _, c := range calls {
						if c.Name != pg.toolChoice {
							invalid = fmt.Errorf("tool_choice requires calling only %q, model also called %q", pg.toolChoice, c.Name)
							invalidCode = "invalid_tool_call"
							break
						}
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
		if invalid == nil && len(pg.tools) > 0 && len(out.toolCalls) == 0 && strings.TrimSpace(content) == "" {
			invalid, invalidCode = fmt.Errorf("model produced no final reply or tool call"), "invalid_tool_call"
		}
		if invalid == nil && len(out.toolCalls) == 0 && pg.format != nil {
			canonical, perr := parseStructured(content, pg.format)
			if perr != nil {
				invalid, invalidCode = perr, "invalid_structured_output"
			} else {
				out.content = canonical
			}
		}
		if invalid == nil {
			break
		}
		if res.FinishReason == "length" {
			invalid = fmt.Errorf("%w (reply hit max_tokens=%d; increase max_tokens)", invalid, pg.req.MaxTokens)
		}
		maxRepairs := 1
		if invalidCode == "invalid_tool_call" {
			maxRepairs = 2 // bounded retry, never execute a rejected call
		}
		if round >= maxRepairs {
			return nil, &serveError{http.StatusBadGateway, invalidCode,
				fmt.Sprintf("%v (after %d repair attempt(s); raw reply: %.500s)", invalid, maxRepairs, content)}
		}
		repair := req
		correction := fmt.Sprintf("Your previous reply was invalid: %v. Reply again correctly, following the instructions exactly, with no extra commentary.", invalid)
		if invalidCode == "invalid_tool_call" {
			repair.Think = "off"
			repair.PreferNative = true
			correction = toolcall.RepairPromptWithOptions(invalid, toToolcallTools(pg.tools), toolFamily(pg.req.Model), content, pg.toolChoice, pg.parallel)
			if pg.toolChoice == "auto" && strings.TrimSpace(content) == "" {
				correction = "Your previous reply had no final answer. Answer directly or emit a complete valid tool call if needed. Do not output only reasoning."
			}
		}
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
			return nil, classifyGenError(pg.req.Model, err, false)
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
	// Bounded queue: one generation at a time (single engine), at
	// most maxQueue waiting. Beyond that, 429 now beats heartbeats
	// for the length of someone else's cold MoE turn.
	if s.queueReserve() {
		w.Header().Set("Retry-After", "30")
		writeAPIError(w, r, http.StatusTooManyRequests, "rate_limit_exceeded",
			fmt.Sprintf("generation queue full (%d waiting, one engine); retry later or raise LIGHTLLAMA_SERVE_QUEUE", s.maxQueue))
		return
	}
	ctx := r.Context()
	deltas := make(chan thinkDelta, 64)
	done := make(chan genRunResult, 1)
	go func() {
		// Wait for the engine (heartbeat streams meanwhile), but
		// leave the queue immediately if the client disconnects.
		release, qerr := s.queueWait(ctx)
		if qerr != nil {
			done <- genRunResult{nil, qerr}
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
		// Free the engine before signalling: the next queued turn
		// (or a fresh request) starts without waiting for this
		// handler to finish writing its response.
		release()
		done <- genRunResult{out, err}
	}()

	if !pg.stream {
		// JSON has no heartbeat frame. After the first keepalive
		// interval, commit headers and flush JSON whitespace
		// periodically; parsers ignore it and the final object is
		// unchanged. Fast errors before that keep real HTTP status.
		var tick <-chan time.Time
		var ticker *time.Ticker
		if s.heartbeat > 0 {
			ticker = time.NewTicker(s.heartbeat)
			tick = ticker.C
			defer ticker.Stop()
		}
		committed := false
		cw := &committedResponseWriter{ResponseWriter: w}
		w = cw
		flusher, _ := w.(http.Flusher)
		for {
			select {
			case <-ctx.Done():
				return
			case <-tick:
				if !committed {
					committed = true
					w.Header().Set("Content-Type", "application/json")
					w.Header().Set("Cache-Control", "no-cache")
					w.Header().Set("X-Accel-Buffering", "no")
					w.Header().Set("X-LightLlama-Keepalive", "json-whitespace")
					w.WriteHeader(http.StatusOK)
				}
				fmt.Fprint(w, "\n")
				if flusher != nil {
					flusher.Flush()
				}
			case res := <-done:
				if res.err != nil {
					if committed {
						// Status already sent; return protocol-shaped
						// JSON error object, never a fake answer.
						code, msg := "generation_failed", res.err.Error()
						var se *serveError
						if errors.As(res.err, &se) {
							code, msg = se.code, se.msg
						}
						if strings.HasPrefix(r.URL.Path, "/v1/") {
							data, _ := json.Marshal(map[string]any{"error": map[string]any{"message": msg, "type": "server_error", "param": nil, "code": code}})
							fmt.Fprintln(w, string(data))
						} else {
							data, _ := json.Marshal(map[string]any{"error": msg})
							fmt.Fprintln(w, string(data))
						}
						if flusher != nil {
							flusher.Flush()
						}
					} else {
						writeGenError(w, r, res.err)
					}
					return
				}
				s.writeFinalJSON(w, r, pg, res.out)
				return
			}
		}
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
// keep_alive=0 unloads it. It does not queue behind a running
// generation: preloading the next model while a turn runs is the
// point, and acquire/loadMu make it safe. Unloading a busy model
// reports done_reason=unload_pending (it unloads when the turn
// ends) instead of claiming an unload that has not happened.
func (s *serveMux) loadOnly(w http.ResponseWriter, r *http.Request, pg *parsedGen) {
	reason := "load"
	if pg.keepAlive != nil && *pg.keepAlive == 0 {
		if s.unloadNow(pg.req.Model) {
			reason = "unload"
		} else if s.isLoaded(pg.req.Model.Name) {
			reason = "unload_pending"
		} else {
			reason = "unload" // was not loaded; nothing to do
		}
	} else {
		_, err := s.acquire(r.Context(), pg.req.Model, pg.keepAlive)
		if err == nil {
			s.release(pg.req.Model)
		}
		if err != nil {
			writeGenError(w, r, classifyGenError(pg.req.Model, err, true))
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
			"model": pg.req.Model.Name, "system_fingerprint": "lightllama-" + buildVersion(),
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
	started := time.Now()
	flusher, _ := w.(http.Flusher)
	flush := func() {
		if flusher != nil {
			flusher.Flush()
		}
	}
	// DSH/agent keepalive: headers and a first valid empty chunk are
	// flushed immediately, before queue/prefill/CDN work can look
	// like a hung connection. Errors after this point are protocol
	// error frames, never fake answer tokens.
	committed := false
	roleSent := false
	commit := func() {
		if committed {
			return
		}
		committed = true
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("X-Accel-Buffering", "no")
		w.Header().Set("Connection", "keep-alive")
		w.Header().Set("X-LightLlama-Keepalive", "stream")
		if isOpenAI {
			w.Header().Set("Content-Type", "text/event-stream")
		} else {
			w.Header().Set("Content-Type", "application/x-ndjson")
		}
		w.WriteHeader(http.StatusOK)
		flush()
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
	writeOllamaProgress := func(prog serveProgress) {
		chunk := map[string]any{
			"model": pg.req.Model.Name, "created_at": time.Now().UTC().Format(time.RFC3339Nano),
			"done": false, "lightllama": map[string]any{"keepalive": true, "progress": prog},
		}
		if isChat {
			chunk["message"] = map[string]any{"role": "assistant", "content": "", "thinking": ""}
		} else {
			chunk["response"] = ""
			chunk["thinking"] = ""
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
		prog := currentServeProgress(started)
		sendRole()
		commit()
		if isOpenAI {
			eta := "unknown"
			if prog.ETAS != nil {
				eta = fmt.Sprintf("%.1fs", *prog.ETAS)
			}
			fmt.Fprintf(w, ": lightllama keepalive phase=%s elapsed=%.1fs eta=%s layer=%d/%d generated=%d\n\n",
				prog.Phase, prog.ElapsedS, eta, prog.Layer, prog.Layers, prog.Generated)
			flush()
			// Also a valid empty delta: some clients only reset
			// their idle timer on data events, not SSE comments.
			writeOpenAI(map[string]any{"content": ""}, nil)
		} else {
			writeOllamaProgress(prog)
		}
	}
	// Immediate first valid chunk (role/empty), flushed now.
	heartbeat()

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
				// Validated content/tool calls arrive as one delta.
				// Thinking already streamed live during generation;
				// resending it here would duplicate it.
				if isOpenAI {
					delta := map[string]any{}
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
					writeOllama(out.content, "", out.toolCalls)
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
