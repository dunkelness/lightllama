package main

// Native serve backend: real generation through the LightLlama
// engine (the native-run path) for every model it can assemble,
// dense or huge MoE, streamed token by token. Sessions are cached
// per model so keep_alive means something: Load assembles the
// session (shard headers + tokenizer + trunk wiring; weights still
// stream from CDN/SSD cache per forward), Unload drops it.
//
// LIGHTLLAMA_SERVE_ENGINE:
//   auto   (default) small dense fallback-eligible models run on
//          llama.cpp for plain chat (fast), but requests needing
//          semantics that path cannot honour (tools/structured
//          output, stop, think, explicit max_tokens>128) run native
//          first. MoE/huge models always run native (CDN/SSD expert
//          streaming). If native assembly/generation fails before
//          the first token and llama.cpp/Colibri can run the model,
//          fall back to it; a failure after tokens were emitted is
//          returned, never papered over.
//   native never fall back.
//   llama  always the llama.cpp/Colibri runModel path (no token
//          streaming, fixed output cap, sampling options ignored by
//          that path — explicit operator choice).

import (
	"context"
	"fmt"
	"math/rand"
	"os"
	"strings"
	"sync"
	"time"
)

var errStopSequence = fmt.Errorf("stop sequence reached")

type nativeServeBackend struct {
	mu       sync.Mutex
	sessions map[string]*nativeSession
	loading  map[string]*sessionLoad
	engine   string
	legacy   legacyBackend
}

// sessionLoad is one in-flight native assembly: concurrent callers
// share it instead of serialising behind the backend mutex for the
// minutes a cold MoE header map can take, and an Unload during the
// load marks it discarded so the finished session is not cached.
type sessionLoad struct {
	done      chan struct{}
	session   *nativeSession
	err       error
	discarded bool
}

func newNativeServeBackend() *nativeServeBackend {
	// LIGHTLLAMA_SERVE_ENGINE overrides the shared LIGHTLLAMA_ENGINE
	// (run/serve) selector.
	engine := strings.ToLower(os.Getenv("LIGHTLLAMA_SERVE_ENGINE"))
	if engine == "" {
		engine = strings.ToLower(os.Getenv("LIGHTLLAMA_ENGINE"))
	}
	switch engine {
	case "native", "llama":
	default:
		engine = "auto"
	}
	return &nativeServeBackend{
		sessions: map[string]*nativeSession{},
		loading:  map[string]*sessionLoad{},
		engine:   engine,
		legacy:   legacyBackend{run: runModel},
	}
}

func (b *nativeServeBackend) session(m Model) (*nativeSession, time.Duration, error) {
	b.mu.Lock()
	if s, ok := b.sessions[m.Name]; ok {
		b.mu.Unlock()
		return s, 0, nil
	}
	if load, ok := b.loading[m.Name]; ok {
		b.mu.Unlock()
		start := time.Now()
		<-load.done
		if load.err != nil {
			return nil, 0, load.err
		}
		return load.session, time.Since(start), nil
	}
	load := &sessionLoad{done: make(chan struct{})}
	b.loading[m.Name] = load
	b.mu.Unlock()

	start := time.Now()
	telemetrySetModel(m, "native")
	telemetrySetPhase("loading")
	s, err := openNativeSession(m)

	b.mu.Lock()
	load.session, load.err = s, err
	if err == nil && !load.discarded {
		b.sessions[m.Name] = s
	}
	delete(b.loading, m.Name)
	close(load.done)
	b.mu.Unlock()
	if err != nil {
		return nil, 0, err
	}
	return s, time.Since(start), nil
}

// coliConfiguredFor reports whether Colibri delegation is configured
// for exactly this model (COLI_MODEL_NAME, when set, must match —
// answering with a different model than requested is never ok).
func coliConfiguredFor(m Model) bool {
	if os.Getenv("COLI_BIN") == "" || os.Getenv("COLI_MODEL") == "" {
		return false
	}
	name := os.Getenv("COLI_MODEL_NAME")
	return name == "" || name == m.Name
}

func (b *nativeServeBackend) canFallback(m Model) bool {
	if strings.EqualFold(os.Getenv("LIGHTLLAMA_FALLBACK"), "none") {
		return false
	}
	return fallbackEligible(m) || coliConfiguredFor(m)
}

// usesLegacy is the auto-routing decision, shared by Load and
// Generate so a load-only request never assembles a native session
// for a model whose turns will run on llama.cpp anyway:
//   - engine=llama: always legacy.
//   - auto + small dense fallback-eligible: legacy (fast), UNLESS
//     the request needs semantics legacy cannot honour
//     (PreferNative: tools/structured/stop/think/max_tokens>128),
//     in which case native runs first and legacy is only the
//     pre-first-token fallback.
//   - auto + Colibri configured for this model and not
//     fallback-eligible (huge MoE delegation): legacy/Colibri.
//   - everything else (MoE, huge dense): native.
func (b *nativeServeBackend) usesLegacy(req serveGenRequest) bool {
	switch b.engine {
	case "llama":
		return true
	case "native":
		return false
	}
	m := req.Model
	if fallbackEligible(m) && !strings.Contains(m.Kind, "moe") {
		return !req.PreferNative
	}
	return coliConfiguredFor(m) && !fallbackEligible(m)
}

func (b *nativeServeBackend) Load(_ context.Context, m Model) error {
	if b.usesLegacy(serveGenRequest{Model: m}) {
		return nil // turns run on llama.cpp/Colibri; nothing to assemble
	}
	_, _, err := b.session(m)
	if err != nil && b.engine == "auto" && b.canFallback(m) {
		fmt.Fprintf(os.Stderr, "serve: native load of %s failed (%v); llama.cpp fallback armed\n", m.Name, err)
		return nil
	}
	return err
}

func (b *nativeServeBackend) Unload(m Model) {
	b.mu.Lock()
	delete(b.sessions, m.Name)
	if load, ok := b.loading[m.Name]; ok {
		load.discarded = true // do not cache when assembly finishes
	}
	empty := len(b.sessions) == 0
	b.mu.Unlock()
	if empty {
		telemetryClearModel()
	}
}

func (b *nativeServeBackend) Generate(ctx context.Context, req serveGenRequest, emit func(string) error) (serveGenResult, error) {
	if b.usesLegacy(req) {
		return b.legacy.Generate(ctx, req, emit)
	}
	if b.engine == "auto" && req.PreferNative && fallbackEligible(req.Model) && !strings.Contains(req.Model.Kind, "moe") {
		fmt.Fprintf(os.Stderr, "serve: native engine for %s (request needs tools/structured/stop/think/max_tokens semantics llama.cpp legacy cannot honour)\n", req.Model.Name)
	}
	emitted := false
	trackingEmit := func(chunk string) error {
		if chunk != "" {
			emitted = true
		}
		if emit == nil {
			return nil
		}
		return emit(chunk)
	}
	res, err := b.generateNative(ctx, req, trackingEmit)
	if err != nil && !emitted && b.engine == "auto" && b.canFallback(req.Model) && ctx.Err() == nil {
		fmt.Fprintf(os.Stderr, "serve: native generation for %s failed before first token (%v); falling back to llama.cpp/Colibri path\n", req.Model.Name, err)
		return b.legacy.Generate(ctx, req, emit)
	}
	return res, err
}

func (b *nativeServeBackend) generateNative(ctx context.Context, req serveGenRequest, emit func(string) error) (serveGenResult, error) {
	session, loadDuration, err := b.session(req.Model)
	if err != nil {
		return serveGenResult{}, err
	}
	res, err := session.generateServe(ctx, req, emit)
	res.LoadDuration += loadDuration
	return res, err
}

// reasoningEffortFor maps the API-neutral think level onto each
// template family's vocabulary; "" keeps the template default.
func reasoningEffortFor(family, think string) string {
	if think == "" {
		return ""
	}
	switch family {
	case "qwen4-chatml":
		switch think {
		case "off":
			return "off"
		case "low":
			return "low"
		case "xhigh":
			return "xhigh"
		default:
			return "high"
		}
	case "deepseek":
		if think == "off" {
			return "none"
		}
		return think
	case "glimmer":
		if think == "off" {
			return "low" // glimmer has no off; lowest strength
		}
		return think
	}
	return ""
}

// startsInThink reports whether the generation prompt itself opens a
// <think> block (qwen4/deepseek thinking modes), so the streamed
// text can be prefixed with the opener the model will close.
func startsInThink(family, effort string) bool {
	switch family {
	case "qwen4-chatml":
		return effort != "off"
	case "deepseek":
		return effort != "none"
	}
	return false
}

// generateServe is nativeSession generation with serve options:
// sampler, stop sequences, think level, raw/chat modes, token
// streaming with abort, and usage/finish reporting.
func (s *nativeSession) generateServe(ctx context.Context, req serveGenRequest, emit func(string) error) (serveGenResult, error) {
	start := time.Now()
	// Topic/conversation/token context for the index ML predictor.
	{
		chat := make([]ChatMessage, 0, len(req.Messages)+2)
		if req.System != "" {
			chat = append(chat, ChatMessage{Role: "system", Content: req.System})
		}
		for _, msg := range req.Messages {
			chat = append(chat, ChatMessage{Role: msg.Role, Content: msg.Content})
		}
		if req.Prompt != "" {
			chat = append(chat, ChatMessage{Role: "user", Content: req.Prompt})
		}
		s.index.beginGeneration(chat)
	}
	family := s.tok.ChatFamily()
	effort := reasoningEffortFor(family, req.Think)
	raw := req.Raw || req.Mode == "completion"

	var ids []int
	var err error
	var estimateText string
	if raw {
		estimateText = req.Prompt
		ids, err = s.tok.Encode(req.Prompt, EncodeOptions{})
	} else {
		messages := req.Messages
		if req.Mode != "chat" {
			messages = nil
			if req.System != "" {
				messages = append(messages, serveMessage{Role: "system", Content: req.System})
			}
			messages = append(messages, serveMessage{Role: "user", Content: req.Prompt})
		}
		chat := make([]ChatMessage, 0, len(messages))
		var est strings.Builder
		for _, msg := range messages {
			chat = append(chat, ChatMessage{Role: msg.Role, Content: msg.Content})
			est.WriteString(msg.Content)
			est.WriteByte('\n')
		}
		estimateText = est.String()
		ids, err = s.tok.EncodeChat(chat, ChatOptions{AddGenerationPrompt: true, ReasoningEffort: effort})
		if err != nil {
			fmt.Fprintf(os.Stderr, "serve: chat template failed for %s (%v); falling back to plain transcript prompt\n", s.m.Name, err)
			ids, err = s.tok.Encode(transcriptPrompt(chat), EncodeOptions{})
			effort = "" // no template, no opened think block
		}
	}
	if err != nil {
		return serveGenResult{}, fmt.Errorf("native decode: encode prompt: %w", err)
	}

	plan := autoContextPlan(s.m, estimateText, 0)
	if req.NumCtx > 0 {
		plan.ContextTokens = req.NumCtx
	}
	plan, err = normalizeContextPlan(s.m, estimateText, plan)
	if err != nil {
		return serveGenResult{}, err
	}
	maxNew, err := fitContextBudget(len(ids), req.MaxTokens, plan)
	if err != nil {
		return serveGenResult{}, err
	}
	if s.arch != nil {
		applyContextPlan(s.arch, plan)
	}
	fmt.Fprintf(os.Stderr, "serve: native %s model=%s prompt_tokens=%d max_new=%d context=%d kv=%s\n",
		s.describe, s.m.Name, len(ids), maxNew, plan.ContextTokens, plan.KVType)

	var rng *rand.Rand
	if req.Sampler.Seed >= 0 {
		rng = rand.New(rand.NewSource(req.Sampler.Seed))
	}
	filter := newStopFilter(req.Stop)
	dec := s.tok.NewIncrementalDecoder(true)
	if !raw {
		dec = s.tok.NewChatIncrementalDecoder()
	}
	var full strings.Builder
	var emitErr error
	send := func(chunk string) bool {
		if chunk == "" {
			return true
		}
		full.WriteString(chunk)
		if emit != nil {
			if err := emit(chunk); err != nil {
				emitErr = err
				return false
			}
		}
		return true
	}
	if !raw && startsInThink(family, effort) {
		if !send("<think>") {
			return serveGenResult{Text: full.String()}, emitErr
		}
	}
	defer telemetryBeginGeneration(s.m, "native", len(ids), maxNew, plan.ContextTokens)()
	out, _, hitEOS, genErr := s.generate(ids, maxNew, req.Sampler, s.stop, rng, func(id int) error {
		telemetryToken()
		if ctx.Err() != nil {
			return ctx.Err()
		}
		chunk, derr := dec.Push([]int{id})
		if derr != nil {
			emitErr = derr
			return derr
		}
		if !send(filter.push(chunk)) {
			return emitErr
		}
		if filter.stopped {
			return errStopSequence
		}
		return nil
	})
	if genErr == errStopSequence {
		genErr = nil
	}
	if emitErr == nil && !filter.stopped && ctx.Err() == nil {
		if tail := dec.Flush(); tail != "" {
			send(filter.push(tail))
		}
		if !filter.stopped {
			send(filter.flush())
		}
	}
	if s.index != nil {
		s.index.flush()
		fmt.Fprintf(os.Stderr, "serve: %s\n", s.index.metricsString())
	}
	res := serveGenResult{
		Text: full.String(), PromptTokens: len(ids), CompletionTokens: len(out),
		EvalDuration: time.Since(start),
	}
	switch {
	case ctx.Err() != nil:
		return res, ctx.Err()
	case emitErr != nil:
		return res, emitErr
	case genErr != nil:
		return res, genErr
	case filter.stopped || hitEOS:
		res.FinishReason = "stop"
	case maxNew > 0 && len(out) >= maxNew:
		res.FinishReason = "length"
	default:
		res.FinishReason = "stop"
	}
	return res, nil
}
