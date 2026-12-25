package main

// Native serve backend: real generation through the LightLlama
// engine (the native-run path) for every model it can assemble,
// dense or huge MoE, streamed token by token. Sessions are cached
// per model so keep_alive means something: Load assembles the
// session (shard headers + tokenizer + trunk wiring; weights still
// stream from CDN/SSD cache per forward), Unload drops it.
//
// LIGHTLLAMA_SERVE_ENGINE:
//   auto   (default) native first; if native assembly/generation
//          fails before the first token and the model is runnable
//          via llama.cpp (or COLI_BIN/COLI_MODEL delegation is
//          configured), fall back to that path. A failure after
//          tokens were emitted is returned, never papered over.
//   native never fall back.
//   llama  always the llama.cpp/Colibri runModel path (no token
//          streaming, sampling options ignored by that path).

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
	engine   string
	legacy   legacyBackend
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
		engine:   engine,
		legacy:   legacyBackend{run: runModel},
	}
}

func (b *nativeServeBackend) session(m Model) (*nativeSession, time.Duration, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if s, ok := b.sessions[m.Name]; ok {
		return s, 0, nil
	}
	start := time.Now()
	s, err := openNativeSession(m)
	if err != nil {
		return nil, 0, err
	}
	b.sessions[m.Name] = s
	return s, time.Since(start), nil
}

func (b *nativeServeBackend) Load(_ context.Context, m Model) error {
	if b.engine == "llama" {
		return nil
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
	b.mu.Unlock()
}

func (b *nativeServeBackend) canFallback(m Model) bool {
	if strings.EqualFold(os.Getenv("LIGHTLLAMA_FALLBACK"), "none") {
		return false
	}
	return fallbackEligible(m) || (os.Getenv("COLI_BIN") != "" && os.Getenv("COLI_MODEL") != "" && (os.Getenv("COLI_MODEL_NAME") == "" || os.Getenv("COLI_MODEL_NAME") == m.Name))
}

func (b *nativeServeBackend) Generate(ctx context.Context, req serveGenRequest, emit func(string) error) (serveGenResult, error) {
	if b.engine == "llama" || (b.engine == "auto" && fallbackEligible(req.Model) && !strings.Contains(req.Model.Kind, "moe")) || (b.engine == "auto" && os.Getenv("COLI_BIN") != "" && os.Getenv("COLI_MODEL") != "" && !fallbackEligible(req.Model)) {
		return b.legacy.Generate(ctx, req, emit)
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
	out, _, hitEOS, genErr := s.generate(ids, maxNew, req.Sampler, s.stop, rng, func(id int) error {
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
