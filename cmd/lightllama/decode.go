package main

import (
	"errors"
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"runtime/debug"
	"strconv"
	"strings"
	"time"
)

// errStopGeneration aborts GenerateStream from the token callback
// (chat Ctrl-C, or a decode failure already recorded by the caller).
var errStopGeneration = errors.New("generation stopped by caller")

// applyNativeMemoryLimit honours LIGHTLLAMA_MEM_LIMIT_MB as a Go soft
// memory limit (debug.SetMemoryLimit) so a native forward on a small VM
// GCs hard instead of growing into the OOM killer (exit 137). An
// explicit GOMEMLIMIT in the environment wins and is left alone.
// Returns the limit applied in bytes, 0 = none.
func applyNativeMemoryLimit() int64 {
	if os.Getenv("GOMEMLIMIT") != "" {
		return 0
	}
	v := os.Getenv("LIGHTLLAMA_MEM_LIMIT_MB")
	if v == "" {
		return 0
	}
	mb, err := strconv.ParseInt(v, 10, 64)
	if err != nil || mb <= 0 {
		fmt.Fprintf(os.Stderr, "native-decode: ignoring LIGHTLLAMA_MEM_LIMIT_MB=%q (want positive MiB)\n", v)
		return 0
	}
	limit := mb << 20
	debug.SetMemoryLimit(limit)
	return limit
}

// normalizeContextPlan fills a zero/partial plan from autoContextPlan
// and rejects a KV type the native cache cannot store, so the context
// printed by the CLI is always a context the decoder can apply.
func normalizeContextPlan(m Model, prompt string, plan ContextPlan) (ContextPlan, error) {
	if plan.ContextTokens <= 0 || plan.KVType == "" {
		plan = autoContextPlan(m, prompt, 0)
	}
	if plan.KVType != "q8_0" && plan.KVType != "q4_0" && plan.KVType != "f32" {
		return plan, fmt.Errorf("native decode: unsupported KV type %q (want f32, q8_0 or q4_0)", plan.KVType)
	}
	return plan, nil
}

// fitContextBudget applies the plan's context as a hard position
// budget: a prompt that alone exceeds it is a clear error, and
// generation is capped so prompt+generated never exceeds it. This is
// the bound every native architecture honours (generic KV eviction,
// qwen4exp QSA state and deepseek41 compressed state are
// architecture-defined and must not be evicted by the CLI plan).
func fitContextBudget(promptTokens, maxNew int, plan ContextPlan) (int, error) {
	if promptTokens > plan.ContextTokens {
		return 0, fmt.Errorf("native decode: prompt is %d tokens, exceeds context %d (shorten the prompt or raise LIGHTLLAMA_CONTEXT)", promptTokens, plan.ContextTokens)
	}
	if room := plan.ContextTokens - promptTokens; maxNew > room {
		maxNew = room
	}
	return maxNew, nil
}

// applyContextPlan wires the printed plan into the generic native KV:
// quantized K/V at plan.KVType and a per-layer cap of
// plan.ContextTokens (NewKV keeps a smaller sliding window where the
// architecture defines one).
func applyContextPlan(arch *archModel, plan ContextPlan) {
	arch.KVQuant = plan.KVType
	arch.KVMax = plan.ContextTokens
}

// nativeSession is one loaded native model (dense or MoE, any
// architecture the engine assembles: generic archModel, qwen4exp,
// deepseek41) kept open across chat turns, so `lightllama run`
// interactive does not re-inspect shards / re-assemble the trunk per
// message. Weights still stream from CDN/SSD cache per forward; the
// chat template is re-encoded per turn, and architectures with a
// prompt cache (generic KV, qwen4exp state) reuse the exact fed
// prefix and prefill only the suffix — bit-identical to re-prefill,
// which remains the fallback on any prefix/plan mismatch.
type nativeSession struct {
	m        Model
	info     *GGUFInfo
	tok      *Tokenizer
	stop     []int
	describe string // architecture summary for stderr diagnostics
	arch     *archModel
	encoder  *encoderModel // bert/nomic-bert embedding sessions (arch nil)
	index    *indexWiring  // persistent index: ranges + predictor (nil = fallback)
	rng      *rand.Rand
	lastGen  *nativeGenStats // last generateText real counts (chat /stats)
	effort   string          // family-neutral reasoning effort for chat (off|low|"")
	generate func(ids []int, maxNew int, cfg SamplerConfig, eos []int, rng *rand.Rand, onToken func(int) error) ([]int, fetchStats, bool, error)
}

// openNativeSession inspects the (possibly sharded, CDN-mapped) GGUF
// and assembles the architecture model. It fails explicitly on
// unsupported architectures/tensors; it never fabricates text.
func openNativeSession(m Model) (*nativeSession, error) {
	telemetrySetModel(m, "native")
	telemetrySetPhase("loading")
	if limit := applyNativeMemoryLimit(); limit > 0 {
		techLogf("native-decode: memory limit %d MiB (LIGHTLLAMA_MEM_LIMIT_MB)\n", limit>>20)
	}
	set, err := inspectShardModel(m)
	if err != nil {
		return nil, err
	}
	// Persistent index as principal range/predictor source
	// (index_wiring.go): loaded+validated if present, built from
	// these same headers if missing/stale, zero extra network.
	// Headers still supply metadata/tokenizer (not in the index).
	idxW := attachModelIndex(set)
	telemetrySetIndex(idxW.telemetryIndex())
	// Deep index is default-on for MoE: build it at session open
	// so the summary (and /stats) shows deep=on with real bytes,
	// not pending/off. Dense models stay off (adaptive rule).
	idxW.ensureOptIns()
	techLogf("native-decode: %s\n", idxW.summary())
	info := set.Merged
	if arch := info.Metadata["general.architecture"]; arch != "" {
		m2 := m
		m2.Architecture = arch
		telemetrySetModel(m2, "native")
	}
	if err := detectModelCapabilities(info).unsupportedError(); err != nil {
		return nil, err
	}
	tok, err := tokenizerFromGGUF(info)
	if err != nil {
		return nil, err
	}
	s := &nativeSession{m: m, info: info, tok: tok, index: idxW}
	// Stop on EOS and, when declared, EOT (Glimmer chat ends turns with
	// eot_token_id 200008, eos is 200001).
	s.stop = []int{tok.EOS}
	if eot := metadataID(info, "tokenizer.ggml.eot_token_id"); eot >= 0 && eot != tok.EOS {
		s.stop = append(s.stop, eot)
	}
	// Shard-aware assembly: info (merged) is only the metadata/tokenizer
	// view; weights must be fetched from each tensor's owning shard,
	// never from shard 1 at merged offsets. qwen4exp has its own trunk
	// assembly (hyper-connections/QSA/PLE, qwen4exp.go); everything else
	// goes through the generic architecture assembly.
	switch {
	case info.Metadata["general.architecture"] == "deepseek41":
		model, err := loadDS41ModelShards(set)
		if err != nil {
			return nil, fmt.Errorf("native deepseek41 assembly: %w", err)
		}
		telemetrySetLayers(model.cfg.Layers)
		s.describe = fmt.Sprintf("deepseek41 hidden=%d layers=%d heads=%d experts=%d topk=%d (position budget; compressed state is architecture-defined)",
			model.cfg.Hidden, model.cfg.Layers, model.cfg.NHead, model.cfg.Experts, model.cfg.TopK)
		s.generate = model.GenerateStream
	case isQwen4Exp(info):
		model, err := loadQwen4ModelShards(set)
		if err != nil {
			return nil, fmt.Errorf("native qwen4exp assembly: %w", err)
		}
		telemetrySetLayers(model.Cfg.Layers)
		s.describe = fmt.Sprintf("%s (position budget; QSA/SSM state is architecture-defined)", model.Cfg)
		if model.Cfg.PLE != nil && model.Cfg.PLE.EOS != tok.EOS {
			s.stop = append(s.stop, model.Cfg.PLE.EOS)
		}
		s.generate = model.GenerateStream
	case isEncoderArch(info):
		// Embedding-only session: bidirectional encoder trunk
		// (encoder.go), no lm-head, no generation. Chat/completion
		// against it fails by name instead of fabricating text.
		model, err := loadEncoderModelShards(set)
		if err != nil {
			return nil, fmt.Errorf("native encoder assembly: %w", err)
		}
		s.encoder = model
		s.describe = fmt.Sprintf("%s", model.Cfg)
		s.generate = func(ids []int, maxNew int, cfg SamplerConfig, eos []int, rng *rand.Rand, onToken func(int) error) ([]int, fetchStats, bool, error) {
			return nil, fetchStats{}, false, fmt.Errorf("architecture %s is an embedding-only encoder model; it cannot generate text (use /api/embed or /v1/embeddings)", model.Cfg.Arch)
		}
	default:
		arch, err := loadArchModelShards(set)
		if err != nil {
			return nil, fmt.Errorf("native architecture assembly: %w", err)
		}
		if arch.Cfg.ExpertCount > 0 {
			// Next-layer expert prefetch, shard-aware (fetch_cache.go).
			arch.prefetchNext = func(layer int, choices []ExpertChoice) {
				set.prefetchNextLayer(layer, choices)
			}
			arch.recordChoices = set.recordChoices
		}
		s.arch = arch
		telemetrySetLayers(arch.Cfg.Layers)
		s.describe = fmt.Sprintf("%s", arch.Cfg)
		s.generate = arch.GenerateStream
	}
	telemetrySetPhase("idle")
	return s, nil
}

// encodeMessages renders the full history with the model's chat
// template. Fallbacks are explicit on stderr, never silent: a model
// with no/unknown template gets a plain transcript prompt, and
// LIGHTLLAMA_RAW_PROMPT (bench mode) encodes a single user message
// verbatim with no template at all.
func (s *nativeSession) encodeMessages(messages []ChatMessage) ([]int, error) {
	if os.Getenv("LIGHTLLAMA_RAW_PROMPT") != "" && len(messages) == 1 && messages[0].Role == "user" {
		techLogf("native-decode: raw prompt (LIGHTLLAMA_RAW_PROMPT), no chat template\n")
		return s.tok.Encode(messages[0].Content, EncodeOptions{})
	}
	ids, err := s.tok.EncodeChat(messages, ChatOptions{AddGenerationPrompt: true, ReasoningEffort: reasoningEffortFor(s.tok.ChatFamily(), s.effort)})
	if err == nil {
		return ids, nil
	}
	techLogf("native-decode: chat template failed (%v); falling back to plain transcript prompt\n", err)
	return s.tok.Encode(transcriptPrompt(messages), EncodeOptions{})
}

// transcriptPrompt is the template-less rendering of a history, used
// for the llama.cpp fallback and for native models whose Jinja chat
// template family is not recognised.
func transcriptPrompt(messages []ChatMessage) string {
	var b strings.Builder
	for _, msg := range messages {
		switch msg.Role {
		case "system":
			b.WriteString("System: " + msg.Content + "\n\n")
		case "assistant":
			b.WriteString("Assistant: " + msg.Content + "\n\n")
		default:
			b.WriteString("User: " + msg.Content + "\n\n")
		}
	}
	b.WriteString("Assistant:")
	return b.String()
}

// generateText generates one assistant reply for the full history.
// onText, when non-nil, receives decoded text chunks as tokens are
// sampled (real token streaming via IncrementalDecoder, UTF-8 safe);
// returning false stops generation at the next token boundary and
// the partial text is returned with a nil error. On a generation
// error the partial text generated so far is returned with the error.
func (s *nativeSession) generateText(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error) {
	plan, err := normalizeContextPlan(s.m, transcriptPrompt(messages), plan)
	if err != nil {
		return "", err
	}
	start := time.Now()
	// Topic/conversation context for the single prediction route;
	// also lazily builds the opt-ins (LIGHTLLAMA_ML_PREDICTOR /
	// LIGHTLLAMA_DEEP_INDEX) on first generation. See index_wiring.go.
	s.index.beginGeneration(messages)
	ids, err := s.encodeMessages(messages)
	if err != nil {
		return "", fmt.Errorf("native decode: encode prompt: %w", err)
	}
	// The printed context is a real budget: cap generation to it
	// before any weight fetch, for every architecture.
	capped, err := fitContextBudget(len(ids), maxNew, plan)
	if err != nil {
		return "", err
	}
	if capped != maxNew {
		techLogf("native-decode: max_new capped %d -> %d by context=%d (prompt_tokens=%d)\n", maxNew, capped, plan.ContextTokens, len(ids))
		maxNew = capped
	}
	sampler := samplerFromEnv()
	if s.rng == nil && sampler.Seed >= 0 {
		s.rng = rand.New(rand.NewSource(sampler.Seed))
	}
	if s.arch != nil {
		// Printed context/KV, applied: quantized KV capped at the
		// plan window (sliding layers keep their smaller window).
		applyContextPlan(s.arch, plan)
		techLogf("native-decode: %s prompt_tokens=%d max_new=%d context=%d kv=%s kv_max=%d\n", s.describe, len(ids), maxNew, plan.ContextTokens, s.arch.KVQuant, s.arch.KVMax)
	} else {
		techLogf("native-decode: %s prompt_tokens=%d max_new=%d context=%d kv=%s\n", s.describe, len(ids), maxNew, plan.ContextTokens, plan.KVType)
	}
	dec := s.tok.NewChatIncrementalDecoder()
	var full strings.Builder
	var decErr error
	stopped := false
	defer telemetryBeginGeneration(s.m, "native", len(ids), maxNew, plan.ContextTokens)()
	out, stats, _, err := s.generate(ids, maxNew, sampler, s.stop, s.rng, func(id int) error {
		telemetryToken()
		chunk, err := dec.Push([]int{id})
		if err != nil {
			decErr = err
			return errStopGeneration
		}
		full.WriteString(chunk)
		if onText != nil && !onText(chunk) {
			stopped = true
			return errStopGeneration
		}
		return nil
	})
	if stopped || decErr != nil {
		err = nil // caller-requested stop / decode error reported below
	}
	if tail := dec.Flush(); tail != "" {
		full.WriteString(tail)
		if onText != nil && err == nil {
			onText(tail) // completes a split UTF-8 char, even on Ctrl-C
		}
	}
	// Real counts for chat /stats (also on partial/error turns).
	kvApplied := plan.KVType
	if s.arch != nil && s.arch.KVQuant != "" {
		kvApplied = s.arch.KVQuant
	}
	s.lastGen = &nativeGenStats{
		PromptTokens: len(ids), GeneratedTokens: len(out),
		ContextTokens: plan.ContextTokens, KVType: kvApplied, Describe: s.describe,
	}
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	elapsed := time.Since(start).Seconds()
	techLogf("native-decode: generated=%d elapsed=%.3fs heap_alloc=%d heap_sys=%d fetch_slices=%d fetch_bytes=%d cache_hits=%d cache_misses=%d err=%v\n",
		len(out), elapsed, ms.HeapAlloc, ms.HeapSys,
		stats.Slices, stats.Bytes, stats.CacheHits, stats.CacheMisses, err)
	// Ground truth for fetch economics: CDN bytes actually pulled,
	// deduped waiters, prefetch used vs wasted (fetch_cache.go).
	// Prefetches still in flight at exit are not flushed: waiting for
	// them would delay the answer, and their writes are atomic.
	techLogf("native-decode: %s prompt_tokens=%d gen_tok_s=%.3f\n",
		expertFetchCacheMetrics(), len(ids),
		float64(len(out))/max(elapsed, 1e-9))
	// Cumulative phase counters (speed.go): compute worker-seconds
	// vs network/SSD, prompt-cache reuse, speculative acceptance.
	// Chat /stats diffs the same counters per turn.
	techLogf("native-decode: %s\n", phaseStatsSnapshot())
	if s.index != nil {
		// Persist learning (index learned layer + usage + ML) and
		// report prediction accuracy/waste for this run.
		s.index.flush()
		techLogf("native-decode: %s\n", s.index.metricsString())
	}
	text := strings.TrimSpace(full.String())
	if decErr != nil {
		return text, fmt.Errorf("native decode: decode generated token: %w", decErr)
	}
	if err != nil {
		return text, err
	}
	// The streamed chunks are authoritative; if the callback was nil
	// full already holds the same text. (out is only counted above.)
	_ = out
	return text, nil
}

// Native decode wiring: tokenizer EncodeChat -> architecture Generate -> Decode.
// Fails explicitly on IQ/shard/MLA blockers; never fabricates text.
// plan is the context plan the CLI printed; it is applied to the
// native KV cache / position budget here, not merely reported.
func nativeDecode(m Model, prompt string, maxNew int, plan ContextPlan) (string, error) {
	s, err := openNativeSession(m)
	if err != nil {
		return "", err
	}
	return s.generateText([]ChatMessage{{Role: "user", Content: prompt}}, maxNew, plan, nil)
}
