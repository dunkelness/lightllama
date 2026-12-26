package main

// Semantic embeddings from the GGUF model itself.
//
// When the named model assembles on the generic native engine
// (archModel: qwen3/qwen3moe/llama/gemma-style layouts, including
// dedicated causal embedding models such as Qwen3-Embedding), the
// embedding is the pooled final-norm hidden state of the real
// forward pass — the same vector llama.cpp's embedding mode
// extracts — L2-normalised so cosine similarity is meaningful.
// Pooling comes from the GGUF metadata the converter wrote
// (<arch>.pooling_type: 1=mean, 2=cls, 3=last, the llama.cpp
// llama_pooling_type enum); a model that declares none (a plain
// chat model) gets mean pooling over its tokens.
//
// Honest limits, all reported as errEmbedUnavailable so the serve
// layer fails loudly by default. Feature hashing (lexical, NOT
// semantic) is never a silent/default fallback: it answers only
// when the operator explicitly opts in with
// LIGHTLLAMA_EMBEDDINGS=hashing (hashing only) or =auto (model,
// with hashing fallback). A vector store that ingested hashing
// vectors believing them semantic is silently corrupted data, and
// most clients never look at the X-LightLlama-Embedding header:
//   - encoder embedding models other than bert/nomic-bert
//     (jina-bert, modern-bert, ...): bert and nomic-bert run their
//     real bidirectional forward (encoder.go: LayerNorm post-norm
//     blocks, GELU / SwiGLU+RoPE, WordPiece [CLS]...[SEP]); the
//     rest do not assemble here, and a causal pass over any of
//     them would be a wrong vector, not an approximation.
//     <arch>.attention.causal=false on a causal-engine session is
//     rejected for the same reason even if its tensor layout
//     happened to assemble.
//   - pooling_type none (0, per-token only) and rank (4, a
//     reranker head, not an embedding).
//   - an extra dense projection head after pooling
//     (dense_2/dense_3/cls tensors, e.g. EmbeddingGemma): pooling
//     alone would not be the model's vector, so it is not faked.
//   - qwen4exp/deepseek41 sessions: their trunks do not expose a
//     pooled hidden state here.
//
// The internal RAG memory (memory_rag.go/project.go) deliberately
// stays on its stored 256-dim feature hashing: it has no model
// session at index time and its vectors are persisted, so mixing
// spaces would corrupt retrieval. These API embeddings are the
// semantic path for external clients/vector stores.

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"time"
)

// errEmbedUnavailable marks "this model cannot produce a model
// embedding here" (422 in the default/model mode). Transient
// assembly/fetch/forward failures are plain errors (classified
// 502/422 by the serve layer in model mode). Only the explicit
// LIGHTLLAMA_EMBEDDINGS=auto opt-in falls back to hashing, with
// the reason in X-LightLlama-Embedding-Fallback.
// errEmbedTooLong is a client error in every mode.
var errEmbedUnavailable = errors.New("model embeddings unavailable")
var errEmbedTooLong = errors.New("input too long for embedding")

func embedUnavailable(format string, args ...any) error {
	return fmt.Errorf("%w: %s", errEmbedUnavailable, fmt.Sprintf(format, args...))
}

// embedInfo describes one Embed call for the API layer: which
// vector space answered, real token counts and timings.
type embedInfo struct {
	Mode         string // "model-mean" | "model-cls" | "model-last"
	Pooling      string // "mean" | "cls" | "last"
	Dims         int    // native hidden size, before dimensions truncation
	PromptTokens int
	LoadDuration time.Duration
	EvalDuration time.Duration
}

// embedBackend is the optional serveBackend extension for model
// embeddings. Backends without it (legacy llama.cpp runner, test
// fakes) error by default; hashing answers only on explicit
// operator opt-in (see embeddingMode).
type embedBackend interface {
	Embed(ctx context.Context, m Model, inputs []string, truncate bool, numCtx int) ([][]float64, embedInfo, error)
}

// embeddingMode resolves LIGHTLLAMA_EMBEDDINGS:
//
//   - unset/empty or "model" (DEFAULT): semantic model vectors
//     or an error. Hashing never answers by default.
//   - "hashing"/"hash": explicit opt-in to lexical feature
//     hashing only; never loads a model. NOT semantic — for
//     tests/smoke checks that know what they are getting.
//   - "auto": explicit opt-in to model-with-hashing-fallback.
//   - "off"/"none": embeddings disabled (an error, never
//     hashing vectors dressed as "off").
//   - anything else: a configuration error. A typo must not
//     silently change the vector space a client ingests.
func embeddingMode() (string, error) {
	switch v := strings.ToLower(strings.TrimSpace(os.Getenv("LIGHTLLAMA_EMBEDDINGS"))); v {
	case "", "model":
		return "model", nil
	case "hashing", "hash":
		return "hashing", nil
	case "auto":
		return "auto", nil
	case "off", "none":
		return "off", nil
	default:
		return "", fmt.Errorf("LIGHTLLAMA_EMBEDDINGS=%q not understood, want model (default), hashing, auto or off", v)
	}
}

// hashingOptInHint is appended to default-mode embedding errors
// so the operator learns the explicit opt-in exists, with its
// non-semantic nature named in the same breath.
const hashingOptInHint = " (feature hashing is lexical, not semantic, and never answers by default; set LIGHTLLAMA_EMBEDDINGS=hashing or =auto to explicitly opt in)"

// ggufPooling reads <arch>.pooling_type. declared=false means the
// GGUF carries no pooling metadata (plain causal LM). An invalid
// or non-embedding value (none/rank) is an error naming it.
func ggufPooling(info *GGUFInfo) (pooling string, declared bool, err error) {
	if info == nil {
		return "", false, nil
	}
	arch := info.Metadata["general.architecture"]
	v, ok := archMeta(info, arch, ".pooling_type")
	if !ok {
		return "", false, nil
	}
	n, cerr := strconv.Atoi(strings.TrimSpace(v))
	if cerr != nil {
		// Some converters write the name instead of the enum.
		switch strings.ToLower(strings.TrimSpace(v)) {
		case "mean":
			return "mean", true, nil
		case "cls":
			return "cls", true, nil
		case "last":
			return "last", true, nil
		case "none":
			return "", true, embedUnavailable("pooling_type=none (per-token embeddings only, no pooled vector)")
		case "rank":
			return "", true, embedUnavailable("pooling_type=rank (reranker head, not an embedding model)")
		}
		return "", true, embedUnavailable("pooling_type %q not understood", v)
	}
	switch n {
	case 1:
		return "mean", true, nil
	case 2:
		return "cls", true, nil
	case 3:
		return "last", true, nil
	case 0:
		return "", true, embedUnavailable("pooling_type=0/none (per-token embeddings only, no pooled vector)")
	case 4:
		return "", true, embedUnavailable("pooling_type=4/rank (reranker head, not an embedding model)")
	default:
		return "", true, embedUnavailable("pooling_type=%d not in 0-4", n)
	}
}

// embedBlocker returns "" when the session can produce model
// embeddings, else the honest reason it cannot. Checked before any
// weight fetch beyond session assembly.
func (s *nativeSession) embedBlocker() (pooling string, reason string) {
	if s.encoder != nil {
		cfg := s.encoder.Cfg
		if cfg.PoolingErr != "" {
			return "", cfg.PoolingErr
		}
		if cfg.HeadBlocker != "" {
			return "", cfg.HeadBlocker
		}
		if cfg.Pooling == "cls" && s.tok != nil && s.tok.CLS < 0 && s.tok.BOS < 0 {
			return "", "pooling_type=cls but the tokenizer has no [CLS]/BOS token to pool"
		}
		return cfg.Pooling, ""
	}
	if s.arch == nil {
		arch := ""
		if s.info != nil {
			arch = s.info.Metadata["general.architecture"]
		}
		return "", fmt.Sprintf("architecture %s has no pooled embedding path in the native engine", arch)
	}
	pooling, declared, err := ggufPooling(s.info)
	if err != nil {
		return "", strings.TrimPrefix(err.Error(), errEmbedUnavailable.Error()+": ")
	}
	if !declared {
		pooling = "mean" // plain causal LM: mean over tokens
	}
	if s.info != nil {
		arch := s.info.Metadata["general.architecture"]
		if v, ok := archMeta(s.info, arch, ".attention.causal"); ok &&
			(v == "false" || v == "0") {
			return "", "bidirectional (encoder) attention: a causal forward would produce the wrong vector"
		}
		for _, t := range s.info.Tensors {
			switch t.Name {
			case "dense_2.weight", "dense_3.weight", "cls.weight",
				"cls.output.weight", "cls_norm.weight", "token_types.weight",
				"position_embd.weight":
				return "", fmt.Sprintf("tensor %s: embedding head/encoder layout the generic engine does not execute", t.Name)
			}
		}
	}
	return pooling, ""
}

// embedMaxTokens caps one input: the model's declared context when
// known, else 8192, overridable with LIGHTLLAMA_EMBED_MAX_TOKENS.
// An unbounded input is an unbounded forward bill; truncation is
// explicit (the API
// layer reports it via prompt_tokens and honours truncate=false).
func (s *nativeSession) embedMaxTokens() int {
	// Encoder hard cap: bert cannot address positions past its
	// position table, and neither encoder was trained past its
	// declared context (nomic RoPE extrapolation is a different
	// vector space than the published one). The env override can
	// only lower this, never raise it past the table.
	encCap := 0
	if s.encoder != nil {
		encCap = s.encoder.Cfg.Context
		if s.encoder.Cfg.PosRows > 0 && (encCap == 0 || s.encoder.Cfg.PosRows < encCap) {
			encCap = s.encoder.Cfg.PosRows
		}
	}
	if v := os.Getenv("LIGHTLLAMA_EMBED_MAX_TOKENS"); v != "" {
		if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && n > 0 {
			if encCap > 0 && n > encCap {
				return encCap
			}
			return n
		}
	}
	if encCap > 0 {
		return encCap
	}
	if s.info != nil {
		arch := s.info.Metadata["general.architecture"]
		if n := archMetaInt(s.info, arch, ".context_length", 0); n > 0 {
			if n > 32768 {
				n = 32768
			}
			return n
		}
	}
	return 8192
}

// embedTokens encodes one input the way the model expects to be
// embedded: its own add_bos/add_eos defaults, plus the pooling
// anchor token when the defaults did not add it (last pooling is
// trained on a trailing EOS, cls on a leading BOS/CLS).
func (s *nativeSession) embedTokens(text, pooling string) ([]int, error) {
	if s.encoder != nil {
		// WordPiece body, wrapped [CLS] ... [SEP] exactly once
		// regardless of add_bos/add_eos metadata (converters set
		// those inconsistently for bert; the reference tokenizer
		// always wraps a single sequence this way). BOS/EOS stand
		// in only when the vocab has no literal [CLS]/[SEP].
		ids, err := s.tok.Encode(text, EncodeOptions{})
		if err != nil {
			return nil, err
		}
		cls, sep := s.tok.CLS, s.tok.SEP
		if cls < 0 {
			cls = s.tok.BOS
		}
		if sep < 0 {
			sep = s.tok.EOS
		}
		out := make([]int, 0, len(ids)+2)
		if cls >= 0 {
			out = append(out, cls)
		}
		out = append(out, ids...)
		if sep >= 0 {
			out = append(out, sep)
		}
		if len(out) == 0 {
			return nil, fmt.Errorf("input tokenizes to zero tokens")
		}
		return out, nil
	}
	ids, err := s.tok.Encode(text, s.tok.DefaultEncodeOptions())
	if err != nil {
		return nil, err
	}
	switch pooling {
	case "last":
		if s.tok.EOS >= 0 && (len(ids) == 0 || ids[len(ids)-1] != s.tok.EOS) {
			ids = append(ids, s.tok.EOS)
		}
	case "cls":
		if s.tok.BOS >= 0 && (len(ids) == 0 || ids[0] != s.tok.BOS) {
			ids = append([]int{s.tok.BOS}, ids...)
		}
	}
	if len(ids) == 0 {
		return nil, fmt.Errorf("input tokenizes to zero tokens")
	}
	return ids, nil
}

// poolStates pools final-norm hidden states. states are consumed
// in order; mean accumulates in float64 so long inputs do not lose
// precision. The result is L2-normalised (a zero state stays zero
// rather than NaN).
func poolStates(states [][]float32, pooling string) []float64 {
	if len(states) == 0 {
		return nil
	}
	dims := len(states[0])
	out := make([]float64, dims)
	switch pooling {
	case "cls":
		for i, v := range states[0] {
			out[i] = float64(v)
		}
	case "last":
		for i, v := range states[len(states)-1] {
			out[i] = float64(v)
		}
	default: // mean
		for _, st := range states {
			for i, v := range st {
				out[i] += float64(v)
			}
		}
		inv := 1 / float64(len(states))
		for i := range out {
			out[i] *= inv
		}
	}
	normalize64(out)
	return out
}

func normalize64(v []float64) {
	var norm float64
	for _, x := range v {
		norm += x * x
	}
	if norm > 0 {
		norm = math.Sqrt(norm)
		for i := range v {
			v[i] /= norm
		}
	}
}

// truncateDims applies an OpenAI-style dimensions request to a
// model vector: keep the first dims components and renormalise
// (Matryoshka-style). Asking for more than the native size is an
// error, never zero-padding dressed as dimensions.
func truncateDims(vec []float64, dims int) ([]float64, error) {
	if dims <= 0 || dims == len(vec) {
		return vec, nil
	}
	if dims > len(vec) {
		return nil, fmt.Errorf("dimensions %d exceeds the model's native embedding size %d", dims, len(vec))
	}
	out := append([]float64(nil), vec[:dims]...)
	normalize64(out)
	return out, nil
}

// archEmbedStates runs the trunk layer-major over ids and returns
// every position's residual state: prefillBatch's loop without the
// lm-head (embeddings pool hidden states; logits would be a wasted
// vocab x hidden streamed matvec per input). Layer-major matters:
// token-by-token Forward unloads each layer after every token on
// >8-layer models, so mean pooling a sentence re-read the whole
// trunk from SSD cache per token (measured ~2 s/token on a 0.5B).
// Numerically identical to Forward per position (layerForwardBatch
// is bit-identical, pinned by the dense-prefill tests). Peak extra
// RAM is len(ids) hidden states; embedOne falls back to per-token
// accumulation when that would be large.
func (s *nativeSession) archEmbedStates(ctx context.Context, ids []int) ([][]float32, error) {
	arch := s.arch
	states := make([][]float32, len(ids))
	for pos, token := range ids {
		x, err := arch.embedState(token)
		if err != nil {
			return nil, fmt.Errorf("embed pos %d: %w", pos, err)
		}
		states[pos] = x
	}
	kv := arch.NewKV()
	var prefetch chan error
	for i, l := range arch.Layers {
		if err := ctx.Err(); err != nil {
			if prefetch != nil {
				<-prefetch
			}
			return nil, err
		}
		if prefetch != nil {
			if err := <-prefetch; err != nil {
				return nil, fmt.Errorf("embed layer %d: %w", i, err)
			}
			prefetch = nil
		} else if err := l.ensureLoaded(arch.get, arch.getRaw); err != nil {
			return nil, fmt.Errorf("embed layer %d: %w", i, err)
		}
		prefetch = arch.startLayerPrefetch(i+1, l)
		for start := 0; start < len(ids); start += archPrefillChunk {
			end := start + archPrefillChunk
			if end > len(ids) {
				end = len(ids)
			}
			choicesAll, _, err := arch.layerForwardBatch(states[start:end], l, i, kv[i], start)
			if err != nil {
				if prefetch != nil {
					<-prefetch
				}
				if arch.shouldUnloadLayers() {
					l.unload()
				}
				return nil, fmt.Errorf("embed pos %d layer %d: %w", start, i, err)
			}
			if end == len(ids) && len(choicesAll) > 0 && arch.recordChoices != nil {
				if choices := choicesAll[len(choicesAll)-1]; len(choices) > 0 {
					arch.recordChoices(i, choices)
				}
			}
		}
		if arch.shouldUnloadLayers() {
			l.unload()
		}
	}
	return states, nil
}

// embedOne runs the forward pass for one token sequence and pools.
// cls needs only position 0; mean/last share the layer-major states
// pass, except very long/wide inputs where holding every state is
// the memory problem and mean accumulates per token instead.
func (s *nativeSession) embedOne(ctx context.Context, ids []int, pooling string) ([]float64, error) {
	arch := s.arch
	if err := arch.ensureFinalNorm(); err != nil {
		return nil, err
	}
	final := func(hidden []float32) []float32 {
		return rmsNorm(hidden, arch.finalNorm, arch.Cfg.Eps)
	}
	if pooling == "cls" || len(ids) == 1 {
		step, err := arch.forward(ids[0], 0, arch.NewKV(), false)
		if err != nil {
			return nil, err
		}
		return poolStates([][]float32{final(step.Hidden)}, pooling), nil
	}
	const maxStateFloats = 64 << 20 // 256 MiB of residual states
	if pooling == "mean" && len(ids)*arch.Cfg.Hidden > maxStateFloats {
		kv := arch.NewKV()
		sum := make([]float64, arch.Cfg.Hidden)
		for pos, id := range ids {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			step, err := arch.forward(id, pos, kv, false)
			if err != nil {
				return nil, err
			}
			h := final(step.Hidden)
			if len(h) != len(sum) {
				return nil, fmt.Errorf("hidden state %d values, want %d", len(h), len(sum))
			}
			for i, v := range h {
				sum[i] += float64(v)
			}
		}
		inv := 1 / float64(len(ids))
		for i := range sum {
			sum[i] *= inv
		}
		normalize64(sum)
		return sum, nil
	}
	states, err := s.archEmbedStates(ctx, ids)
	if err != nil {
		return nil, err
	}
	if pooling == "last" {
		return poolStates([][]float32{final(states[len(states)-1])}, pooling), nil
	}
	for i := range states {
		states[i] = final(states[i])
	}
	return poolStates(states, pooling), nil
}

// embedInputs is the session-level work: blocker check, encode,
// truncate-or-reject, forward+pool per input.
func (s *nativeSession) embedInputs(ctx context.Context, inputs []string, truncate bool, numCtx int) ([][]float64, embedInfo, error) {
	pooling, reason := s.embedBlocker()
	if reason != "" {
		return nil, embedInfo{}, embedUnavailable("%s", reason)
	}
	info := embedInfo{Mode: "model-" + pooling, Pooling: pooling}
	if s.encoder != nil {
		info.Dims = s.encoder.Cfg.Hidden
	} else {
		info.Dims = s.arch.Cfg.Hidden
	}
	maxTokens := s.embedMaxTokens()
	if numCtx > 0 && numCtx < maxTokens {
		maxTokens = numCtx // options.num_ctx caps, never raises past the model
	}
	if s.arch != nil {
		// KV shape for the embedding pass: q8_0 like generation, capped
		// at the input cap so nothing evicts mid-sequence (sliding
		// layers keep their own smaller window inside NewKV). The
		// generation path re-applies its context plan per request, so
		// this does not leak into chat. Serialized by the serve queue.
		s.arch.KVQuant = "q8_0"
		s.arch.KVMax = maxTokens
	}
	out := make([][]float64, len(inputs))
	for i, text := range inputs {
		if err := ctx.Err(); err != nil {
			return nil, info, err
		}
		ids, err := s.embedTokens(text, pooling)
		if err != nil {
			return nil, info, fmt.Errorf("encode input %d: %w", i, err)
		}
		if len(ids) > maxTokens {
			if !truncate {
				return nil, info, fmt.Errorf("%w: input %d is %d tokens, exceeds the embedding limit %d (send truncate=true or shorten it)", errEmbedTooLong, i, len(ids), maxTokens)
			}
			ids = ids[:maxTokens]
			// Keep the pooling anchor after truncation.
			if pooling == "last" && s.tok.EOS >= 0 {
				ids[len(ids)-1] = s.tok.EOS
			}
			if s.encoder != nil && s.tok.SEP >= 0 && len(ids) > 1 {
				ids[len(ids)-1] = s.tok.SEP
			}
		}
		info.PromptTokens += len(ids)
		var vec []float64
		if s.encoder != nil {
			var states [][]float32
			states, err = s.encoder.forward(ctx, ids)
			if err == nil {
				vec = poolStates(states, pooling)
			}
		} else {
			vec, err = s.embedOne(ctx, ids, pooling)
		}
		if err == nil {
			// A non-finite component would make json.Encode fail
			// after the 200 header: an empty body dressed as
			// success. Name it as the forward failure it is.
			for _, v := range vec {
				if math.IsNaN(v) || math.IsInf(v, 0) {
					err = fmt.Errorf("non-finite embedding component")
					break
				}
			}
		}
		if err != nil {
			if ctx.Err() != nil {
				return nil, info, ctx.Err()
			}
			return nil, info, fmt.Errorf("forward input %d: %w", i, err)
		}
		out[i] = vec
	}
	return out, info, nil
}

// Embed implements embedBackend on the native backend. The
// llama.cpp legacy engine has no embedding head here, so
// engine=llama is unavailable rather than silently native.
func (b *nativeServeBackend) Embed(ctx context.Context, m Model, inputs []string, truncate bool, numCtx int) ([][]float64, embedInfo, error) {
	if b.engine == "llama" {
		return nil, embedInfo{}, embedUnavailable("LIGHTLLAMA_SERVE_ENGINE=llama: the legacy path has no model embedding head (use auto/native, or LIGHTLLAMA_EMBEDDINGS=hashing)")
	}
	start := time.Now()
	session, loadDuration, err := b.session(m)
	if err != nil {
		if ctx.Err() != nil {
			return nil, embedInfo{}, ctx.Err()
		}
		return nil, embedInfo{}, fmt.Errorf("native assembly: %w", err)
	}
	vecs, info, err := session.embedInputs(ctx, inputs, truncate, numCtx)
	info.LoadDuration = loadDuration
	info.EvalDuration = time.Since(start) - loadDuration
	if info.EvalDuration < 0 {
		info.EvalDuration = 0
	}
	return vecs, info, err
}
