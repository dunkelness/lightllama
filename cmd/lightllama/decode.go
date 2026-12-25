package main

import (
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"runtime/debug"
	"strconv"
	"strings"
	"time"
)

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

// Native decode wiring: tokenizer EncodeChat -> architecture Generate -> Decode.
// Fails explicitly on IQ/shard/MLA blockers; never fabricates text.
func nativeDecode(m Model, prompt string, maxNew int) (string, error) {
	start := time.Now()
	if limit := applyNativeMemoryLimit(); limit > 0 {
		fmt.Fprintf(os.Stderr, "native-decode: memory limit %d MiB (LIGHTLLAMA_MEM_LIMIT_MB)\n", limit>>20)
	}
	set, err := inspectShardModel(m)
	if err != nil {
		return "", err
	}
	info := set.Merged
	tok, err := tokenizerFromGGUF(info)
	if err != nil {
		return "", err
	}
	var ids []int
	if os.Getenv("LIGHTLLAMA_RAW_PROMPT") != "" {
		// Bench/completion mode: encode the prompt verbatim, no chat
		// template (a 35B first token is GBs of Range fetches; the
		// template alone is ~23 prefill tokens on qwen4exp).
		ids, err = tok.Encode(prompt, EncodeOptions{})
		fmt.Fprintf(os.Stderr, "native-decode: raw prompt (LIGHTLLAMA_RAW_PROMPT), no chat template\n")
	} else {
		ids, err = tok.EncodeChat([]ChatMessage{{Role: "user", Content: prompt}}, ChatOptions{AddGenerationPrompt: true})
		if err != nil {
			ids, _ = tok.Encode(prompt, EncodeOptions{})
		}
	}
	sampler := samplerFromEnv()
	rng := rand.New(rand.NewSource(42))
	// Stop on EOS and, when declared, EOT (Glimmer chat ends turns with
	// eot_token_id 200008, eos is 200001).
	stop := []int{tok.EOS}
	if eot := metadataID(info, "tokenizer.ggml.eot_token_id"); eot >= 0 && eot != tok.EOS {
		stop = append(stop, eot)
	}
	// Shard-aware assembly: info (merged) is only the metadata/tokenizer
	// view; weights must be fetched from each tensor's owning shard,
	// never from shard 1 at merged offsets. qwen4exp has its own trunk
	// assembly (hyper-connections/QSA/PLE, qwen4exp.go); everything else
	// goes through the generic architecture assembly.
	var out []int
	var stats fetchStats
	if info.Metadata["general.architecture"] == "deepseek41" {
		// DeepSeek V4.1: hyper-connection streams, shared-KV MLA,
		// compressed/indexed attention and Engram (deepseek41.go).
		model, err := loadDS41ModelShards(set)
		if err != nil {
			return "", fmt.Errorf("native deepseek41 assembly: %w", err)
		}
		fmt.Fprintf(os.Stderr, "native-decode: deepseek41 hidden=%d layers=%d heads=%d experts=%d topk=%d prompt_tokens=%d max_new=%d\n",
			model.cfg.Hidden, model.cfg.Layers, model.cfg.NHead, model.cfg.Experts, model.cfg.TopK, len(ids), maxNew)
		out, stats, err = model.Generate(ids, maxNew, sampler, stop, rng)
	} else if isQwen4Exp(info) {
		model, err := loadQwen4ModelShards(set)
		if err != nil {
			return "", fmt.Errorf("native qwen4exp assembly: %w", err)
		}
		fmt.Fprintf(os.Stderr, "native-decode: %s prompt_tokens=%d max_new=%d\n", model.Cfg, len(ids), maxNew)
		if model.Cfg.PLE != nil && model.Cfg.PLE.EOS != tok.EOS {
			stop = append(stop, model.Cfg.PLE.EOS)
		}
		out, stats, err = model.Generate(ids, maxNew, sampler, stop, rng)
	} else {
		arch, err := loadArchModelShards(set)
		if err != nil {
			return "", fmt.Errorf("native architecture assembly: %w", err)
		}
		if arch.Cfg.ExpertCount > 0 {
			// Next-layer expert prefetch, shard-aware (fetch_cache.go).
			arch.prefetchNext = func(layer int, choices []ExpertChoice) {
				set.prefetchNextLayer(layer, choices)
			}
			arch.recordChoices = defaultExpertFetchCache().RecordChoices
		}
		fmt.Fprintf(os.Stderr, "native-decode: %s prompt_tokens=%d max_new=%d\n", arch.Cfg, len(ids), maxNew)
		out, stats, err = arch.Generate(ids, maxNew, sampler, stop, rng)
	}
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	elapsed := time.Since(start).Seconds()
	fmt.Fprintf(os.Stderr, "native-decode: generated=%d elapsed=%.3fs heap_alloc=%d heap_sys=%d fetch_slices=%d fetch_bytes=%d cache_hits=%d cache_misses=%d err=%v\n",
		len(out), elapsed, ms.HeapAlloc, ms.HeapSys,
		stats.Slices, stats.Bytes, stats.CacheHits, stats.CacheMisses, err)
	// Ground truth for fetch economics: CDN bytes actually pulled,
	// deduped waiters, prefetch used vs wasted (fetch_cache.go).
	// Prefetches still in flight at exit are not flushed: waiting for
	// them would delay the answer, and their writes are atomic.
	fmt.Fprintf(os.Stderr, "native-decode: %s prompt_tokens=%d gen_tok_s=%.3f\n",
		expertFetchCacheMetrics(), len(ids),
		float64(len(out))/max(elapsed, 1e-9))
	if err != nil {
		return "", err
	}
	text, err := tok.Decode(out, true)
	return strings.TrimSpace(text), err
}
