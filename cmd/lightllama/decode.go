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

// normalizeContextPlan fills a zero/partial plan from autoContextPlan
// and rejects a KV type the native cache cannot store, so the context
// printed by the CLI is always a context the decoder can apply.
func normalizeContextPlan(m Model, prompt string, plan ContextPlan) (ContextPlan, error) {
	if plan.ContextTokens <= 0 || plan.KVType == "" {
		plan = autoContextPlan(m, prompt, 0)
	}
	if plan.KVType != "q8_0" && plan.KVType != "q4_0" {
		return plan, fmt.Errorf("native decode: unsupported KV type %q (want q8_0 or q4_0)", plan.KVType)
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

// Native decode wiring: tokenizer EncodeChat -> architecture Generate -> Decode.
// Fails explicitly on IQ/shard/MLA blockers; never fabricates text.
// plan is the context plan the CLI printed; it is applied to the
// native KV cache / position budget here, not merely reported.
func nativeDecode(m Model, prompt string, maxNew int, plan ContextPlan) (string, error) {
	plan, err := normalizeContextPlan(m, prompt, plan)
	if err != nil {
		return "", err
	}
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
			fmt.Fprintf(os.Stderr, "native-decode: chat template failed (%v); falling back to raw prompt\n", err)
			ids, err = tok.Encode(prompt, EncodeOptions{})
		}
	}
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
		fmt.Fprintf(os.Stderr, "native-decode: max_new capped %d -> %d by context=%d (prompt_tokens=%d)\n", maxNew, capped, plan.ContextTokens, len(ids))
		maxNew = capped
	}
	sampler := samplerFromEnv()
	var rng *rand.Rand
	if sampler.Seed >= 0 {
		rng = rand.New(rand.NewSource(sampler.Seed))
	}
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
		fmt.Fprintf(os.Stderr, "native-decode: deepseek41 hidden=%d layers=%d heads=%d experts=%d topk=%d prompt_tokens=%d max_new=%d context=%d kv=%s (position budget; compressed state is architecture-defined)\n",
			model.cfg.Hidden, model.cfg.Layers, model.cfg.NHead, model.cfg.Experts, model.cfg.TopK, len(ids), maxNew, plan.ContextTokens, plan.KVType)
		out, stats, err = model.Generate(ids, maxNew, sampler, stop, rng)
	} else if isQwen4Exp(info) {
		model, err := loadQwen4ModelShards(set)
		if err != nil {
			return "", fmt.Errorf("native qwen4exp assembly: %w", err)
		}
		fmt.Fprintf(os.Stderr, "native-decode: %s prompt_tokens=%d max_new=%d context=%d kv=%s (position budget; QSA/SSM state is architecture-defined)\n", model.Cfg, len(ids), maxNew, plan.ContextTokens, plan.KVType)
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
		// Printed context/KV, applied: quantized KV capped at the
		// plan window (sliding layers keep their smaller window).
		applyContextPlan(arch, plan)
		fmt.Fprintf(os.Stderr, "native-decode: %s prompt_tokens=%d max_new=%d context=%d kv=%s kv_max=%d\n", arch.Cfg, len(ids), maxNew, plan.ContextTokens, arch.KVQuant, arch.KVMax)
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
