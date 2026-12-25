package main

// Speed knobs for the native path (fase5). All default ON; each is an
// explicit kill switch so a regression on a real model can be bisected
// without a rebuild:
//
//	LIGHTLLAMA_PREFETCH=0       no next-layer expert prefetch
//	LIGHTLLAMA_PREFILL_BATCH=0  token-by-token prefill (old path)
//	LIGHTLLAMA_CACHE_BUDGET_MB  SSD chunk budget (fetch_cache.go)
//	LIGHTLLAMA_EXPERT_RAM_CACHE_MB  RAM tier for demanded slices
//	LIGHTLLAMA_FETCH_PARALLEL   per-layer trunk fetch workers

import (
	"os"
	"strings"
)

func speedEnvEnabled(name string) bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(name))) {
	case "0", "off", "false", "no":
		return false
	}
	return true
}

// prefetchEnabled gates next-layer expert prefetch. Prefetch is
// admission-controlled (never evicts demanded slices, zero CDN when it
// cannot fit), but a wrong prediction still spends CDN bandwidth that
// demand fetches could have used, so it stays switchable.
func prefetchEnabled() bool { return speedEnvEnabled("LIGHTLLAMA_PREFETCH") }

// prefillBatchEnabled gates layer-major batched prefill in archModel
// and qwen4Model (fase6: matmat projections + expert grouping there).
func prefillBatchEnabled() bool { return speedEnvEnabled("LIGHTLLAMA_PREFILL_BATCH") }
