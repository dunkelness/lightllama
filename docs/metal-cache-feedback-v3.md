# Shared expert cache, prefill and adaptive speculation

With LIGHTLLAMA_METAL_SHARED_WEIGHTS=1, a successful no-copy Metal
upload and its original fetch-cache entry share the same immutable
pages. The registry tracks both lifetimes independently. If the RAM
LRU drops its entry while Metal still holds the pages, a later exact
demand can reuse the same bytes rather than reading SSD/CDN. Entries
are removed when both owners release them. The lookup is scoped to
the fetch cache and chunk key, validates size and has an ordinary
fallback. No approximate weight or prediction changes inference.

Counters: shared_cache_hits, shared_cache_mib (reused payload),
shared_overlap_mib (current payload counted in both logical tiers;
not a process RSS measurement, does not include padding).
Automatic budget limits stay conservative by default. Opt-in
LIGHTLLAMA_METAL_SHARED_BUDGET=1 grants the adaptive GPU budget up to
256 MiB of current confirmed overlap, bounded by 1/4 of overlap and
1/4 of available memory above the system reserve, withdrawn at the
next pressure sample. Explicit operator budgets stay unchanged.

The layer lookahead scheduler ranks mature horizons by actual persisted
routing precision, independently for prefill/decode, with a modest
lead-time preference; cold horizons preserve the old ordering.
Speculative auto mode can propose a two-token continuation when
the known next token has a consistent successor in >=3 examples
and >=75% of matches. All emitted tokens still pass full target
verification. Disable with LIGHTLLAMA_SPEC_CONSENSUS=0. Prefill tuning
discards timing samples from an abandoned candidate size.

Validate on M1 with gpu-selftest metal and identical deterministic
prompts with shared weights off/on and speculation off/auto; compare
TTFT, decode tok/s, exact token identity, memory pressure and counters.
