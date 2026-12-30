# Shared Metal weights and adaptive execution

The CDN/SSD ↔ host cache ↔ GPU hierarchy retains exact model bytes. On Apple
Silicon, `LIGHTLLAMA_METAL_SHARED_WEIGHTS=1` experimentally allows immutable
large expert slices in page-aligned pinned storage to back a shared MTLBuffer.
The Go owner remains pinned until the GPU buffer is released; failed shared
uploads fall back to the original copied buffer. The public upload API retains
copy semantics. Logical host and GPU admission budgets remain conservative
and separate even for shared physical pages. Do not raise both limits based
only on shared bytes. The feature is off by default pending real M1 testing.

Prefill prioritizes already resident experts (then larger batches), preserving
original output slots and exact fallback on eviction. Chunk tuning now needs
two full observations before changing size or rejecting a candidate.
Disable resident-first scheduling with `LIGHTLLAMA_METAL_PREFILL_RESIDENT_FIRST=0`
for A/B tests.

The direct skip-layer predictor persists independent prefill/decode lead
distances along with observed router counts and horizon quality; old binary
snapshots remain readable. Speculation uses exact verified tokens only and
backs off up to 128 ordinary tokens after repeatedly costly recovery probes.
Neither scheduler changes expert routing, model quantization or sampling.

Compare the same prompt and cache state with and without shared weights:
```sh
LIGHTLLAMA_BACKEND=metal LIGHTLLAMA_METAL_SIMD_ROWS=1 LIGHTLLAMA_METAL_VERIFY=1 LIGHTLLAMA_PERF_REPORT=1 lightllama run qwen4:35b-a3b
LIGHTLLAMA_BACKEND=metal LIGHTLLAMA_METAL_SIMD_ROWS=1 LIGHTLLAMA_METAL_VERIFY=1 LIGHTLLAMA_PERF_REPORT=1 LIGHTLLAMA_METAL_SHARED_WEIGHTS=1 lightllama run qwen4:35b-a3b
```

Record TTFT, decode tok/s, unified footprint, uploads/evictions, shared uploads,
copy avoided MiB and shared upload fallbacks. Run `gpu-selftest metal` and
the model token identity gate before adopting experimental shared weights.
Long prompts and agent tool steps matter as much as the short weekday test.
