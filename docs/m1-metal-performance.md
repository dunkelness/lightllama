# Apple Silicon 16 GiB: Metal and memory fast path

> **Development update (2026-12-30):** The short M1 user log now reports 2.48 decode tok/s, 55,581 commands and 0 matrix fallback attempts. Experimental group rows 2/4/8 and extended types remain opt-in. Repeat with `gpu-selftest metal` and the same benchmark prompt to select settings; command duty is not GPU occupancy. See [current status and roadmap](current-status.md) and [source map](source-map.md).

This is an experimental native Metal acceleration path, not MLX and not a
claim of measured end-to-end speedup. It preserves CPU fallback and existing
model/streaming formats. Select Metal explicitly until measured CPU/Metal
throughput establishes a winner.

## Memory

On darwin/arm64 hosts with 15–24 GiB physical memory, the automatic performance
profile uses the following cache ceilings (MiB):

| Cache | MiB |
| --- | ---: |
| Shared trunk/head | 1536 |
| Routed experts | 2048 |
| Fetch RAM | 4096 |
| Metal resident (host + device charged) | 4096 |
| Total charged ceilings | 11776 |

These are ceilings, not reservations or a process RSS guarantee. Metal
counts both the original host weights and the copied device buffer, so
4 GiB charged can mean only around 2 GiB of GPU buffers. Shared host slices
may overlap other caches. The controller caps fetch growth against the
other budgets in a 75%-of-RAM envelope; remaining RAM is needed for macOS,
KV/state, scratch, allocations and filesystem cache. Go's soft memory
limit is 8 GiB with explicit GPU or 10 GiB on CPU on this tier. Pressure and
swap growth trigger cache shrink; unavailable telemetry also makes the
controller conservative. Existing explicit environment overrides remain
available but raising them can cause swapping/OOM.

Metal's resident cache uses separate O(1) protected and transient idle
LRUs: persistent trunk/head matrices are protected from routed-expert
churn. In-use entries cannot be evicted until their operation finishes.

## Native GPU path

* Fused routed SwiGLU FFN: gate projection, up projection, SiLU multiply
  and down projection use one command buffer; scratch stays on GPU.
* Up to 16 output head matrices with a common input can share one command.
* Native IQ4_NL, Q4_0 and F16 alongside existing supported quantizations;
  IQ1_S and IQ3_S hot-loop kernels avoid redundant barriers.
* First use checks sampled CPU reference rows by operation/quantization;
  errors disable the dispatcher and fall back instead of returning partial
  results. Floating-point reduction order can differ, so test full greedy
  token identity as well.
* Diagnostics: dispatched, commands, uploads, evictions, fused_ffn,
  batched_matvec, protected_mib and fallback counters. A GPU label alone
  does not prove execution on GPU.

## Validation

From the repository on a native M1 with Go and Xcode command line tools:
```sh
sh scripts/m1-verify.sh
```

With the installed CLI:
```sh
lightllama update --channel main --build metal
lightllama gpu-selftest metal
lightllama benchmark qwen4:35b-a3b --mode warm --repeat 4 --max-new 32 --env LIGHTLLAMA_BACKEND=metal --env LIGHTLLAMA_GPU_STATS=1
lightllama benchmark qwen4:35b-a3b --mode warm --repeat 4 --max-new 32 --env LIGHTLLAMA_BACKEND=cpu
```

Use the same model, prompt, context, cache and generation settings. Check
CDN bytes (zero on genuinely warm runs where all needed blocks are local),
RSS, swap, TTFT, decode rate, GPU dispatch counters and generated text.
Run in both orders to reduce cache/order bias. Test a real chat prompt
and tool invocation too; raw completion is not a tool/quality test.

Diagnostic A/B toggles (defaults enabled):
`LIGHTLLAMA_METAL_FUSION=0`, `LIGHTLLAMA_METAL_HEAD_BATCH=0`,
`LIGHTLLAMA_METAL_VERIFY=0` (last only for isolating validation overhead;
keep it on normally). Pass through `--env NAME=VALUE` for benchmark.
Tune worker count and cache size only against measurements on the device.
`scripts/m1-perf-sweep.sh` provides a short initial sweep; its results are
not publishable medians.

## Tool calls

Protocol delimiters are preserved by chat decoding and assistant tool
history in ChatML. Literal delimiters inside JSON arguments must remain
literal. The parser rejects duplicate keys, undeclared tools, invalid
schema and choice violations, and returns a batch only after all calls
validate. Terminal model repair switches thinking off, enlarges a
non-explicitly-capped output budget on truncation up to 2048, and never
executes a partial invalid batch. Serve performs bounded corrections and
honors none/required/named/parallel choice. No local model can guarantee
a correct tool call on every prompt: regeneration cannot fix every
semantic mistake, and tools themselves may fail. Keep existing execution
permissions and report execution failures instead of guessing.

## Further speed options and tradeoffs

* Reduce memory traffic first: warm local SSD chunks and predictable
  weights retained in unified RAM, bounded prefetch, routing reuse.
  A 35B quantized model may exceed the useful RAM budget; active expert
  count does not equal total storage. A fully local model removes CDN
  latency but requires disk space.
* Next investigate no-copy page-aligned MTLBuffer/mmap ownership,
  SIMD-group reduction and vectorized block kernels, and larger GPU
  graph segments with KV/attention and residuals resident on device.
  These need conformance and real profiling; unsafe aliasing, arithmetic
  changes or unbounded caches are not enabled.
* Batch prompt prefill; reuse KV safely, limit context to actual workload,
  and evaluate exact greedy speculative decoding where supported. Draft
  model weights cost RAM and may not pay off on an M1.
* Quantization trades capacity/bandwidth for accuracy. Compare different
  compatible quantizations and smaller MoE/dense models without silently
  changing the requested 35B model.
* MLX is a possible alternate engine for fully local compatible weights;
  converting GGUF and retaining streaming/quantization/template semantics
  is not a drop-in Metal optimization. Keep the existing native format.
* Grammar-constrained token generation and full schema-aware native chat
  templates can further improve tool-call validity; neither guarantees
  correct arguments, tool selection, or tool execution. They require
  per-family/tokenizer compatibility and are future work.
