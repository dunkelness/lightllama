# GPU backend design (Metal / CUDA) — not implemented yet

Status: detection + honest CPU-SIMD fallback only
(`LIGHTLLAMA_BACKEND=metal|cuda|vulkan` detects and falls back with an
explicit note; `doctor` reports the route). No native GPU kernels
exist today; `doctor` must keep saying so until an end-to-end GPU
generation test passes. This doc is the plan, not a claim.

## Principles

- Same HormigaAI memory model: RAM/VRAM for context, KV and hot
  experts; SSD/CDN for cold weights. GPU never requires downloading a
  huge model.
- CPU path stays the reference: every GPU op is validated against CPU
  (exact for integer/dequant paths, tight tolerance for f16/f32
  reductions) and `LIGHTLLAMA_BACKEND=cpu` always works.
- Optional at build and runtime: default release stays
  `CGO_ENABLED=0` pure Go; GPU builds are separate artefacts behind
  build tags, so the single-binary install story does not regress.
- Fallback is explicit, never silent: unsupported op/architecture logs
  the reason and runs that op (or the model) on CPU.

## Interface (Go side)

A small backend interface over the existing resident-weight
abstraction: `MatVecQ`, `MatMatQ` (prefill), `Attention`, `RMSNorm`,
`RoPE`, `Softmax`, `MoEGroupedMatVec` (experts grouped by id),
`KVAppend/Read`, plus buffer management (`Upload`, `Evict`, `Sync`)
with a VRAM budget and LRU for expert/trunk chunks mirroring the SSD
cache keys. Sampler and tokenizer stay on CPU; logits return once per
token.

## Metal (macOS, priority: M1 16 GB)

- MSL compute kernels compiled at first run (or embedded metallib in
  the GPU artefact); unified memory means SSD-cache chunks can be
  wrapped as `MTLBuffer`s with minimal copies — still budget residency
  explicitly.
- First kernels: quantized matvec for the common GGML types
  (Q4_K/Q5_K/Q6_K/Q8_0, IQ2_XXS for Glimmer), fused dequant+dot in
  registers/threadgroup memory; then matmat for prefill, attention,
  norms/RoPE.
- Binding route to evaluate: cgo Objective-C shim in the GPU build
  only; keep the shim tiny (device, queue, buffers, dispatch) with all
  logic in Go.

## CUDA (Linux/Windows NVIDIA)

- Driver API + embedded PTX/cubin per kernel, loaded at runtime; no
  CUDA toolkit needed by end users, only the driver. Pinned staging
  buffers and streams so CDN/SSD fetch overlaps H2D upload and
  compute; expert chunks cached in VRAM under the same LRU/budget
  policy as SSD.
- Same kernel order as Metal. Tensor-core paths (fp16/bf16 matmat for
  prefill) only after correctness vs CPU reference; decode matvec is
  bandwidth-bound, so fused dequant is the main win.
- Binding route to evaluate: cgo shim or purego-style dynamic loading
  of libcuda in the GPU build; default build unaffected.

## Validation gates before any GPU claim

1. Per-op tests vs CPU reference on synthetic + real GGUF tensors.
2. End-to-end: same prompt/seed on CPU and GPU, token-identical (or
   documented tolerance) for a small dense model, then Glimmer, then
   MoE.
3. Benchmarks with the protocol in `docs/benchmark.md`, GPU model/VRAM
   named; cold/warm/prewarmed separated.
4. `doctor` reports backend, device, VRAM budget and fallback reason.
