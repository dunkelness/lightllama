# GPU backend design (Metal / MLX / CUDA / Vulkan)

> **Development update (2026-12-30):** Native Metal now includes resident buffer/pipeline caches, grouped MoE and head projections, SSM pair grouping and opt-in SIMD extensions. CPU regression and host mock syntax passed for aa8e4c4; Apple SDK compilation and M1 token identity are independent gates. Do not extrapolate Metal coverage to CUDA or Vulkan. See [current status and roadmap](current-status.md) and [source map](source-map.md).

Status: detection + honest CPU-SIMD fallback for native GGUF, a real
MLX adaptor on Apple Silicon, native kernel sources + host bindings
in `internal/gpu` (below), and now opt-in engine dispatch of resident
quantized matvec (Metal binding only) behind an explicit
`LIGHTLLAMA_BACKEND=metal` request in a `CGO_ENABLED=1
-tags lightllama_metal` build, with counted CPU fallback for
unsupported types/shapes and prefill (`cmd/lightllama/gpu_dispatch.go`).
`auto` stays CPU and no GPU execution is proven yet: `doctor` reports
`route=` + `dispatch=[...]` counters, `lightllama gpu-selftest metal`
is the per-op hardware gate, and docs/metal-m1.md is the exact M1
protocol (build, doctor, selftest, Go gate test, greedy token
identity, benchmark) that must pass before any GPU claim or any
change to the auto default.

## Native kernels (`internal/gpu`, implemented, hardware-untested)

Kernels (one 256-thread workgroup per row/norm/softmax): matvec
F32/Q8_0/Q4_K/Q6_K with fused dequant, RMSNorm, Softmax, SiLU-mul.
One ABI across stacks: buffer A = weights/gate raw bytes, B = x/up
f32, out f32, and a 48-byte little-endian params block
(rows/cols/blocks_per_row/op/eps/scale/strides/flags; layout token
pinned in every shader source and by golden-byte tests). Vulkan uses
a single `main` entry dispatched by `op`/`flags` (GGML type) with
push constants; Metal/CUDA use named entry points. Dispatch planning
splits workgroups over grid X/Y within spec-guaranteed limits.

- Sources embedded in the binary: `shaders/metal/kernels.metal`
  (MSL, compiled at runtime by the Metal framework),
  `shaders/cuda/kernels.cu` (compiled at runtime via NVRTC for the
  device's compute capability), `shaders/vulkan/kernels.comp`
  (GLSL, compiled to SPIR-V at runtime via libshaderc). Embedding
  source, not binaries, keeps the default `CGO_ENABLED=0` release
  free of GPU artefacts.
- Host bindings are opt-in build tags + cgo, dlopen-based (no
  headers/toolkit at build time): Metal on darwin
  (`-tags lightllama_metal`), CUDA/Vulkan on linux
  (`-tags lightllama_cuda` / `lightllama_vulkan`). Tag without
  cgo/platform registers an explicitly unavailable backend with the
  rebuild reason. `gpu.Select` returns a native backend only when
  compiled + detected + driver probe succeeds; otherwise the CPU
  reference with the exact reason. No silent GPU claims.
- CPU reference (`reference.go`) implements the shader semantics and
  is cross-checked against the engine's exact GGML dequantizers on
  random Q8_0/Q4_K/Q6_K blocks (`cmd/lightllama/gpu_reference_test.go`);
  it is the oracle for hardware diffs (tolerance, not bit equality:
  reduction order differs).
- Build a GPU variant, e.g. on the M1:
  `CGO_ENABLED=1 go build -tags lightllama_metal ./cmd/lightllama`
  (linux NVIDIA: `lightllama_cuda`, needs driver + libnvrtc at
  runtime; Vulkan: `lightllama_vulkan`, needs loader + ICD +
  libshaderc_shared at runtime).
- Resident weights: `ResidentBackend.UploadMatVecQ` (Metal shared
  MTLBuffer kept across launches + CPU reference copy; CUDA/Vulkan
  return ErrUnsupported). Engine cache is LRU under
  `LIGHTLLAMA_GPU_BUDGET_MB` (default 2048), keyed by pinned data
  pointer+shape, min shape `LIGHTLLAMA_GPU_MIN_ELEMS` (default
  262144); any GPU error disables dispatch for the process and
  recomputes on CPU. Metal host MRC leaks (per-launch buffers) and a
  softmax threadgroup-reduction race + 32-bit row-offset overflow in
  the MSL were fixed in the same pass.
- Verified on the Linux VM (no GPU/M1): unit tests for packing,
  params layout, dispatch planning, reference math, resident
  upload/close, dispatcher cache/budget/eviction/error-disable with
  a fake resident backend, gpu-selftest CPU pass + explicit-metal
  loud failure, and fallback honesty; cross-compile darwin/arm64
  (+amd64/linux-arm64/windows) default and `-tags lightllama_metal`
  with `CGO_ENABLED=0` (stub), darwin/arm64 vet + test compile;
  ObjC shim syntax-checked against mock headers
  (`scripts/metal-syntax-check.sh`). NOT verified: Metal binding
  compilation against the macOS SDK, MSL compilation, any kernel
  execution, token identity, speed. Next: docs/metal-m1.md on the M1.

## MLX adaptor (implemented, Apple Silicon)

`lightllama mlx <model> [prompt...]` delegates to Apple's mlx-lm
(`mlx_lm.generate`, `pip install mlx-lm`, venv via
`LIGHTLLAMA_MLX_BIN`), so Metal execution is real on a Mac today.
Verified alias: `qwen2.5:0.5b` ->
`mlx-community/Qwen2.5-0.5B-Instruct-4bit`; other models must be an
explicit MLX HF repo id or local folder (no guessed mappings).
Limits, plainly: MLX uses safetensors MLX repos, not GGUF and not
CDN expert streaming; mlx-lm downloads the whole MLX model on first
use. Command construction/detection are unit-tested on Linux;
end-to-end Metal generation is NOT yet proven — it needs the M1
16 GB test: `sh scripts/mlx-m1.sh --run` on the M1 (platform/arm64
python checks, venv + mlx-lm install, `doctor` expecting
`mlx=detected`, timed cold+warm `lightllama mlx qwen2.5:0.5b` via
`/usr/bin/time -l`, native `benchmark --mode warm` comparison), with
TTFT/tok-s/RAM recorded in `docs/benchmark.md` before any speed
claim. `doctor` prints the `mlx=` state and this checklist path on
every platform.
`LIGHTLLAMA_BACKEND=mlx` routes doctor reporting to this adaptor;
the native GGUF engine remains CPU SIMD.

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

Implemented in `internal/gpu`: `Backend` with `MatVecQ`, `RMSNorm`,
`Softmax`, `SiLUMul`, `Available`, `Close`, `Select` fallback, and
`ResidentBackend.UploadMatVecQ` (Metal + reference). Engine dispatch
(single-vector matvec only) lives in `cmd/lightllama/gpu_dispatch.go`.
Still planned: `MatMatQ` (prefill), `Attention`, `RoPE`,
`MoEGroupedMatVec`, `KVAppend/Read`, IQ/Q5_K kernels, x/out buffer
reuse and per-layer command-buffer chaining (today: synchronous
launch, fresh x/out buffers). Sampler and tokenizer stay on CPU;
logits return once per token.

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
