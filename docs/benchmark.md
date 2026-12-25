# Benchmark notes

Updated 2026-12-25 (independent verification pass, version 1.8.0).
Machine: Linux x86_64 VM, 4 vCPU visible (~1.5 CPU quota, shared/noisy),
7.8 GiB RAM, CPU only, slow CDN (~2.3 MB/s aggregate). Cold-cache and
warm-cache numbers differ by orders of magnitude and are never mixed.
Extrapolations are labelled; everything else below was measured.

## Verified 2026-12-25

- Binary: linux/amd64, `go build -trimpath -ldflags="-s -w"` =
  7,573,764 bytes (7.22 MiB). `lightllama version` → 1.8.0.
- `go vet ./...` passes (1.2 s). `go test ./... -count=1` passes
  (146 test functions in 19 files, package time 2.059 s, wall 7.7 s).
  Legacy Python prototype: 1 unittest, passes (version 0.2.0, subset of
  aliases; not the product surface).
- `doctor` exits 0: version, CPU-only GPU line, memory records, cache
  stats (3,379 files / 1,302,918,360 bytes in `~/.lightllama/cache` at
  check time), native dequant list. Note: its `backend=` line still says
  "Colibri optional for huge MoE" and does not mention `native-run`;
  that string is stale (code, not docs).
- `selftest` exits 0: rmsnorm/RoPE/softmax/MoE/attention/sampler,
  quantized KV, forward, MoE forward with fetch stats, dequant exact
  list (incl. Q2_K–Q8_K, IQ1–IQ4), tokenizer roundtrip.
- `bench` (shard-merged header inspection over CDN, ~8–11 s per model
  on this link): qwen2.5:0.5b 1 shard/290 tensors/header 8,388,608 B;
  qwen3.5:4b 1/426/12,582,912 B; qwen4:35b-a3b 2 shards/912 tensors/
  123 expert tensors/16,777,216 B; deepseek-v4.1:flash 5 shards/1,043
  tensors/120 expert tensors/22,559,581 B of merged header bytes.
  `pull` is cheaper than `bench`/`inspect`: it Range-reads at most
  16 MiB of the first file only (for DeepSeek that first shard is a
  5.78 MB header-only file). Neither downloads the model.
- Native `hello` smoke test, bounded: `LIGHTLLAMA_MAX_NEW=8
  lightllama hello` (qwen2.5:0.5b, 30 prompt tokens, context 8192,
  KV q8_0) did **not** finish within a 240 s timeout and produced no
  generated text (exit 124; 57.9 s user CPU in 240 s wall, so the wait
  was fetch/IO-bound, not compute). The dense GGUF was already on disk
  for the llama.cpp backend, but the native path loads through the
  CDN/SSD chunk cache, which was cold for this model. Treat native
  `hello` as a correctness path, not a fast smoke test, until the
  chunk cache is warm or native dense loading reuses the local file.
  The same hello via the llama.cpp backend (`run`) measured
  5.689–7.808 s earlier.

## Huge MoE (measured earlier, still the current record)

- Qwen4-35B-A3B (21.27 GB, never downloaded whole): native raw prompt
  `hello` → `, i have a`, 4 tokens, 497.7 s cold, RSS ~295 MB,
  925 MB of expert slices fetched. Chat-template prefill (23 prompt
  tokens, phase-6 layer-major batched prefill) did not finish cold:
  one attempt died on a header-fetch timeout at 361 s, another hit a
  600 s cap at layer 15/40; cold chat prefill extrapolates to ~23 min
  on this CDN. `prewarm` + the persistent SSD cache move that cost
  offline; they do not remove it.
- DeepSeek V4.1 Flash (232.98 GB): no end-to-end native generation
  measured yet. `prewarm` plan is ~6.15 GiB (deterministic trunk +
  LM head, resumable/capped). Cold first token 1.5–2.5 h and warm
  decode ~55–65 s/token are *extrapolations*, not measurements.
- Muse Glimmer 30B (10.741 GB): native forward runs at ~290 MB RSS
  with a memory limit; 158-token chat prefill is compute-bound on
  1.5 CPU. No timed end-to-end generation recorded.

## Historical (first test, superseded)

- First binary was 5.8 MB; Qwen4 `run` then only mapped the CDN header
  (16,777,216 bytes) with MoE generation pending. Native MoE
  generation has since landed (see above and `docs/native-engine.md`).
- Ollama Linux amd64 release asset at first test: 1,757,318,934 bytes
  tar.zst before any model download. Ollama/Colibri were not executed
  in this VM; see `docs/comparative.md`.
