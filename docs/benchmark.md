# Benchmark notes

Updated 2026-12-26 (next release 1.9.0, not yet published; the
2026-12-25 numbers below were measured with version 1.8.0).
Machine: Linux x86_64 VM, 4 vCPU visible (~1.5 CPU quota, shared/noisy),
7.8 GiB RAM, CPU only, slow CDN (~2.3 MB/s aggregate). Cold-cache and
warm-cache numbers differ by orders of magnitude and are never mixed.
Extrapolations are labelled; everything else below was measured.

## Front table (measured, 2026-12-25/26, VM above)

| Model (never downloaded whole) | Cache state | Result | Peak RSS | CDN fetched | CDN MB/token |
|---|---|---|---|---|---|
| Qwen4-35B-A3B (21.27 GB), raw `hello` | cold | 4 tokens in 497.7 s total (TTFT not recorded separately) | ~295 MB | 925 MB | ~231 |
| Muse Glimmer 30B (10.741 GB), raw `Hola` | prewarmed (730/730, ~9.45 GiB cached; prewarm time excluded) | first token in 488.7 s | ~996 MiB | not recorded | — |
| DeepSeek V4.1 Flash (232.98 GB) | prewarmed (prewarm time excluded) | first token in 666.7 s | ~1.78 GiB | not recorded | — |
| qwen2.5:0.5b, local GGUF resident, network broken | warm/local | 16 tokens in 24.3 s (0.66 tok/s overall), `cdn_bytes=0`, 342 local hits | heap ~564 MB (RSS not recorded) | 0 | 0 |
| MLX (Apple Silicon, `lightllama mlx qwen2.5:0.5b`) | — | **not yet proven on the M1** — checklist `scripts/mlx-m1.sh` | — | whole MLX model by mlx-lm | — |

Reading it honestly: the huge-MoE rows prove end-to-end native
generation without downloading the model, at CDN-bound cold/prewarmed
latency on a small shared VM — not chat speed. Warm decode medians on
an idle machine are still pending (harness below).

## Reproducing: `lightllama benchmark`

```bash
lightllama benchmark qwen2.5:0.5b                 # 1 cold + 3 warm, isolated empty cache home
lightllama benchmark qwen4:35b-a3b --repeat 3 --max-new 16 --markdown
lightllama benchmark qwen2.5:0.5b --mode warm     # existing cache, as found
lightllama benchmark <model> --mode cold --home /tmp/ll-cold   # kept, must start empty
lightllama benchmark <model> --json               # full manifest + per-run reports
```

Every repetition is a fresh process running greedy
`metrics bench --repeat 1 --logits none` (raw prompt `hello` by
default, `--chat` for the chat template). Per run: TTFT (generation
and incl. session load), total, decode/overall tok/s, child peak RSS
from wait4 rusage (real RSS on Linux and macOS), sampled RSS/heap,
cache hits/misses/hit-rate, CDN/served/SSD bytes, CDN MB/token
(decimal MB; MiB/token also in JSON), cache-dir delta. The warm
median excludes the cold run; the JSON carries version, OS/arch,
CPUs, backend line, cache home and bytes before, env knobs and start
time. Cold mode never touches or deletes the real cache: it uses an
isolated `LIGHTLLAMA_HOME` and refuses a non-empty `--home`.
`metrics bench --repeat R` remains the in-process validation harness
(run 1 labelled `first-as-found`, later runs `warm-repeat-same-process`,
median over warm repeats only).

Command smoke-verified 2026-12-26 on this VM (shared, load ~0.6,
not an idle-machine headline): `lightllama benchmark qwen2.5:0.5b
--mode warm --repeat 2 --max-new 4 --markdown` → warm-as-found runs
TTFT incl. load 3.848/2.826 s, total 8.457/6.612 s, 4 tokens each,
decode 0.545/0.716 tok/s, child peak RSS 445.4/443.2 MiB, CDN 0 MB
(0 MB/token), SSD delta 0, cache hit 100%; warm median (n=2) TTFT
3.337 s, decode 0.631 tok/s, RSS 444.3 MiB.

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
- DeepSeek V4.1 Flash (232.98 GB): **superseded 2026-12-26** — see
  below. (At this point: prewarm plan ~6.15 GiB; cold first token
  1.5–2.5 h and warm decode ~55–65 s/token were *extrapolations*.)
- Muse Glimmer 30B (10.741 GB): **superseded 2026-12-26** — see below.
  (At this point: forward at ~290 MB RSS, no timed generation.)

## Verified 2026-12-26

- DeepSeek V4.1 Flash: prewarm complete; first native token `.` in
  **666.7 s**, RSS ~1.78 GiB. End-to-end native generation measured;
  decode throughput/chat latency not claimed. (A loader bug found by
  this run was fixed in the same integration; older `dist/` binaries
  predate the fix.)
- Muse Glimmer 30B: prewarm 730/730 (~9.45 GiB cached); first native
  token, raw prompt `Hola`, **488.7 s**, RSS ~996 MiB, no OOM.
- Qwen4-35B-A3B warm-cache chat: 4 tokens generated
  (`The user just said`), TTFT 849 s **under contention** (parallel
  agents saturating CPU/CDN). Recorded as contended, discarded as a
  benchmark number; the 2026-12-25 cold raw record above stands.
- Small dense local-file reuse: `HTTPS_PROXY=http://127.0.0.1:9
  LIGHTLLAMA_ENGINE=native LIGHTLLAMA_MAX_NEW=16 lightllama run
  qwen2.5:0.5b "Di hola en una frase corta"` → 16 tokens, 24.3 s
  native elapsed, `cdn_bytes=0`, `local_hits=342`, heap ~564 MB,
  coherent Spanish output. Zero-CDN native generation from the
  on-disk GGUF is proven; the 2026-12-25 cold `hello` timeout
  predates local-file reuse. Auto mode for this alias still prefers
  the llama.cpp fallback (~4 s hello, local file reused).
- CPU SIMD dot/axpy (AVX/SSE2/NEON, bit-identical grouping,
  `LIGHTLLAMA_SIMD=0` scalar kill switch) is in tree; `doctor`
  reports `simd=avx` and explicit CPU route (no GPU kernels yet).
- `gofmt` clean, `go vet ./...` clean, `go test ./... -count=1`:
  313 PASS, 3 SKIP (env-gated). Working-tree binary reports
  `dev+<rev>-dirty`, never the unpublished 1.9.0.

### Reproducible benchmark protocol (required for new numbers)

1. Record commit, binary sha256, `lightllama version`, OS/arch, CPU
   model and quota, RAM, GPU (none/CPU-only if so), CDN/cache state.
2. Idle machine: no parallel builds/agents; note load before/after.
   Discard contended runs — do not average them away.
3. Fix env explicitly: model alias/spec+revision, prompt (raw vs chat
   template), `LIGHTLLAMA_MAX_NEW`, temperature/seed, SIMD on/off,
   backend, mem limit, cache budget, prefetch on/off.
4. Separate cold (empty chunk cache), prewarmed (trunk+head cached,
   experts cold) and warm (repeat run) — three different numbers.
5. Report per run: TTFT, total time, tokens, s/token after first,
   peak RSS, bytes fetched (misses/hits), exit code. Minimum 3 warm
   repetitions; publish median and range, not best run.
6. A claim needs the exact command line next to the number.
   Extrapolations must say "extrapolation" in the same sentence.

## Historical (first test, superseded)

- First binary was 5.8 MB; Qwen4 `run` then only mapped the CDN header
  (16,777,216 bytes) with MoE generation pending. Native MoE
  generation has since landed (see above and `docs/native-engine.md`).
- Ollama Linux amd64 release asset at first test: 1,757,318,934 bytes
  tar.zst before any model download. Ollama/Colibri were not executed
  in this VM; see `docs/comparative.md`.

## Headline benchmark vs llama.cpp --cpu-moe (harness ready, numbers pending)

Added 2026-12-26. No new figure is claimed in this section: the shared VM
was busy with DeepSeek/Qwen native runs, so only the harness was prepared
and dry-run/guard-tested. The README headline table keeps the one
already-measured LightLlama cold record above (Qwen4-35B-A3B: 497.7 s,
4 tokens, RSS ~295 MB, 925 MB fetched) and marks every llama.cpp and
prewarmed/warm cell *pending* until this harness produces it.

Harness: `scripts/bench-headline.py` (stdlib Python, dry-run by default).

```bash
# plan only, executes nothing:
python3 scripts/bench-headline.py --model qwen4:35b-a3b \
  --gguf /path/to/Qwen4-35B-A3B.gguf
# measure on an idle machine (refuses if a native-run is active,
# MemAvailable < 2 GiB, or load is high; --force labels it contended):
python3 scripts/bench-headline.py --run --mode prewarmed --reps 3 \
  --model qwen4:35b-a3b --gguf /path/to/Qwen4-35B-A3B.gguf \
  --llama-cli /path/to/llama-cli --prompt hello --max-new 16
# also run --mode cold and --mode warm; report the three separately.
```

Method (enforced by the harness, not by convention):

- Same GGUF weights both arms; raw prompt (`LIGHTLLAMA_RAW_PROMPT=1` vs
  `llama-cli -p`), temp 0, seed 42, same `--max-new`, `-ngl 0 --cpu-moe`
  for llama.cpp. The harness aborts the llama.cpp arm if the binary has
  no `--cpu-moe` flag instead of benchmarking a different configuration.
- Arms interleaved per rep (AB, BA, ...) against drift; median + range
  over reps, never best run; failed runs stay in `results.json` and are
  excluded from aggregates, with exit codes.
- Per run recorded: wall, TTFT (first stdout byte; progress is stderr),
  peak RSS (`ru_maxrss`), exit code, load before, exact command, machine
  manifest; LightLlama arm also cache bytes before/after (= bytes
  fetched), llama.cpp arm the GGUF bytes that had to be on disk first.
- Fairness caveats printed in every `summary.md`: cold/prewarmed/warm
  never mixed; llama.cpp reps after the first benefit from OS page
  cache (dropping caches needs root and is not done); the up-front
  download cost is a row of the table, not hidden.
- Output: `bench-results/<timestamp>/results.json` (raw) + `summary.md`
  (paste-ready README table). A number enters README only with its
  mode, prompt, max_new, machine and n next to it.

Small-model sanity arm available locally (dense, `--cpu-moe` is a no-op
there but the flag path is exercised): `qwen2.5:0.5b` vs the local
Qwen2.5-0.5B Q4_K_M GGUF + llama.cpp b13707 `llama-cli`. Still requires
an idle machine; do not run it against the shared VM under load.

## The 16 GB demo

`scripts/demo-16gb.sh` — one demo, one model (`qwen4:35b-a3b`, 21.27 GB)
on a 16 GB machine: `doctor` → `analyze` → `pull` (headers only) →
`prewarm --dry-run` → `prewarm --max-bytes 2GB` (resumable) → timed
`native-run` with `LIGHTLLAMA_MEM_LIMIT_MB=4096`, then `du` of the cache.
Dry-run by default; `--run` executes. It states up front that cold first
token is CDN-bound and can take minutes; what it proves is generation +
peak RSS + bytes fetched, all measured at run time. Record wall, RSS,
cache `du`, exact output, machine/OS, link and cold-vs-prewarmed state
here after the first real 16 GB run — until then, no demo figure exists.
