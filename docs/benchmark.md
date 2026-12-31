# Benchmark notes

> **Development update (2026-12-30):** New user measurements: 2.48 tok/s (130 generated tokens, TTFT 8.881 s, total 62.835 s) on M1 16 GiB with Qwen4 35B-A3B; two longer unsuccessful coding turns reached 1.30 and 1.57 tok/s. These are single runs with different cache/context conditions, not medians. Keep the historical figures above; publish a comparable warm median and range before a speed claim. See [current status and roadmap](current-status.md) and [source map](source-map.md).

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
# Giant model, bounded: few tokens, per-child timeout, pinned mem limit.
# On timeout the partial report (wall, RSS, cache delta at kill) is
# still printed and the command exits non-zero.
lightllama benchmark deepseek-v4.1:flash --mode cold --max-new 4 \
  --timeout 1800 --env LIGHTLLAMA_MEM_LIMIT_MB=4096 --json
lightllama benchmark muse-glimmer:30b --mode cold-warm --repeat 3 \
  --max-new 4 --timeout 1800 --env LIGHTLLAMA_MEM_LIMIT_MB=4096 --markdown
```

Every repetition is a fresh process running greedy
`metrics bench --repeat 1 --logits none` (raw prompt `hello` by
default, `--chat` for the chat template). Per run: TTFT (generation
and incl. resolve+session load+prompt encode), phase breakdown
(`resolve` / `session_load` = GGUF header+tokenizer+trunk assembly /
`prompt_encode` / `prefill_first_token` = trunk+routed
experts+lm-head+compute / `decode_rest`; header-vs-tokenizer-vs-trunk
and trunk-vs-experts-vs-lm-head are not separable through the
session API and are never split by guessing), total, decode/overall
tok/s, peak RSS (best of wait4 rusage — real RSS on Linux and
macOS — sampled VmRSS, VmHWM and the load-phase sampler),
cache hits/misses/deduped/mem/local, hit rate, CDN bytes **and
leader fetches incl. session load** (generation-only fields keep
their old meaning; `cdn_*_incl_load` is the headline), CDN MB/token
(decimal MB; MiB/token also in JSON), SSD/cache-dir delta. The warm
median+range excludes the cold run (cold is n=1, labelled as such);
the JSON carries version, OS/arch, CPUs/GOMAXPROCS, loadavg at
start/end, backend line, cache home and bytes before, pinned env,
proxy/HF-token presence (names only), warnings and start time.

Cold isolation is enforced, not assumed. The child environment is
sanitized: inherited `LIGHTLLAMA_*`/`OLLAMA_*`/`COLI_*` knobs are
stripped (an inherited `LIGHTLLAMA_LOCAL_MODELS` or
`LIGHTLLAMA_EXPERT_TRACE_PRIOR` would serve/seed weights from
outside the isolated home and silently warm the "cold" run), and in
cold modes `HOME`/`XDG_*`/`TMPDIR`/`HF_HOME` point inside the
isolated home. Knobs to measure are pinned explicitly with
`--env KEY=VAL` (`LIGHTLLAMA_*`/`GOMEMLIMIT`/`GOMAXPROCS` only;
isolation breakers refused) and recorded. Cold mode never touches
or deletes the real cache: it refuses a non-empty `--home`, a
`--home` equal to the real `LIGHTLLAMA_HOME`, and a local `.gguf`
model path (unless `--allow-local-model`, which labels the result
`cold_valid=false`). If a cold run still records local hits,
`cold_valid=false` with a warning — it is not a pure CDN-cold
number. Two accounting limits stay explicit: GGUF header Range
reads bypass the chunk cache, so their CDN bytes are not in
`cdn_bytes` (`header_bytes_mapped` reports the mapped header size),
and `cdn_fetches` counts leader fetches, a lower bound on HTTP
requests when a fetch splits into parallel subranges; prefetches in
flight at a phase boundary are reported, not dropped.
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

Cold/warm re-run 2026-12-26 after the cold-CDN pass (same shared VM,
proxied CDN): `benchmark qwen2.5:0.5b --repeat 1 --max-new 4
--timeout 180` cold run **timed out at 180 s** with SSD delta
245.89 MB fetched of the 398 MB model (partial report printed,
exit non-zero) — the small dense cold path is still whole-model
bytes over a ~1.4-2.3 MB/s link. Warm-as-found repeat: TTFT incl.
load 2.398 s, total 4.802 s, 4 tokens, decode 1.123 tok/s, peak RSS
441.4 MiB, CDN 0, cache hit 100%, 294 local hits (n=1, not a
publishable median). Giant prewarm offline verification same day:
Qwen4 1029/1029, DeepSeek 1047/1047, Glimmer 927/927 items cached,
0 bytes fetched.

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
7. Check `cold_valid=true`, `warnings` and loadavg in the report
   before publishing; a warm run that still fetched CDN bytes is
   labelled as such and is not a fully-warm number.

### Exact VM commands (cold/warm, small + giants)

Run on an idle VM, one at a time, saving JSON next to the claim.
Small model first (validates the harness end to end), then giants
bounded (`--max-new 4`, per-child `--timeout`, pinned mem limit;
cold giant TTFT on this CDN is minutes-to-hours, so the timeout is
the bound, and a timed-out partial report is still a result):

```bash
export PATH=$HOME/workspace/go/bin:$PATH   # VM toolchain location
cd ~/workspace/lightllama && go build -trimpath -o /tmp/lightllama-bench ./cmd/lightllama
/tmp/lightllama-bench version; uptime

# Small: 1 cold + 3 warm, isolated empty home (real cache untouched)
/tmp/lightllama-bench benchmark qwen2.5:0.5b --mode cold-warm --repeat 3 \
  --max-new 16 --timeout 900 --json > /tmp/bench-qwen25-coldwarm.json
# Small warm-as-found against the existing cache (separate number)
/tmp/lightllama-bench benchmark qwen2.5:0.5b --mode warm --repeat 3 \
  --max-new 16 --timeout 300 --markdown

# Giants, cold only, bounded (each is its own cold sample)
/tmp/lightllama-bench benchmark qwen4:35b-a3b --mode cold --max-new 4 \
  --timeout 3600 --env LIGHTLLAMA_MEM_LIMIT_MB=4096 --json > /tmp/bench-qwen4-cold.json
/tmp/lightllama-bench benchmark muse-glimmer:30b --mode cold --max-new 4 \
  --timeout 3600 --env LIGHTLLAMA_MEM_LIMIT_MB=4096 --json > /tmp/bench-glimmer-cold.json
/tmp/lightllama-bench benchmark deepseek-v4.1:flash --mode cold --max-new 4 \
  --timeout 7200 --env LIGHTLLAMA_MEM_LIMIT_MB=4096 --json > /tmp/bench-deepseek-cold.json

# Giants, warm repeats against a kept home populated by a cold run
# (prewarm into that home first if trunk+head warm / experts cold is
# the state being measured — label it prewarmed, not warm):
/tmp/lightllama-bench benchmark qwen4:35b-a3b --mode cold --max-new 4 \
  --timeout 3600 --home /tmp/ll-qwen4-home --env LIGHTLLAMA_MEM_LIMIT_MB=4096 --json
/tmp/lightllama-bench benchmark qwen4:35b-a3b --mode warm --repeat 3 --max-new 4 \
  --timeout 3600 --home /tmp/ll-qwen4-home --env LIGHTLLAMA_MEM_LIMIT_MB=4096 --markdown
```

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

## Index-in-use VM run, 2026-12-26

Warm-as-found, raw prompt `hello`, max_new=1, n=1 each (not publishable
medians), index wired as primary range/predictor source:

| Model | TTFT incl. load | Peak RSS | CDN | Cache hit |
|---|---:|---:|---:|---:|
| qwen2.5:0.5b | 2.561 s | 442.8 MiB | 0 MB | 100% |
| qwen4:35b-a3b | 37.166 s | 884.8 MiB | 0 MB | 100% |
| deepseek-v4.1:flash | 627.669 s | 1944.8 MiB | 1149.89 MB | 76.7% |
| muse-glimmer:30b | 194.284 s | 1018.6 MiB | 0.0029 MB | 99.9% |

DeepSeek was not fully warm for this prompt: it fetched 1.15 GB of
experts. A/B warm Qwen4 max_new=1: index off TTFT 31.975 s/RSS
842.1 MiB, index on 32.234 s/RSS 898.7 MiB, both CDN 0/cache 100%:
no warm speedup claimed; the index value is cold planning, exact
ranges, prediction/retention and avoiding useless bytes/requests.
Small-model A/B was order/noise dominated and is not quoted as a gain.

Commands for Santos:

```bash
lightllama index-bundle list
lightllama index-bundle fetch qwen4:35b-a3b
lightllama index qwen4:35b-a3b --plan
LIGHTLLAMA_MAX_NEW=4 lightllama hello qwen4:35b-a3b "Hola"
lightllama benchmark qwen4:35b-a3b --mode warm --repeat 3 --max-new 4 --timeout 1800 --markdown
LIGHTLLAMA_DEEP_INDEX=1 LIGHTLLAMA_ML_PREDICTOR=1 lightllama run qwen4:35b-a3b
```


## Automatic A/B diagnostic: `benchtest`

Run `lightllama benchtest` for Qwen4 35B-A3B, or supply another model.
The fixed Spanish weekday question is rendered with the model's chat template.
Default: 64 generated tokens, one repetition of each of auto, alternative online
ML learner, and next-layer prefetch disabled. On Apple Silicon the profile pins
Metal, SIMD rows, verification, and fetch parallelism 16. `--max-new 160`
covers the usual full response. `--repeat 3` is recommended for comparison.
`--full` also compares RAM-only CDN prefetch, route-plan deadlines, and adaptive
prediction disabled individually, plus a coding prompt (chat only; no tools).
`--profiles auto,ml-alt` limits the matrix. `--report benchtest.json` creates
a new JSON file; `--json` emits JSON instead of the text report.
`--ssd-matrix` is an intentionally slower separate measurement with isolated
2/5/10 GiB SSD caps (may use up to 17 GiB of temporary chunk storage), first
run cold, later rounds as-found. Real cache is never deleted. Normal runs
use the real cache as found and can populate it; rotation reduces but cannot
eliminate learned-state/cache-order bias. Failed runs continue and return a
nonzero status with the report. Timeouts default to 600 seconds per child.

The report includes token identity (exact token-ID hash against the reference
profile per prompt), medians excluding mismatches, TTFT incl. load, decode and
overall throughput, p95 inter-token latency, cache bytes and CDN traffic, GPU
device time, I/O wall and summed waits, planner costs, late expert joins and
speculative usefulness. Parallel time sums overlap and must not be added as
elapsed time. Peak RSS is not unified physical footprint. The report does not
automatically change settings or certify quality across all prompts.
The default index learner already adapts from routing observations across runs;
the alternative learner is opt-in. The router always chooses exact experts.
New: when demand is queued on the CDN gate, adaptive prediction stops adding
speculative network work for the current plan; previously this gate applied
only to the warm fast path. Local staging and learning still occur first.


### Long-prompt prefill, exact row reuse, and adaptive lead

`lightllama benchtest --prefill-long --max-new 8 --timeout 1800` runs a
fixed synthetic HTML context with the default and experimental prefill-tune
profiles. No files are read or written by the model. Compare prompt token
counts, prefill wall time, TTFT, CDN demand by type, exact generated-token
hash, avoided embedding and PLE row fetches, chunk count, and tuner events.
Additional profiles: `prefill-64,prefill-128,rows-off,lookahead-static`.
A long prompt may take minutes even with a warm SSD. Use --repeat 3 for
stable comparisons; shared-cache ordering can bias results.

During Qwen4 prefill, actual token IDs and actual PLE table row numbers
are deduplicated and memoized within one generation (8 MiB each including
estimated metadata, cleared on pressure; disabled via
LIGHTLLAMA_PREFILL_EXACT_ROWS=0). State updates and router are unchanged.
Direct skip-layer transition counts now persist in a bounded versioned
per-model .lookahead.bin sidecar, atomically, on generation completion
after sufficient observations (LIGHTLLAMA_LOOKAHEAD_PERSIST=0 disables).
Conflicting concurrent processes may replace one another's learned counts;
no weights or raw prompts are saved. Invalid/incompatible sidecars are
ignored. Measured late-join duration relative to layer interval adapts
candidate priority among the 2–4-layer horizons; the same precision gate,
six-candidate limit and demand priority still apply. This is a global
feedback heuristic, not horizon-specific latency attribution. Disable via
LIGHTLLAMA_ADAPTIVE_LOOKAHEAD=0.

Opt-in LIGHTLLAMA_PREFILL_AUTOTUNE=1 tests 64/96/128 position chunks on
long real Metal prefills and reverts on >15% per-position time regression
or resource pressure. Explicit LIGHTLLAMA_PREFILL_CHUNK remains fixed;
CPU, collect/speculative verification and short prompts retain the previous
path. Measurements across chunks can differ due to cache warmth and token
mix; this is a bounded experimental controller, not an unconditional
speed guarantee. Do not promote the tuned Metal profile to default until
the M1 token-identity and repeatability gates pass.

## Long agent-like prefill diagnosis

`--prefill-long --prefill-rows 128` increases the synthetic HTML test size (default 32). Use `--profiles auto --max-new 8 --timeout 3600` first; this is a stress test, not a quick chat test. Cost lines separately report actual prefill tokens/s and decode milliseconds/token; 5 generated tokens/s requires 200 ms/token. Use `--profiles auto,cache-coord-off,time-budget-off,stage-probe-off` to isolate cache policy changes after the coordinated cache implementation is installed. A token hash mismatch excludes the run from medians. Agent protocol tests remain separate; this bench intentionally never writes user files.


### Isolated decode experiments (2026-12-31)

Run `lightllama benchtest qwen4:35b-a3b --backend metal --profiles diagnose-base,diagnose-wide,diagnose-no-res --repeat 2 --max-new 130`. These profiles pair shared weights, persistent token routing, CDN hints and the residency planner; one variable differs from the baseline. Additional profiles: `diagnose-no-spec`, `diagnose-context-off`, `diagnose-short` (two-token context drafts), `diagnose-no-hints`, `diagnose-memory`. Keep token hashes matching and compare medians. JSON pipeline exposes exclusive native command/maintenance hold times and phase-level speculative/normal forward cost. The wide path requires real Metal validation (`LIGHTLLAMA_METAL_SPEC_GROUP_JOBS=16 lightllama gpu-selftest metal`); the host/reference fake is not Apple GPU execution.
