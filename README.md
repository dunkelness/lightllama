# 🪶 LightLlama

**Run models bigger than your memory. Keep the model, virtualize its weights.**

LightLlama is an open-source local inference engine exploring virtual model
memory: instead of requiring an entire supported model to fit in RAM or GPU
memory, it maps exact weight ranges, caches them across storage tiers and
brings them into device-ready buffers as computation needs them.

```text
Remote GGUF / CDN  →  SSD cache  →  RAM  →  device-ready Metal buffers
                              ↑            ↑
                persistent route learning · deadline-based prefetch
```

The ambition is to approach the speed of fully resident inference on the
same hardware and model, while using much less resident memory. **Not every
architecture is supported today**, and dense models must still read all
weights for each forward pass. MoE models can exploit exact sparse routing.
No extra quantization, expert pruning or substitute model is required by
the virtualization mechanism; exact target verification remains authoritative.

### What works today

| Demonstration | Measured result |
|---|---:|
| Model | Qwen4 35B-A3B, reported 19.81 GiB GGUF |
| Machine | Mac mini M1, 16 GiB unified memory |
| Recent single warm prompt (before residency experiment) | 1.77 decode tok/s; 9.50 GiB process unified footprint |
| Earlier best reported single warm prompt | 2.48 decode tok/s (not sustained benchmark median) |
| Initial residency experiment | 1.56 decode tok/s; 9.49 GiB estimated unified footprint |
| Latest reported warm run (after scheduler backoff) | 1.47 decode tok/s; 9.51 GiB estimated unified footprint |
| Near-term engineering goal | Recover sustained 2 decode tok/s, then 3 and 5; not validated |

The residency experiment regressed despite similar GPU device work; its
throttled follow-up was 1.47 tok/s with zero speculative uploads. The next
experiment batches up to 16 independent expert/position jobs and instruments
exclusive backend time and speculative phases, awaiting M1 remeasurement.
Repeated warm prompts are not representative of novel prompts or long coding
tasks. See [measurements and limitations](docs/current-status.md) and
[virtual memory research](docs/streaming-inference-research.md).

## Development status · 2026-12-31

- **Local Web Workspace:** `lightllama --web` or `lightllama chat MODEL --web` opens an original browser harness with streaming chat, projects, model catalogue, generation controls and a live graphical monitor. [Usage and security](docs/web-workspace.md).

- **Agent latency / 5 tok/s validation:** [reproduction and technical research](docs/agent-prefill-recovery.md). Measure long prompt prefill separately from decode and validate actual tool completion. `benchtest --prefill-long --prefill-rows 128 --profiles auto --max-new 8 --timeout 3600` reproduces an agent-sized context without touching user files.

- **Exact prefill row reuse and persistent lookahead:** bounded token/PLE row deduplication, learned skip-layer routing counts persisted per model, adaptive lead based on actual late joins. Experimental Metal long-prompt chunk tuning via `benchtest --prefill-long --max-new 8 --timeout 1800`.

- **Agent latency and adaptive planning:** metadata-only pre-inspection, compact validated tools, bounded larger edit output and adaptive warm Metal scoring. See [agent latency](docs/qwen4-agent-latency.md).

- **Automated A/B diagnostics:** `lightllama benchtest` compares the default, alternate ML predictor and prefetch disabled with a fixed chat prompt and token-identity check. Use `--repeat 3 --max-new 160` for stronger comparisons; `--full` adds a coding workload. See [benchmark notes](docs/benchmark.md).

- **[Current status and roadmap](docs/current-status.md)** — measured M1 results,
  architecture support, remaining bottlenecks, reproducible tests and targets.
- **[Source map](docs/source-map.md)** — repository-wide file-by-file reference
  for source, tests, scripts, indexes and documentation.
- **[Native correctness CI](.github/workflows/native-ci.yml)** — protocol, agent,
  CPU regressions, Metal host syntax and Apple Silicon build gates.

Latest experimental work: adaptive residency admission, persistent
model-specific expert hints, exact speculative target verification and
a live local monitor. Current focus: fewer CPU/GPU waits, lower prefill
latency, and reproducible sustained throughput on warm and novel prompts.

Inside the REPL, both `/files:<dir> [task]` and `files:<dir> [task]` grant
the terminal agent a workspace; quote paths with spaces. Default permission
is ask, and `/files off` revokes. See [agent guide](docs/agent.md).

## Quickstart (anyone)

```bash
# macOS / Linux (release asset if published; else zip/source routes, see Install)
curl -fsSL https://raw.githubusercontent.com/dunkelness/lightllama/main/install.sh | sh
# Windows (PowerShell): irm https://raw.githubusercontent.com/dunkelness/lightllama/main/install.ps1 | iex
# No release yet / offline: LIGHTLLAMA_ZIP=/path/lightllama-binaries.zip sh install.sh

lightllama doctor
lightllama search qwen3                 # HF GGUF search + fit for your machine
lightllama analyze qwen4:35b-a3b        # headers only, no weights; fit verdict
lightllama pull qwen4:35b-a3b           # map CDN headers, register model
lightllama run qwen2.5:0.5b "Hola en una frase"
lightllama run qwen4:35b-a3b            # native MoE chat, experts SSD/CDN
lightllama serve                        # Ollama + OpenAI APIs :11434 for DSH/OpenCode/agents
lightllama agent qwen4:35b-a3b --files ~/proyecto --permission ask
                                        # terminal agent, no DSH: tools over that dir
```

Engine rule: **native first** for dense/MoE GGUF it can assemble exactly;
**llama.cpp fallback for a GGUF of any size** — automatic within the
whole-download budget (`LIGHTLLAMA_FALLBACK_MAX_GB`, default 8 GB), and
above it only with explicit authorization
(`LIGHTLLAMA_FALLBACK_MAX_GB=<size>` or `=unlimited`; `=0` never
auto-downloads, `LIGHTLLAMA_FALLBACK=none` disables the backend). The
error states the disk/RAM cost: all shards download resumably (`.part`,
rerun to resume) and llama.cpp mmaps them from SSD, so a model larger
than RAM runs but pages slowly. Otherwise a clear error with the exact
command to authorize/prewarm — never fake model text. Huge MoE
models are not downloaded whole: RAM holds context/KV/operations, SSD/CDN
holds weights/experts. Cold first token can be slow; `prewarm` warms SSD.

Mac mini M1 update + three-model test/evaluation guide:
`docs/mac-m1-update-test.md`.

Agent config: OpenAI base URL `http://127.0.0.1:11434/v1`, any dummy API
key, model e.g. `qwen4:35b-a3b`; or Ollama provider at
`http://127.0.0.1:11434`. Use streaming and long timeouts for cold MoE.
If Ollama/another daemon already owns 11434, `serve` identifies the
occupant (never kills it), falls back to 11435+ and prints the exact
DSH URL to configure; `doctor`/`ps` diagnose the same conflict.
See `docs/dsh.md`.

---

### Ollama-compatible CLI. CDN-first. HormigaAI bases. Native MoE engine.

LightLlama keeps the familiar Ollama command surface, but changes the storage model:

- **No required wholesale download for supported native streaming MoE models.** Weights are mapped remotely
  from Hugging Face/CDN by HTTP Range; only needed chunks are cached on SSD.
- RAM is reserved for context, KV cache, operations and tools.
- **LightLlama itself is the engine** (`run` chat, `native-run`): GGUF
  tokenizer, per-architecture forward, router-driven expert fetch from
  CDN/SSD cache, quantized KV, sampler — dense and huge MoE alike, with
  token streaming. See `docs/native-engine.md`.
- llama.cpp remains only as an explicit fallback for small runnable dense
  aliases if the native engine fails (`LIGHTLLAMA_ENGINE=llama` forces it;
  those models *are* downloaded whole, plus a llama.cpp binary, on first
  use). HormigaAI provides the memory policy, chunk planning, dynamic
  cache and Settings AUTO.

> An Ollama-shaped CLI/API for people whose disk/RAM cannot hold monster
> models — a substitute in surface, not yet in speed (limits below).

Next release: 1.9.0 (not yet published). Only release builds stamp that
version into the binary; `make build` / `go build` from a working tree
report an honest `dev[+<rev>[-dirty]]` (`lightllama version`, `/api/version`).
Linux amd64 binary is about 8 MB stripped.

## Commands

```bash
lightllama list --remote
lightllama pull qwen4:35b-a3b                 # maps CDN headers only, no model download
lightllama search qwen3 gguf                  # HF catalog, prints pullable repo:file specs
lightllama pull bartowski/Qwen2.5-0.5B-Instruct-GGUF:Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
lightllama pull https://huggingface.co/owner/repo/resolve/main/dir/model-Q4_K_M.gguf
lightllama show qwen4:35b-a3b                 # spec, URL, architecture, capabilities
lightllama inspect deepseek-v4.1:flash        # shard-merged GGUF directory as JSON
lightllama run qwen2.5:0.5b "Hola, preséntate en una frase"   # native engine, streamed
lightllama run qwen4:35b-a3b                                  # native MoE chat (prewarm first; cold is CDN-bound, minutes)
lightllama hello                              # native hello smoke test (qwen2.5:0.5b)
lightllama native-run qwen4:35b-a3b "hello"   # native MoE generation, experts from CDN/SSD
lightllama native-run deepseek-v4.1:flash "Hola"   # after prewarm; first token measured 666.7 s on the test VM
lightllama prewarm deepseek-v4.1:flash --dry-run
lightllama prewarm deepseek-v4.1:flash --max-bytes 500MB   # resumable; rerun to continue
lightllama cp qwen2.5:0.5b mi-modelo
lightllama create mi-modelo -f Modelfile
lightllama rm mi-modelo
lightllama ps
lightllama stop qwen2.5:0.5b
lightllama serve                              # Ollama + OpenAI APIs on :11434
lightllama top                                # live view of a running run/serve, from another terminal
lightllama doctor
lightllama version
```

`run` is Ollama-style chat on the **native engine for every model** (dense
and MoE): one-shot with a prompt argument, interactive REPL on a TTY
(history, `/bye`, `/clear`, `/set system …`, `/show info`, `"""` multi-line,
Ctrl-C stops generation), piped stdin read as a single prompt. Replies
stream token by token; the model session stays loaded across turns and the
full history is re-encoded with the model's chat template each turn.
Normal mode is clean (reply only; errors and important fallbacks still
speak) — except one live status line on stderr while a reply is being
produced, redrawn in place (no repeated "waiting" lines): phase
(`loading`/`prefill`/`decode`, plus `/CDN` or `/cache` weight IO),
progress bar, layer `x/total`, routed experts, token count, cache hit
rate, CDN bytes/rate, elapsed, ETA and tok/s. In `run` it clears when
the reply starts streaming; in agent mode it stays through decode.
Terminal only (pipes/logs get no `\r` spam); `LIGHTLLAMA_STATUS=0`
disables it, `=1` forces it. `pull` shows the same kind of live line
while mapping CDN headers plus a `✓ pulled … 100%` summary, and
`update` prints current/available versions with a real download bar
(bytes, rate, ETA), checksum and `✓ updated: old -> new` (or
`✓ already up to date`). In the REPL, `/debug` toggles technical logs plus a stats block
after each reply, and `/stats` shows last-response + session statistics
anytime: real engine (LightLlama native vs llama.cpp auto/fallback vs MLX
via `LIGHTLLAMA_ENGINE=mlx` on Apple Silicon), model/context/KV, TTFT,
decode and overall tok/s, prompt/generated tokens, RAM RSS/peak, a
network/SSD/compute time split (demand weight-IO wall union vs the
compute+other residual; per-source parallel waits labelled), CDN
bytes/fetches, cache hit/miss/rate with RAM/SSD/local hits, prefetch
used/wasted, and unique/routed experts. Unknowns are `n/d`, estimates
labelled `(est.)` — llama.cpp/MLX tok/s come from the backend's own
timing footer when present. Start in debug with `--verbose`/`--debug` or
`LIGHTLLAMA_DEBUG=1`.
Fallback is explicit, never a fake answer: if the native engine fails
before emitting text on a small runnable dense alias, `run` says so on
stderr and falls back to llama.cpp (`LIGHTLLAMA_FALLBACK=none` disables;
`LIGHTLLAMA_ENGINE=llama` forces llama.cpp and errors clearly on MoE).
`native-run` is the single-prompt native smoke path. Output length and
sampling are controlled by env
(`LIGHTLLAMA_MAX_NEW`, `LIGHTLLAMA_TEMP/TOP_K/TOP_P/MIN_P/REPEAT_PENALTY/SEED`,
`LIGHTLLAMA_RAW_PROMPT`, `LIGHTLLAMA_PROGRESS`, `LIGHTLLAMA_FETCH_PARALLEL`,
`LIGHTLLAMA_CACHE_BUDGET_MB`, `LIGHTLLAMA_PREFETCH=0`, `LIGHTLLAMA_SIMD=0`
(scalar dot/axpy instead of AVX/SSE2/NEON), `LIGHTLLAMA_BACKEND`
(auto|cpu|metal|mlx|cuda|vulkan; Metal builds support opt-in resident
matvec including IQ1_S/IQ3_S; unsupported paths fall back to CPU SIMD.
See `doctor` and docs/metal-m1.md),
`LIGHTLLAMA_PREFILL_BATCH=0`, `LIGHTLLAMA_MEM_LIMIT_MB`).

Disk safety: the SSD chunk-cache budget (`LIGHTLLAMA_CACHE_BUDGET_MB`,
default 32 GiB) is a cap, not an entitlement — the effective budget
also folds in free disk and a reserve (`LIGHTLLAMA_DISK_RESERVE_MB`,
default 1 GiB, scaled down on small volumes), so the cache shrinks
instead of filling the disk; index saves reclaim oldest chunks
rather than failing on a full disk. `doctor` warns when disk is low.
Cleanup is safe by default: `lightllama cache prune` prints a dry-run
plan and deletes nothing without `--yes` (`--free 5GB` frees until
5 GB is available, `--target <size>` caps kept chunks, `cache clean`
empties the chunk cache; models/indexes are never touched).

`lightllama top` is an htop-style live view for a second terminal
while `run`/`serve`/`native-run`/`prewarm` works: model, phase
(loading/prefill/decode/idle), current layer, prompt/generated
tokens, tok/s and ETA, the current activity (agent tool:
leyendo/escribiendo/buscando fichero+ruta, or ejecutando the exact
shell command safely truncated, with tool/cwd/elapsed/child
PID/exit; plus the chunk/expert being fetched), CDN MB/s +
bytes/requests/queue, cache hit rate (RAM/SSD/local), prefetch
used/wasted, predictor precision/recall, index size/RAM, process
RSS/heap/swap, system CPU/RAM/swap, and disk
free/cache/needed-upper-bound. Publishers write a JSON snapshot
once a second to `~/.lightllama/telemetry/<pid>.json` (0600; never
prompt/generated text, token ids or URLs; `LIGHTLLAMA_TOP=0` disables,
`LIGHTLLAMA_TOP_INTERVAL_MS` tunes). `top --once` prints one frame,
`top --once --json` one JSON object for scripts, `top --json`
streams NDJSON, `--interval 500ms` and `--pid N` filter/refresh.
In the TUI, `q`+Enter or Ctrl-C quits; with no publisher running
it waits and says how to start one. Fields that cannot be measured
on the OS (e.g. RSS/system CPU on macOS/Windows) are `n/d`, never
invented; with concurrent serve requests the detail line describes
the most recent generation and `active_requests` stays exact.

More commands: `search`, `fetch-experts`, `fetch-decode`, `engine`, `cache`,
`plan`, `bench`, `selftest`, `context`, `context-auto`, `load-test`,
`memory`, `compact`, `search-memory`, `native`, `index-project`,
`project-search`, `agent`, `write-file`, `arch-map`, `hello-compare`,
`tokenize`. Run `lightllama` with no arguments for the list; `prewarm --help`
documents prewarm flags.

## Models (built-in aliases)

| Alias | Size | Kind | Path |
|---|---:|---|---|
| `qwen2.5:0.5b` | 0.398 GB | dense-tiny | `run`/`serve`/`hello`/`native-run` (native) |
| `qwen3.5:0.8b` / `1.5b` / `2b` / `4b` | 0.533–2.741 GB | dense | `run`/`serve` (native, llama.cpp fallback) |
| `qwen3:30b-a3b` | 9.04 GB | MoE | `native-run` |
| `muse-glimmer:30b` | 10.741 GB | dense gated | `native-run` |
| `qwen4:35b-a3b` | 21.27 GB | MoE | `native-run` |
| `deepseek-v4.1:flash` | 232.98 GB | MoE huge | `native-run` + `prewarm` |

Any GGUF is a model, not only the aliases. Every command that takes a
model also accepts `owner/repo:file.gguf` (file may be a subpath and/or one
shard of a split set), `owner/repo@revision:file.gguf` (pinned branch/tag/
sha), `hf:owner/repo:file.gguf`, `owner/repo/path/file.gguf`, a Hugging Face
`resolve`/`blob` URL, or a direct `https://…/file.gguf` URL on any
Range-capable CDN. `search <query>` lists HF repos with their pullable
`repo:file` specs (split sets collapse to shard 1, mmproj sidecars last).

`pull` maps the remote GGUF headers of **every shard** by HTTP Range (the
DeepSeek first shard is a 5.78 MB header-only file; vocabularies make some
headers ~13 MB). It does not download the weights. From the merged tensor
directory it derives kind (dense/MoE), approximate size, architecture and
capabilities, and registers the model under both the spec you typed and its
canonical `repo:file` name, so `list`/`show`/`inspect`/`native-run`/
`prewarm`/`serve` resolve it afterwards. Capabilities are honest: an
unpulled generic GGUF is `cdn-map,inspect,prewarm`; after `pull`,
`completion`/`chat` come from the tokenizer/chat template and `native-run`
only when the architecture assembly accepts the layout (MLA/SSM-style
layouts stay mapped+prewarmable, not generatable). `show` and Ollama
`POST /api/show` report spec, CDN URL, revision, architecture, quantization
and capabilities without network access; `/api/tags` carries capabilities
too. Cache keys embed the pinned revision / direct-URL identity, so two
revisions of one file never share SSD chunks (the default `main` keeps the
historical keys). `cp`/`create`/`rm` only edit the local registry
(`~/.lightllama/registry.json`, mode 0600, override with `LIGHTLLAMA_HOME`);
they do not copy or delete weight files.

## Prewarm (offline cache warming)

`prewarm` warms the SSD cache ahead of time with the deterministic trunk
(everything except routed experts) plus the LM head in the exact 1024-row
chunks decode requests, under the exact cache keys decode uses. It is
resumable (manifest under `~/.lightllama/cache/prewarm/`, Ctrl-C safe,
already-cached chunks are free), byte-capped per run with `--max-bytes`
(also `--max-items`, `--concurrency`), narrowable with
`--only deterministic|lm-head` / `--layers A-B`, and checkable without
fetching via `--dry-run` / `--offline` (`--refresh` re-inspects shard
headers, `--force` overrides the cache-budget gate, `--json` for machines).
Routed experts (llama.cpp `ffn_*_exps`, fused `ffn_gate_up_exps` and
per-expert layouts; shared experts do warm) and per-token embedding/engram
rows stay on CDN until actually needed. The plan is built from the tensor
directory of any GGUF — dense, MoE, split, tied-head, `lm_head.weight`, or
headless files such as mmproj — and tensors whose GGML type cannot be sized
are skipped and reported (`unknown-type=N`), never guessed. For DeepSeek-V4.1-Flash the plan is ~6.15 GiB of the
233 GB model; after it completes, a cold token only pays routed experts on
first use.

Notes: an incomplete (capped or dry-run) prewarm still exits 0 — parse the
summary/`--json` `complete` field in scripts. `--dry-run` fetches shard
headers to build the plan but writes no manifest, so the first real run
re-inspects headers once; after that, resume/`--offline` need no CDN.

## Executable

LightLlama is a Go executable like Ollama, not only a Python script
(`lightllama.py` is the legacy prototype).

```bash
make build
./lightllama version
./lightllama run qwen3.5:4b "Hola"
./lightllama serve
```

Release binaries for macOS arm64/amd64, Linux amd64/arm64 and Windows amd64
are built with `make release` (they are not signed yet).

## Install

On Windows, set `LIGHTLLAMA_NO_PAUSE=1` to skip the final pause in `install.bat` (automation);
`install.bat` needs `install.ps1` next to it, the `irm … | iex` one-liner above does not.

Timing, honestly: the per-platform archive is ~3.5 MB, so install +
`doctor` is well under a minute on a normal connection once a release
exists (the all-platforms zip is ~17 MB). The first `run qwen2.5:0.5b`
additionally fetches that model (~0.4 GB) — that part is network-bound,
not part of the 1-minute install.

Routes, in the order the installers try them (`install.sh` macOS/Linux,
`install.ps1`/`install.bat` Windows amd64). Zip/release routes are
**fail-closed**: sha256 is verified against `checksums.txt` and a missing
checksums file, missing entry or mismatch refuses the install
(`LIGHTLLAMA_ALLOW_UNVERIFIED=1` is the explicit override). Checksums prove
integrity, not authenticity; for authenticity set
`LIGHTLLAMA_MINISIGN_PUBKEY=<maintainer public key, once published here>`
and the installer additionally requires + verifies `checksums.txt.minisig`
(release route) or `checksums-binaries.txt.minisig` next to the zip
(zip route) with the `minisign` binary. No minisign public key is
published yet, so today installs are checksums-only.

1. **Local zip/binary** (works today, no Go/git, no release needed):
   get `lightllama-binaries.zip` (5 platform binaries + `install.sh`/`install.ps1`/`install.bat` + `checksums.txt`), unzip it and run the installer from that folder, or point an installer at the zip:
   `LIGHTLLAMA_ZIP=/path/to/lightllama-binaries.zip sh install.sh`
   (Windows: `$env:LIGHTLLAMA_ZIP='C:\path\lightllama-binaries.zip'; .\install.ps1`),
   or just unzip it and run `./lightllama-<os>-<arch> doctor`.
2. **GitHub Release** (once published, no Go/git):
   `curl -fsSL https://raw.githubusercontent.com/dunkelness/lightllama/main/install.sh | sh`
   (Windows PowerShell:
   `irm https://raw.githubusercontent.com/dunkelness/lightllama/main/install.ps1 | iex`)
   resolves the **latest** release, downloads
   `lightllama_<version>_<os>_<arch>.tar.gz` for macOS arm64/amd64
   (Rosetta shells get the native arm64 binary) or Linux
   amd64/arm64 (Windows: `lightllama_<version>_windows_amd64.zip`),
   falling back to the raw `lightllama-<os>-<arch>` asset, verifies
   the SHA-256, installs atomically to `~/.local/bin` (previous
   binary kept as `lightllama.bak`), adds that dir to PATH in
   `~/.zshrc`/`~/.bashrc`/`~/.bash_profile` exactly once
   (`LIGHTLLAMA_NO_MODIFY_PATH=1` skips; Windows: user PATH), and
   finishes with `lightllama version` + `lightllama doctor`.
   `LIGHTLLAMA_DRY_RUN=1 sh install.sh` prints the plan and writes
   nothing. Until the first release exists the latest lookup fails,
   the pinned `v1.9.0` assets 404, and the installer moves on to
   route 3 — it does not fake success.
3. **Source build** (Go 1.23+; the installer does this automatically if
   Go is present, `LIGHTLLAMA_NO_SOURCE=1` skips it):
   ```bash
   git clone https://github.com/dunkelness/lightllama.git
   cd lightllama
   make build && ./lightllama doctor
   ```
Install dir: `~/.local/bin` (Windows `%LOCALAPPDATA%\Programs\LightLlama`),
override `LIGHTLLAMA_INSTALL_DIR`; version override `LIGHTLLAMA_VERSION`
(default: latest release).

### Updating

```bash
lightllama update --check   # report only; writes nothing
lightllama update           # chooses native Metal source build on Apple Silicon with Go
lightllama update --channel main --build metal --with-mlx   # require Metal + set up MLX
lightllama update --channel main --build cpu                # portable CPU-only source build
lightllama update --channel release --version v1.9.0        # a specific release
lightllama update --force   # reinstall / downgrade
```

On Apple Silicon, the updater prefers a source build when Go is
installed (the normal cross-platform release assets are CPU-only).
The macOS SDK/clang from Xcode Command Line Tools enable
`CGO_ENABLED=1 -tags lightllama_metal`. Explicit `--build metal` fails
without these tools or if compilation fails, leaving the old binary
untouched; explicit `--build cpu` forces portable CPU. Runtime Metal
remains opt-in via `LIGHTLLAMA_BACKEND=metal` until the hardware gate passes.

An older installed updater still compiles CPU-only: update once from
main to acquire the new updater, then run the Metal command above.
Alternatively the newest installer can bootstrap directly into Metal:

```bash
curl -fsSL https://raw.githubusercontent.com/dunkelness/lightllama/main/install.sh | LIGHTLLAMA_INSTALL_MAIN=1 LIGHTLLAMA_BUILD_BACKEND=metal LIGHTLLAMA_WITH_MLX=1 sh
```

MLX is the external Python `mlx-lm` adapter, not a Metal build tag
and not the native GGUF engine. `--with-mlx` or `lightllama mlx setup`
reuses an existing executable or installs mlx-lm into
`~/.lightllama/mlx-venv` (respects LIGHTLLAMA_HOME). No model is downloaded
by setup; a subsequent MLX generation downloads its own MLX/safetensors
model. Go 1.23+, Xcode tools and native arm64 Python 3.10+ are required
for the combined setup.

On explicit release updates and other platforms, `update` queries the
latest GitHub Release of `dunkelness/lightllama`, picks the prebuilt asset for this OS/arch
(per-platform archive, else raw binary, else the all-platforms
`lightllama-binaries.zip` with its inner checksums verified),
downloads it over HTTPS from GitHub hosts only, and requires its
SHA-256 to match the release `checksums.txt` — missing checksums,
a missing entry or a mismatch refuses the update with the current
binary untouched (fail-closed, same policy as the installers).
The downloaded binary is never executed during the update; the
swap is an atomic rename in the executable's own directory and
the previous binary stays as `lightllama.bak` next to it for
rollback (`mv lightllama.bak lightllama`). A dev build
(`dev+<rev>`) updates to the latest release with a warning (it
could be newer than the release), unless it was built from that
release's own commit. If no release is published yet, auto falls
back to the main source channel; `--channel release` fails clearly.
A release missing an asset prints the zip/source routes instead of guessing.
Binaries are **not code-signed** (no Apple notarisation, no Microsoft
Authenticode — both need paid accounts) and no minisign key is published
yet. macOS Gatekeeper: right-click → Open, or
`xattr -d com.apple.quarantine ~/.local/bin/lightllama`. Windows
SmartScreen: *More info → Run anyway*. The source-build route reports an
honest `dev…` version, never the next release number.

### Publishing a release (maintainer, manual — no CI workflow)

There is deliberately no GitHub Actions workflow: publishing is a manual
step by the repo owner after commit + push. Exact sequence:

```bash
# 1. Clean tree, gates green, then tag the exact commit being shipped
gofmt -l cmd/ && go vet ./... && go test ./... -count=1
git tag v1.9.0 && git push origin main v1.9.0
# 2. Build + verify the assets from that tagged tree
make release && make verify-release
# 3. OPTIONAL free signing (your own key; never commit the secret):
#    minisign -G   # once; then put the PUBLIC key in this README
make sign-release MINISIGN_SECRET_KEY=~/.minisign/minisign.key
# 4a. Publish with gh (authenticated as the repo owner):
gh release create v1.9.0 \
  dist/lightllama_v1.9.0_darwin_amd64.tar.gz \
  dist/lightllama_v1.9.0_darwin_arm64.tar.gz \
  dist/lightllama_v1.9.0_linux_amd64.tar.gz \
  dist/lightllama_v1.9.0_linux_arm64.tar.gz \
  dist/lightllama_v1.9.0_windows_amd64.zip \
  dist/lightllama-darwin-arm64 dist/lightllama-darwin-amd64 \
  dist/lightllama-linux-amd64 dist/lightllama-linux-arm64 \
  dist/lightllama-windows-amd64.exe \
  dist/lightllama-binaries.zip dist/checksums.txt \
  --repo dunkelness/lightllama --title "LightLlama v1.9.0" \
  --notes "Ollama-compatible CLI, native GGUF/MoE engine, llama.cpp fallback any size. Binaries are not code-signed; verify sha256 against checksums.txt. Install: see README."
#     If step 3 ran, add: dist/checksums.txt.minisig dist/checksums-binaries.txt.minisig
# 4b. Or GitHub UI: github.com/dunkelness/lightllama → Releases →
#     Draft a new release → Choose a tag: v1.9.0 → title "LightLlama v1.9.0"
#     → drag the same dist/ files listed in 4a → Publish release.
# 5. Smoke the published route on a clean machine/VM:
curl -fsSL https://raw.githubusercontent.com/dunkelness/lightllama/main/install.sh | sh
lightllama version   # must print 1.9.0
```

Asset names are a contract with the installers; the installers start
working as soon as the release is published, nothing else to change.
Until then the release route 404s and installers fall back to the local
zip / source routes above — they never fake success.

## Compatibility

Ollama-shaped CLI subset today: `run`, `list`, `pull`, `show`, `rm`, `cp`,
`create`, `serve`, `ps`, `stop`, `version` — plus LightLlama-native commands
(`native-run`, `hello`, `prewarm`, `inspect`, `doctor`, `context-auto`, …).
`ps` and `stop` are real client commands against the verified
LightLlama `serve` instance (state discovery incl. fallback ports,
`--host`/`--port` flags, `LIGHTLLAMA_HOST`/`OLLAMA_HOST`, default
`127.0.0.1:11434`): `ps` shows the daemon, resident models and
installed models (`lightllama list`), `stop <model>` unloads it there
and verifies it left `/api/ps` before printing `stopped`. An Ollama
endpoint on 11434 is named as such, never mistaken for LightLlama.

API in `serve` on port 11434 by default (`LIGHTLLAMA_HOST`/`OLLAMA_HOST`,
`--host`/`--port`), for OpenCode, DSH and other agents:

- Ollama: `/api/tags`, `/api/generate`, `/api/chat` with streaming NDJSON
  (streaming is the default, as in Ollama), `/api/embed`, `/api/embeddings`,
  `/api/ps`, `/api/show`, `/api/version`.
- OpenAI-compatible: `/v1/models` (+`/v1/models/<id>`),
  `/v1/chat/completions`, `/v1/completions` with SSE streaming,
  `/v1/embeddings`.

Agent base URL: `http://127.0.0.1:11434/v1`

Generation in `serve` is the native engine (same as `native-run`), for
dense and huge MoE aliases alike, streamed token by token as tokens are
sampled. Agent features: `tools`/`tool_choice` with tool-result history
and `finish_reason=tool_calls` — parsed in each family's native syntax
(Qwen/Hermes, Qwen3-Coder, Llama python_tag, Mistral `[TOOL_CALLS]`,
DeepSeek DSML, GLM, Granite, Gemma, invoke-style, generic JSON),
validated against the declared schemas with bounded, logged repairs
(fences, trailing commas, stringified/coerced arguments; unknown tools
are never auto-corrected) and one repair round-trip on invalid output, structured output (Ollama `format` as
`"json"` or a JSON schema; OpenAI `response_format` `json_object` /
`json_schema`) validated before replying with one repair round-trip,
sampling options (`temperature`, `top_p`, `top_k`, `min_p`, penalties,
`seed`, `stop`, `max_tokens`/`num_predict`, `num_ctx`), `think` /
`reasoning_effort` with thinking split into `thinking` /
`reasoning_content`, usage counts and Ollama durations, and
`keep_alive` (seconds, `"5m"`, `0` unload, `-1` forever; load/unload
via empty-prompt requests, `/api/ps` lists loaded models). Long cold
prefills emit stream heartbeats (`LIGHTLLAMA_STREAM_KEEPALIVE_MS`,
default 15s) so agent clients do not time out. Tool/structured replies
are buffered whole and validated, not streamed piecemeal.
`LIGHTLLAMA_SERVE_ENGINE=auto|native|llama` selects the backend: auto
(default) is native with a llama.cpp/Colibri fallback only when native
fails before the first token on a runnable model. Embeddings
(`/api/embed`, `/v1/embeddings`) are semantic model vectors when the
named GGUF assembles on the native engine — pooled final-norm hidden
state, pooling from `<arch>.pooling_type` (mean/cls/last; mean for
plain chat models), native hidden size, `dimensions` truncates and
renormalises, `encoding_format=base64` supported, `keep_alive` real.
Encoder embedding models run their real bidirectional forward
(bert: position table + GELU; nomic-bert: RoPE + SwiGLU; WordPiece
[CLS]...[SEP], pooling mean/cls/last). When the model cannot embed
here (other encoder layouts such as jina-bert, rank/none
pooling, dense projection heads, qwen4exp/deepseek41 trunks) that is an
explicit error by default: local feature-hashing is lexical, not semantic,
and never answers silently, because a client ingesting it as semantic
would corrupt its vector store. Hashing is explicit operator opt-in only:
`LIGHTLLAMA_EMBEDDINGS=hashing` (hashing only, never loads a model) or
`=auto` (model, with hashing fallback named in the
`X-LightLlama-Embedding` header and the reason in
`X-LightLlama-Embedding-Fallback`); `=off` disables embeddings and an
unknown value is a config error. The built-in RAG memory keeps its own
stored feature-hashing vectors.
Unsupported requests (images/audio, `n>1`, logprobs) are explicit 400s.

Interactive run:

```bash
lightllama run qwen4:35b-a3b
>>> Hola, ¿qué eres?
>>> ¿Y en una frase?
>>> /bye
```

## Colibri backend

Colibri analysis: `docs/colibri-analysis.md`.

If Colibri is installed by the user (external binary, untested here),
LightLlama can delegate huge MoE generation to it:

```bash
COLI_BIN=/path/to/coli COLI_MODEL=/path/to/model lightllama run qwen4:35b-a3b "Hola"
lightllama engine
lightllama fetch-experts qwen4:35b-a3b
```

## HormigaAI bases

- Remote GGUF map by HTTP Range, split-GGUF shard-aware.
- Chunk planner by heat/precision; budgeted LRU SSD chunk cache wired into
  every load path, with next-layer expert prefetch from previous routing.
- Dynamic RAM/SSD/network expert cache; layer streaming keeps RSS in the
  hundreds of MB on multi-GB models.
- Memory policy: RAM for context/operations, weights on SSD/CDN.
- llama.cpp Settings AUTO: mmap, mlock off, cpu-moe, KV quantization.

See HormigaAI: https://github.com/dunkelness/hormigaai

## Context, KV, sampler and RAG (automatic)

No flags needed: the context window is a tier fitting prompt + retrieved RAG
chunks + output reserve, with a model-size floor (8k tiny dense, 16k >1 GB,
32k >4 GB, 64k MoE); the whole project/conversation is *virtual context*
served by RAG, never loaded into KV. KV is `q8_0` by default and drops to
`q4_0` (then a smaller window, floor 8k) only when the KV RAM budget (25% of
RAM) requires it — with a very small budget the 8k floor can still exceed
it; `context-auto` prints the estimate vs budget so you can see it. The
native KV cache is really quantized (per-token scales, q4 packed) with a
sliding-window cap.

```bash
lightllama context-auto qwen2.5:0.5b "arregla el sampler"
lightllama index-project .          # incremental; skips .env/secrets, node_modules, .gitignore
lightllama project-search . sampler top-p
lightllama memory                   # conversation RAG store (0600, atomic)
lightllama compact                  # dedup + extractive compaction
lightllama agent qwen4:35b-a3b --files . --permission ask "mejora el sampler"
# inside run: /files:/ruta [task], /permission ask|auto|full, /agent, /files off
# tools list/read/search/write/edit/shell; see docs/agent.md
```

Overrides: `LIGHTLLAMA_CONTEXT` (clamped 512..1M), `LIGHTLLAMA_KV_BUDGET_MB`,
`LIGHTLLAMA_RAG_CHARS`, `LIGHTLLAMA_RAG_TOKENS`, `LIGHTLLAMA_PROJECT_CHARS`,
and sampler `LIGHTLLAMA_TEMP/TOP_K/TOP_P/MIN_P/REPEAT_PENALTY/SEED`
(defaults: temp 0.2, top-k 40, top-p 0.95, min-p 0.05, repeat 1.05),
applied identically to the native sampler and llama.cpp. Invalid env values
are ignored and the automatic plan is used instead — check with
`context-auto` if a setting seems not to apply.

## Measured numbers (front table)

Small shared Linux VM (~1.5 CPU quota, 7.8 GiB RAM, CPU only, slow CDN),
2026-12-25/26. Cold, prewarmed and warm are different numbers and are
never averaged; prewarm time is excluded where stated and is itself
CDN-bound. Reproduce with `lightllama benchmark <model>` (1 cold run in
an isolated empty cache home + warm repeats, fresh process each:
TTFT incl. load, tok/s, child peak RSS, CDN MB/token, SSD delta, cache
hit rate; `--markdown` prints a paste-ready table). Full protocol and
caveats: `docs/benchmark.md`.

| Model (never downloaded whole) | Cache state | Result | Peak RSS | CDN fetched | CDN MB/token |
|---|---|---|---|---|---|
| Qwen4-35B-A3B (21.27 GB), raw `hello` | cold | 4 tokens in 497.7 s total (TTFT not recorded separately) | ~295 MB | 925 MB | ~231 |
| Muse Glimmer 30B (10.741 GB), raw `Hola` | prewarmed (730/730, ~9.45 GiB cached; prewarm time excluded) | first token in 488.7 s | ~996 MiB | not recorded | — |
| DeepSeek V4.1 Flash (232.98 GB) | prewarmed (prewarm time excluded) | first token in 666.7 s | ~1.78 GiB | not recorded | — |
| qwen2.5:0.5b, local GGUF resident, network broken | warm/local | 16 tokens in 24.3 s (0.66 tok/s overall), `cdn_bytes=0`, 342 local hits | heap ~564 MB (RSS not recorded) | 0 | 0 |
| MLX (Apple Silicon, `lightllama mlx qwen2.5:0.5b`) | — | **not yet proven on the M1** — checklist `scripts/mlx-m1.sh` | — | whole MLX model by mlx-lm | — |

## Headline benchmark vs llama.cpp `--cpu-moe`

Same weights, same raw prompt, temp 0, fixed seed, arms interleaved,
cold/prewarmed/warm never mixed. Harness: `scripts/bench-headline.py`
(dry-run by default; `--run` refuses a busy machine and emits
`results.json` + a paste-ready `summary.md`). The llama.cpp arm needs the
complete GGUF on local disk before it can start; LightLlama fetches only
the chunks it routes to. Cells marked *pending* have not been measured
yet — no number is published here until the harness produces it on an
idle machine (protocol in `docs/benchmark.md`).

| Qwen4-35B-A3B (21.27 GB), raw prompt `hello` | LightLlama native | llama.cpp `--cpu-moe` |
|---|---|---|
| Model bytes on disk before first token | 0 (CDN/SSD chunks) | 21.27 GB (full download first) |
| Bytes fetched during first cold run | 925 MB (measured 2026-12-25) | 0 (pre-downloaded) |
| Peak RSS, cold | ~295 MB (measured 2026-12-25) | *pending* |
| Time to first token | *pending* (cold total below) | *pending* |
| Total, 4 tokens, cold, small shared VM | 497.7 s (measured 2026-12-25) | *pending* |
| Prewarmed/warm median (3 reps) | *pending* | *pending* |

One-command 16 GB demo (same model, no wholesale download):
`sh scripts/demo-16gb.sh` prints the plan; `--run` executes it and
measures wall time, peak RSS and cache size.

## Status and measured numbers

Native generation is proven end-to-end today for qwen4exp, deepseek41,
muse-glimmer and generic dense/MoE architectures, with exact dequant
(incl. IQ1–IQ4 and Q2_K–Q8_K), quantized matvec/matmat and CPU SIMD
dot/axpy (AVX/SSE2/NEON, bit-identical grouping; `LIGHTLLAMA_SIMD=0` is
the scalar kill switch). Exact *dequant* is test-pinned; per-family
token-exactness against llama.cpp is still pending. It is **slow cold
on a small VM**: the bottleneck is CDN fetch of the deterministic
trunk + first routed experts, which is what `prewarm` and the
persistent SSD cache are for. Native Metal kernels are implemented
for selected resident matvec types, including IQ1_S and IQ3_S; the
physical-device correctness/speed gate is still pending. On Apple
Silicon, `lightllama mlx setup` then `lightllama mlx
qwen2.5:0.5b "Hola"` delegates to Apple's mlx-lm for real Metal
generation (MLX safetensors repos, whole-model download by mlx-lm,
not GGUF/CDN streaming; M1 end-to-end proof still pending —
`sh scripts/mlx-m1.sh --run` on the M1 is the checklist).

Measured 2026-12-26 on the test VM (Linux x86_64, ~1.5 CPU quota
shared/noisy, 7.8 GiB RAM, CPU only; method in `docs/benchmark.md`):

- DeepSeek V4.1 Flash (232.98 GB, never downloaded whole): prewarm
  complete, first native token `.` in **666.7 s**, RSS ~1.78 GiB.
  End-to-end generation proven; not a chat-speed claim.
- Muse Glimmer 30B (10.741 GB): prewarm 730/730 (~9.45 GiB cached),
  first native token (raw prompt `Hola`) in **488.7 s**, RSS ~996 MiB,
  no OOM.
- Qwen4-35B-A3B: raw-prompt record 4 tokens in 497.7 s cold, RSS
  ~295 MB, 925 MB fetched of 21.27 GB (2026-12-25). A warm-cache chat
  turn generated 4 tokens (`The user just said`) with TTFT 849 s
  **under contention** from parallel agents — recorded as contended,
  not representative; re-measure idle before quoting.
- Small dense, local GGUF resident: `LIGHTLLAMA_ENGINE=native
  lightllama run qwen2.5:0.5b` with the network proxy broken generated
  16 coherent tokens in 24.3 s with `cdn_bytes=0` (342 local-file hits,
  heap ~564 MB) — the native path reuses an on-disk GGUF instead of
  re-fetching it. (The 2026-12-25 cold-cache native `hello` that did
  not finish in 240 s predates local-file reuse; the llama.cpp
  fallback hello takes ~4–8 s.)
- Cold CDN first token (nothing in RAM/SSD) is bytes/bandwidth
  bound: at this VM's ~2.3 MB/s plateau, Qwen4 chat prefill floors
  at ~22 min (~28 min with rate sag; extrapolation, not a measured
  cold TTFT), DeepSeek ~57 min, dense Glimmer ~74 min fetch.
  Implemented exactness-preserving cuts to the bubbles around that
  floor: priority CDN gate (demand over prefetch), redirect
  memoization, adaptive subranges, mirror striping
  (`LIGHTLLAMA_RANGE_MIRRORS`), header chunk cache, no-evidence cold
  speculation off by default, parallel LM-head fetch+dot, cold
  prewarm ordering/coalescing and a labelled TTFT estimator
  (`analyze`/`prewarm --bandwidth-mbps`). Details:
  `docs/distribution-architecture.md`. Persistent per-model SSD
  index from headers only (`lightllama index <model> --plan`,
  Santos's idea): tensor/layer/expert gate-up-down ranges,
  critical/hot/cold, coalesced useful-part fetch plan; measured
  Qwen4 32,400 entries/5.7 MiB, DeepSeek 47,123/8.5 MiB, Glimmer
  731/239.9 KiB. The index is now wired as the primary decode/fetch/predictor source, with pre-generated signed-checksum bundles in `indices/` (696 KiB total), online ML learning, EV download admission and RAM/SSD retention; the deep index is default-on adaptive (200 MiB ceiling, RAM/32 cap, useful route-fed components only; kill switch `LIGHTLLAMA_DEEP_INDEX=0`) and the ML predictor is opt-in (`LIGHTLLAMA_ML_PREDICTOR=1`). See `docs/model-index.md`, `docs/model-index-deep.md`, `docs/ml-predictor.md`, `docs/experiments.md`.
- `go vet ./...` clean; `go test ./... -count=1`: **482 PASS, 3 SKIP**
  (env-gated), incl. the tool-call parser corpus. `doctor` exits 0.

What still has to land: GPU kernels, per-family token-exactness vs
llama.cpp, idle-machine warm benchmarks (headline table above),
signed releases (binaries are unsigned; release 1.9.0 not yet
published — see `docs/release.md`). Details: `docs/benchmark.md`,
`docs/native-engine.md`, `docs/comparative.md`.

## License / attribution

LightLlama is a clean-room compatible CLI inspired by Ollama's user experience. Ollama is open source under the MIT License; this project does not copy Ollama's Go codebase. Model and llama.cpp licenses apply to their respective components.
