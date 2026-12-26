# 🪶 LightLlama

## Quickstart (anyone)

```bash
# macOS / Linux (release asset if published; else zip/source routes, see Install)
curl -fsSL https://raw.githubusercontent.com/dunkelness/lightllama/main/install.sh | sh
# Windows: install.bat, or install.ps1 in PowerShell
# No release yet / offline: LIGHTLLAMA_ZIP=/path/lightllama-binaries.zip sh install.sh

lightllama doctor
lightllama search qwen3                 # HF GGUF search + fit for your machine
lightllama analyze qwen4:35b-a3b        # headers only, no weights; fit verdict
lightllama pull qwen4:35b-a3b           # map CDN headers, register model
lightllama run qwen2.5:0.5b "Hola en una frase"
lightllama run qwen4:35b-a3b            # native MoE chat, experts SSD/CDN
lightllama serve                        # Ollama + OpenAI APIs :11434 for DSH/OpenCode/agents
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

Agent config: OpenAI base URL `http://127.0.0.1:11434/v1`, any dummy API
key, model e.g. `qwen4:35b-a3b`; or Ollama provider at
`http://127.0.0.1:11434`. Use streaming and long timeouts for cold MoE.

---

### Ollama-compatible CLI. CDN-first. HormigaAI bases. Native MoE engine.

LightLlama keeps the familiar Ollama command surface, but changes the storage model:

- **No wholesale downloads of huge models.** MoE weights are mapped remotely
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

> A substitute for Ollama for people whose disk/RAM cannot hold monster models.

Version 1.9.0. Linux amd64 binary is about 8 MB stripped.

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
lightllama run qwen4:35b-a3b                                  # interactive native MoE chat
lightllama hello                              # native hello smoke test (qwen2.5:0.5b)
lightllama native-run qwen4:35b-a3b "hello"   # native MoE generation, experts from CDN/SSD
lightllama native-run deepseek-v4.1:flash "Hola"
lightllama prewarm deepseek-v4.1:flash --dry-run
lightllama prewarm deepseek-v4.1:flash --max-bytes 500MB   # resumable; rerun to continue
lightllama cp qwen2.5:0.5b mi-modelo
lightllama create mi-modelo -f Modelfile
lightllama rm mi-modelo
lightllama ps
lightllama stop qwen2.5:0.5b
lightllama serve                              # Ollama + OpenAI APIs on :11434
lightllama doctor
lightllama version
```

`run` is Ollama-style chat on the **native engine for every model** (dense
and MoE): one-shot with a prompt argument, interactive REPL on a TTY
(history, `/bye`, `/clear`, `/set system …`, `/show info`, `"""` multi-line,
Ctrl-C stops generation), piped stdin read as a single prompt. Replies
stream token by token; the model session stays loaded across turns and the
full history is re-encoded with the model's chat template each turn.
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
(auto|cpu|metal|cuda|vulkan; native GPU kernels do not exist yet, GPU
requests fall back to CPU SIMD with an explicit note — see `doctor`),
`LIGHTLLAMA_PREFILL_BATCH=0`, `LIGHTLLAMA_MEM_LIMIT_MB`).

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

On Windows, set `LIGHTLLAMA_NO_PAUSE=1` to skip the final pause in `install.bat` (automation).

Routes, in the order the installers try them (`install.sh` macOS/Linux,
`install.ps1`/`install.bat` Windows amd64; all verify sha256 against
`checksums.txt` when available and refuse on mismatch):

1. **Local zip/binary** (works today, no Go/git, no release needed):
   get `lightllama-binaries.zip` (5 platform binaries + `checksums.txt`), then
   `LIGHTLLAMA_ZIP=/path/to/lightllama-binaries.zip sh install.sh`
   (Windows: `$env:LIGHTLLAMA_ZIP='C:\path\lightllama-binaries.zip'; .\install.ps1`),
   or just unzip it and run `./lightllama-<os>-<arch> doctor`.
2. **GitHub Release** (once published, no Go/git):
   `curl -fsSL https://raw.githubusercontent.com/dunkelness/lightllama/main/install.sh | sh`
   downloads `lightllama_v1.9.0_<os>_<arch>.tar.gz` (Windows:
   `lightllama_v1.9.0_windows_amd64.zip`), falling back to the raw
   `lightllama-<os>-<arch>` asset. Until the release exists this route
   404s and the installer moves on to route 3 — it does not fake success.
3. **Source build** (Go 1.23+; the installer does this automatically if
   Go is present, `LIGHTLLAMA_NO_SOURCE=1` skips it):
   ```bash
   git clone https://github.com/dunkelness/lightllama.git
   cd lightllama
   make build && ./lightllama doctor
   ```
Install dir: `~/.local/bin` (Windows `%LOCALAPPDATA%\Programs\LightLlama`),
override `LIGHTLLAMA_INSTALL_DIR`; version override `LIGHTLLAMA_VERSION`.
Binaries are not code-signed yet (macOS Gatekeeper: right-click → Open,
or `xattr -d com.apple.quarantine ./lightllama`).

### Publishing a release (maintainer)

`make release` cross-compiles darwin-arm64/amd64, linux-amd64/arm64 and
windows-amd64 into `dist/` (raw binaries, installer archives,
`lightllama-binaries.zip`, `checksums.txt`); `make verify-release`
re-checks the hashes. Rebuild right before publishing so the assets
match the tagged commit. Then, with `gh` authenticated as the repo owner:

```bash
git tag v1.9.0 && git push origin main v1.9.0
make release && make verify-release
gh release create v1.9.0 dist/lightllama_v1.9.0_*.tar.gz \
  dist/lightllama_v1.9.0_windows_amd64.zip dist/lightllama-darwin-arm64 \
  dist/lightllama-darwin-amd64 dist/lightllama-linux-amd64 \
  dist/lightllama-linux-arm64 dist/lightllama-windows-amd64.exe \
  dist/lightllama-binaries.zip dist/checksums.txt \
  --repo dunkelness/lightllama --title "LightLlama v1.9.0" \
  --notes "Ollama-compatible CLI, native GGUF/MoE engine, llama.cpp fallback any size. Install: see README."
```

No `gh`: github.com/dunkelness/lightllama → Releases → Draft a new
release → tag `v1.9.0` → drag the same `dist/` files → Publish. The
installers start working as soon as the release is published; nothing
else to change (asset names above are exactly what they request).

## Compatibility

Ollama-shaped CLI subset today: `run`, `list`, `pull`, `show`, `rm`, `cp`,
`create`, `serve`, `ps`, `stop`, `version` — plus LightLlama-native commands
(`native-run`, `hello`, `prewarm`, `inspect`, `doctor`, `context-auto`, …).
Known stubs: `ps` always reports no running models and `stop` only prints a
confirmation; there is no daemon tracking yet.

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
and `finish_reason=tool_calls`, structured output (Ollama `format` as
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
When the model cannot embed here (encoder/bert layouts, rank/none
pooling, dense projection heads, qwen4exp/deepseek41 trunks) the
fallback is local feature-hashing, named in the
`X-LightLlama-Embedding` response header with the reason in
`X-LightLlama-Embedding-Fallback`; `LIGHTLLAMA_EMBEDDINGS=model`
makes that an error instead, `=hashing` never loads a model. The
built-in RAG memory keeps its own stored feature-hashing vectors.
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

If Colibri is installed by the user, LightLlama can delegate huge MoE generation to it:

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
lightllama agent . "mejora el sampler"
```

Overrides: `LIGHTLLAMA_CONTEXT` (clamped 512..1M), `LIGHTLLAMA_KV_BUDGET_MB`,
`LIGHTLLAMA_RAG_CHARS`, `LIGHTLLAMA_RAG_TOKENS`, `LIGHTLLAMA_PROJECT_CHARS`,
and sampler `LIGHTLLAMA_TEMP/TOP_K/TOP_P/MIN_P/REPEAT_PENALTY/SEED`
(defaults: temp 0.2, top-k 40, top-p 0.95, min-p 0.05, repeat 1.05),
applied identically to the native sampler and llama.cpp. Invalid env values
are ignored and the automatic plan is used instead — check with
`context-auto` if a setting seems not to apply.

## Status and measured numbers

Native generation is real today for qwen4exp, deepseek41, muse-glimmer and
generic dense/MoE architectures, with exact dequant (incl. IQ1–IQ4 and
Q2_K–Q8_K) and quantized matvec/matmat. It is **slow cold on a small VM**:
the bottleneck is CDN fetch of the deterministic trunk + first routed
experts, which is what `prewarm` and the persistent SSD cache are for.
That includes small models: on 2026-12-25 native `hello`
(qwen2.5:0.5b, max_new=8, cold chunk cache) did not finish within
240 s and emitted no text, while the same hello via the llama.cpp
backend takes ~6–8 s — use `run` for a quick smoke test, `hello` to
exercise the native path. `go vet`, `go test` (146 tests), `doctor`
and `selftest` pass; details in `docs/benchmark.md`.
Measured numbers, extrapolations (labelled as such) and what still has to
land (GPU kernels, native dense fast enough to retire llama.cpp in
`run`/`serve`, exactness tests vs llama.cpp, encoder (bert) embeddings, signed
releases) are in `docs/native-engine.md` and `docs/comparative.md`.

## License / attribution

LightLlama is a clean-room compatible CLI inspired by Ollama's user experience. Ollama is open source under the MIT License; this project does not copy Ollama's Go codebase. Model and llama.cpp licenses apply to their respective components.
