# 🪶 LightLlama

### Ollama-compatible CLI. CDN-first. HormigaAI bases. Native MoE engine.

LightLlama keeps the familiar Ollama command surface, but changes the storage model:

- **No wholesale downloads of huge models.** MoE weights are mapped remotely
  from Hugging Face/CDN by HTTP Range; only needed chunks are cached on SSD.
- RAM is reserved for context, KV cache, operations and tools.
- **LightLlama itself is the engine for huge MoE models** (`native-run`):
  GGUF tokenizer, per-architecture forward, router-driven expert fetch from
  CDN/SSD cache, quantized KV, sampler. See `docs/native-engine.md`.
- llama.cpp is still the backend for small runnable dense models in
  `run`/`serve` (those *are* downloaded whole, plus a llama.cpp binary, on
  first use). HormigaAI provides the memory policy, chunk planning, dynamic
  cache and Settings AUTO.

> A substitute for Ollama for people whose disk/RAM cannot hold monster models.

Version 1.8.0. Linux amd64 binary is 7,573,764 bytes stripped
(measured 2026-12-25).

## Commands

```bash
lightllama list --remote
lightllama pull qwen4:35b-a3b                 # maps CDN header only, no model download
lightllama show qwen4:35b-a3b
lightllama inspect deepseek-v4.1:flash        # shard-merged GGUF directory as JSON
lightllama run qwen2.5:0.5b "Hola, preséntate en una frase"   # dense, llama.cpp backend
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

`run` on a non-runnable (huge MoE) alias does **not** generate: it maps the
CDN header and says so (or delegates to Colibri if `COLI_BIN`/`COLI_MODEL`
are set). Use `native-run` for native generation. `native-run` requires a
prompt; output length and sampling are controlled by env
(`LIGHTLLAMA_MAX_NEW`, `LIGHTLLAMA_TEMP/TOP_K/TOP_P/MIN_P/REPEAT_PENALTY/SEED`,
`LIGHTLLAMA_RAW_PROMPT`, `LIGHTLLAMA_PROGRESS`, `LIGHTLLAMA_FETCH_PARALLEL`,
`LIGHTLLAMA_CACHE_BUDGET_MB`, `LIGHTLLAMA_PREFETCH=0`,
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
| `qwen2.5:0.5b` | 0.398 GB | dense-tiny | `run`/`serve` (llama.cpp), `hello`/`native-run` |
| `qwen3.5:0.8b` / `1.5b` / `2b` / `4b` | 0.533–2.741 GB | dense | `run`/`serve` (llama.cpp) |
| `qwen3:30b-a3b` | 9.04 GB | MoE | `native-run` |
| `muse-glimmer:30b` | 10.741 GB | MoE | `native-run` |
| `qwen4:35b-a3b` | 21.27 GB | MoE | `native-run` |
| `deepseek-v4.1:flash` | 232.98 GB | MoE huge | `native-run` + `prewarm` |

`pull` maps the remote GGUF header only (up to 16 MiB of Range reads; the
DeepSeek first shard is a 5.78 MB header-only file). It does not download
the model. `cp`/`create`/`rm` only edit the local registry
(`~/.lightllama/registry.json`, override with `LIGHTLLAMA_HOME`); they do not
copy or delete weight files.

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
Routed experts and per-token embedding/engram rows stay on CDN until
actually needed. For DeepSeek-V4.1-Flash the plan is ~6.15 GiB of the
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
are built with `make release` (a tag-triggered GitHub Actions workflow also
builds them as artifacts; they are not signed yet).

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/dunkelness/lightllama/main/install.sh | sh
```

Or:

```bash
git clone https://github.com/dunkelness/lightllama.git
cd lightllama
make build && ./lightllama list --remote
```

## Compatibility

Ollama-shaped CLI subset today: `run`, `list`, `pull`, `show`, `rm`, `cp`,
`create`, `serve`, `ps`, `stop`, `version` — plus LightLlama-native commands
(`native-run`, `hello`, `prewarm`, `inspect`, `doctor`, `context-auto`, …).
Known stubs: `ps` always reports no running models and `stop` only prints a
confirmation; there is no daemon tracking yet.

API in `serve` on port 11434 by default (`LIGHTLLAMA_HOST`/`OLLAMA_HOST`,
`--host`/`--port`), for OpenCode, DSH and other agents:

- Ollama: `/api/tags`, `/api/generate`, `/api/chat` with streaming NDJSON,
  `/api/embed` and `/api/embeddings`.
- OpenAI-compatible: `/v1/models`, `/v1/chat/completions`, `/v1/completions`
  with SSE streaming, `/v1/embeddings`.

Agent base URL: `http://127.0.0.1:11434/v1`

Caveats: `serve` generation goes through the same `run` path, so huge MoE
aliases return the CDN-mapping message there, not generated text — native
generation is CLI-only (`native-run`) for now. Embeddings are local
feature-hashing vectors (for the built-in RAG), not model embeddings.
Streaming replays the finished answer word by word; it is not token-streaming
from the engine.

Interactive run:

```bash
lightllama run qwen2.5:0.5b
>>> Hola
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
`run`/`serve`, exactness tests vs llama.cpp, semantic embeddings, signed
releases) are in `docs/native-engine.md` and `docs/comparative.md`.

## License / attribution

LightLlama is a clean-room compatible CLI inspired by Ollama's user experience. Ollama is open source under the MIT License; this project does not copy Ollama's Go codebase. Model and llama.cpp licenses apply to their respective components.
