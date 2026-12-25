# 🪶 LightLlama

### Ollama-compatible CLI. CDN-first. HormigaAI bases.

LightLlama keeps the familiar Ollama command surface, but changes the storage model:

- **No wholesale model downloads.**
- Models are mapped remotely from Hugging Face/CDN by HTTP Range.
- Only needed chunks are cached on SSD.
- RAM is reserved for context, KV cache, operations and tools.
- llama.cpp provides local inference; HormigaAI provides memory policy, chunk planning, dynamic cache and Settings AUTO.

> A substitute for Ollama for people whose disk/RAM cannot hold monster models.

## Commands

```bash
lightllama list --remote
lightllama pull qwen4:35b-a3b
lightllama show qwen4:35b-a3b
lightllama run qwen2.5:0.5b "Hola, preséntate en una frase"
lightllama run deepseek-v4.1:flash "Hola"
lightllama prewarm deepseek-v4.1:flash --dry-run
lightllama prewarm deepseek-v4.1:flash --max-bytes 500MB   # resumable; rerun to continue
lightllama cp qwen2.5:0.5b mi-modelo
lightllama create mi-modelo -f Modelfile
lightllama rm mi-modelo
lightllama ps
lightllama stop qwen2.5:0.5b
lightllama serve
lightllama version
```

`pull` maps the remote GGUF header only. It does not download the model.

`prewarm` warms the SSD cache ahead of time with the deterministic trunk
(everything except routed experts) plus the LM head in the exact 1024-row
chunks decode requests, under the exact cache keys decode uses. It is
resumable (manifest under `~/.lightllama/cache/prewarm/`, Ctrl-C safe,
already-cached chunks are free), byte-capped per run with `--max-bytes`,
narrowable with `--only deterministic|lm-head` / `--layers A-B`, and
checkable without fetching via `--dry-run` / `--offline`. Routed experts
and per-token embedding/engram rows stay on CDN until actually needed.
For DeepSeek-V4.1-Flash the plan is ~6.15 GiB of the 233 GB model; after it
completes, a cold token only pays routed experts on first use.

`run` uses llama.cpp for runnable local/cached models. Huge MoE models generate natively with `lightllama native-run <model> <prompt>`: weights are fetched by HTTP Range from CDN into a persistent SSD chunk cache, experts only as the router chooses them, RAM stays for context/KV/operations. See `docs/native-engine.md` for measured numbers.

## Executable

LightLlama is now a Go executable like Ollama, not only a Python script.

```bash
make build
./lightllama version
./lightllama run qwen3.5:4b "Hola"
./lightllama serve
```

Release binaries for macOS arm64/amd64, Linux amd64/arm64 and Windows amd64 are built with `make release`.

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

CLI-compatible subset today: `run`, `list`, `pull`, `show`, `rm`, `cp`, `create`, `serve`, `ps`, `stop`, `version`.

API in `serve` on port 11434 by default, for OpenCode, DSH and other agents:

- Ollama: `/api/tags`, `/api/generate`, `/api/chat` with streaming NDJSON.
- OpenAI-compatible: `/v1/models`, `/v1/chat/completions`, `/v1/completions` with SSE streaming.

Agent base URL: `http://127.0.0.1:11434/v1`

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

- Remote GGUF map by HTTP Range.
- Chunk planner by heat/precision.
- SSD chunk store with admission policy.
- Dynamic RAM/SSD/network expert cache.
- Memory policy: RAM for context/operations, weights on SSD/CDN.
- llama.cpp Settings AUTO: mmap, mlock off, cpu-moe, KV quantization.

See HormigaAI: https://github.com/dunkelness/hormigaai

## Context, KV, sampler and RAG (automatic)

No flags needed: the context window is the smallest tier fitting prompt +
retrieved RAG chunks + output reserve; the whole project/conversation is
*virtual context* served by RAG, never loaded into KV. KV is `q8_0` by
default and drops to `q4_0` (then a smaller window) only when the KV RAM
budget (25% of RAM) requires it. The native KV cache is really quantized
(per-token scales, q4 packed) with a sliding-window cap.

```bash
lightllama context-auto qwen2.5:0.5b "arregla el sampler"
lightllama index-project .          # incremental; skips .env/secrets, node_modules, .gitignore
lightllama project-search . sampler top-p
lightllama memory                   # conversation RAG store (0600, atomic)
lightllama compact                  # dedup + extractive compaction
lightllama agent . "mejora el sampler"
```

Overrides: `LIGHTLLAMA_CONTEXT`, `LIGHTLLAMA_KV_BUDGET_MB`,
`LIGHTLLAMA_RAG_CHARS`, `LIGHTLLAMA_RAG_TOKENS`, `LIGHTLLAMA_PROJECT_CHARS`,
and sampler `LIGHTLLAMA_TEMP/TOP_K/TOP_P/MIN_P/REPEAT_PENALTY/SEED`
(defaults: temp 0.2, top-k 40, top-p 0.95, min-p 0.05, repeat 1.05),
applied identically to the native sampler and llama.cpp.

## License / attribution

LightLlama is a clean-room compatible CLI inspired by Ollama's user experience. Ollama is open source under the MIT License; this project does not copy Ollama's Go codebase. Model and llama.cpp licenses apply to their respective components.
