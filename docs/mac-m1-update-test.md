# Mac mini M1: update, test the three big models, evaluate

> **Development update (2026-12-30):** Source update: `lightllama update --channel main --build metal`. First run the Metal selftest, then use a fixed prompt and capture `[perf]`; compare a repeat-4 warm benchmark, and test the terminal agent with both `/files:` and `files:`. Do not assume the previous binary's selftest proves a newer kernel. See [current status and roadmap](current-status.md) and [source map](source-map.md).

No GitHub Release exists yet. Two routes work today:
- Old binary without the `update` command: one-command bootstrap
  below (downloads latest main source tarball, builds with Go,
  replaces the old binary, keeps `.bak`). Needs Go, no git.
- New binary: `lightllama update` prefers a Metal-capable source build
  on Apple Silicon with Go, with explicit CPU/Metal build modes and
  optional managed MLX setup. Other platforms keep the release/main
  fallback (`--channel release` selects a prebuilt asset).

## Update on the Mac

Existing older updater (CPU-only, first pass installs the new updater):
```bash
lightllama update --channel main
lightllama update --channel main --build metal --with-mlx
LIGHTLLAMA_BACKEND=metal lightllama doctor
lightllama gpu-selftest metal
```

Or bootstrap directly from the latest installer, without first building
CPU (Go 1.23+ and Xcode Command Line Tools; native arm64 Python 3.10+
for MLX). If the SDK is missing, run `xcode-select --install` first:

```bash
curl -fsSL https://raw.githubusercontent.com/dunkelness/lightllama/main/install.sh | LIGHTLLAMA_INSTALL_MAIN=1 LIGHTLLAMA_BUILD_BACKEND=metal LIGHTLLAMA_WITH_MLX=1 sh
hash -r
LIGHTLLAMA_BACKEND=metal lightllama doctor
lightllama gpu-selftest metal
```

The new updater prefers an Apple Silicon source build with Go.
Metal is compiled with cgo and the build tag; execution is still opt-in.
If compilation fails, the current binary is untouched. MLX setup
uses an existing installation or the isolated `~/.lightllama/mlx-venv`;
it downloads no model. Test MLX independently:

```bash
lightllama mlx setup
lightllama mlx qwen2.5:0.5b "Hola en una frase"
```

This last command uses MLX-format weights, not the existing GGUF cache.
For the native Qwen4 model:

```bash
lightllama benchmark qwen4:35b-a3b --mode warm --repeat 1 --max-new 32 --env LIGHTLLAMA_BACKEND=metal --env LIGHTLLAMA_GPU_STATS=1
```

Zip route (no Go):

```bash
# download lightllama-binaries.zip + lightllama-checksums.txt, then:
shasum -a 256 -c lightllama-checksums.txt   # zip hash must say OK
unzip -o lightllama-binaries.zip -d ~/lightllama-dist
LIGHTLLAMA_ZIP=~/Downloads/lightllama-binaries.zip sh ~/lightllama-dist/install.sh
lightllama version
lightllama doctor
```

The installer verifies SHA-256 fail-closed, installs to `~/.local/bin`
(previous binary kept as `lightllama.bak`), and adds PATH once. If
Gatekeeper blocks the unsigned binary: right-click → Open, or
`xattr -d com.apple.quarantine ~/.local/bin/lightllama`.

Once the GitHub Release is published, updating becomes:

```bash
lightllama update --check   # report only
lightllama update           # verified in-place replace, .bak kept
# or fresh install:
curl -fsSL https://raw.githubusercontent.com/dunkelness/lightllama/main/install.sh | sh
```

Source route (needs Go 1.23+): `git pull && make build`, then run
`./lightllama`. It reports an honest `dev…` version.

## Test Qwen4, DeepSeek, Muse Glimmer

Same prompt, one model at a time, debug on. First run per model is cold
(index build + trunk/expert fetch); repeat the same prompt warm.

```bash
lightllama pull qwen4:35b-a3b
lightllama pull deepseek-v4.1:flash
lightllama pull muse-glimmer:30b

lightllama run qwen4:35b-a3b
>>> /debug on
>>> Escribe hello world en Python. Solo el código.
>>> /stats
>>> /bye
```

Repeat with `deepseek-v4.1:flash` and `muse-glimmer:30b`. For DeepSeek,
prewarm first or the first token pays the deterministic trunk from CDN:

```bash
lightllama prewarm deepseek-v4.1:flash --dry-run
lightllama prewarm deepseek-v4.1:flash            # resumable, Ctrl-C safe
lightllama prewarm muse-glimmer:30b
lightllama prewarm qwen4:35b-a3b
```

Comparable numbers instead of chat impressions:

```bash
lightllama benchmark qwen4:35b-a3b --mode warm --repeat 3 --max-new 32 --markdown
lightllama benchmark deepseek-v4.1:flash --mode warm --repeat 3 --max-new 32 --markdown
lightllama benchmark muse-glimmer:30b --mode warm --repeat 3 --max-new 32 --markdown
```

## Evaluate

From `/stats` or the benchmark table, per model and cold vs warm:

- **TTFT** (time to first token): cold is mostly CDN bytes/bandwidth;
  warm should collapse if cache/index work.
- **tok/s decode**: compute-bound once warm; compare repeat 2–3, not 1.
- **CDN MB/token and cache hit %**: the index/ML predictor earns its
  keep only if these improve across repeats of similar prompts.
- **RSS peak and swap** (`vm_stat` / Activity Monitor): no sustained
  swap growth on 16 GB.
- **Answer quality**: same prompt, check the code actually runs.

## Why Qwen4 answers first

Qwen4 is MoE with ~1.81 GB active per token and only ~13% routed
experts; once trunk/head are cached it decodes from SSD/RAM. DeepSeek
touches ~8.41 GB/token with a ~6.15 GiB deterministic trunk to prewarm
before experts, and Muse Glimmer is dense: essentially all ~10.15 GB
active per token, so the index can order/coalesce but cannot skip
weights. On first contact both also build/verify their index and fetch
trunk chunks, so they look "stuck creating indices" while Qwen4, already
warm, is already answering. That is fetch+prefill cost, not a hang:
`/debug on` shows index, fetch and cache counters while it works.


## DSH no ve los modelos / puerto ocupado

```bash
lightllama doctor
lightllama list
lightllama serve
# otra terminal
lightllama ps
curl -s http://127.0.0.1:11434/
lsof -nP -iTCP:11434 -sTCP:LISTEN
```

Si `/` dice `Ollama is running`, 11434 es de Ollama y DSH ve sus
modelos. `lightllama serve` caerá a 11435+ e imprimirá la URL DSH
exacta (Ollama `http://127.0.0.1:11435`, OpenAI
`http://127.0.0.1:11435/v1`); configura DSH con esa URL o cierra
Ollama tú mismo y usa 11434. Detalle: `docs/dsh.md`.

## Qwen4: respuesta dentro de think y velocidad real

El decodificador de chat conserva los delimitadores de razonamiento
aunque aparezcan como tokens especiales GGUF. Si no hay respuesta
final (EOS, presupuesto o longitud máxima), el chat nativo puede
reintentar una vez con thinking desactivado sin añadir otra pregunta
al historial. Auto usa esfuerzo bajo para las plantillas de thinking
nativas; `/think on` restaura el esfuerzo de la plantilla y
`/think off` pide una respuesta directa.

```bash
LIGHTLLAMA_BACKEND=metal LIGHTLLAMA_GPU_STATS=1 lightllama run qwen4:35b-a3b
# Dentro del chat:
# /think off
# dime los días de la semana, solo los nombres
# /stats
# /bye
```

La cabecera "native engine" no demuestra que Metal esté en uso.
`/stats` / `gpu-dispatch` informan de los lanzamientos reales,
hits, uploads, evictions y fallbacks. Para comparar CPU y Metal
el benchmark **debe** recibir los ajustes vía `--env`, porque
el proceso hijo elimina las variables LIGHTLLAMA_* heredadas:

```bash
lightllama benchmark qwen4:35b-a3b --mode warm --repeat 1 --max-new 16 --env LIGHTLLAMA_BACKEND=cpu --env LIGHTLLAMA_GPU_STATS=1
lightllama benchmark qwen4:35b-a3b --mode warm --repeat 1 --max-new 16 --env LIGHTLLAMA_BACKEND=metal --env LIGHTLLAMA_GPU_STATS=1
```

Usar tres repeticiones si los resultados preliminares son útiles.
Comparar `decode_tok_s`, CDN MB/token, peak RSS y los contadores GPU;
si el caché todavía descarga datos, repetir en caliente. Validar
también que los tokens generados coinciden antes de cambiar el
backend por defecto. Si Metal muestra muchos uploads/evictions y
pocos hits, probar por separado `--env LIGHTLLAMA_GPU_BUDGET_MB=1024`
con la presión de memoria bajo control. No confundir reducir el
número de tokens de razonamiento con aumentar tokens por segundo.
