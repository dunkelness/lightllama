# Metal en el Mac mini M1: protocolo exacto de validación

> **Development update (2026-12-30):** Current user logs validate earlier quantization/grouped kernels and show zero matrix fallback attempts. The old limitations above about unsupported IQ1_S/IQ2_XXS and pointer-only expert caching describe the initial design, not current Metal paths. Actual coverage depends on the active backend and tensor format; run the selftest and token identity gate on the exact build. See [current status and roadmap](current-status.md) and [source map](source-map.md).

Estado honesto a 2026-12-26 (VM Linux, sin Mac): el dispatch Metal está
**implementado y armado solo como opt-in**, pero **ninguna ejecución GPU
está probada**. Lo verificado en la VM: tests de la referencia CPU y de
la política de dispatch (fake residente), cross-compile darwin/arm64
(default y con `-tags lightllama_metal` sin cgo = stub que se declara no
disponible), `go vet` darwin/arm64, y syntax-check del shim ObjC contra
headers mock (`scripts/metal-syntax-check.sh`; cazó un bug real: un
parámetro llamado `id` sombreaba el tipo ObjC). No verificado: compilación
contra el SDK de macOS, compilación MSL en el driver, ejecución de
kernels, identidad de tokens, velocidad.

Actualización del código: los nuevos kernels IQ de CPU y Metal se
incluyen en las pruebas; la ejecución real del M1 sigue pendiente.
El selftest informa operaciones de matriz por segundo, no tokens/s.

## Qué despacha hoy (y qué no)

Con `LIGHTLLAMA_BACKEND=metal` en un binario construido con
`CGO_ENABLED=1 -tags lightllama_metal` en el M1:

- Solo matvec de un vector (decode) de matrices cuantizadas residentes
  de tipos F32/Q8_0/Q4_K/Q6_K/IQ1_S/IQ3_S, con `rows*cols >= LIGHTLLAMA_GPU_MIN_ELEMS`
  (defecto 262144).
- Pesos subidos una vez a `MTLBuffer` compartidos (memoria unificada),
  caché LRU con presupuesto `LIGHTLLAMA_GPU_BUDGET_MB` (defecto 1/32 de
  la RAM, entre 128 y 512 MiB). Cuenta conservadoramente tanto la copia
  Go retenida como el MTLBuffer; se reduce bajo presión de RAM.
- Todo lo demás (otros tipos IQ/Q5_K/…, formas pequeñas, prefill matmat,
  atención, normas, sampler) sigue en CPU SIMD, contado por motivo.
- Cualquier error GPU desactiva el dispatch en el proceso, lo dice una
  vez por stderr y recalcula en CPU. `auto` nunca despacha: sigue CPU
  hasta que este protocolo pase entero.
- Numérica: kernels acumulan f32 con reducción en árbol; CPU acumula
  f64 (`dotAcc`). Coinciden con tolerancia, no bit a bit.

## Protocolo (en el M1, desde el repo)

Automatizado: `sh scripts/metal-m1.sh --run` hace los pasos 1–6 y
falla en el primero que no cumpla. Manual equivalente:

```bash
# 0. Requisitos: darwin/arm64, Go 1.23+, Command Line Tools (cgo+frameworks)
uname -m            # arm64
go version
xcode-select -p     # si falta: xcode-select --install

# 1. Build Metal (binario aparte; el release sigue CGO_ENABLED=0)
CGO_ENABLED=1 go build -tags lightllama_metal -o lightllama-metal ./cmd/lightllama

# 2. Doctor debe armar la ruta opt-in
LIGHTLLAMA_BACKEND=metal ./lightllama-metal doctor | grep '^gpu='
#    Esperado: route=metal, compiled=[metal], dispatch=[metal dispatched=0 ...]
#    Si route=cpu, la nota dice el motivo exacto (no compilado / probe / sin residente).

# 3. Gate por op contra la referencia CPU (matvec F32/Q8_0/Q4_K/Q6_K/IQ1_S/IQ3_S,
#    residente subir/reusar/cerrar, RMSNorm, Softmax, SiLU-mul, timing)
./lightllama-metal gpu-selftest metal
#    Esperado: cada op ok con max_err <= tol y
#    "gpu-selftest: PASS (metal ops matched CPU reference ...)"
#    Cualquier MISMATCH o FAIL = parar y pegar la salida completa.

# 4. Mismo gate como test de Go
CGO_ENABLED=1 go test -tags lightllama_metal ./internal/gpu/ \
  -run TestNativeOpsVsReferenceHardwareGate -v
#    Esperado: PASS (no SKIP) con "metal executing on hardware".

# 5. Identidad de tokens greedy, modelo denso pequeño (Q4_K_M: cobertura
#    alta de tipos despachables). Primera vez descarga el modelo.
./lightllama-metal pull qwen2.5:0.5b
export LIGHTLLAMA_TEMP=0 LIGHTLLAMA_SEED=1 LIGHTLLAMA_MAX_NEW=32 LIGHTLLAMA_GPU_STATS=1
LIGHTLLAMA_BACKEND=cpu   ./lightllama-metal run qwen2.5:0.5b "Escribe hello world en Python. Solo el código." > /tmp/cpu.txt
LIGHTLLAMA_BACKEND=metal ./lightllama-metal run qwen2.5:0.5b "Escribe hello world en Python. Solo el código." > /tmp/metal.txt
diff /tmp/cpu.txt /tmp/metal.txt
#    Esperado: sin diferencias y, en stderr de la pasada metal,
#    gpu-dispatch: metal dispatched=>0 ... fallback[...] disabled=false
#    Si diff difiere: es el gate de tolerancia numérica, no un crash;
#    pegar ambos textos + stats antes de tocar umbrales.

# 6. Velocidad/RAM comparables (warm, mismo prompt; registrar en
#    docs/benchmark.md con máquina/macOS antes de cualquier claim)
/usr/bin/time -l ./lightllama-metal benchmark qwen2.5:0.5b --mode warm --repeat 3 --max-new 32 --env LIGHTLLAMA_BACKEND=cpu --env LIGHTLLAMA_GPU_STATS=1 --markdown
/usr/bin/time -l ./lightllama-metal benchmark qwen2.5:0.5b --mode warm --repeat 3 --max-new 32 --env LIGHTLLAMA_BACKEND=metal --env LIGHTLLAMA_GPU_STATS=1 --markdown
```

## Criterio para cambiar el defecto

Solo cuando 3+4+5 pasen en el M1 (y 6 no sea más lento que CPU en
decode) se plantea que `auto` despache en Apple Silicon. Hasta
entonces: `doctor` con `auto` dice CPU, y cualquier texto que afirme
ejecución Metal sin la salida de `gpu-selftest metal` es falso.

## Límites conocidos tras el gate

- Lanzamiento síncrono por matvec (`waitUntilCompleted`); los buffers
  x/out del camino residente se reutilizan. Encadenar command buffers
  por capa sigue siendo una optimización futura, sujeta al paso 6.
- Expertos MoE que llegan como slices nuevos por token no aciertan la
  caché residente (clave = puntero de datos): subirán y expulsarán por
  LRU dentro del presupuesto; los contadores `uploads/evictions` lo
  muestran. IQ1_S/IQ2_XXS (Qwen4/Glimmer/DeepSeek) no tienen kernel
  todavía: esos modelos seguirán en CPU aunque el gate pase.
- CUDA/Vulkan no tienen ruta residente: `LIGHTLLAMA_BACKEND=cuda|vulkan`
  se declara sin residente y ejecuta en CPU.

## Ajuste general SIMD (experimental)

Estas rutas son independientes de la arquitectura: se seleccionan por tipo de
tensor compatible, tanto para modelos densos como MoE.

- `LIGHTLLAMA_METAL_SIMD_ROWS=1`: activa la ruta de varias filas.
- `LIGHTLLAMA_METAL_SIMD_GROUP_ROWS=2|4|8`: prueba 64, 128 o 256 hilos por
  grupo; 8 conserva el valor previo. Valores no válidos usan 8.
- `LIGHTLLAMA_METAL_SIMD_EXTENDED=1`: añade F32, F16, IQ4_NL, Q4_0,
  Q8_0 y Q6_K a las rutas de varias filas. Desactivado por defecto.
  No cambia la cuantización de los pesos. Puede cambiar el orden de suma.
- La caché nativa de pipelines y referencias a buffers residentes se usa
  independientemente de las opciones SIMD; las referencias se invalidan al
  liberar los buffers.

Antes de habilitar una configuración para un modelo, ejecutar
`gpu-selftest metal` con las mismas variables y el gate de identidad de
tokens CPU/Metal. Comparar un benchmark warm repetido, con idéntico
prompt/semilla y revisar tanto velocidad como errores y memoria.
No elegir una configuración solo por su microbenchmark Q4_K.

### Agent truncation regression and persistent speculative proposals

The Mac M1 agent report exposed a panic when a truncated JSON string ended with an escape byte. The repair scanner now rejects it without slicing beyond EOF; malformed batches return no executable calls. Regression and fuzz seed tests cover the exact boundary. Agent file reads explicitly indicate EOF, and large writes are split into smaller transactional fragments; the original is untouched until commit.

The optional early-layer draft learner now stores a bounded per-model, exit-layer and geometry sketch in the index cache (owner-only permissions, at most 98,316 bytes). It retains stronger votes when full; only verified target outcomes are learned. Set `LIGHTLLAMA_SPEC_LEARN_PERSIST=0` to disable persistence. The sketch contains token IDs, activation sign sketches and counts, not raw prompt text; it may still reflect local workload patterns. Separate simultaneous processes may replace each other's last saved sketch; they do not share live state. The target verification path is unchanged. Actual M1 throughput and identity still require hardware benchmarks.

### Adaptive prefill, verified-token learning and agent streaming

Qwen4exp now learns midpoint sign-sketch votes during ordinary greedy generation (including verified batch transitions), not just an explicit speculative experiment. `LIGHTLLAMA_SPEC_EARLY_LAYER=0` disables the learner; `LIGHTLLAMA_SPEC_LEARN_PERSIST=0` disables disk persistence. A bounded confidence index skips intermediate draft attempts when no token signature has enough evidence. The cheap learned path is default for explicit or adaptive GPU speculation; the speculative intermediate vocabulary projection is opt-in via `LIGHTLLAMA_SPEC_EARLY_HEAD=1`. Greedy target verification remains mandatory. On a supported native MoE GPU, unset `LIGHTLLAMA_SPECULATIVE` selects cost-controlled auto; set it to `off` for the non-speculative baseline. CPU default remains non-speculative. Actual model token identity and performance require on-device benchmarks.

Healthy long native GPU prefill can now tune its chunk size automatically from 64 up to 128, respecting explicit sizes and pressure guards. Set `LIGHTLLAMA_PREFILL_AUTOTUNE=0` to disable trials. The long-prompt checkpoint retains the exact end and logits when the existing two-snapshot budget permits; otherwise the prior checkpoint policy remains. Set `LIGHTLLAMA_PROMPT_END_CHECKPOINT=0` to disable end checkpoints. PLE row fetches overlap early speculative layer ranges without approximating data.

Agent pre-read now covers one explicitly named source up to 8 KiB by default, configurable via `LIGHTLLAMA_AGENT_NAMED_READ_BYTES`. Valid standalone write_chunk/finish tool envelopes stop streaming immediately, before redundant generated prose, while all original permission/transaction checks remain. Disable early stop with `LIGHTLLAMA_AGENT_STOP_COMPLETE_TOOL=0`. Use `benchtest --profiles auto,spec-off,spec-early,spec-early-learned,prefill-tune-off` to compare; the perf line reports learning observations and skipped low-confidence proposals. No throughput guarantee on actual M1 hardware until measured.

### Decode A/B: inexpensive learned drafts and grouped HC positions

`decode-current` enables the previous split verifier and disables the new HC
multi-position command and persistent token transitions. `decode-next` selects
the new paths. This is a feature-toggle comparison, not a byte-for-byte older
build; persistent caches can warm during the repetitions. Use equal prompts,
greedy sampling and compare token hashes before accepting a speed improvement.

The default midpoint learner remains active, but expensive split verification
now requires `LIGHTLLAMA_SPEC_EARLY_SPLIT=1` or an explicit early-layer setting.
The inexpensive token-only consensus requires unanimous observed successors and
at least two confident signature bands; the full target always verifies them.
Disable with `LIGHTLLAMA_SPEC_EARLY_CHEAP=0`. The new bounded transition store
contains only emitted-token triples, is local and owner-readable, and is
disabled by `LIGHTLLAMA_SPEC_LEARNED_PERSIST=0` or
`LIGHTLLAMA_SPEC_LEARN_PERSIST=0`. It is not a replacement for target sampling.

HC multi-position fusion reduces two to four independent positions to a single
command containing ordered down, scaled-SiLU and up dispatches. A first-use
bitwise comparison against singleton GPU outputs guards each shape; a failure
disables this optional path and keeps the existing projection path.
Disable with `LIGHTLLAMA_METAL_HC_MULTI=0`. Native Metal validation and speed
measurements must be performed on the target Mac.

### Decode 1.72 → next iteration

`decode-172` disables the new switches while retaining the existing
multi-position HC path; `decode-3ts` enables them. The name denotes the goal,
not measured throughput. The profile comparison is not an older build.
Run multiple repetitions and compare exact token hashes.

- `LIGHTLLAMA_METAL_MOE_SHARED_JOIN` opportunistically joins one or two cold
  siblings with the shared and resident experts. The measured join policy
  backs off if the short bounded wait does not save a command.
- `LIGHTLLAMA_METAL_MOE_SPEC_SHARED` fills spare slots in short speculative
  MoE groups with shared FFN positions. Missing slots use the original FFN.
- `LIGHTLLAMA_SPEC_SAMPLED_LEARNING` allows exact emitted-token sketch
  learning and cheap proposals under stochastic sampling. The split
  intermediate verifier remains greedy-only.
- `LIGHTLLAMA_SPEC_CONTEXT` learns four-token generated contexts, including
  across restarts. Single observations require a chain of at least two
  proposed successors. Full target sampling and rollback are mandatory.
  The local owner-only cache is governed by the existing learned-persistence
  flags; no prompt tokens are inserted into this new context cache.
- `LIGHTLLAMA_METAL_FAR_SCORE_SKIP` skips optional warm far-horizon scoring
  when scheduling would already skip it, but preserves all routing training
  and periodic scoring probes.

The optional `decode-memory` profile tests a larger overlap credit up to
1536 MiB (rather than 768 MiB) with
`LIGHTLLAMA_METAL_SHARED_BUDGET_EXTENDED=1`. The real measured shared pages
and available headroom still bound the credit; pressure revokes it.
Use it only with healthy memory telemetry, and monitor memory pressure/swap.
Native Metal and large-model speed are still measured on the Mac.
