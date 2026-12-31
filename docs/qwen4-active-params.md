# Qwen4-35B-A3B: parámetros/bytes activos por token y por prompt

> **Development update (2026-12-30):** Active parameter count bounds work per token but is not a speed estimate by itself: total footprint, quantized bytes, PLE lookups, command synchronization, expert locality and routing cost matter. Latest measured short run is 2.48 tok/s. See [current status and roadmap](current-status.md) and [source map](source-map.md).

Calculado el 2026-12-26 desde el código y los datos ya medidos del repo
(`qwen4exp.go`, `ssm.go`, `analyze_plan.go`, `docs/model-index.md`,
`docs/benchmark.md`, `docs/native-engine.md`), sin tocar el motor.
**No es una medición nueva**: los parámetros son aritmética exacta de las
formas de tensores validadas en `validateQwen4Tensors`/`validateSSMLayer`;
los bytes salen de los totales ya medidos del índice/plan (trunk
critical+hot 1.20 GiB, tablas row-addressed excluidas 11.26 GiB, fichero
21.27 GB UD-IQ1_S) y por tanto llevan el redondeo de esas cifras.
Benchmarks A/B del índice: protocolo viable al final, **no ejecutados**
en esta pasada (ver «Estado»).

## Geometría usada

Hidden 2048, HC 4 streams (hcDim 8192), low_rank 256, 40 capas trunk
(+1 MTP no ejecutada), 30 recurrentes Gated-DeltaNet (Hk 16, Hv 32,
state 128, conv 4) + 10 QSA (16 cabezas Q / 2 KV × 256, indexer 4×128,
compress 4, budget 2048), 256 expertos top-8, intermedio de experto y
de shared 512, vocab 248 320, PLE en capa 1 (16 cabezas × 128 sobre
tabla de 160 003 584 filas IQ4_NL).

Comprobación de cierre: parámetros totales sin PLE =
32.21 B (routed) + 1.81 B (trunk) + 0.51 B (embed) + 0.51 B (head)
= **35.04 B**, el «35B» del nombre. La tabla PLE (20.48 B) va aparte:
con ella el fichero lleva ≈55.5 B parámetros (sin MTP).

## Parámetros activos por token (decode)

| Pieza | Cálculo | Parámetros | Frecuencia |
|---|---|---:|---|
| HC mixers (×2/capa) | 40 × 2 × (8192 + 260×8192 + 8192×256) | 338.8 M | 100 % |
| SSM DeltaNet | 30 × (12288×2048 + 64×2048 + 4096×2048 + conv/normas) | 1 011.6 M | 100 % |
| QSA + indexer | 10 × (8192×2048 + 2×512×2048 + 4096×2048 + 512×2048 + 128×2048 + normas) | 285.7 M | 100 % |
| Router + gate shared | 40 × (256×2048 + 2048) | 21.1 M | 100 % |
| Shared expert | 40 × 3×2048×512 | 125.8 M | 100 % |
| PLE proyecciones (capa 1) | 8192×2048 + 2048×2048 + normas/conv | 21.0 M | 100 % |
| Output HC | 8192 + 2×8192×256 | 4.2 M | 100 % |
| **Trunk determinista** | | **1 808.2 M** | 100 % |
| Routed top-8 | 40 capas × 8 × 3×2048×512 | 1 006.6 M | ver abajo |
| Embed row + PLE rows | 2048 + 16×128 | 4 096 | 100 % (filas) |
| **Activo sin lm-head** | | **2 814.9 M** | |
| Lm-head completo | 248 320 × 2048 | 508.6 M | 100 % |
| **Activo decode total** | | **3 323.4 M** | |

El «A3B» es el activo sin embed/head (2.81 B); con head, cada token de
decode dota 3.32 B parámetros ≈ 6.65 GFLOP de matvec (2 FLOP/parámetro;
atención QSA con selección ≤2048 e indexer añaden <1 %: ~34 MFLOP a
contexto lleno; el estado SSM, 30×32×128², es constante).

Frecuencia de uso:

- Trunk, shared, router, head: **cada token**, sin excepción. Son el
  suelo de bytes tocados; ningún índice ni predictor los reduce, solo
  se pueden tener residentes/precalentados.
- Cada experto routed concreto: top-8/256 = **3.125 % por token y capa**
  en uniforme (recurrencia media 32 tokens). El router real es sesgado
  y correlado entre posiciones vecinas (ver prefill), así que la
  frecuencia real se concentra en un subconjunto hot que solo se conoce
  con traza (`index_usage.go` / predictor ya recogen counts y
  coactivación; en el repo no hay traza real guardada de la que sacar
  la CDF hot).
- Fila embed: 1 de 248 320 por token. Filas PLE: 16 filas hash de
  160 M por token. Ambas despreciables en bytes (~1.1 KB cada grupo).

## Bytes activos por token (decode, UD-IQ1_S)

| Pieza | Bytes tocados/token | Origen |
|---|---:|---|
| Trunk determinista | ≈1.20 GiB = 1.288 GB (71 %) | plan critical+hot medido |
| Routed top-8 | ≈0.23–0.24 GB (13 %) | 320 slices × ≈0.72–0.75 MB |
| Lm-head | ≈0.285 GB (16 %) | mitad de embed+head (0.531 GiB) |
| Embed + PLE rows | ≈2.3 KB | 2048 + 2048 elems × 0.5625 B |
| **Total tocado** | **≈1.81 GB/token** | |

Derivación routed: 21.27 GB fichero − 11.52 GB PLE
(20.48 B × 0.5625 B IQ4_NL = 10.73 GiB) − 0.57 GB embed/head
− 1.29 GB trunk ≈ 7.89 GB routed+MTP+headers; descontando MTP
(≈1/40 del routed + su trunk) quedan ≈7.67 GB de routed trunk,
≈0.75 MB por slice de experto (gate+up+down), ≈240 MB/token.
Coherente con lo medido: 925 MB de slices en 4 tokens cold
= 231 MB/token (`docs/benchmark.md`).

Lectura importante: **el experto routed es solo el 13 % de los bytes
tocados por token**. El 71 % es trunk y el 16 % head, deterministas.
En frío CDN la foto se invierte (trunk+head se precalientan una vez,
1.57 GB; el experto es lo impredecible, ~0.24 GB/token de primer
toque), pero en caliente el límite es leer/tocar 1.81 GB/token de
SSD/RAM + cómputo, no el CDN. Con la caché RAM de trunk por defecto
(128 MiB, `qwen4exp.go`) el trunk se relee de SSD casi entero cada
token; subir residencia de trunk+head ataca el 87 % de los bytes,
prefetch de expertos solo el 13 %.

KV/estado (no pesos): QSA 10 capas × 2 KV × 256 × (K+V) = 10 240
valores/token (20 KiB f16, ~10.6 KiB q8_0) + claves indexer crudas
10×128 f32 = 5 KiB/token en el código actual; estado SSM constante
30×32×128²×4 B ≈ 63 MB f32, no crece con el contexto.

## Prefill vs decode

Prefill (chunk de 32 posiciones, layer-major, `docs/native-engine.md`):

- Cómputo por posición: igual que decode **sin lm-head** (head solo en
  la última posición): 2.815 B parámetros, ~5.63 GFLOP/posición.
- Pesos trunk: se cargan **una vez por chunk**, no por posición
  (matmat). Tocado de trunk ≈ ceil(P/32) × 1.288 GB de SSD/RAM;
  fetch CDN solo la primera vez si la caché SSD retiene.
- Expertos: agrupados por experto distinto por capa y chunk; el fetch
  CDN es por **experto distinto en todo el prompt**, no por asignación.
- Embed/PLE rows: por posición, concurrentes, ~2.3 KB/posición.

Expertos distintos por capa para P posiciones: uniforme independiente
`D = 256·(1−(1−8/256)^P)` es cota superior pesimista. El único ancla
empírica del repo: prefill chat de 23 tokens llegó a capa 15/40 con
546 MB de slices fetched y 0 hits ⇒ ≈49 expertos distintos/capa
(si slice ≈0.75 MB), frente a 133 en uniforme: el router correlaciona
fuerte entre posiciones vecinas. Extrapolado a 40 capas ≈1.46 GB de
expertos para el prompt de 23, que con trunk+head (1.57 GB) da
~3.0 GB de fetch TTFT cold ≈ 22 min a 2.3 MB/s, coherente con la
extrapolación de ~23 min ya documentada. Es un ancla parcial y
contendida, no una distribución medida.

| Prompt P | D/capa uniforme | D/capa correlado* | Fetch expertos cold | Fetch total TTFT cold† | Amortizado experto/token |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 8 | 0.24 GB | 1.81 GB | 240 MB |
| 23 (chat) | 133 | ≈49 (ancla) | 1.46–3.97 GB | 3.0–5.5 GB | 63–173 MB |
| 128 | 252 | ≈177 | 5.3–7.5 GB | 6.9–9.1 GB | 41–59 MB |
| 512 | 256 | ≈254 | ≈7.6 GB | ≈9.2 GB | ≈15 MB |
| 4096 | 256 | 256 | 7.67 GB (todo) | 9.24 GB | 1.9 MB |

\* Correlado = ajuste ilustrativo `256·(1−exp(−0.00922·P))` al ancla
P=23; no usar como medición. Con p_i reales por experto,
`D = Σ_i (1−(1−p_i)^P)`; el sesgo siempre reduce D frente a uniforme.
† Trunk+head 1.57 GB incluidos una vez; headers (~16.8 MB mapeados)
aparte. Tiempos cold = bytes / ancho de banda; a 2.3 MB/s el prompt
de 23 son ~22–40 min según correlación, el de 512 ~67 min: prefill
cold largo es descargar el modelo routed entero por la puerta de atrás.

Decode largo: los distintos saturan igual (tras ~128 tokens casi todo
experto ha tocado alguna vez en uniforme; con sesgo, el hot set mucho
antes y la cola cold puede no tocar nunca). El fetch CDN tiende a 0
en caliente, pero el tocado sigue 1.81 GB/token: la velocidad warm la
mandan residencia de trunk/head, ancho SSD y matvec, no el índice.

Tamaños hot de referencia (SSD/RAM): top-32 expertos/capa =
1280 slices ≈0.96 GB; top-64/capa ≈1.92 GB; trunk+head residentes
1.57 GB. Qué cobertura da cada top-N exige la CDF de una traza real.

## Hueco en el código existente (sin tocar motor)

`analyze_plan.go` ya calcula activo/token genérico, pero para qwen4exp
clasifica `per_layer_token_embd.weight` como embed (sufijo
`token_embd`) y cuenta 1 fila de 128 elems/token en vez de las 16
filas (2048 elems) reales; además no separa HC/SSM/QSA/PLE/head ni
modela distintos de prefill. Herramienta útil y segura: función pura
`qwen4ActiveParams(info)` (nuevo fichero, sin tocar forward) que desde
la tabla de tensores sume por clase con `tensorBytes`, corrija PLE a
16 filas, y emita esta tabla + escenarios P∈{1,23,128,512,4096} con
D uniforme y, si hay traza, D empírico; test con fixture sintética de
formas qwen4 y golden de cabecera real. No implementada en esta pasada
por el bloqueo de ejecución descrito abajo: código sin compilar/testar
no debe entrar en el árbol.

## Benchmarks A/B índice on/off, frío/caliente (protocolo viable VM)

Precondición honesta: en el código leído, el índice existe como
comando/plan (`index_cli.go`, `modelindex.go`) y el tracking de uso
declara su wiring «not done here» (`index_usage.go`); `modelindex.go`
deja el wiring en decode al integrador. **Si el índice no está en el
camino de fetch de generación, un A/B de generación on/off es un no-op
y no debe publicarse como efecto del índice.** Lo medible hoy sin
wiring es build/load/plan; el A/B de generación exige primero toggle
explícito (p. ej. `LIGHTLLAMA_INDEX=0/1`) en el camino de fetch.

A/B viable en esta VM (1.5 CPU, CDN ~2.3 MB/s), en orden:

1. **Índice solo (minutos)**: 4 estados × 3 reps, proceso fresco:
   sin índice+sin caché de headers / sin índice+headers calientes /
   índice en SSD (load) / índice+`--plan`. Medir wall, bytes de header
   fetched, tamaño índice (5.7 MiB medido), requests del plan
   (759→2 medido), bytes útiles vs gap. Esto prueba el ahorro real
   del índice hoy: no re-mapear headers y coalescer requests; **no**
   reduce bytes activos (1.81 GB/token tocados igual).
2. **Generación warm (si hay toggle)**: mismo snapshot de caché SSD
   restaurado entre brazos, ABBA, greedy, raw `hello` y chat 23,
   `--max-new 4`, timeout 3600, 3 reps warm/brazo con
   `lightllama benchmark qwen4:35b-a3b --mode warm --home <snapshot>
   --env LIGHTLLAMA_INDEX=0|1 --json`. Medir TTFT, s/token decode,
   CDN bytes/fetches, hit rate, RSS. Esperado: diferencia solo en
   requests/latencia de fetch, no en bytes útiles; si salen bytes
   distintos, hay gap waste o prefetch distinto y hay que decirlo.
3. **Generación cold**: 1 rep/brazo como máximo (TTFT cold chat
   ~22–40 min/brazo en esta CDN; cold-warm completo no es viable en
   sesión compartida). Homes aislados vacíos idénticos, `--mode cold
   --max-new 4 --timeout 3600`, etiquetado n=1, nunca mezclado con warm.
4. Sanity del harness antes con `qwen2.5:0.5b` warm (segundos), sin
   extrapolar su resultado a Qwen4.

Criterio de aceptación: publicar solo con comando exacto, estado de
caché (índice/headers/chunks por separado), `cold_valid`, loadavg y
n; mediana+rango en warm, n=1 etiquetado en cold, contended descartado.

## Estado

Documento de cálculo + protocolo. No se ejecutó código del repo ni
benchmarks en esta pasada: el chequeo de seguridad de ejecución marcó
la salida del primer comando sobre el árbol y prohibió correr/build/
test dentro de él sin aprobación explícita; se trabajó solo con
lectura plana de ficheros. Pendiente de esa aprobación: (a) verificar
con `analyze`/`index --plan` los bytes exactos por clase (sustituir
los ≈ derivados), (b) implementar `qwen4ActiveParams` + test,
(c) correr el A/B del índice en los estados de arriba. Sin push.

## Exact index audit and token-first experiment (2026-12-31)

The bundled UD-IQ1_S index has 21,272,334,624 bytes across its two GGUF
shards (19.81 GiB). Counting only one representation of routed tensors
(the per-expert slices, not the overlapping aggregate tensor entries),
excluding the unused MTP extra block and using eight experts per trunk
layer gives the following raw quantized weight footprint per ordinary
decode position:

| Piece | Bytes |
|---|---:|
| 40 fixed trunk layers (including shared experts) | 1,278,906,880 |
| 320 routed expert slices | 231,211,008 |
| Output projection | 286,064,640 |
| Output HC | 4,489,216 |
| Input embedding row + 16 PLE rows | 2,304 |
| Total | 1,800,674,048 |

The 10.73 GiB PLE table contains 160,003,584 rows of 72 bytes. Only
16 rows are needed for a position; their IDs are deterministic from the
token and predecessor window. These are raw tensor bytes referenced,
not actual DRAM traffic, downloads or peak working memory.

Experimental hardware-independent token-first route hinting:
`LIGHTLLAMA_TOKEN_ROUTE_HINT=1` uses a bounded per-model, in-memory
256-slot table keyed by (token, previous token) during ordinary Qwen4
Forward. After two successful observations the intersection of the last
two actual routes can hint at most two experts per layer for layers 0–3.
It does not replace the router, fetch from the CDN, persist user token IDs,
or modify logits. Existing local-only staging admission, pressure and
device-residency gates apply. Batched prefill and speculative verification
do not train this experimental table directly; this deliberately keeps
the first experiment small. Compare the same benchmark with flag unset
and set; report `token_route_queries`, `predicted`, `hits` and
`stage_candidates`. Candidates are not confirmed staging successes.
The experiment is opt-in until real-machine A/B demonstrates a benefit.

The resident grouped Metal multi-position LM head also now exposes
capacity-clipped views of the position-major output rather than allocating
a second full set of logits and copying each extent twice. The original
bitwise first-use validation and per-extent fallback remain.

The next iteration extends the experimental hinting to eight layers,
prefill/accepted routes, bounded token-only backoff and optional
demand-priority CDN staging. See [streaming inference research](streaming-inference-research.md)
for current flags, exact limits, and the offline index/cache audit.
