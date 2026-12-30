# Qwen4 en M1 16 GB: diagnóstico, cambios y protocolo de medición

> **Development update (2026-12-30):** Latest short user run: 2.48 decode tok/s, 8.881 s TTFT, 29.186 s GPU device time and 0 matrix fallback attempts. Long prompts are still slower. Focus next on predictor join, small PLE range batching and fully resident intermediate activations before claiming 5 tok/s. See [current status and roadmap](current-status.md) and [source map](source-map.md).

Contexto: Mac mini M1, 16 GB RAM unificada, fibra 300 Mb/s
(≈37,5 MB/s teóricos). Qwen4-35B-A3B nativo funcionaba lento sin
error (RAM 8,35/16 GB, swap 557 MB); qwen2.5 vía llama.cpp daba
84,7 tok/s (modelo denso pequeño residente: no comparable con un
MoE que toca ~1,81 GB/token, ver `docs/qwen4-active-params.md`).

**Ningún speedup de este documento está medido en el M1.** Los
números son de la VM amd64 compartida (ruidosa, otros agentes en
paralelo) y sirven como dirección, no como promesa. El protocolo
de abajo es lo que hay que correr en el M1.

## Diagnóstico (ordenado por impacto esperado)

1. **Decode era escalar.** Cada token, HC (338 M params), QSA
   (286 M), router+shared+routed (1.153 M) y PLE corrían como
   `matmat` de **una** posición: el axpy interno sobre n=1 tiene
   `main = n&^3 = 0`, es decir Go escalar con una llamada a función
   por elemento y **cero NEON**. Solo SSM y lm-head usaban matvec
   SIMD. En la VM, matmat_1 costaba 17–41 ms frente a 1–5 ms del
   matvec equivalente en formas Qwen4 IQ1_S (8–17×).
2. **Nada residente.** Defaults RAM: tronco 128 MiB, expertos
   128 MiB, tier RAM del fetch cache **apagado**. Cada token
   releía ~1,5 GB del caché SSD con `os.ReadFile` (alloc+copia por
   slice), tronco y head incluidos, con 16 GB casi libres. El
   swap de 557 MB encaja con ese churn de heap + page cache.
3. **Paralelismo anidado multiplicado.** 8 expertos routed en
   paralelo × pool matvec de GOMAXPROCS (8) = 64 goroutines
   runnable para 8 cores, más el shared expert concurrente.
4. **Chunks estáticos P/E.** `parallelWorkers` repartía filas en
   trozos iguales: en M1 (4 P + 4 E) el trozo del core E marca el
   ritmo de cada matvec.
5. **Re-prefill completo por turno** de chat (historial entero),
   aunque el estado SSM/QSA es append-only y el prompt nuevo
   extiende el anterior.
6. Red: con fibra 300, un token frío (1,81 GB) serían ~48 s a
   velocidad de línea. La red no puede alimentar decode; solo
   puede precalentar. HTTP/2 + pool persistente ya existían
   (`ForceAttemptHTTP2`, 32 idle/host en `main.go`), igual que
   subrangos paralelos, singleflight, prefetch de capa siguiente
   y predicción de expertos (índice ML). Los "packs coalescidos"
   no se implementaron: gate/up/down de un experto viven en
   tensores distintos y coalescer rompería las claves del caché
   SSD; con tronco/head residentes y expertos calientes en RAM,
   el tráfico por token tiende a los expertos fríos (~0,24 GB
   peor caso, ~6 s a 37,5 MB/s si ninguno estuviera cacheado:
   por eso importa el prewarm/predictor, no el pack).

## Cambios implementados

- `qmatvec.go`: `matmat` con n<4 delega en matvec SIMD
  (bit-idéntico por el contrato matmat); scheduling dinámico de
  filas (grabs ~64K elementos, buffers por worker); dos filas
  entrelazadas por bloque para esconder la latencia de la cadena
  f64 de `dotAcc` sin reasociar sumas; presupuestos de workers
  (`matvecW/matmatW/ffn*W`) para pools anidados; contador de
  tiempo compute.
- `moe_forward.go`: presupuesto por experto =
  `computeWorkers()/pool` (decode: 1 worker/experto, 8 expertos
  en 8 cores). Shared expert acotado a `computeWorkers()/4`.
- `speed.go`: `LIGHTLLAMA_WORKERS` (A/B P-only vs P+E en M1:
  `=4` vs `=8`); perfil de host darwin/arm64 vía sysctl
  (`hw.memsize`, P-cores); defaults RAM adaptativos — 16 GB:
  tronco 1408 MiB (residente), expertos 768 MiB, tier fetch
  2048 MiB (head residente, > scan/token para que LRU no haga
  thrashing cíclico); límite blando de memoria Go 3/8 RAM para
  que el GC no duplique el heap residente hacia swap. Todo
  env-overridable, 0 = off. Contadores de fase
  red/SSD/compute/prompt-cache/speculative (`phaseStatsSnapshot`,
  `diffPhase`) para `/stats` y el log de decode.
- `qwen4exp.go`: prompt-cache por prefijo exacto entre turnos
  (bit-idéntico a re-prefill; `LIGHTLLAMA_PROMPT_CACHE=0` lo
  apaga; cap 8192 tokens); speculative n-gram **exacto y
  greedy-only** (`LIGHTLLAMA_SPECULATIVE=ngram|auto`, default
  off: draft verificado en batch contra `sampleLogits` en cada
  posición, mismatch = restore de snapshot + paso normal; con
  temperatura >0 nunca se activa); atención QSA con `axpyF32`
  NEON bit-idéntico; defaults RAM adaptativos.
- `fetch_cache.go`: tier RAM con default adaptativo (antes off).
  El split de tiempo demand-IO de `/stats` (red/SSD/local vs
  compute) ya lo aporta `chat_stats.go`; los contadores de fase
  lo complementan con compute worker-seconds y aceptación
  speculative, siempre activos (serve/metrics/log).
- Metal: binding cgo y despacho residente optativo para
  F32/Q8_0/Q4_K/Q6_K/IQ1_S/IQ3_S. Las tablas IQ de CPU y Metal
  comparten el mismo codebook GGML. Aún requiere compilar y validar
  en M1 con el protocolo de `docs/metal-m1.md`. El modo auto sigue
  CPU hasta poder comparar tokens y rendimiento end-to-end.

## Segunda fase: seis optimizaciones integradas

- CPU ARM64: NEON ensancha los bytes IQ1_S/IQ3_S directamente,
  aplica escala/delta/signos y acumula en cuatro lanes f64.
  Los otros formatos conservan sus rutas previas.
- Memoria unificada: coste conservador Go + MTLBuffer para cada
  entrada GPU; evicción LRU al bajar el presupuesto o fallar Metal.
  No se retienen punteros Go mediante buffers Metal no-copy.
- Red: concurrencia AIMD ante congestión (429/502/503/timeout),
  recuperación gradual, prefetch acotado por throughput y demanda.
- Metal IQ: kernels de 256 hilos por fila, referencia CPU y
  validación de tablas/formatos en los tests.
- Coordinador: presión de RAM compartida para GPU, tronco, caché
  de expertos y prefetch; el tier RAM de fetch conserva su controlador
  y reserva espacio para las demás cachés. Presupuestos explícitos
  prevalecen. `LIGHTLLAMA_RESOURCE_ADAPTIVE=0` desactiva la nueva señal.
- Prefill/decode: SwiGLU reutiliza la salida gate, límite de trabajo
  computacional por experto, prefix-cache evita crear estado nuevo
  cuando lo reutiliza y rollback libera referencias KV rechazadas.

Validación nueva pendiente de compilación Go y ejecución Apple Silicon;
no se afirma mejora de tok/s. Ejecutar `sh scripts/m1-verify.sh`
desde el repo para el gate integrado CPU/Metal sin descargar modelos.


VM (amd64, ruidosa): expertos routed concurrentes 183→114 ms/op
y 680→329 KB/op en el benchmark focalizado; matmat_1 pasa a
costar lo mismo que matvec por construcción. Cross-compile
darwin/arm64 OK; tests focalizados + race OK.

## Protocolo en el M1 (medir, no asumir)

```bash
# Build nativo y verificación NEON (bit-identidad dot/axpy)
go build -o lightllama ./cmd/lightllama
go test ./cmd/lightllama/ -run 'TestDot|TestAxpy|TestMatmat|TestQwen4' -count=1
go test ./cmd/lightllama/ -run '^$' -bench 'BenchmarkQwen4|BenchmarkDot2048' -benchtime=20x

# Warm decode (tras prewarm del tronco/head; repetir 3, mediana)
./lightllama benchmark qwen4:35b-a3b --mode warm --repeat 3 --max-new 32 --markdown

# A/B workers P-only vs P+E (mismo prompt, warm)
LIGHTLLAMA_WORKERS=4 ./lightllama benchmark qwen4:35b-a3b --mode warm --repeat 3 --max-new 32
LIGHTLLAMA_WORKERS=8 ./lightllama benchmark qwen4:35b-a3b --mode warm --repeat 3 --max-new 32

# A/B residencia RAM (defaults nuevos vs históricos)
LIGHTLLAMA_QWEN4_CACHE_MB=128 LIGHTLLAMA_QWEN4_EXPERT_CACHE_MB=128 \
LIGHTLLAMA_EXPERT_RAM_CACHE_MB=0 \
  ./lightllama benchmark qwen4:35b-a3b --mode warm --repeat 3 --max-new 32

# Chat: /stats tras 2-3 turnos (split red/SSD/compute, prompt-cache)
./lightllama run qwen4:35b-a3b   # /debug on, preguntar, /stats

# Speculative greedy (solo temp 0): comparar tok/s y aceptación
LIGHTLLAMA_TEMP=0 LIGHTLLAMA_SPECULATIVE=auto \
  ./lightllama benchmark qwen4:35b-a3b --mode warm --repeat 3 --max-new 64
```

Qué mirar: `gen_tok_s`, línea `phase compute_s=… network_s=…
ssd_s=… prompt_cache_reused_tokens=… spec_accepted/spec_drafted`,
`mem_hits` vs `ssd_hits`/`cdn_bytes` por token (warm debería
tender a cdn_bytes≈0 y mem_hits dominando), RAM/swap en Monitor
de Actividad (si swap crece, bajar
`LIGHTLLAMA_EXPERT_RAM_CACHE_MB` a 1024 y re-medir).
