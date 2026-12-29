# LightLlama 2.0 — auditoría técnica y plan de ejecución

Fecha de auditoría: 2026-12-29. Rama de trabajo: `main`.

## Objetivo del producto

Ejecutar modelos grandes, especialmente MoE, en equipos modestos sin
materializar todos sus pesos en RAM. La ruta debe mover únicamente los
bloques necesarios, traerlos con anticipación cuando sea posible y
aprovechar CPU, memoria unificada/GPU, RAM, SSD y CDN sin que una caché
compita de forma descontrolada con las demás.

Equipo de referencia: Mac mini M1, 16 GB de memoria unificada.
Modelo de referencia: Qwen4-35B-A3B, cuantizado IQ1_S.
La compatibilidad con otras arquitecturas, sistemas operativos y
cuantizaciones es un requisito, no una optimización opcional.

## Hallazgos confirmados en el código actual

1. **Motor cuantizado residente.** `qmatvec.go` conserva los pesos en
   bytes GGML y decodifica bloques acotados en scratch por worker. La
   memoria temporal no crece como filas × columnas × 4.
2. **CPU ARM64.** `dot_arm64.s` implementa NEON para dot/axpy con el
   agrupamiento numérico del camino de referencia. Sin embargo,
   `dot_arm64.go:fusedQuantAvailable` devuelve `false`: IQ1_S/IQ3_S
   recorren decodificador de bloque + scratch + dot NEON, no un dot
   cuantizado fusionado.
3. **MoE.** `moe_forward.go` limita el paralelismo interno por experto
   para evitar multiplicar el número de workers por el número de expertos.
   El prefetch de siguiente capa y los caches específicos de Qwen4 y
   DeepSeek ya están conectados.
4. **Prefill.** Qwen4 tiene prefill layer-major por chunks, matmat
   cuantizado y agrupación de expertos por posición. Esto reduce lecturas
   repetidas, pero no elimina el coste de traer el conjunto frío de pesos.
5. **Caché.** `fetch_cache.go` aporta LRU SSD, tier RAM opcional,
   singleflight, admisión de prefetch y métricas. `cache_disk.go` aplica
   reserva de espacio y limpieza segura. Hay además caches RAM propios
   de arquitectura. Comparten slices en algunos caminos, pero no existe
   todavía un único planificador global de memoria.
6. **Descargas.** El sistema ya dispone de HTTP Range, subrangos paralelos,
   prioridad demanda/prefetch, deduplicación y prewarm reanudable. La
   velocidad efectiva depende del CDN, RTT, límites del host, disco y
   concurrencia; aumentar workers sin medir puede empeorar la demanda.
7. **GPU/Metal.** Existe despacho optativo y cache LRU de matrices
   residentes. Los kernels Metal cubren F32, Q8_0, Q4_K y Q6_K en matvec,
   además de algunas operaciones auxiliares. No cubren IQ1_S/IQ3_S, que
   son centrales para el Qwen4 de referencia. Tampoco se ha demostrado
   ejecución correcta y más rápida en el M1. Los buffers Metal consumen
   memoria unificada adicional a los slices Go que quedan fijados.
8. **Medición.** Hay contadores de compute, red, SSD, caché y dispatch,
   además de benchmarks y protocolos M1. Los resultados Linux/amd64 no
   deben presentarse como resultados del Mac mini.

## Orden de prioridades

### P0 — Instrumentación reproducible y seguridad de memoria

- Consolidar una línea base separando cold-start, prefill frío, prefill
  caliente y decode caliente.
- Medir por token: CDN bytes/tiempo, SSD bytes/tiempo, RAM hits/misses,
  bytes de prefetch útiles/desperdiciados, compute worker-seconds,
  asignaciones/GC, RSS, memoria Go, swap y memoria GPU residente.
- Registrar versión de Go, macOS, commit, modelo, quant, prompt, workers,
  batch size y configuración de caches en cada benchmark.
- Establecer presupuesto de memoria coordinado: heap Go, caches de
  arquitectura, tier RAM de fetch, buffers GPU y margen para macOS.
- No habilitar Metal automáticamente ni subir su presupuesto hasta
  superar los gates de corrección y rendimiento.

**Aceptación:** tres ejecuciones repetidas con la misma configuración,
mediana y dispersión publicadas; ningún aumento de memoria sin límite.

### P1 — Camino CPU para IQ en Apple Silicon

- Perfilar por separado decodificación IQ1_S/IQ3_S, acumulación, copias
  a scratch, matvec y matmat de una posición.
- Diseñar dot cuantizado fusionado NEON empezando por IQ1_S, después
  IQ3_S y los formatos que más bytes/compute representen en los modelos
  objetivo.
- Mantener la ruta actual como referencia y fallback.
- Probar igualdad bit a bit cuando el orden de acumulación lo permita;
  si un kernel cambia el orden, documentar tolerancia y comprobar logits
  y tokens greedy sobre fixtures y modelos pequeños.
- Medir P-cores frente a P+E; no fijar `LIGHTLLAMA_WORKERS=4` u 8 por
  intuición.

**Aceptación:** tests de todos los bloques y bordes, race detector,
benchmarks antes/después en arm64 y ninguna regresión significativa en
amd64.

### P2 — Memoria unificada y GPU

- Ampliar kernels Metal a IQ1_S/IQ3_S y después a otros tipos frecuentes.
- Evitar subir a Metal matrices que no se reutilizarán o cuyo tamaño no
  amortice la transferencia/launch.
- Reutilizar buffers de entrada/salida y command buffers; hoy los
  lanzamientos son síncronos y tienen coste de sincronización.
- Diseñar una reserva global con límites independientes y prioridades:
  pesos activos, KV/estado, activaciones, cache CPU caliente y cache GPU.
- Liberar o reducir caches bajo presión de memoria; no confiar solo en
  el límite del heap Go, porque Metal usa memoria unificada fuera de él.
- Mantener fallback CPU exacto ante cualquier error.

**Aceptación:** `gpu-selftest` real en M1, tests hardware sin skip,
identidad greedy CPU/Metal en un modelo compatible, y mejora de decode
end-to-end superior al ruido de medida. Solo entonces estudiar `auto`.

### P3 — Descargas, SSD y prefetch

- Medir latencia por Range, throughput agregado, tiempo de cola,
  deduplicación, bytes servidos desde RAM/SSD/CDN y presión del disco.
- Adaptar concurrencia a throughput observado y latencia, con límites
  para no saturar el CDN ni retrasar descargas de demanda.
- Priorizar demanda sobre especulación y cancelar prefetch obsoleto
  cuando el presupuesto de red se necesite para pesos demandados.
- Comprobar si el tamaño de chunk actual es óptimo para CDN y SSD.
- Mantener escrituras atómicas, reserva de disco y reanudación del prewarm.
- Evitar "packs" que rompan claves de caché o descarguen pesos que no se
  necesitan. Coalescer solo rangos contiguos del mismo shard cuando el
  ahorro de RTT supere los bytes extra.

**Aceptación:** menos tiempo de espera de demanda, sin incremento de
bytes desperdiciados, sin corrupción y con cache hit ratio reproducible.

### P4 — Prefill, estado y decode

- Optimizar chunk size de prefill por memoria disponible y forma de
  proyección, sin cambiar el resultado.
- Revisar reutilización de prefijo de conversación y coste de snapshots
  de estado.
- Medir speculative n-gram solo en greedy; mantenerlo desactivado cuando
  aceptación o ahorro sean negativos.
- Optimizar el decode de un token por separado del prefill: son perfiles
  distintos y no deben compartir decisiones de scheduling a ciegas.

### P5 — Planificador adaptativo

- Unificar la información de hardware, memoria, cachés, predictor de
  expertos y métricas de red.
- Empezar con reglas deterministas y feedback online sencillo; no añadir
  una red neuronal al planificador antes de demostrar que una política
  sencilla no basta.
- Toda predicción debe tener coste/beneficio: probabilidad de uso,
  bytes que cuesta, tiempo que ahorra y riesgo de expulsar datos útiles.

## Decisiones de arquitectura

- No descargar modelos enteros como requisito de ejecución.
- No expandir pesos cuantizados completos a float32.
- No usar procesos independientes por experto: duplicarían memoria y
  cargarían el scheduler. La concurrencia debe ser acotada dentro del
  proceso.
- CPU sigue siendo la referencia de corrección y fallback.
- GPU solo recibe formatos y formas que soporte de forma demostrada.
- Toda optimización tendrá kill switch, test de regresión y benchmark.
- No se cambia un default basándose solo en resultados de una VM.

## Protocolo inicial en el M1

Desde la raíz del repo:

```bash
git rev-parse HEAD
sw_vers
uname -m
go version
sysctl -n hw.memsize
sysctl -n hw.perflevel0.physicalcpu

go test ./cmd/lightllama/... ./internal/gpu/...
go test -race ./cmd/lightllama/... ./internal/gpu/...
go build -o lightllama ./cmd/lightllama

./lightllama doctor
./lightllama benchmark qwen4:35b-a3b --mode warm --repeat 3 --max-new 32 --markdown
```

Para aislar workers, repetir el mismo benchmark con
`LIGHTLLAMA_WORKERS=4` y `LIGHTLLAMA_WORKERS=8`. Para medir Metal,
seguir íntegramente `docs/metal-m1.md`; no se debe comparar CPU y Metal
si el contador `dispatched` es cero.

## Restricciones de validación de este plan

La lectura del repositorio confirma la presencia de las rutas descritas,
pero no demuestra su velocidad en el Mac mini. El entorno de esta sesión
no tiene acceso al hardware M1 ni puede resolver GitHub desde el
contenedor de pruebas. Por ello, ningún resultado M1, Metal o benchmark
nuevo se declara ejecutado. Los cambios se incorporarán en pasos
pequeños y se validarán en CI/arm64 o con el protocolo del equipo real.

## Implemented follow-up: unified-memory-safe GPU cache default

The explicit GPU cache default is now derived from host physical RAM:
unknown RAM = 256 MiB; otherwise 1/32 of RAM, clamped to 128–512 MiB.
On a 16 GiB M1 this is 512 MiB instead of the previous fixed 2048 MiB.
`LIGHTLLAMA_GPU_BUDGET_MB` remains an explicit override. This is a
conservative residency cap, not a claim that the current Metal kernels
accelerate Qwen4: IQ1_S/IQ3_S remain unsupported by the GPU matvec path.
The helper has host-independent unit cases for 4/8/16/32 GiB.
