# M1 performance report

The native chat prints a short [perf] report after each terminal response.
Use LIGHTLLAMA_PERF_REPORT=1 to force it on stderr (including redirected
output), or LIGHTLLAMA_PERF_REPORT=0 to suppress it. /stats keeps the last
report.

- decode_tok_s excludes the initial prompt/first-token latency; ttft_s and
  total_s are wall times.
- gpu_device_s comes from command GPU timestamps, when available.
  gpu_call_sum_s and gpu_upload_sum_s accumulate caller durations (including
  waits and possible contention). These and the I/O sums can overlap; do not
  add them to total_s.
- io_wall_s is the union of measured demand I/O; network/SSD/local/gate are
  sums over workers. CDN MB, RAM/SSD hits and demand misses are turn deltas.
- Prediction recall = predict_hits/routed; precision = predict_hits/predicted
  when denominators are nonzero. Stage requests, ready, used, dropped and
  not_local count separate RAM staging events. Asynchronous events can cross
  turn boundaries.
- GPU resident charge is a conservative budget estimate, not dedicated VRAM.
  macOS physical footprint is the appropriate unified-memory measure. Do not
  add RSS and GPU residency to estimate total physical RAM.
- Pressure 0/1/2 = normal/constrained/critical.

Concurrent MoE dispatch uses independent scratch slices for each expert,
buffer barriers between gate/up, activation and down phases, and the original
router reductions. A command failure switches to the older serialized path.

Check it on Apple Silicon:
```sh
lightllama update --channel main --build metal
LIGHTLLAMA_METAL_MOE_PARALLEL=force lightllama gpu-selftest metal
LIGHTLLAMA_BACKEND=metal LIGHTLLAMA_PERF_REPORT=1 lightllama run qwen4:35b-a3b
```

For A/B tests use the identical model/prompt, with warm cache and the same
generation limit. Set LIGHTLLAMA_METAL_MOE_PARALLEL=0 for the serialized
GPU path. The default enables concurrent dispatch with safe fallback.
Keep numerical verification enabled. No change to model weights, topK,
sampling or KV precision is required. Real throughput depends on actual model
quantization, RAM pressure, cache residency and network.
