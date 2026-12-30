# Repository source map

Updated: 2026-12-30. An index of every tracked file in the source snapshot plus this documentation update. Links are relative to the repository. Descriptions identify responsibilities or the regression area; presence of a test file does not establish that it has passed. See [current status](current-status.md) for gates and measured evidence. Generated lookup tables and index bundles should be regenerated with their corresponding tooling, not edited by hand.

## Entry points and build

| File | Responsibility / test area |
|---|---|
| [`.github/workflows/native-ci.yml`](../.github/workflows/native-ci.yml) | CI workflow: tool protocol, terminal agent/REPL, native CPU, mock Metal syntax, portable arm64 and real macOS Metal build. |
| [`.gitignore`](../.gitignore) | Untracked generated files and local build exclusions. |
| [`LICENSE`](../LICENSE) | Project licensing terms. |
| [`Makefile`](../Makefile) | Build, test and distribution targets. |
| [`README.md`](../README.md) | Quickstart, model and engine capabilities, installation and CLI examples. |
| [`go.mod`](../go.mod) | Go module identity and language version. |
| [`install.bat`](../install.bat) | Windows batch installation entry point. |
| [`install.ps1`](../install.ps1) | PowerShell installation and backend choice. |
| [`install.sh`](../install.sh) | Unix installation and backend choice. |
| [`lightllama.py`](../lightllama.py) | Python implementation/utility companion; see Python tests. |

## Native engine and CLI

| File | Responsibility / test area |
|---|---|
| [`cmd/lightllama/activity.go`](../cmd/lightllama/activity.go) | Shared generation/activity snapshots and counters for live status. |
| [`cmd/lightllama/adaptive_ram_cache.go`](../cmd/lightllama/adaptive_ram_cache.go) | Adaptive RAM-tier cache policy and budget changes. |
| [`cmd/lightllama/agent.go`](../cmd/lightllama/agent.go) | Legacy project-agent planning entry point. |
| [`cmd/lightllama/analyze_plan.go`](../cmd/lightllama/analyze_plan.go) | Model analysis and fit/planning output without full weight downloads. |
| [`cmd/lightllama/architecture.go`](../cmd/lightllama/architecture.go) | GGUF metadata interpretation, model configuration and architecture dispatch. |
| [`cmd/lightllama/backend.go`](../cmd/lightllama/backend.go) | Engine/backend selection, feature detection and fallback policy. |
| [`cmd/lightllama/benchmark.go`](../cmd/lightllama/benchmark.go) | Cold/warm benchmark runner, reporting and phase statistics. |
| [`cmd/lightllama/benchmark_rusage_unix.go`](../cmd/lightllama/benchmark_rusage_unix.go) | Unix process resource sampling for benchmark runs. |
| [`cmd/lightllama/benchmark_rusage_windows.go`](../cmd/lightllama/benchmark_rusage_windows.go) | Windows benchmark resource sampling implementation. |
| [`cmd/lightllama/cache_disk.go`](../cmd/lightllama/cache_disk.go) | Persistent SSD chunk cache and eviction policy. |
| [`cmd/lightllama/catalog.go`](../cmd/lightllama/catalog.go) | Built-in model names, metadata and catalog resolution. |
| [`cmd/lightllama/chat.go`](../cmd/lightllama/chat.go) | Chat session, argument parsing, REPL and generation dispatch. |
| [`cmd/lightllama/chat_stats.go`](../cmd/lightllama/chat_stats.go) | Chat/session speed and timing reports. |
| [`cmd/lightllama/coldplan.go`](../cmd/lightllama/coldplan.go) | Plan initial fetch and warm-up requirements. |
| [`cmd/lightllama/complete.go`](../cmd/lightllama/complete.go) | Completion command and generation-facing glue. |
| [`cmd/lightllama/consensus.go`](../cmd/lightllama/consensus.go) | Consensus/verification facilities for model results. |
| [`cmd/lightllama/decode.go`](../cmd/lightllama/decode.go) | Decode/token generation primitives. |
| [`cmd/lightllama/deepindex.go`](../cmd/lightllama/deepindex.go) | Deep model-index representation and access. |
| [`cmd/lightllama/deepindex_learn.go`](../cmd/lightllama/deepindex_learn.go) | Update deep-index statistics from observed usage. |
| [`cmd/lightllama/deepindex_plan.go`](../cmd/lightllama/deepindex_plan.go) | Use deep-index information for planning. |
| [`cmd/lightllama/deepindex_store.go`](../cmd/lightllama/deepindex_store.go) | Deep-index persistence and reload. |
| [`cmd/lightllama/deepseek41.go`](../cmd/lightllama/deepseek41.go) | Native DeepSeek V4.1 architecture implementation. |
| [`cmd/lightllama/dequant.go`](../cmd/lightllama/dequant.go) | Quantized weight decoding and CPU reference operations. |
| [`cmd/lightllama/dequant_q3k.go`](../cmd/lightllama/dequant_q3k.go) | Q3_K-specific decoding. |
| [`cmd/lightllama/disk_unix.go`](../cmd/lightllama/disk_unix.go) | Unix disk-capacity helpers. |
| [`cmd/lightllama/disk_windows.go`](../cmd/lightllama/disk_windows.go) | Windows disk-capacity helpers. |
| [`cmd/lightllama/distribution.go`](../cmd/lightllama/distribution.go) | Distribution/range-fetch execution planning. |
| [`cmd/lightllama/dot_amd64.go`](../cmd/lightllama/dot_amd64.go) | amd64 dot-product dispatch and declarations. |
| [`cmd/lightllama/dot_amd64.s`](../cmd/lightllama/dot_amd64.s) | amd64 dot-product dispatch and declarations. Assembly implementation. |
| [`cmd/lightllama/dot_arm64.go`](../cmd/lightllama/dot_arm64.go) | arm64 dot-product dispatch and declarations. |
| [`cmd/lightllama/dot_arm64.s`](../cmd/lightllama/dot_arm64.s) | arm64 dot-product dispatch and declarations. Assembly implementation. |
| [`cmd/lightllama/dot_generic.go`](../cmd/lightllama/dot_generic.go) | Portable CPU dot-product fallback. |
| [`cmd/lightllama/dot_simd.go`](../cmd/lightllama/dot_simd.go) | SIMD dot-product selection and wrappers. |
| [`cmd/lightllama/embeddings.go`](../cmd/lightllama/embeddings.go) | Embedding model execution and pooling. |
| [`cmd/lightllama/encoder.go`](../cmd/lightllama/encoder.go) | Encoder-side inference primitives. |
| [`cmd/lightllama/engine.go`](../cmd/lightllama/engine.go) | Core native engine integration. |
| [`cmd/lightllama/expert_lookahead.go`](../cmd/lightllama/expert_lookahead.go) | Speculative expert lookahead and observations. |
| [`cmd/lightllama/fetch_cache.go`](../cmd/lightllama/fetch_cache.go) | Cache-aware range acquisition, deduplication and demand/prefetch scheduling. |
| [`cmd/lightllama/forward.go`](../cmd/lightllama/forward.go) | Shared forward computation. |
| [`cmd/lightllama/gated.go`](../cmd/lightllama/gated.go) | Gated network operations. |
| [`cmd/lightllama/generic_engine.go`](../cmd/lightllama/generic_engine.go) | Generic dense/MoE engine path. |
| [`cmd/lightllama/glimmer.go`](../cmd/lightllama/glimmer.go) | Native Muse Glimmer architecture path. |
| [`cmd/lightllama/gpu_dispatch.go`](../cmd/lightllama/gpu_dispatch.go) | GPU routing, resident-weight policy, batching, reference checks and selftest. |
| [`cmd/lightllama/hardware_detect.go`](../cmd/lightllama/hardware_detect.go) | Host hardware and capability detection. |
| [`cmd/lightllama/hardware_integration.go`](../cmd/lightllama/hardware_integration.go) | Connect detected hardware profile to engine/resource configuration. |
| [`cmd/lightllama/hybrid.go`](../cmd/lightllama/hybrid.go) | Hybrid architecture/state processing. |
| [`cmd/lightllama/index_bundle.go`](../cmd/lightllama/index_bundle.go) | Load and verify bundled model indexes. |
| [`cmd/lightllama/index_bundle_data.go`](../cmd/lightllama/index_bundle_data.go) | Embedded/prepackaged index data declarations. |
| [`cmd/lightllama/index_cli.go`](../cmd/lightllama/index_cli.go) | Model-index CLI commands. |
| [`cmd/lightllama/index_usage.go`](../cmd/lightllama/index_usage.go) | Track index usage and related counters. |
| [`cmd/lightllama/index_wiring.go`](../cmd/lightllama/index_wiring.go) | Connect index to loader and inference paths. |
| [`cmd/lightllama/iq.go`](../cmd/lightllama/iq.go) | Importance-quantization decode support. |
| [`cmd/lightllama/iq_grids.go`](../cmd/lightllama/iq_grids.go) | Importance-quantization codebook tables. |
| [`cmd/lightllama/kernels.go`](../cmd/lightllama/kernels.go) | CPU numerical kernels and vector operations. |
| [`cmd/lightllama/lmhead.go`](../cmd/lightllama/lmhead.go) | Language-model output head/logit computation. |
| [`cmd/lightllama/loader.go`](../cmd/lightllama/loader.go) | Model tensor data loading and references. |
| [`cmd/lightllama/local_gguf.go`](../cmd/lightllama/local_gguf.go) | Local GGUF file resolution and ingestion. |
| [`cmd/lightllama/main.go`](../cmd/lightllama/main.go) | CLI entry point and top-level commands. |
| [`cmd/lightllama/memory_rag.go`](../cmd/lightllama/memory_rag.go) | Memory/retrieval augmentation facilities. |
| [`cmd/lightllama/metrics.go`](../cmd/lightllama/metrics.go) | Validation and metrics harness. |
| [`cmd/lightllama/mlpredictor.go`](../cmd/lightllama/mlpredictor.go) | Online ML expert-route predictor and retention. |
| [`cmd/lightllama/mlpredictor_plan.go`](../cmd/lightllama/mlpredictor_plan.go) | Construct and schedule candidate prefetch plans. |
| [`cmd/lightllama/mlx.go`](../cmd/lightllama/mlx.go) | MLX backend integration and detection. |
| [`cmd/lightllama/model_store.go`](../cmd/lightllama/model_store.go) | Installed model registration and storage. |
| [`cmd/lightllama/modelindex.go`](../cmd/lightllama/modelindex.go) | Persistent tensor/expert byte-range index. |
| [`cmd/lightllama/moe_forward.go`](../cmd/lightllama/moe_forward.go) | MoE routing, expert acquisition and forward/FFN execution. |
| [`cmd/lightllama/native_more.go`](../cmd/lightllama/native_more.go) | Additional native command/engine integration. |
| [`cmd/lightllama/perf_report.go`](../cmd/lightllama/perf_report.go) | Per-turn diagnostic counters and formatted performance report. |
| [`cmd/lightllama/predictor.go`](../cmd/lightllama/predictor.go) | Base expert prediction facilities. |
| [`cmd/lightllama/prewarm.go`](../cmd/lightllama/prewarm.go) | Warm cache through explicit prefetch. |
| [`cmd/lightllama/progress_ux.go`](../cmd/lightllama/progress_ux.go) | Live terminal progress and rendering. |
| [`cmd/lightllama/project.go`](../cmd/lightllama/project.go) | Project/workspace-oriented CLI helpers. |
| [`cmd/lightllama/ps_stop.go`](../cmd/lightllama/ps_stop.go) | Running process/session listing and stop commands. |
| [`cmd/lightllama/qmatvec.go`](../cmd/lightllama/qmatvec.go) | Quantized matrix-vector primitives. |
| [`cmd/lightllama/qwen4exp.go`](../cmd/lightllama/qwen4exp.go) | Native Qwen4 experimental architecture (attention, SSM, PLE and MoE). |
| [`cmd/lightllama/resource_coordinator.go`](../cmd/lightllama/resource_coordinator.go) | Coordinate memory budgets, pressure and admission. |
| [`cmd/lightllama/sampler_kv.go`](../cmd/lightllama/sampler_kv.go) | Token sampling and KV cache primitives. |
| [`cmd/lightllama/search_fit.go`](../cmd/lightllama/search_fit.go) | Model search and hardware fit suggestions. |
| [`cmd/lightllama/serve.go`](../cmd/lightllama/serve.go) | HTTP API service and endpoint integration. |
| [`cmd/lightllama/serve_daemon.go`](../cmd/lightllama/serve_daemon.go) | Server daemon lifecycle. |
| [`cmd/lightllama/serve_native.go`](../cmd/lightllama/serve_native.go) | Native generation integration for HTTP serving. |
| [`cmd/lightllama/serve_security.go`](../cmd/lightllama/serve_security.go) | Server access and security policy. |
| [`cmd/lightllama/serve_tools.go`](../cmd/lightllama/serve_tools.go) | Tool call handling for HTTP APIs. |
| [`cmd/lightllama/shard.go`](../cmd/lightllama/shard.go) | GGUF shard ingestion and addressing. |
| [`cmd/lightllama/shard_arch.go`](../cmd/lightllama/shard_arch.go) | Architecture-specific shard mapping. |
| [`cmd/lightllama/speed.go`](../cmd/lightllama/speed.go) | Performance profiles and speed options. |
| [`cmd/lightllama/ssm.go`](../cmd/lightllama/ssm.go) | State-space model recurrence and numerical operations. |
| [`cmd/lightllama/telemetry_darwin_cgo.go`](../cmd/lightllama/telemetry_darwin_cgo.go) | Darwin native process/memory telemetry. |
| [`cmd/lightllama/telemetry_darwin_stub.go`](../cmd/lightllama/telemetry_darwin_stub.go) | Darwin portable telemetry fallback. |
| [`cmd/lightllama/terminal_agent.go`](../cmd/lightllama/terminal_agent.go) | Terminal agent tools, workspace grant/revocation, prompts and permission checks. |
| [`cmd/lightllama/terminal_agent_shell_unix.go`](../cmd/lightllama/terminal_agent_shell_unix.go) | Unix shell process execution for the terminal agent. |
| [`cmd/lightllama/terminal_agent_shell_windows.go`](../cmd/lightllama/terminal_agent_shell_windows.go) | Windows shell execution for the terminal agent. |
| [`cmd/lightllama/terminal_agent_task.go`](../cmd/lightllama/terminal_agent_task.go) | Persisted task lifecycle, checkpoint and resume logic. |
| [`cmd/lightllama/think_ux.go`](../cmd/lightllama/think_ux.go) | Thinking stream parsing, budgets and UI handling. |
| [`cmd/lightllama/tokenizer.go`](../cmd/lightllama/tokenizer.go) | Tokenizer/vocabulary and token encoding/decoding. |
| [`cmd/lightllama/top.go`](../cmd/lightllama/top.go) | Interactive resource, cache and inference monitor. |
| [`cmd/lightllama/top_sys_unix.go`](../cmd/lightllama/top_sys_unix.go) | Unix system metrics for top. |
| [`cmd/lightllama/top_sys_windows.go`](../cmd/lightllama/top_sys_windows.go) | Windows system metrics for top. |
| [`cmd/lightllama/top_term_darwin.go`](../cmd/lightllama/top_term_darwin.go) | Darwin terminal support for top. |
| [`cmd/lightllama/top_term_linux.go`](../cmd/lightllama/top_term_linux.go) | Linux terminal support for top. |
| [`cmd/lightllama/top_term_other.go`](../cmd/lightllama/top_term_other.go) | Other-platform terminal fallback. |
| [`cmd/lightllama/top_term_windows.go`](../cmd/lightllama/top_term_windows.go) | Windows terminal support for top. |
| [`cmd/lightllama/update.go`](../cmd/lightllama/update.go) | Binary/source update, deployment and rollback. |
| [`cmd/lightllama/version.go`](../cmd/lightllama/version.go) | Version/build identification. |

## Native engine regressions

| File | Responsibility / test area |
|---|---|
| [`cmd/lightllama/activity_test.go`](../cmd/lightllama/activity_test.go) | Regression coverage: Shared generation/activity snapshots and counters for live status. |
| [`cmd/lightllama/adaptive_ram_cache_test.go`](../cmd/lightllama/adaptive_ram_cache_test.go) | Regression coverage: Adaptive RAM-tier cache policy and budget changes. |
| [`cmd/lightllama/analyze_plan_test.go`](../cmd/lightllama/analyze_plan_test.go) | Regression coverage: Model analysis and fit/planning output without full weight downloads. |
| [`cmd/lightllama/architecture_test.go`](../cmd/lightllama/architecture_test.go) | Regression coverage: GGUF metadata interpretation, model configuration and architecture dispatch. |
| [`cmd/lightllama/backend_test.go`](../cmd/lightllama/backend_test.go) | Regression coverage: Engine/backend selection, feature detection and fallback policy. |
| [`cmd/lightllama/benchmark_test.go`](../cmd/lightllama/benchmark_test.go) | Regression coverage: Cold/warm benchmark runner, reporting and phase statistics. |
| [`cmd/lightllama/cache_disk_test.go`](../cmd/lightllama/cache_disk_test.go) | Regression coverage: Persistent SSD chunk cache and eviction policy. |
| [`cmd/lightllama/cache_victim_test.go`](../cmd/lightllama/cache_victim_test.go) | Regression coverage: cache victim. |
| [`cmd/lightllama/catalog_test.go`](../cmd/lightllama/catalog_test.go) | Regression coverage: Built-in model names, metadata and catalog resolution. |
| [`cmd/lightllama/cdn_fetch_test.go`](../cmd/lightllama/cdn_fetch_test.go) | Regression coverage: cdn fetch. |
| [`cmd/lightllama/cgo_boundary_test.go`](../cmd/lightllama/cgo_boundary_test.go) | Regression coverage: cgo boundary. |
| [`cmd/lightllama/chat_stats_test.go`](../cmd/lightllama/chat_stats_test.go) | Regression coverage: Chat/session speed and timing reports. |
| [`cmd/lightllama/chat_test.go`](../cmd/lightllama/chat_test.go) | Regression coverage: Chat session, argument parsing, REPL and generation dispatch. |
| [`cmd/lightllama/cli_test.go`](../cmd/lightllama/cli_test.go) | Regression coverage: cli. |
| [`cmd/lightllama/coldplan_test.go`](../cmd/lightllama/coldplan_test.go) | Regression coverage: Plan initial fetch and warm-up requirements. |
| [`cmd/lightllama/consensus_test.go`](../cmd/lightllama/consensus_test.go) | Regression coverage: Consensus/verification facilities for model results. |
| [`cmd/lightllama/decode_speed_test.go`](../cmd/lightllama/decode_speed_test.go) | Regression coverage: decode speed. |
| [`cmd/lightllama/deepindex_default_test.go`](../cmd/lightllama/deepindex_default_test.go) | Regression coverage: deepindex default. |
| [`cmd/lightllama/deepindex_test.go`](../cmd/lightllama/deepindex_test.go) | Regression coverage: Deep model-index representation and access. |
| [`cmd/lightllama/deepseek41_test.go`](../cmd/lightllama/deepseek41_test.go) | Regression coverage: Native DeepSeek V4.1 architecture implementation. |
| [`cmd/lightllama/dense_prefill_test.go`](../cmd/lightllama/dense_prefill_test.go) | Regression coverage: dense prefill. |
| [`cmd/lightllama/dequant_test.go`](../cmd/lightllama/dequant_test.go) | Regression coverage: Quantized weight decoding and CPU reference operations. |
| [`cmd/lightllama/distribution_test.go`](../cmd/lightllama/distribution_test.go) | Regression coverage: Distribution/range-fetch execution planning. |
| [`cmd/lightllama/dot_amd64_test.go`](../cmd/lightllama/dot_amd64_test.go) | Regression coverage: amd64 dot-product dispatch and declarations. |
| [`cmd/lightllama/dot_simd_test.go`](../cmd/lightllama/dot_simd_test.go) | Regression coverage: SIMD dot-product selection and wrappers. |
| [`cmd/lightllama/embeddings_test.go`](../cmd/lightllama/embeddings_test.go) | Regression coverage: Embedding model execution and pooling. |
| [`cmd/lightllama/encoder_test.go`](../cmd/lightllama/encoder_test.go) | Regression coverage: Encoder-side inference primitives. |
| [`cmd/lightllama/experiment_test.go`](../cmd/lightllama/experiment_test.go) | Regression coverage: experiment. |
| [`cmd/lightllama/expert_lookahead_test.go`](../cmd/lightllama/expert_lookahead_test.go) | Regression coverage: Speculative expert lookahead and observations. |
| [`cmd/lightllama/fetch_cache_test.go`](../cmd/lightllama/fetch_cache_test.go) | Regression coverage: Cache-aware range acquisition, deduplication and demand/prefetch scheduling. |
| [`cmd/lightllama/fused_quant_test.go`](../cmd/lightllama/fused_quant_test.go) | Regression coverage: fused quant. |
| [`cmd/lightllama/gated_test.go`](../cmd/lightllama/gated_test.go) | Regression coverage: Gated network operations. |
| [`cmd/lightllama/generic_engine_test.go`](../cmd/lightllama/generic_engine_test.go) | Regression coverage: Generic dense/MoE engine path. |
| [`cmd/lightllama/glimmer_test.go`](../cmd/lightllama/glimmer_test.go) | Regression coverage: Native Muse Glimmer architecture path. |
| [`cmd/lightllama/gpu_dispatch_test.go`](../cmd/lightllama/gpu_dispatch_test.go) | Regression coverage: GPU routing, resident-weight policy, batching, reference checks and selftest. |
| [`cmd/lightllama/gpu_reference_test.go`](../cmd/lightllama/gpu_reference_test.go) | Regression coverage: gpu reference. |
| [`cmd/lightllama/hardware_detect_test.go`](../cmd/lightllama/hardware_detect_test.go) | Regression coverage: Host hardware and capability detection. |
| [`cmd/lightllama/hardware_integration_test.go`](../cmd/lightllama/hardware_integration_test.go) | Regression coverage: Connect detected hardware profile to engine/resource configuration. |
| [`cmd/lightllama/header_shard_test.go`](../cmd/lightllama/header_shard_test.go) | Regression coverage: header shard. |
| [`cmd/lightllama/hybrid_test.go`](../cmd/lightllama/hybrid_test.go) | Regression coverage: Hybrid architecture/state processing. |
| [`cmd/lightllama/index_bundle_test.go`](../cmd/lightllama/index_bundle_test.go) | Regression coverage: Load and verify bundled model indexes. |
| [`cmd/lightllama/index_cli_test.go`](../cmd/lightllama/index_cli_test.go) | Regression coverage: Model-index CLI commands. |
| [`cmd/lightllama/index_usage_test.go`](../cmd/lightllama/index_usage_test.go) | Regression coverage: Track index usage and related counters. |
| [`cmd/lightllama/index_wiring_test.go`](../cmd/lightllama/index_wiring_test.go) | Regression coverage: Connect index to loader and inference paths. |
| [`cmd/lightllama/iq_test.go`](../cmd/lightllama/iq_test.go) | Regression coverage: Importance-quantization decode support. |
| [`cmd/lightllama/lmhead_test.go`](../cmd/lightllama/lmhead_test.go) | Regression coverage: Language-model output head/logit computation. |
| [`cmd/lightllama/local_dense_test.go`](../cmd/lightllama/local_dense_test.go) | Regression coverage: local dense. |
| [`cmd/lightllama/m1_qwen4_speed_test.go`](../cmd/lightllama/m1_qwen4_speed_test.go) | Regression coverage: m1 qwen4 speed. |
| [`cmd/lightllama/matvec_fast_test.go`](../cmd/lightllama/matvec_fast_test.go) | Regression coverage: matvec fast. |
| [`cmd/lightllama/metrics_test.go`](../cmd/lightllama/metrics_test.go) | Regression coverage: Validation and metrics harness. |
| [`cmd/lightllama/mlpredictor_test.go`](../cmd/lightllama/mlpredictor_test.go) | Regression coverage: Online ML expert-route predictor and retention. |
| [`cmd/lightllama/mlx_test.go`](../cmd/lightllama/mlx_test.go) | Regression coverage: MLX backend integration and detection. |
| [`cmd/lightllama/model_store_test.go`](../cmd/lightllama/model_store_test.go) | Regression coverage: Installed model registration and storage. |
| [`cmd/lightllama/modelindex_test.go`](../cmd/lightllama/modelindex_test.go) | Regression coverage: Persistent tensor/expert byte-range index. |
| [`cmd/lightllama/moe_forward_test.go`](../cmd/lightllama/moe_forward_test.go) | Regression coverage: MoE routing, expert acquisition and forward/FFN execution. |
| [`cmd/lightllama/moe_speed_test.go`](../cmd/lightllama/moe_speed_test.go) | Regression coverage: moe speed. |
| [`cmd/lightllama/part5_test.go`](../cmd/lightllama/part5_test.go) | Regression coverage: part5. |
| [`cmd/lightllama/perf_report_test.go`](../cmd/lightllama/perf_report_test.go) | Regression coverage: Per-turn diagnostic counters and formatted performance report. |
| [`cmd/lightllama/predictor_test.go`](../cmd/lightllama/predictor_test.go) | Regression coverage: Base expert prediction facilities. |
| [`cmd/lightllama/prewarm_test.go`](../cmd/lightllama/prewarm_test.go) | Regression coverage: Warm cache through explicit prefetch. |
| [`cmd/lightllama/progress_ux_test.go`](../cmd/lightllama/progress_ux_test.go) | Regression coverage: Live terminal progress and rendering. |
| [`cmd/lightllama/ps_stop_test.go`](../cmd/lightllama/ps_stop_test.go) | Regression coverage: Running process/session listing and stop commands. |
| [`cmd/lightllama/qmatvec_test.go`](../cmd/lightllama/qmatvec_test.go) | Regression coverage: Quantized matrix-vector primitives. |
| [`cmd/lightllama/qwen4_prefill_test.go`](../cmd/lightllama/qwen4_prefill_test.go) | Regression coverage: qwen4 prefill. |
| [`cmd/lightllama/qwen4exp_test.go`](../cmd/lightllama/qwen4exp_test.go) | Regression coverage: Native Qwen4 experimental architecture (attention, SSM, PLE and MoE). |
| [`cmd/lightllama/range_exact_test.go`](../cmd/lightllama/range_exact_test.go) | Regression coverage: range exact. |
| [`cmd/lightllama/resource_coordinator_test.go`](../cmd/lightllama/resource_coordinator_test.go) | Regression coverage: Coordinate memory budgets, pressure and admission. |
| [`cmd/lightllama/serve_audit_test.go`](../cmd/lightllama/serve_audit_test.go) | Regression coverage: serve audit. |
| [`cmd/lightllama/serve_daemon_test.go`](../cmd/lightllama/serve_daemon_test.go) | Regression coverage: Server daemon lifecycle. |
| [`cmd/lightllama/serve_keepalive_test.go`](../cmd/lightllama/serve_keepalive_test.go) | Regression coverage: serve keepalive. |
| [`cmd/lightllama/serve_security_test.go`](../cmd/lightllama/serve_security_test.go) | Regression coverage: Server access and security policy. |
| [`cmd/lightllama/serve_test.go`](../cmd/lightllama/serve_test.go) | Regression coverage: HTTP API service and endpoint integration. |
| [`cmd/lightllama/serve_toolcall_test.go`](../cmd/lightllama/serve_toolcall_test.go) | Regression coverage: serve toolcall. |
| [`cmd/lightllama/shard_test.go`](../cmd/lightllama/shard_test.go) | Regression coverage: GGUF shard ingestion and addressing. |
| [`cmd/lightllama/speed_test.go`](../cmd/lightllama/speed_test.go) | Regression coverage: Performance profiles and speed options. |
| [`cmd/lightllama/ssm_row_fusion_test.go`](../cmd/lightllama/ssm_row_fusion_test.go) | Regression coverage: ssm row fusion. |
| [`cmd/lightllama/ssm_test.go`](../cmd/lightllama/ssm_test.go) | Regression coverage: State-space model recurrence and numerical operations. |
| [`cmd/lightllama/terminal_agent_task_test.go`](../cmd/lightllama/terminal_agent_task_test.go) | Regression coverage: Persisted task lifecycle, checkpoint and resume logic. |
| [`cmd/lightllama/terminal_agent_test.go`](../cmd/lightllama/terminal_agent_test.go) | Regression coverage: Terminal agent tools, workspace grant/revocation, prompts and permission checks. |
| [`cmd/lightllama/think_ux_test.go`](../cmd/lightllama/think_ux_test.go) | Regression coverage: Thinking stream parsing, budgets and UI handling. |
| [`cmd/lightllama/tokenizer_test.go`](../cmd/lightllama/tokenizer_test.go) | Regression coverage: Tokenizer/vocabulary and token encoding/decoding. |
| [`cmd/lightllama/top_test.go`](../cmd/lightllama/top_test.go) | Regression coverage: Interactive resource, cache and inference monitor. |
| [`cmd/lightllama/update_test.go`](../cmd/lightllama/update_test.go) | Regression coverage: Binary/source update, deployment and rollback. |
| [`cmd/lightllama/verifier_index_test.go`](../cmd/lightllama/verifier_index_test.go) | Regression coverage: verifier index. |

## Tool protocol

| File | Responsibility / test area |
|---|---|
| [`cmd/lightllama/toolcall/extract.go`](../cmd/lightllama/toolcall/extract.go) | Extract tool call representations from model output. |
| [`cmd/lightllama/toolcall/fuzz_test.go`](../cmd/lightllama/toolcall/fuzz_test.go) | Regression coverage: toolcall / fuzz. |
| [`cmd/lightllama/toolcall/pythonic.go`](../cmd/lightllama/toolcall/pythonic.go) | Parse Python-like tool calls. |
| [`cmd/lightllama/toolcall/repair.go`](../cmd/lightllama/toolcall/repair.go) | Repair/normalize malformed tool call output. |
| [`cmd/lightllama/toolcall/toolcall.go`](../cmd/lightllama/toolcall/toolcall.go) | Tool protocol data structures and parsing. |
| [`cmd/lightllama/toolcall/toolcall_test.go`](../cmd/lightllama/toolcall/toolcall_test.go) | Regression coverage: Tool protocol data structures and parsing. |
| [`cmd/lightllama/toolcall/validate.go`](../cmd/lightllama/toolcall/validate.go) | Tool schema/argument validation. |

## GPU and low-level support

| File | Responsibility / test area |
|---|---|
| [`internal/gpu/gpu.go`](../internal/gpu/gpu.go) | GPU abstraction, types, capabilities and dispatch interfaces. |
| [`internal/gpu/gpu_cuda_linux.go`](../internal/gpu/gpu_cuda_linux.go) | CUDA backend for Linux builds. |
| [`internal/gpu/gpu_cuda_stub.go`](../internal/gpu/gpu_cuda_stub.go) | CUDA unavailable/portable stub. |
| [`internal/gpu/gpu_metal_darwin.go`](../internal/gpu/gpu_metal_darwin.go) | Darwin cgo binding, embedded MSL compile and runtime dispatch selection. |
| [`internal/gpu/gpu_metal_stub.go`](../internal/gpu/gpu_metal_stub.go) | Metal unavailable/portable stub. |
| [`internal/gpu/gpu_resident_test.go`](../internal/gpu/gpu_resident_test.go) | Regression coverage: gpu resident. |
| [`internal/gpu/gpu_test.go`](../internal/gpu/gpu_test.go) | Regression coverage: gpu. |
| [`internal/gpu/gpu_vulkan_linux.go`](../internal/gpu/gpu_vulkan_linux.go) | Vulkan backend for Linux builds. |
| [`internal/gpu/gpu_vulkan_stub.go`](../internal/gpu/gpu_vulkan_stub.go) | Vulkan unavailable/portable stub. |
| [`internal/gpu/iq_test.go`](../internal/gpu/iq_test.go) | Regression coverage: Importance-quantization decode support. |
| [`internal/gpu/metal_host.h`](../internal/gpu/metal_host.h) | C ABI for native Metal host functions. |
| [`internal/gpu/metal_host_darwin.m`](../internal/gpu/metal_host_darwin.m) | Objective-C pipelines, buffers, command encoding, resident cache and timing. |
| [`internal/gpu/reference.go`](../internal/gpu/reference.go) | CPU reference functions for GPU operations and numerical comparisons. |
| [`internal/gpu/shaders.go`](../internal/gpu/shaders.go) | Embed and expose backend shader sources. |
| [`internal/gpu/shaders/cuda/kernels.cu`](../internal/gpu/shaders/cuda/kernels.cu) | CUDA numerical kernels. |
| [`internal/gpu/shaders/metal/kernels.metal`](../internal/gpu/shaders/metal/kernels.metal) | Metal numerical kernels, quantization decode, SIMD and fused operations. |
| [`internal/gpu/shaders/vulkan/kernels.comp`](../internal/gpu/shaders/vulkan/kernels.comp) | Vulkan compute shader. |
| [`internal/hostmetrics/mach_darwin.go`](../internal/hostmetrics/mach_darwin.go) | macOS Mach host metrics. |
| [`internal/iqgrid/grids.go`](../internal/iqgrid/grids.go) | Shared IQ quantization lookup grids. |

## Scripts and Python tests

| File | Responsibility / test area |
|---|---|
| [`scripts/bench-headline.py`](../scripts/bench-headline.py) | Benchmark headline extraction/reporting. |
| [`scripts/demo-16gb.sh`](../scripts/demo-16gb.sh) | 16 GiB demo commands. |
| [`scripts/gen-metal-iq.py`](../scripts/gen-metal-iq.py) | Generate Metal IQ lookup tables from the shared codebooks. |
| [`scripts/m1-perf-sweep.sh`](../scripts/m1-perf-sweep.sh) | M1 parameter and performance sweep. |
| [`scripts/m1-verify.sh`](../scripts/m1-verify.sh) | M1 validation harness. |
| [`scripts/metal-m1.sh`](../scripts/metal-m1.sh) | Native Metal build/test workflow for M1. |
| [`scripts/metal-syntax-check.sh`](../scripts/metal-syntax-check.sh) | Mock-header Metal Objective-C host syntax validation. |
| [`scripts/mlx-m1.sh`](../scripts/mlx-m1.sh) | MLX setup/validation on M1. |
| [`scripts/test-install-backend.sh`](../scripts/test-install-backend.sh) | Installer backend-selection checks. |
| [`tests/test_lightllama.py`](../tests/test_lightllama.py) | Python-side regression tests. |

## Index data

| File | Responsibility / test area |
|---|---|
| [`indices/README.md`](../indices/README.md) | Bundled index formats and verification. |
| [`indices/SHA256SUMS`](../indices/SHA256SUMS) | Bundled index checksum list. |
| [`indices/deepseek-v4.1-flash.index.json.gz.b64`](../indices/deepseek-v4.1-flash.index.json.gz.b64) | Compressed, base64-encoded model-index bundle for deepseek-v4.1-flash. |
| [`indices/manifest.json`](../indices/manifest.json) | Bundled model index manifest. |
| [`indices/muse-glimmer-30b.index.json.gz.b64`](../indices/muse-glimmer-30b.index.json.gz.b64) | Compressed, base64-encoded model-index bundle for muse-glimmer-30b. |
| [`indices/qwen4-35b-a3b.index.json.gz.b64`](../indices/qwen4-35b-a3b.index.json.gz.b64) | Compressed, base64-encoded model-index bundle for qwen4-35b-a3b. |

## Documentation

| File | Responsibility / test area |
|---|---|
| [`docs/agent.md`](../docs/agent.md) | Terminal agent permissions, workflow and tools. |
| [`docs/benchmark.md`](../docs/benchmark.md) | Historical measurements and reproducible benchmark protocol. |
| [`docs/colibri-analysis.md`](../docs/colibri-analysis.md) | Prior comparison with Colibri architecture. |
| [`docs/comparative.md`](../docs/comparative.md) | Comparative measurements and caveats. |
| [`docs/current-status.md`](../docs/current-status.md) | Current measured evidence, validation gates, bottlenecks and roadmap. |
| [`docs/distribution-architecture.md`](../docs/distribution-architecture.md) | Range-streaming and storage architecture. |
| [`docs/dsh.md`](../docs/dsh.md) | Connect DSH to the local daemon. |
| [`docs/experiments.md`](../docs/experiments.md) | Hypotheses, experiments and validation protocol. |
| [`docs/gpu-design.md`](../docs/gpu-design.md) | GPU abstraction and backend roadmap. |
| [`docs/hardware-adaptive-models.md`](../docs/hardware-adaptive-models.md) | Hardware detection and adaptive cache policy. |
| [`docs/lightllama-2.0-plan.md`](../docs/lightllama-2.0-plan.md) | Technical audit and engineering plan. |
| [`docs/m1-metal-performance.md`](../docs/m1-metal-performance.md) | M1 Metal and memory fast-path notes. |
| [`docs/m1-performance-report.md`](../docs/m1-performance-report.md) | Meaning and interpretation of performance report counters. |
| [`docs/m1-qwen4-optimization.md`](../docs/m1-qwen4-optimization.md) | Qwen4 optimization strategy and M1 checks. |
| [`docs/mac-m1-update-test.md`](../docs/mac-m1-update-test.md) | Update, install and model-validation steps on Mac. |
| [`docs/metal-m1.md`](../docs/metal-m1.md) | Metal numerical validation and experimental SIMD options. |
| [`docs/metrics.md`](../docs/metrics.md) | Validation harness and metric interpretation. |
| [`docs/ml-predictor.md`](../docs/ml-predictor.md) | Learning predictor design and evaluation. |
| [`docs/model-index-deep.md`](../docs/model-index-deep.md) | Deep index schema and policy. |
| [`docs/model-index.md`](../docs/model-index.md) | Persistent range index and storage design. |
| [`docs/native-engine.md`](../docs/native-engine.md) | Native engine architecture and implementation status. |
| [`docs/progress-ux.md`](../docs/progress-ux.md) | Progress and terminal UX design. |
| [`docs/qwen4-active-params.md`](../docs/qwen4-active-params.md) | Active parameter/byte accounting for Qwen4. |
| [`docs/qwen4-agent-latency.md`](../docs/qwen4-agent-latency.md) | Historical agent latency and streaming troubleshooting. |
| [`docs/release.md`](../docs/release.md) | Release/version/build process. |
| [`docs/source-map.md`](../docs/source-map.md) | This file-by-file reference. |

