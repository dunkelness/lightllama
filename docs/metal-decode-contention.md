# Decode contention and mixed resident/demand expert groups

The M1 report at 1.50 tok/s had 29.606 s GPU device time and 80.877 s
sum of GPU calls, compared with 30.433 s and 55.513 s in the earlier
2.30 tok/s run. Summed call durations include concurrency/queue wait
and are not elapsed critical-path time. CDN demand was also higher
(93 expert misses vs 31), so not a controlled shared-weights comparison.

New metrics separate command backend lock wait from maintenance lock
wait. Both are summed durations, not utilization or wall time.
moe_join_tries, moe_join_groups, moe_join_wait_sum_s show attempts at
combining a mostly resident route with up to two freshly fetched siblings.
The exact group's outputs are returned in router order. Shape/quant
mismatches and upload/refusal/verification failures retain exact fallback.
A bounded per-dispatcher feedback controller pauses costly joins and
periodically probes again. Disable via LIGHTLLAMA_METAL_MOE_JOIN_READY=0,
or set LIGHTLLAMA_METAL_MOE_JOIN_US=0 for nonblocking joining.

Benchmark both cache modes with identical prompt, max_new, greedy
sampling, and multiple warm repeats; test the agent's separate long
prefill and tool-writing path. No quantization or layer skipping.
