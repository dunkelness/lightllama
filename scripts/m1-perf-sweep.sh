#!/bin/sh
# Short diagnostic only; use repeat >=4 for medians.
set -eu
MODEL="${1:-qwen4:35b-a3b}"
TOKENS="${2:-16}"
LL="${LIGHTLLAMA_BIN:-lightllama}"
bench() {
    "$LL" benchmark "$MODEL" --mode warm --repeat 1 --max-new "$TOKENS" "$@"
}
"$LL" gpu-selftest metal
bench --env LIGHTLLAMA_BACKEND=cpu
bench --env LIGHTLLAMA_BACKEND=metal --env LIGHTLLAMA_GPU_STATS=1
bench --env LIGHTLLAMA_BACKEND=metal --env LIGHTLLAMA_GPU_STATS=1 --env LIGHTLLAMA_METAL_FUSION=0
bench --env LIGHTLLAMA_BACKEND=metal --env LIGHTLLAMA_GPU_STATS=1 --env LIGHTLLAMA_METAL_HEAD_BATCH=0
echo "Review warm CDN bytes, decode rate, peak RSS, GPU counters; rerun the winner with --repeat 4."
