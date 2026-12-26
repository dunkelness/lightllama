#!/bin/sh
# Metal dispatch gate on Apple Silicon (M1 16 GB) — docs/metal-m1.md.
#
# Status until this script passes on the M1 and its output is
# recorded: Metal execution is NOT proven. The engine dispatches
# resident quantized matvec only on explicit LIGHTLLAMA_BACKEND=metal
# in a CGO_ENABLED=1 -tags lightllama_metal build; auto stays CPU.
#
# Usage:
#   sh scripts/metal-m1.sh          # print the plan, run nothing
#   sh scripts/metal-m1.sh --check  # build + doctor + gpu-selftest + go test gate
#   sh scripts/metal-m1.sh --run    # --check + greedy CPU-vs-Metal token identity
# Env: METAL_MODEL (default qwen2.5:0.5b), METAL_PROMPT.
set -eu
cd "$(dirname "$0")/.."
MODE="${1:-plan}"
MODEL="${METAL_MODEL:-qwen2.5:0.5b}"
PROMPT="${METAL_PROMPT:-Escribe hello world en Python. Solo el código.}"

step() { printf '\n== %s ==\n' "$*"; }
run() { printf '+ %s\n' "$*"; "$@"; }

if [ "$MODE" = "plan" ]; then
  sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
  echo "Plan only. Re-run with --check or --run on the M1. Full protocol: docs/metal-m1.md"
  exit 0
fi
case "$MODE" in --check|--run) ;; *) echo "usage: $0 [--check|--run]" >&2; exit 2;; esac

step "1. Platform (must be darwin/arm64, Go, Command Line Tools)"
run uname -a
if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "ERROR: Metal gate needs Apple Silicon (darwin/arm64); this is $(uname -s)/$(uname -m)." >&2
  echo "Here you can still run: ./lightllama gpu-selftest cpu  (reference only, no GPU claim)" >&2
  exit 1
fi
run sysctl -n machdep.cpu.brand_string hw.memsize
command -v go >/dev/null 2>&1 || { echo "ERROR: go not found (need Go 1.23+)." >&2; exit 1; }
run go version
run xcode-select -p

step "2. Build Metal variant (separate binary; release stays CGO_ENABLED=0)"
run env CGO_ENABLED=1 go build -tags lightllama_metal -o lightllama-metal ./cmd/lightllama

step "3. Doctor must arm opt-in dispatch (route=metal, compiled=[metal])"
LIGHTLLAMA_BACKEND=metal ./lightllama-metal doctor | tee /tmp/ll-doctor.txt | grep '^gpu='
grep -q 'route=metal' /tmp/ll-doctor.txt || {
  echo "ERROR: route is not metal; the gpu= note above names the exact reason." >&2; exit 1; }

step "4. Per-op gate vs CPU reference (incl. resident upload/reuse/close)"
run ./lightllama-metal gpu-selftest metal

step "5. Same gate as Go test (must PASS, not SKIP)"
CGO_ENABLED=1 go test -tags lightllama_metal ./internal/gpu/ \
  -run TestNativeOpsVsReferenceHardwareGate -v 2>&1 | tee /tmp/ll-gpu-test.txt
grep -q -- '--- PASS: TestNativeOpsVsReferenceHardwareGate' /tmp/ll-gpu-test.txt || {
  echo "ERROR: hardware gate test did not PASS (SKIP means no usable device)." >&2; exit 1; }

if [ "$MODE" = "--check" ]; then
  echo
  echo "metal-m1 --check: PASS (ops match CPU reference on this GPU)."
  echo "Next: sh scripts/metal-m1.sh --run  (greedy token identity + dispatch stats)"
  exit 0
fi

step "6. Greedy token identity: $MODEL CPU vs Metal (temp=0, seed=1, 32 tokens)"
run ./lightllama-metal pull "$MODEL"
export LIGHTLLAMA_TEMP=0 LIGHTLLAMA_SEED=1 LIGHTLLAMA_MAX_NEW=32 LIGHTLLAMA_GPU_STATS=1
LIGHTLLAMA_BACKEND=cpu ./lightllama-metal run "$MODEL" "$PROMPT" \
  > /tmp/ll-cpu.txt 2> /tmp/ll-cpu.err
LIGHTLLAMA_BACKEND=metal ./lightllama-metal run "$MODEL" "$PROMPT" \
  > /tmp/ll-metal.txt 2> /tmp/ll-metal.err
echo "--- dispatch stats (metal run) ---"
grep '^gpu-dispatch:' /tmp/ll-metal.err || {
  echo "ERROR: no gpu-dispatch stats; dispatch was not armed." >&2; exit 1; }
grep -Eq 'dispatched=[1-9]' /tmp/ll-metal.err || {
  echo "ERROR: dispatched=0; nothing ran on GPU (see fallback counters)." >&2; exit 1; }
if ! diff /tmp/ll-cpu.txt /tmp/ll-metal.txt; then
  echo "ERROR: greedy output differs CPU vs Metal (numeric-tolerance gate)." >&2
  echo "Paste /tmp/ll-cpu.txt, /tmp/ll-metal.txt and the stats line before tuning." >&2
  exit 1
fi
echo "metal-m1 --run: PASS (identical greedy output, dispatched>0)."
echo "Record benchmark + RSS in docs/benchmark.md before any speed claim:"
echo "  /usr/bin/time -l env LIGHTLLAMA_BACKEND=metal ./lightllama-metal benchmark $MODEL --mode warm --repeat 3 --max-new 32 --markdown"
