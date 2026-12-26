#!/bin/sh
# The one demo: a 21.27 GB MoE (qwen4:35b-a3b) generating natively on a
# 16 GB machine (e.g. Mac mini M1) without downloading the model whole.
# RAM holds context/KV/operations; weights/experts come from CDN/SSD cache.
#
#   sh scripts/demo-16gb.sh            # dry-run: print every command, run none
#   sh scripts/demo-16gb.sh --run      # do it (first run is CDN-bound, slow;
#                                      #  prewarm + SSD cache make repeats fast)
# Overrides: MODEL=... PROMPT=... MAX_NEW=16 MEM_LIMIT_MB=4096 PREWARM_MAX=2GB
set -eu
MODEL="${MODEL:-qwen4:35b-a3b}"
PROMPT="${PROMPT:-hello}"
MAX_NEW="${MAX_NEW:-16}"
MEM_LIMIT_MB="${MEM_LIMIT_MB:-4096}"
PREWARM_MAX="${PREWARM_MAX:-2GB}"
BIN="${LIGHTLLAMA_BIN:-lightllama}"
RUN=0
[ "${1:-}" = "--run" ] && RUN=1

step() { printf '\n$ %s\n' "$*"; if [ "$RUN" = 1 ]; then "$@"; fi; }

echo "LightLlama 16 GB demo — model $MODEL, prompt '$PROMPT', max_new $MAX_NEW"
echo "Expectation, stated honestly: first token cold is bounded by CDN fetch"
echo "of the trunk + first routed experts and can take minutes on a slow link."
echo "What this demo proves is generation + peak RSS + bytes fetched, measured"
echo "below by /usr/bin/time and du — not chat speed. No figure is pre-printed."

step "$BIN" doctor
step "$BIN" analyze "$MODEL"          # headers only; fit verdict for 16 GB
step "$BIN" pull "$MODEL"             # maps CDN headers, downloads no weights
step "$BIN" prewarm "$MODEL" --dry-run
step "$BIN" prewarm "$MODEL" --max-bytes "$PREWARM_MAX"   # resumable; rerun to continue

echo
echo "$ LIGHTLLAMA_RAW_PROMPT=1 LIGHTLLAMA_TEMP=0 LIGHTLLAMA_SEED=42 \\"
echo "  LIGHTLLAMA_MAX_NEW=$MAX_NEW LIGHTLLAMA_MEM_LIMIT_MB=$MEM_LIMIT_MB \\"
echo "  /usr/bin/time $BIN native-run $MODEL \"$PROMPT\""
if [ "$RUN" = 1 ]; then
  # GNU time: -v (Maximum resident set size, KB). BSD/macOS: -l (bytes).
  if /usr/bin/time -v true 2>/dev/null; then TIMEFLAG=-v; else TIMEFLAG=-l; fi
  LIGHTLLAMA_RAW_PROMPT=1 LIGHTLLAMA_TEMP=0 LIGHTLLAMA_SEED=42 \
  LIGHTLLAMA_MAX_NEW="$MAX_NEW" LIGHTLLAMA_MEM_LIMIT_MB="$MEM_LIMIT_MB" \
    /usr/bin/time "$TIMEFLAG" "$BIN" native-run "$MODEL" "$PROMPT"
  echo
  echo "SSD cache actually used (vs 21.27 GB model):"
  du -sh "${LIGHTLLAMA_HOME:-$HOME/.lightllama}" 2>/dev/null || true
  df -h . | tail -1
else
  echo
  echo "DRY-RUN: nothing executed. Re-run with --run on the 16 GB machine."
  echo "Record for docs/benchmark.md: wall time, peak RSS, du of the cache,"
  echo "exact output text, machine/OS, link speed, cold vs prewarmed."
fi
