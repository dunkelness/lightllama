#!/bin/sh
# MLX on Apple Silicon (M1 16 GB) — checklist + one-command proof.
#
# Status until this script is run on the M1 and its output recorded in
# docs/benchmark.md: MLX end-to-end is NOT proven. Command building and
# detection are unit-tested on Linux; Metal generation is not.
#
# Checklist (what --run does, in order):
#   [ ] 1. Confirm darwin/arm64 and an arm64 python3 (not Rosetta x86_64).
#   [ ] 2. Create/reuse venv ~/.lightllama/mlx-venv, pip install mlx-lm.
#   [ ] 3. lightllama doctor with LIGHTLLAMA_MLX_BIN set: mlx=detected.
#   [ ] 4. Timed MLX generation: lightllama mlx qwen2.5:0.5b (alias ->
#          mlx-community/Qwen2.5-0.5B-Instruct-4bit; mlx-lm downloads
#          the whole MLX model on first use — no GGUF, no CDN streaming).
#          /usr/bin/time -l records wall + maximum resident set size.
#   [ ] 5. Repeat the same prompt warm (model cached by mlx-lm) so cold
#          download and warm generation are never mixed.
#   [ ] 6. Native comparison on the same machine:
#          lightllama benchmark qwen2.5:0.5b --mode warm --repeat 3
#   [ ] 7. Paste both outputs into docs/benchmark.md (machine, macOS,
#          mlx-lm version, TTFT/tok-s/RSS) before any speed claim.
#
# Usage:
#   sh scripts/mlx-m1.sh           # print this plan, run nothing
#   sh scripts/mlx-m1.sh --check   # doctor + platform checks only
#   sh scripts/mlx-m1.sh --run     # execute the checklist
# Env: LIGHTLLAMA_BIN (default ./lightllama, else lightllama on PATH),
#      MLX_VENV (default ~/.lightllama/mlx-venv),
#      MLX_PROMPT (default "Hola en una frase").
set -eu

MODE="${1:-plan}"
BIN="${LIGHTLLAMA_BIN:-}"
if [ -z "$BIN" ]; then
  if [ -x ./lightllama ]; then BIN=./lightllama;
  elif command -v lightllama >/dev/null 2>&1; then BIN=lightllama;
  else BIN=./lightllama; fi
fi
VENV="${MLX_VENV:-$HOME/.lightllama/mlx-venv}"
PROMPT="${MLX_PROMPT:-Hola en una frase}"

step() { printf '\n== %s ==\n' "$*"; }
run() { printf '+ %s\n' "$*"; "$@"; }

if [ "$MODE" = "plan" ]; then
  sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'
  echo "Plan only. Re-run with --check or --run on the M1."
  exit 0
fi
case "$MODE" in --check|--run) ;; *) echo "usage: $0 [--check|--run]" >&2; exit 2;; esac

step "1. Platform (must be darwin/arm64, arm64 python3)"
run uname -a
if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "ERROR: MLX needs Apple Silicon (darwin/arm64); this is $(uname -s)/$(uname -m)." >&2
  echo "Native route here: $BIN doctor ; $BIN benchmark qwen2.5:0.5b --mode warm" >&2
  exit 1
fi
run sysctl -n machdep.cpu.brand_string hw.memsize
command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not found (install arm64 Python 3.10+)." >&2; exit 1; }
PYARCH="$(python3 -c 'import platform; print(platform.machine())')"
echo "python3 arch: $PYARCH ($(python3 --version 2>&1))"
if [ "$PYARCH" != "arm64" ]; then
  echo "ERROR: python3 is $PYARCH (Rosetta); mlx-lm needs native arm64 Python." >&2
  exit 1
fi
[ -x "$BIN" ] || command -v "$BIN" >/dev/null 2>&1 || {
  echo "ERROR: lightllama binary not found at $BIN (build: make build, or set LIGHTLLAMA_BIN)." >&2; exit 1; }
run "$BIN" version

if [ "$MODE" = "--check" ]; then
  step "doctor (mlx= line is the signal)"
  if [ -x "$VENV/bin/mlx_lm.generate" ]; then
    LIGHTLLAMA_MLX_BIN="$VENV/bin/mlx_lm.generate" run "$BIN" doctor
  else
    run "$BIN" doctor
    echo "mlx-lm not installed yet in $VENV — run: sh $0 --run"
  fi
  exit 0
fi

step "2. venv + mlx-lm ($VENV)"
if [ ! -x "$VENV/bin/python" ]; then
  run python3 -m venv "$VENV"
fi
run "$VENV/bin/python" -m pip install --upgrade pip mlx-lm
run "$VENV/bin/python" -c 'import mlx.core as mx, importlib.metadata as m; print("mlx", m.version("mlx"), "mlx-lm", m.version("mlx-lm"), "device", mx.default_device())'
export LIGHTLLAMA_MLX_BIN="$VENV/bin/mlx_lm.generate"

step "3. doctor with MLX wired (expect mlx=detected)"
run "$BIN" doctor

step "4. MLX generation, first run (includes mlx-lm model download)"
/usr/bin/time -l "$BIN" mlx qwen2.5:0.5b "$PROMPT"

step "5. MLX generation, warm repeat (model cached)"
/usr/bin/time -l "$BIN" mlx qwen2.5:0.5b "$PROMPT"

step "6. Native benchmark, same machine (warm cache, 3 repeats)"
run "$BIN" benchmark qwen2.5:0.5b --mode warm --repeat 3 --max-new 16 --markdown

step "7. Record it"
cat <<'EOF'
Paste into docs/benchmark.md + README table: date, Mac model/RAM,
macOS, mlx/mlx-lm versions, both /usr/bin/time -l outputs (wall,
maximum resident set size), the native benchmark table, and the exact
prompt. Until then MLX stays "not yet proven on M1" — no speed claim.
EOF
