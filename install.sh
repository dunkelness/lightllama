#!/bin/sh
set -eu
REPO_URL="https://github.com/dunkelness/lightllama.git"
DIR="${LIGHTLLAMA_DIR:-lightllama}"
if [ -d "$DIR/.git" ]; then
  cd "$DIR" && git pull --ff-only
else
  git clone "$REPO_URL" "$DIR" && cd "$DIR"
fi
chmod +x lightllama.py
if command -v go >/dev/null 2>&1; then go build -trimpath -ldflags="-s -w" -o lightllama ./cmd/lightllama; fi
echo "LightLlama installed in $(pwd)"
echo "Try: ./lightllama list --remote"
./lightllama list --remote || python3 lightllama.py list --remote
