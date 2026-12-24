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
echo "LightLlama installed in $(pwd)"
echo "Try: python3 lightllama.py list --remote"
python3 lightllama.py list --remote
