#!/bin/sh
set -eu
# LightLlama installer: no git/Go/Python required when a release asset exists.
# Override: LIGHTLLAMA_VERSION=v1.9.0 LIGHTLLAMA_INSTALL_DIR=$HOME/.local/bin
#           LIGHTLLAMA_DOWNLOAD_BASE=https://.../releases/download/v1.9.0
OS=$(uname -s); ARCH=$(uname -m)
case "$OS" in Darwin) OS=darwin;; Linux) OS=linux;; *) echo "Unsupported OS: $OS (Windows: use install.ps1)"; exit 1;; esac
case "$ARCH" in arm64|aarch64) ARCH=arm64;; x86_64|amd64) ARCH=amd64;; *) echo "Unsupported arch: $ARCH"; exit 1;; esac
VERSION="${LIGHTLLAMA_VERSION:-v1.9.0}"
BASE="${LIGHTLLAMA_DOWNLOAD_BASE:-https://github.com/dunkelness/lightllama/releases/download/$VERSION}"
DIR="${LIGHTLLAMA_INSTALL_DIR:-$HOME/.local/bin}"
ASSET="lightllama_${VERSION}_${OS}_${ARCH}.tar.gz"
mkdir -p "$DIR"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
echo "Downloading $BASE/$ASSET"
if ! curl -fL "$BASE/$ASSET" -o "$TMP/$ASSET"; then
  echo "Release asset not available yet. Developer fallback: git clone https://github.com/dunkelness/lightllama.git && cd lightllama && make build"
  exit 1
fi
if curl -fsL "$BASE/checksums.txt" -o "$TMP/checksums.txt"; then
  (cd "$TMP" && (sha256sum -c checksums.txt 2>/dev/null || shasum -a 256 -c checksums.txt) ) || { echo "Checksum verification failed"; exit 1; }
fi
tar -xzf "$TMP/$ASSET" -C "$TMP"
install -m 0755 "$TMP/lightllama" "$DIR/lightllama"
case ":$PATH:" in *":$DIR:"*) ;; *) echo "Add to PATH: export PATH=\"$DIR:\$PATH\"  (then reopen terminal)";; esac
"$DIR/lightllama" doctor || true
echo "Next: lightllama search qwen3"
echo "      lightllama run qwen2.5:0.5b \"Hola en una frase\""
echo "      lightllama serve"
