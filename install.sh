#!/bin/sh
# LightLlama installer (macOS/Linux). No git/Go needed when a GitHub
# Release asset exists. Routes, in order:
#   1. LIGHTLLAMA_ZIP=/path/lightllama-binaries.zip  (local zip)
#      LIGHTLLAMA_BINARY=/path/lightllama-<os>-<arch> (local binary)
#   2. Release archive lightllama_<version>_<os>_<arch>.tar.gz
#   3. Release raw binary lightllama-<os>-<arch> (older-style release)
#   4. Source build: this checkout if run inside the repo, else
#      git clone + go build (needs git+Go; LIGHTLLAMA_NO_SOURCE=1 skips)
# Overrides: LIGHTLLAMA_VERSION=v1.9.0 LIGHTLLAMA_INSTALL_DIR=$HOME/.local/bin
#            LIGHTLLAMA_DOWNLOAD_BASE=https://.../releases/download/v1.9.0
# Checksums are fail-closed for zip/release routes (missing checksums.txt
# or missing entry = refuse); LIGHTLLAMA_ALLOW_UNVERIFIED=1 overrides.
# Optional authenticity: LIGHTLLAMA_MINISIGN_PUBKEY=<public key from README>
# requires checksums.txt.minisig + the minisign binary and verifies it.
# Binaries are not Apple code-signed/notarised (Gatekeeper note at end).
set -eu
OS=$(uname -s); ARCH=$(uname -m)
case "$OS" in Darwin) OS=darwin;; Linux) OS=linux;; *) echo "Unsupported OS: $OS (Windows: use install.ps1/install.bat)" >&2; exit 1;; esac
case "$ARCH" in arm64|aarch64) ARCH=arm64;; x86_64|amd64) ARCH=amd64;; *) echo "Unsupported arch: $ARCH (build from source: git clone https://github.com/dunkelness/lightllama.git && cd lightllama && make build)" >&2; exit 1;; esac
VERSION="${LIGHTLLAMA_VERSION:-v1.9.0}"
case "$VERSION" in [0-9]*) VERSION="v$VERSION";; esac
BASE="${LIGHTLLAMA_DOWNLOAD_BASE:-https://github.com/dunkelness/lightllama/releases/download/$VERSION}"
DIR="${LIGHTLLAMA_INSTALL_DIR:-$HOME/.local/bin}"
ASSET="lightllama_${VERSION}_${OS}_${ARCH}.tar.gz"
RAW="lightllama-${OS}-${ARCH}"
mkdir -p "$DIR"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT INT TERM

fetch() { # fetch URL DEST -> 0 on success
  if command -v curl >/dev/null 2>&1; then curl -fL --retry 2 -o "$2" "$1" 2>/dev/null
  elif command -v wget >/dev/null 2>&1; then wget -q -O "$2" "$1"
  else echo "Need curl or wget to download; or set LIGHTLLAMA_ZIP=/path/to/lightllama-binaries.zip" >&2; return 1; fi
}
verify() { # verify FILE CHECKSUMS_FILE BASENAME ; fail-closed
  if [ ! -f "$2" ]; then
    [ "${LIGHTLLAMA_ALLOW_UNVERIFIED:-}" = "1" ] && { echo "WARNING: no checksums.txt; installing $3 UNVERIFIED (LIGHTLLAMA_ALLOW_UNVERIFIED=1)" >&2; return 0; }
    echo "No checksums.txt available for $3; refusing unverified install (set LIGHTLLAMA_ALLOW_UNVERIFIED=1 to override)" >&2; exit 1
  fi
  # Optional minisign authenticity over checksums.txt itself.
  if [ -n "${LIGHTLLAMA_MINISIGN_PUBKEY:-}" ]; then
    command -v minisign >/dev/null 2>&1 || { echo "LIGHTLLAMA_MINISIGN_PUBKEY set but minisign binary not found; refusing" >&2; exit 1; }
    [ -f "$2.minisig" ] || { echo "LIGHTLLAMA_MINISIGN_PUBKEY set but $2.minisig missing; refusing" >&2; exit 1; }
    minisign -Vm "$2" -P "$LIGHTLLAMA_MINISIGN_PUBKEY" >/dev/null || { echo "minisign verification FAILED for checksums.txt; refusing to install" >&2; exit 1; }
    echo "minisign OK: checksums.txt"
  fi
  line=$(awk -v n="$3" '$2==n || $2=="*"n' "$2" || true)
  if [ -z "$line" ]; then
    [ "${LIGHTLLAMA_ALLOW_UNVERIFIED:-}" = "1" ] && { echo "WARNING: $3 not in checksums.txt; installing UNVERIFIED" >&2; return 0; }
    echo "$3 not listed in checksums.txt; refusing unverified install" >&2; exit 1
  fi
  want=$(printf '%s' "$line" | awk '{print $1}')
  if command -v sha256sum >/dev/null 2>&1; then got=$(sha256sum "$1" | awk '{print $1}')
  else got=$(shasum -a 256 "$1" | awk '{print $1}'); fi
  [ "$want" = "$got" ] || { echo "Checksum verification FAILED for $3 (want $want, got $got); refusing to install" >&2; exit 1; }
  echo "Checksum OK: $3"
}
finish() { # finish BINARY_PATH
  install -m 0755 "$1" "$DIR/lightllama"
  # Smoke test: never report success for a binary that cannot run here
  # (wrong arch, truncated download). doctor itself stays advisory.
  "$DIR/lightllama" version || { echo "Installed $DIR/lightllama but it does not run on this machine; install FAILED" >&2; exit 1; }
  case ":$PATH:" in *":$DIR:"*) ;; *) echo "Add to PATH: export PATH=\"$DIR:\$PATH\"  (add it to ~/.zshrc or ~/.bashrc to keep it)";; esac
  "$DIR/lightllama" doctor || echo "WARNING: doctor reported problems (see above); binary itself runs" >&2
  [ "$OS" = darwin ] && echo "Note: binary is not Apple-signed/notarised; if Gatekeeper blocks it: xattr -d com.apple.quarantine $DIR/lightllama"
  echo "Next: lightllama search qwen3"
  echo "      lightllama run qwen2.5:0.5b \"Hola en una frase\""
  echo "      lightllama serve"
  exit 0
}

# 1. Local zip / binary (immediate route while no release is published)
if [ -n "${LIGHTLLAMA_BINARY:-}" ]; then
  [ -f "$LIGHTLLAMA_BINARY" ] || { echo "LIGHTLLAMA_BINARY not found: $LIGHTLLAMA_BINARY" >&2; exit 1; }
  echo "Installing local binary $LIGHTLLAMA_BINARY"; finish "$LIGHTLLAMA_BINARY"
fi
if [ -n "${LIGHTLLAMA_ZIP:-}" ]; then
  [ -f "$LIGHTLLAMA_ZIP" ] || { echo "LIGHTLLAMA_ZIP not found: $LIGHTLLAMA_ZIP" >&2; exit 1; }
  command -v unzip >/dev/null 2>&1 || { echo "Need unzip for LIGHTLLAMA_ZIP; or unzip it manually and run ./$RAW doctor" >&2; exit 1; }
  unzip -q -o "$LIGHTLLAMA_ZIP" -d "$TMP/zip"
  # minisign for the zip route: signature over the zip's inner
  # checksums.txt, published as checksums-binaries.txt.minisig and
  # placed next to the zip (see docs/release.md).
  ZIP_SIG="$(dirname "$LIGHTLLAMA_ZIP")/checksums-binaries.txt.minisig"
  [ -f "$ZIP_SIG" ] && cp "$ZIP_SIG" "$TMP/zip/checksums.txt.minisig"
  [ -f "$TMP/zip/$RAW" ] || { echo "$LIGHTLLAMA_ZIP does not contain $RAW" >&2; exit 1; }
  verify "$TMP/zip/$RAW" "$TMP/zip/checksums.txt" "$RAW"
  echo "Installing $RAW from $LIGHTLLAMA_ZIP"; finish "$TMP/zip/$RAW"
fi

# 2. Release archive
echo "Downloading $BASE/$ASSET"
if fetch "$BASE/$ASSET" "$TMP/$ASSET"; then
  fetch "$BASE/checksums.txt" "$TMP/checksums.txt" || true
  fetch "$BASE/checksums.txt.minisig" "$TMP/checksums.txt.minisig" || true
  verify "$TMP/$ASSET" "$TMP/checksums.txt" "$ASSET"
  tar -xzf "$TMP/$ASSET" -C "$TMP"
  [ -f "$TMP/lightllama" ] || { echo "Archive $ASSET did not contain ./lightllama" >&2; exit 1; }
  finish "$TMP/lightllama"
fi
echo "Release archive not available ($VERSION may not be published yet); trying raw binary asset..."

# 3. Release raw binary
if fetch "$BASE/$RAW" "$TMP/$RAW"; then
  fetch "$BASE/checksums.txt" "$TMP/checksums.txt" || true
  fetch "$BASE/checksums.txt.minisig" "$TMP/checksums.txt.minisig" || true
  verify "$TMP/$RAW" "$TMP/checksums.txt" "$RAW"
  finish "$TMP/$RAW"
fi
echo "No release asset found at $BASE"

# 4. Source build (this checkout, or clone) when git+Go are present
if [ "${LIGHTLLAMA_NO_SOURCE:-}" != "1" ] && command -v go >/dev/null 2>&1; then
  SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" 2>/dev/null && pwd || echo .)
  if [ -f "$SCRIPT_DIR/go.mod" ] && [ -d "$SCRIPT_DIR/cmd/lightllama" ]; then
    echo "Building from this checkout ($SCRIPT_DIR) with Go (dev version, not $VERSION)..."
    (cd "$SCRIPT_DIR" && CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o "$TMP/lightllama" ./cmd/lightllama)
    finish "$TMP/lightllama"
  elif command -v git >/dev/null 2>&1; then
    echo "Building from source: git clone https://github.com/dunkelness/lightllama.git (needs network; dev version, not $VERSION)..."
    git clone --depth 1 https://github.com/dunkelness/lightllama.git "$TMP/src"
    (cd "$TMP/src" && CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o "$TMP/lightllama" ./cmd/lightllama)
    finish "$TMP/lightllama"
  fi
fi

cat >&2 <<EOF
Could not install LightLlama automatically. Pick one route:
  A) Zip (no Go/git): get lightllama-binaries.zip, then
       LIGHTLLAMA_ZIP=/path/to/lightllama-binaries.zip sh install.sh
     or unzip it and run ./$RAW doctor (chmod +x $RAW first)
  B) Source (needs Go 1.23+ and git):
       git clone https://github.com/dunkelness/lightllama.git
       cd lightllama && make build && ./lightllama doctor
  C) Retry later once release $VERSION is published:
       curl -fsSL https://raw.githubusercontent.com/dunkelness/lightllama/main/install.sh | sh
EOF
exit 1
