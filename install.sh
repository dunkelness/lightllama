#!/bin/sh
# LightLlama installer (macOS/Linux), all-in-one:
#   curl -fsSL https://raw.githubusercontent.com/dunkelness/lightllama/main/install.sh | sh
# No git/Go needed when a GitHub Release asset exists: it resolves
# the latest release, downloads the prebuilt binary for this
# OS/arch (macOS arm64/amd64 incl. Rosetta detection, Linux
# amd64/arm64), verifies its SHA-256, installs atomically to
# ~/.local/bin (previous binary kept as lightllama.bak), adds that
# dir to PATH in ~/.zshrc / ~/.bashrc / ~/.bash_profile exactly
# once (LIGHTLLAMA_NO_MODIFY_PATH=1 skips), and finishes with
# `lightllama version` + `lightllama doctor`. Later upgrades:
# `lightllama update` (or `lightllama update --check`).
# Routes, in order:
#   1. LIGHTLLAMA_ZIP=/path/lightllama-binaries.zip  (local zip)
#      LIGHTLLAMA_BINARY=/path/lightllama-<os>-<arch> (local binary)
#   2. Release archive lightllama_<version>_<os>_<arch>.tar.gz
#   3. Release raw binary lightllama-<os>-<arch> (older-style release)
#   4. Source build: this checkout if run inside the repo, else
#      latest main tarball + go build (Go only, no git) — the
#      bootstrap that replaces an old binary lacking `update`
# Overrides: LIGHTLLAMA_VERSION=v1.9.0 (default: latest release,
#            falling back to v1.9.0) LIGHTLLAMA_INSTALL_DIR=$HOME/.local/bin
#            LIGHTLLAMA_DOWNLOAD_BASE=https://.../releases/download/v1.9.0
#            LIGHTLLAMA_DRY_RUN=1 (print the plan, write nothing)
# Checksums are fail-closed for zip/release routes (missing checksums.txt
# or missing entry = refuse); LIGHTLLAMA_ALLOW_UNVERIFIED=1 overrides.
# Optional authenticity: LIGHTLLAMA_MINISIGN_PUBKEY=<public key from README>
# requires checksums.txt.minisig + the minisign binary and verifies it.
# Binaries are not Apple code-signed/notarised (Gatekeeper note at end).
set -eu
OS=$(uname -s); ARCH=$(uname -m)
case "$OS" in Darwin) OS=darwin;; Linux) OS=linux;; *) echo "Unsupported OS: $OS (Windows: use install.ps1/install.bat)" >&2; exit 1;; esac
case "$ARCH" in arm64|aarch64) ARCH=arm64;; x86_64|amd64) ARCH=amd64;; *) echo "Unsupported arch: $ARCH (build from source: git clone https://github.com/dunkelness/lightllama.git && cd lightllama && make build)" >&2; exit 1;; esac
# A shell under Rosetta on Apple Silicon reports x86_64; install
# the native arm64 binary instead of the translated one.
if [ "$OS" = darwin ] && [ "$ARCH" = amd64 ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = "1" ]; then
  ARCH=arm64; echo "Rosetta shell detected; installing native darwin/arm64"
fi
# Choose the source build backend independently from runtime dispatch.
# An explicit Metal build cannot silently install a portable release.
BUILD_REQUEST="${LIGHTLLAMA_BUILD_BACKEND:-auto}"
case "$BUILD_REQUEST" in auto|cpu|metal) ;; *) echo "LIGHTLLAMA_BUILD_BACKEND must be auto, cpu or metal" >&2; exit 1;; esac
WITH_MLX="${LIGHTLLAMA_WITH_MLX:-0}"
case "$WITH_MLX" in 0|1) ;; *) echo "LIGHTLLAMA_WITH_MLX must be 0 or 1" >&2; exit 1;; esac
if [ "$BUILD_REQUEST" = metal ] || [ "$WITH_MLX" = 1 ]; then
  [ "$OS/$ARCH" = darwin/arm64 ] || { echo "Metal/MLX require Apple Silicon (darwin/arm64)" >&2; exit 1; }
fi
SOURCE_BUILD=cpu
if [ "$OS/$ARCH" = darwin/arm64 ] && [ "$BUILD_REQUEST" != cpu ]; then
  if xcode-select -p >/dev/null 2>&1 &&
     xcrun --sdk macosx --find clang >/dev/null 2>&1 &&
     xcrun --sdk macosx --show-sdk-path >/dev/null 2>&1; then
    SOURCE_BUILD=metal
  elif [ "$BUILD_REQUEST" = metal ]; then
    echo "Metal needs the macOS SDK and clang. Run xcode-select --install and retry (previous binary untouched)." >&2; exit 1
  fi
fi
SOURCE_ONLY=0
if [ "$BUILD_REQUEST" = metal ] || [ "${LIGHTLLAMA_INSTALL_MAIN:-0}" = 1 ]; then
  if [ -n "${LIGHTLLAMA_VERSION:-}${LIGHTLLAMA_ZIP:-}${LIGHTLLAMA_BINARY:-}${LIGHTLLAMA_DOWNLOAD_BASE:-}" ]; then
    echo "A main/Metal source build cannot be combined with a prebuilt release, local binary, or zip." >&2; exit 1
  fi
  SOURCE_ONLY=1
elif [ "$SOURCE_BUILD" = metal ] && command -v go >/dev/null 2>&1 &&
     [ -z "${LIGHTLLAMA_VERSION:-}${LIGHTLLAMA_ZIP:-}${LIGHTLLAMA_BINARY:-}${LIGHTLLAMA_DOWNLOAD_BASE:-}" ] &&
     [ "${LIGHTLLAMA_NO_SOURCE:-0}" != 1 ]; then
  SOURCE_ONLY=1
fi
if [ "$SOURCE_ONLY" = 1 ]; then
  [ "${LIGHTLLAMA_NO_SOURCE:-0}" != 1 ] || { echo "Source build requested but LIGHTLLAMA_NO_SOURCE=1" >&2; exit 1; }
  command -v go >/dev/null 2>&1 || { echo "Source build needs Go 1.23+" >&2; exit 1; }
fi
DIR="${LIGHTLLAMA_INSTALL_DIR:-$HOME/.local/bin}"
RAW="lightllama-${OS}-${ARCH}"

fetch() { # fetch URL DEST -> 0 on success
  if command -v curl >/dev/null 2>&1; then curl -fL --retry 2 -o "$2" "$1" 2>/dev/null
  elif command -v wget >/dev/null 2>&1; then wget -q -O "$2" "$1"
  else echo "Need curl or wget to download; or set LIGHTLLAMA_ZIP=/path/to/lightllama-binaries.zip" >&2; return 1; fi
}
fetch_stdout() { # fetch_stdout URL -> body on stdout, 0 on success
  if command -v curl >/dev/null 2>&1; then curl -fsSL --retry 2 "$1" 2>/dev/null
  elif command -v wget >/dev/null 2>&1; then wget -qO- "$1"
  else return 1; fi
}

# Version: explicit override, else latest GitHub Release, else
# the pinned next release (its assets 404 until published and the
# zip/source fallbacks below take over — never a fake success).
VERSION="${LIGHTLLAMA_VERSION:-}"
if [ "$SOURCE_ONLY" = 1 ]; then
  VERSION=main
elif [ -n "$VERSION" ]; then
  case "$VERSION" in [0-9]*) VERSION="v$VERSION";; esac
elif [ -z "${LIGHTLLAMA_DOWNLOAD_BASE:-}" ] && [ -z "${LIGHTLLAMA_ZIP:-}" ] && [ -z "${LIGHTLLAMA_BINARY:-}" ] && [ "${LIGHTLLAMA_DRY_RUN:-}" != "1" ]; then
  LATEST=$(fetch_stdout "https://api.github.com/repos/dunkelness/lightllama/releases/latest" \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1 || true)
  case "$LATEST" in
    v[0-9]*) VERSION="$LATEST"; echo "Latest release: $VERSION";;
    *) VERSION="v1.9.0"; echo "No published GitHub Release found (or offline); trying $VERSION, then zip/source fallbacks";;
  esac
else
  VERSION="v1.9.0"
fi
BASE="${LIGHTLLAMA_DOWNLOAD_BASE:-https://github.com/dunkelness/lightllama/releases/download/$VERSION}"
ASSET="lightllama_${VERSION}_${OS}_${ARCH}.tar.gz"

if [ "${LIGHTLLAMA_DRY_RUN:-}" = "1" ]; then
  echo "LightLlama install plan (dry run, nothing written):"
  echo "  platform:  $OS/$ARCH"
  if [ "$SOURCE_ONLY" = 1 ]; then echo "  source:    latest main source (build $SOURCE_BUILD)"
  elif [ -n "${LIGHTLLAMA_VERSION:-}" ]; then echo "  version:   $VERSION (LIGHTLLAMA_VERSION)"
  elif [ -n "${LIGHTLLAMA_ZIP:-}" ]; then echo "  source:    local zip $LIGHTLLAMA_ZIP (asset $RAW, checksum-verified)"
  elif [ -n "${LIGHTLLAMA_BINARY:-}" ]; then echo "  source:    local binary $LIGHTLLAMA_BINARY"
  else echo "  version:   latest GitHub Release (fallback $VERSION)"; fi
  if [ "$SOURCE_ONLY" = 0 ]; then
    echo "  download:  $BASE/$ASSET (fallback: $BASE/$RAW; SHA-256 vs checksums.txt, fail-closed)"
  fi
  echo "  source build backend: $SOURCE_BUILD (runtime Metal remains opt-in)"
  echo "  MLX setup: $WITH_MLX (managed Python venv; no model downloads)"
  echo "  install:   $DIR/lightllama (atomic, previous kept as lightllama.bak)"
  echo "  PATH:      add $DIR to ~/.zshrc or ~/.bashrc once (LIGHTLLAMA_NO_MODIFY_PATH=1 skips)"
  echo "  finish:    lightllama version && lightllama doctor"
  exit 0
fi
mkdir -p "$DIR"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT INT TERM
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
ensure_path() { # add $DIR to the shell rc exactly once (idempotent)
  case ":$PATH:" in *":$DIR:"*) return 0;; esac
  line="export PATH=\"$DIR:\$PATH\""
  if [ "${LIGHTLLAMA_NO_MODIFY_PATH:-}" = "1" ]; then
    echo "Add to PATH: $line"; return 0
  fi
  case "${SHELL:-}" in
    */zsh) rc="$HOME/.zshrc";;
    */bash) if [ "$OS" = darwin ]; then rc="$HOME/.bash_profile"; else rc="$HOME/.bashrc"; fi;;
    *) echo "Add to PATH: $line  (in your shell's rc file to keep it)"; return 0;;
  esac
  if [ -f "$rc" ] && grep -Fq "$line" "$rc"; then
    echo "PATH: $DIR already in $rc (open a new terminal, or run: $line)"; return 0
  fi
  printf '\n# LightLlama\n%s\n' "$line" >> "$rc"
  echo "PATH: added $DIR to $rc (open a new terminal, or run: $line)"
}
finish() { # finish BINARY_PATH
  # Atomic install: stage in the target dir, keep the previous
  # binary as lightllama.bak, rename over. A binary that cannot
  # run here (wrong arch, truncated) rolls back to the backup.
  staged="$DIR/.lightllama.tmp.$$"
  install -m 0755 "$1" "$staged" || { rm -f "$staged"; echo "Could not stage binary in $DIR; install FAILED" >&2; exit 1; }
  if [ -f "$DIR/lightllama" ]; then cp -p "$DIR/lightllama" "$DIR/lightllama.bak" 2>/dev/null || true; fi
  mv -f "$staged" "$DIR/lightllama"
  # Smoke test: never report success for a binary that cannot run here.
  # doctor itself stays advisory.
  if ! "$DIR/lightllama" version; then
    if [ -f "$DIR/lightllama.bak" ]; then
      mv -f "$DIR/lightllama.bak" "$DIR/lightllama"
      echo "New binary does not run here; previous binary restored from lightllama.bak" >&2
    fi
    echo "Installed $DIR/lightllama but it does not run on this machine; install FAILED" >&2; exit 1
  fi
  ensure_path
  if [ "$WITH_MLX" = 1 ]; then
    if ! "$DIR/lightllama" mlx setup; then
      echo "LightLlama binary installed, but MLX setup failed. Retry: $DIR/lightllama mlx setup" >&2; exit 1
    fi
  fi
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

# 2. Release archive (source-only builds never select a prebuilt asset)
if [ "$SOURCE_ONLY" = 0 ]; then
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
fi

build_source() { # build_source SOURCE_DIR
  echo "Compiling LightLlama with backend $SOURCE_BUILD for $OS/$ARCH ..."
  if [ "$SOURCE_BUILD" = metal ]; then
    (cd "$1" && GOOS="$OS" GOARCH="$ARCH" CGO_ENABLED=1 GOFLAGS=-mod=mod go build -tags=lightllama_metal -trimpath -ldflags="-s -w" -o "$TMP/lightllama" ./cmd/lightllama)
  else
    if [ "$OS/$ARCH" = darwin/arm64 ] && [ "$BUILD_REQUEST" != cpu ]; then
      echo "Apple SDK unavailable: CPU-only source build. Install Xcode Command Line Tools for Metal."
    fi
    (cd "$1" && GOOS="$OS" GOARCH="$ARCH" CGO_ENABLED=0 GOFLAGS=-mod=mod go build -trimpath -ldflags="-s -w" -o "$TMP/lightllama" ./cmd/lightllama)
  fi
}

# 4. Source build (this checkout, or clone) when git+Go are present
if [ "${LIGHTLLAMA_NO_SOURCE:-}" != "1" ] && command -v go >/dev/null 2>&1; then
  SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" 2>/dev/null && pwd || echo .)
  if [ "${LIGHTLLAMA_INSTALL_MAIN:-0}" != 1 ] && [ -f "$SCRIPT_DIR/go.mod" ] && [ -d "$SCRIPT_DIR/cmd/lightllama" ]; then
    echo "Building from this checkout ($SCRIPT_DIR) with Go (dev version, not $VERSION)..."
    build_source "$SCRIPT_DIR"
    finish "$TMP/lightllama"
  else
    # No Release yet / old binary without `update`: bootstrap from
    # latest main source tarball (no git needed, Go only). This is
    # the one-command route that replaces an old binary in place.
    echo "No release asset; building latest main from source tarball (needs Go, no git)..."
    if fetch "https://codeload.github.com/dunkelness/lightllama/tar.gz/refs/heads/main" "$TMP/main.tar.gz"; then
      mkdir -p "$TMP/src"
      tar -xzf "$TMP/main.tar.gz" -C "$TMP/src" --strip-components=1
      build_source "$TMP/src"
      finish "$TMP/lightllama"
    elif command -v git >/dev/null 2>&1; then
      echo "Tarball failed; git clone fallback..."
      git clone --depth 1 https://github.com/dunkelness/lightllama.git "$TMP/src"
      build_source "$TMP/src"
      finish "$TMP/lightllama"
    fi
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
