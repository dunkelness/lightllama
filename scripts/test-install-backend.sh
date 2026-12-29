#!/bin/sh
# Offline installer regression: mock OS, SDK, Go and the tarball.
# No SDK, model, Python package or actual installation is touched.
set -eu
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/bin" "$TMP/src/lightllama-main/cmd/lightllama" "$TMP/target"
printf 'module example.com/mock\n' > "$TMP/src/lightllama-main/go.mod"
tar -czf "$TMP/main.tar.gz" -C "$TMP/src" lightllama-main
export MOCK_TAR="$TMP/main.tar.gz" MOCK_LOG="$TMP/log"
export LIGHTLLAMA_INSTALL_DIR="$TMP/target" LIGHTLLAMA_NO_MODIFY_PATH=1 LIGHTLLAMA_INSTALL_MAIN=1

cat > "$TMP/bin/uname" <<'EOF'
#!/bin/sh
case "$1" in
  -s) echo "${MOCK_OS:-Darwin}";;
  -m) echo "${MOCK_ARCH:-arm64}";;
  *) exit 1;;
esac
EOF
cat > "$TMP/bin/xcode-select" <<'EOF'
#!/bin/sh
[ "${MOCK_SDK:-1}" = 1 ]
EOF
cp "$TMP/bin/xcode-select" "$TMP/bin/xcrun"
cat > "$TMP/bin/curl" <<'EOF'
#!/bin/sh
out=
url=
while [ "$#" -gt 0 ]; do
  case "$1" in -o) out="$2"; shift;; https://*) url="$1";; esac
  shift
done
# Source mode must never select a prebuilt release.
[ "$url" = https://codeload.github.com/dunkelness/lightllama/tar.gz/refs/heads/main ]
cp "$MOCK_TAR" "$out"
EOF
cat > "$TMP/bin/go" <<'EOF'
#!/bin/sh
printf 'build %s/%s CGO=%s %s\n' "$GOOS" "$GOARCH" "$CGO_ENABLED" "$*" >> "$MOCK_LOG"
[ "${MOCK_FAIL:-0}" = 0 ] || exit 1
out=
while [ "$#" -gt 0 ]; do
    if [ "$1" = -o ]; then out="$2"; shift; fi
    shift
done
[ -n "$out" ]
cat > "$out" <<'BIN'
#!/bin/sh
printf 'binary %s\n' "$*" >> "$MOCK_LOG"
BIN
chmod +x "$out"
EOF
chmod +x "$TMP/bin/"*
export PATH="$TMP/bin:$PATH"

# Explicit Metal build and explicit MLX provisioning.
LIGHTLLAMA_BUILD_BACKEND=metal LIGHTLLAMA_WITH_MLX=1 sh "$ROOT/install.sh" > "$TMP/out"
grep -q 'darwin/arm64 CGO=1 .*lightllama_metal' "$MOCK_LOG"
grep -q '^binary mlx setup$' "$MOCK_LOG"
grep -q '^binary doctor$' "$MOCK_LOG"

# The old executable must survive both an SDK absence and a failed build.
cp "$TMP/target/lightllama" "$TMP/saved"
if MOCK_SDK=0 LIGHTLLAMA_BUILD_BACKEND=metal sh "$ROOT/install.sh" > "$TMP/out" 2>&1; then
  echo "unexpected success without SDK" >&2; exit 1
fi
cmp "$TMP/saved" "$TMP/target/lightllama"
if MOCK_FAIL=1 LIGHTLLAMA_BUILD_BACKEND=metal sh "$ROOT/install.sh" > "$TMP/out" 2>&1; then
  echo "unexpected success after build failure" >&2; exit 1
fi
cmp "$TMP/saved" "$TMP/target/lightllama"

# Portable build elsewhere must never compile the Metal tag.
: > "$MOCK_LOG"
MOCK_OS=Linux MOCK_ARCH=x86_64 LIGHTLLAMA_BUILD_BACKEND=auto sh "$ROOT/install.sh" > "$TMP/out"
grep -q 'linux/amd64 CGO=0' "$MOCK_LOG"
if grep -q lightllama_metal "$MOCK_LOG"; then
  echo "unexpected Metal tag on Linux" >&2; exit 1
fi
echo "installer backend selection: PASS (offline mocks only)"
