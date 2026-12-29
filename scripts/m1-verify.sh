#!/bin/sh
# Integrated correctness gate; no model downloads or installation.
set -eu
cd "$(dirname "$0")/.."
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo "This gate requires native Apple Silicon (darwin/arm64)." >&2
    exit 1
fi
go version
xcode-select -p
echo "=== CPU NEON / IQ / memory and download policies ==="
LIGHTLLAMA_BACKEND=cpu CGO_ENABLED=0 go test ./cmd/lightllama ./internal/gpu ./internal/iqgrid \
    -run 'Test(Fused|GPU|MetalIQ|IQBackend|ResourceCoordinator|CDNGate|Qwen4|Matmat|MoE|ChatDecoder|ToolPayload|ServeToolRepairs)' -count=1
LIGHTLLAMA_BACKEND=cpu CGO_ENABLED=0 go test ./cmd/lightllama/toolcall -count=1
echo "=== Scalar fallback ==="
LIGHTLLAMA_BACKEND=cpu CGO_ENABLED=0 go test -tags noasm ./cmd/lightllama \
    -run 'Test(GPUReferenceMatchesEngineDequant|Matmat|Qwen4)' -count=1
echo "=== Metal build and hardware/reference validation ==="
CGO_ENABLED=1 go build -tags lightllama_metal -o lightllama-metal ./cmd/lightllama
./lightllama-metal gpu-selftest metal
CGO_ENABLED=1 go test -tags lightllama_metal ./internal/gpu \
    -run TestNativeOpsVsReferenceHardwareGate -v -count=1
echo "Correctness gates completed. Next: CPU vs Metal warm benchmark and greedy token identity on Qwen4 (docs/metal-m1.md)."
