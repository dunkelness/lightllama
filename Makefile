# LightLlama build/release.
#   make build            native binary ./lightllama
#   make release          dist/: 5 raw binaries + installer archives
#                         (lightllama_vX.Y.Z_<os>_<arch>.tar.gz / .zip,
#                         each containing lightllama[.exe]) +
#                         lightllama-binaries.zip (all raw binaries) +
#                         checksums.txt covering every asset
#   make verify-release   sha256-check dist/ against checksums.txt
# Publish (maintainer, after commit+push+tag): see README "Install".
# VERSION names the NEXT release's assets. Only `make release`
# stamps it into the binary (-X main.version); `make build` and a
# plain `go build` report an honest dev version (version.go), so
# a working-tree binary never claims to be the release.
VERSION ?= v1.9.0
LDFLAGS := -s -w
RELEASE_LDFLAGS := -s -w -X main.version=$(patsubst v%,%,$(VERSION))
GO ?= go
export CGO_ENABLED := 0
PLATFORMS := darwin-arm64 darwin-amd64 linux-amd64 linux-arm64 windows-amd64

build:
	$(GO) build -trimpath -ldflags="$(LDFLAGS)" -o lightllama ./cmd/lightllama

test:
	$(GO) test ./...

release:
	@command -v zip >/dev/null 2>&1 || { echo "make release needs 'zip' (Windows archive + lightllama-binaries.zip)"; exit 1; }
	rm -rf dist
	mkdir -p dist
	@for p in $(PLATFORMS); do \
		os=$${p%-*}; arch=$${p#*-}; ext=; [ "$$os" = windows ] && ext=.exe; \
		echo "build $$os/$$arch"; \
		GOOS=$$os GOARCH=$$arch $(GO) build -trimpath -ldflags="$(RELEASE_LDFLAGS)" \
			-o dist/lightllama-$$os-$$arch$$ext ./cmd/lightllama || exit 1; \
	done
	@for p in $(PLATFORMS); do \
		os=$${p%-*}; arch=$${p#*-}; ext=; [ "$$os" = windows ] && ext=.exe; \
		stage=$$(mktemp -d); \
		cp dist/lightllama-$$os-$$arch$$ext $$stage/lightllama$$ext; \
		chmod 0755 $$stage/lightllama$$ext; \
		extras=; for f in LICENSE README.md; do [ -f $$f ] && cp $$f $$stage/ && extras="$$extras $$f"; done; \
		if [ "$$os" = windows ]; then \
			(cd $$stage && zip -q -X lightllama_$(VERSION)_windows_amd64.zip lightllama.exe $$extras) \
				&& mv $$stage/lightllama_$(VERSION)_windows_amd64.zip dist/; \
		else \
			tar -czf dist/lightllama_$(VERSION)_$$os\_$$arch.tar.gz -C $$stage lightllama $$extras; \
		fi; \
		rm -rf $$stage; \
	done
	cd dist && (sha256sum lightllama-darwin-* lightllama-linux-* lightllama-windows-* 2>/dev/null || shasum -a 256 lightllama-darwin-* lightllama-linux-* lightllama-windows-*) > checksums.txt && zip -q -X lightllama-binaries.zip lightllama-darwin-arm64 lightllama-darwin-amd64 lightllama-linux-amd64 lightllama-linux-arm64 lightllama-windows-amd64.exe checksums.txt
	cd dist && (sha256sum lightllama-* lightllama_* 2>/dev/null || shasum -a 256 lightllama-* lightllama_*) > checksums.txt
	@ls -lh dist && cat dist/checksums.txt

verify-release:
	cd dist && (sha256sum -c checksums.txt 2>/dev/null || shasum -a 256 -c checksums.txt)
