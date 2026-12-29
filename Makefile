# LightLlama build/release.
#   make build            portable binary ./lightllama (honest dev version)
#   make build-metal      Apple Silicon Metal-enabled native binary
#   make setup-mlx        provision the external mlx-lm adapter
#   make release          dist/: 5 raw binaries + installer archives
#                         (lightllama_vX.Y.Z_<os>_<arch>.tar.gz / .zip,
#                         each containing lightllama[.exe]+LICENSE+README) +
#                         lightllama-binaries.zip (all raw binaries +
#                         install.sh/install.ps1/install.bat + checksums.txt) +
#                         checksums.txt (sha256) covering every asset
#   make verify-release   sha256-check dist/ against checksums.txt
#   make sign-release     OPTIONAL free signing: minisign-sign
#                         dist/checksums.txt -> dist/checksums.txt.minisig
#                         Needs the maintainer's own key, never committed:
#                           minisign -G            # once, creates ~/.minisign/
#                           make sign-release MINISIGN_SECRET_KEY=~/.minisign/minisign.key
#                         Without a key the release is checksums-only
#                         (integrity, not authenticity) and stays unsigned;
#                         publish the minisign PUBLIC key in README so
#                         installers/users can verify (LIGHTLLAMA_MINISIGN_PUBKEY).
# Publish (maintainer, manual, no CI workflow): see README "Install" /
# docs/release.md for the exact gh command and the GitHub UI steps.
# VERSION names the NEXT release's assets. Only `make release`
# stamps it into the binary (-X main.version); `make build`, a plain
# `go build` and the installers' source route report an honest dev
# version (version.go), so a working-tree binary never claims to be
# the release.
VERSION ?= v1.9.0
LDFLAGS := -s -w
RELEASE_LDFLAGS := -s -w -X main.version=$(patsubst v%,%,$(VERSION))
GO ?= go
export CGO_ENABLED := 0
PLATFORMS := darwin-arm64 darwin-amd64 linux-amd64 linux-arm64 windows-amd64
# Reproducible archives: normalised timestamps/ownership where the
# local tar/zip support it (GNU tar on Linux; BSD tar on macOS lacks
# --sort/--mtime, so those flags are probed, not assumed).
SOURCE_DATE_EPOCH ?= $(shell git log -1 --format=%ct 2>/dev/null || echo 0)
export SOURCE_DATE_EPOCH
TAR_REPRO := $(shell tar --help 2>/dev/null | grep -q -- --sort=name && echo "--sort=name --owner=0 --group=0 --numeric-owner --mtime=@$(SOURCE_DATE_EPOCH)")

build:
	$(GO) build -trimpath -ldflags="$(LDFLAGS)" -o lightllama ./cmd/lightllama

# Keep cross-platform release builds portable. The M1-only target is
# deliberately explicit and cgo requires the local macOS SDK.
build-metal:
	@test "$$(uname -s)/$$(uname -m)" = Darwin/arm64 || { echo "build-metal requires native Apple Silicon"; exit 1; }
	@xcode-select -p >/dev/null || { echo "Run xcode-select --install first"; exit 1; }
	GOOS=darwin GOARCH=arm64 CGO_ENABLED=1 $(GO) build -tags=lightllama_metal -trimpath -ldflags="$(LDFLAGS)" -o lightllama ./cmd/lightllama

setup-mlx:
	./lightllama mlx setup

test:
	$(GO) test ./...

# Installer syntax + dry-run plan (no writes, no network).
# Asset names below are also the `lightllama update` contract
# (cmd/lightllama/update.go): per-platform archive, raw binary,
# lightllama-binaries.zip and checksums.txt must all be uploaded
# to the GitHub Release for update/install to verify fail-closed.
check-installers:
	sh -n install.sh
	LIGHTLLAMA_DRY_RUN=1 sh install.sh
	sh scripts/test-install-backend.sh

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
		touch -d "@$(SOURCE_DATE_EPOCH)" $$stage/* 2>/dev/null || touch -t 197001010000 $$stage/*; \
		if [ "$$os" = windows ]; then \
			(cd $$stage && zip -q -X lightllama_$(VERSION)_windows_amd64.zip lightllama.exe $$extras) \
				&& mv $$stage/lightllama_$(VERSION)_windows_amd64.zip dist/; \
		else \
			tar $(TAR_REPRO) -cf - -C $$stage lightllama $$extras | gzip -n > dist/lightllama_$(VERSION)_$$os\_$$arch.tar.gz; \
		fi; \
		rm -rf $$stage; \
	done
	cd dist && (sha256sum lightllama-darwin-arm64 lightllama-darwin-amd64 lightllama-linux-amd64 lightllama-linux-arm64 lightllama-windows-amd64.exe 2>/dev/null || shasum -a 256 lightllama-darwin-arm64 lightllama-darwin-amd64 lightllama-linux-amd64 lightllama-linux-arm64 lightllama-windows-amd64.exe) > checksums.txt
	cp install.sh install.ps1 install.bat dist/
	cd dist && touch -d "@$(SOURCE_DATE_EPOCH)" lightllama-darwin-arm64 lightllama-darwin-amd64 lightllama-linux-amd64 lightllama-linux-arm64 lightllama-windows-amd64.exe install.sh install.ps1 install.bat checksums.txt 2>/dev/null || true; zip -q -X lightllama-binaries.zip lightllama-darwin-arm64 lightllama-darwin-amd64 lightllama-linux-amd64 lightllama-linux-arm64 lightllama-windows-amd64.exe install.sh install.ps1 install.bat checksums.txt; rm -f install.sh install.ps1 install.bat
	cd dist && (sha256sum lightllama-binaries.zip lightllama-darwin-arm64 lightllama-darwin-amd64 lightllama-linux-amd64 lightllama-linux-arm64 lightllama-windows-amd64.exe lightllama_$(VERSION)_darwin_amd64.tar.gz lightllama_$(VERSION)_darwin_arm64.tar.gz lightllama_$(VERSION)_linux_amd64.tar.gz lightllama_$(VERSION)_linux_arm64.tar.gz lightllama_$(VERSION)_windows_amd64.zip 2>/dev/null || shasum -a 256 lightllama-binaries.zip lightllama-darwin-arm64 lightllama-darwin-amd64 lightllama-linux-amd64 lightllama-linux-arm64 lightllama-windows-amd64.exe lightllama_$(VERSION)_darwin_amd64.tar.gz lightllama_$(VERSION)_darwin_arm64.tar.gz lightllama_$(VERSION)_linux_amd64.tar.gz lightllama_$(VERSION)_linux_arm64.tar.gz lightllama_$(VERSION)_windows_amd64.zip) > checksums.txt
	@echo "NOTE: binaries are UNSIGNED (no Apple/Microsoft code signing). checksums.txt = integrity only; run 'make sign-release' with your own minisign key for authenticity."
	@ls -lh dist && cat dist/checksums.txt

verify-release:
	cd dist && (sha256sum -c checksums.txt 2>/dev/null || shasum -a 256 -c checksums.txt)
	@if [ -f dist/checksums.txt.minisig ]; then \
		if [ -n "$(MINISIGN_PUBKEY)" ] && command -v minisign >/dev/null 2>&1; then \
			minisign -Vm dist/checksums.txt -P "$(MINISIGN_PUBKEY)"; \
		else echo "checksums.txt.minisig present; verify with: minisign -Vm dist/checksums.txt -P <public-key-from-README>"; fi; \
	fi

sign-release:
	@test -f dist/checksums.txt || { echo "run 'make release' first"; exit 1; }
	@command -v minisign >/dev/null 2>&1 || { echo "minisign not installed (https://jedisct1.github.io/minisign/); release stays checksums-only/unsigned"; exit 1; }
	@test -n "$(MINISIGN_SECRET_KEY)" || { echo "set MINISIGN_SECRET_KEY=/path/to/your/minisign.key (create once with: minisign -G; never commit the secret key)"; exit 1; }
	minisign -Sm dist/checksums.txt -s "$(MINISIGN_SECRET_KEY)" -t "LightLlama $(VERSION) checksums"
	unzip -p dist/lightllama-binaries.zip checksums.txt > dist/checksums-binaries.txt
	minisign -Sm dist/checksums-binaries.txt -s "$(MINISIGN_SECRET_KEY)" -t "LightLlama $(VERSION) zip checksums"
	@echo "Signed: dist/checksums.txt.minisig + dist/checksums-binaries.txt.minisig — upload both with the release and publish the PUBLIC key in README."
