# Release process

> **Development update (2026-12-30):** Source builds from `main` are not stable tagged releases. The CI mock Metal syntax and portable cross-compile are not hardware validation. Require reproducible M1 selftest and token identity before advertising default experimental paths or performance claims. See [current status and roadmap](current-status.md) and [source map](source-map.md).

- Version lives in one place: the Makefile `VERSION` names the next
  release's assets and only `make release` stamps it into the binary
  (`-X main.version`); working-tree builds report an honest
  `dev[+<rev>[-dirty]]`. README/benchmark must match. Docs-only
  changes do not bump the version. Current: next release 1.9.0, not
  yet published as a GitHub Release — the installers' release route
  404s until then and falls back to zip/source (by design, stated in
  README).
- Build from a clean tree at the tagged commit only; record commit +
  Go version. `CGO_ENABLED=0`, `-trimpath`, `-ldflags "-s -w"` (plus
  version stamp), `SOURCE_DATE_EPOCH` set from the tag commit, archive
  timestamps normalised so rebuilds are byte-identical where the
  toolchain allows; publish `checksums.txt` (sha256) for every asset.
- Targets: darwin-arm64/amd64, linux-amd64/arm64, windows-amd64.
  Asset names are a contract with install.sh/install.ps1 and with
  `lightllama update` (`cmd/lightllama/update.go`) — changing them
  requires changing all three in the same commit. Update resolves
  `releases/latest` (or `--version vX.Y.Z`), prefers
  `lightllama_<tag>_<os>_<arch>.tar.gz`/`.zip`, falls back to the
  raw `lightllama-<os>-<arch>[.exe]`, then to
  `lightllama-binaries.zip` (inner checksums verified too), and
  refuses to install anything not listed in the release
  `checksums.txt` — so every one of those assets plus
  `checksums.txt` must be uploaded, or update fails closed with
  manual-install instructions. `update --check` only reads release
  metadata and writes nothing; a successful update keeps the old
  binary as `<exe>.bak`. The curl/irm installers resolve the
  latest release the same way (pinned `v1.9.0` fallback until the
  first release exists), need no Go/git on the release route, add
  the install dir to PATH once (zsh/bash rc, Windows user PATH),
  and support `LIGHTLLAMA_DRY_RUN=1` / `make check-installers`.
- Gate before tagging: `gofmt -l` clean, `go vet ./...`,
  `go test ./... -count=1`, independent verifier, `doctor`/`selftest`
  smoke on the built binary, `make verify-release` hash re-check.
- Signing, free route (minisign-ready, no keys in repo): maintainer
  runs `minisign -G` once, keeps the secret key offline, publishes the
  PUBLIC key in README, and per release runs
  `make sign-release MINISIGN_SECRET_KEY=~/.minisign/minisign.key`,
  which signs `dist/checksums.txt` (release route) and the zip's inner
  checksums as `dist/checksums-binaries.txt.minisig` (zip route).
  Upload both `.minisig` files with the release; installers verify them
  when `LIGHTLLAMA_MINISIGN_PUBKEY` is set and refuse on failure.
  Until a public key is published, releases are checksums-only
  (integrity, not authenticity) — README says so.
- Not yet: Apple code signing/notarisation and Microsoft Authenticode
  (paid accounts), SBOM/provenance attestation. README must keep saying
  binaries are unsigned until that changes. No CI workflow publishes
  releases: manual `gh release create` or GitHub UI only (exact steps
  in README "Publishing a release"); installers are fail-closed on
  checksums for zip/release routes.
- Release notes must use the evidence levels of `docs/benchmark.md`:
  measured vs in-progress vs extrapolation; no GPU claim and no
  chat-speed claim for huge MoE without a measured idle-machine run
  behind it.
