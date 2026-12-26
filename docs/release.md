# Release process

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
  Asset names are a contract with install.sh/install.ps1 — changing
  them requires changing both installers in the same commit.
- Gate before tagging: `gofmt -l` clean, `go vet ./...`,
  `go test ./... -count=1`, independent verifier, `doctor`/`selftest`
  smoke on the built binary, `make verify-release` hash re-check.
- Not yet: code signing / macOS notarisation, SBOM/provenance
  attestation. README must keep saying binaries are unsigned until
  that changes.
- Release notes must use the evidence levels of `docs/benchmark.md`:
  measured vs in-progress vs extrapolation; no GPU claim and no
  chat-speed claim for huge MoE without a measured idle-machine run
  behind it.
