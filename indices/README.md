# Pre-generated model indexes

> **Development update (2026-12-30):** Indexes describe exact ranges, not model quality or throughput. Preserve the manifest and checksums when updating; use the matching model revision. For current architecture and benchmark status, see the linked engineering roadmap. See [current status and roadmap](../docs/current-status.md) and [source map](../docs/source-map.md).

The persistent model index (every tensor/expert byte range, class and
heat — see `docs/model-index.md`) for well-known models, built once
from GGUF headers only and committed here so a fresh install can fetch
the map instead of re-walking CDN shard headers before the first token.
No weight bytes are in these files; usage statistics are stripped on
export.

| Model | File | Entries | Shards |
|---|---|---|---|
| `qwen4:35b-a3b` | `qwen4-35b-a3b.index.json.gz` | 32,400 | 2 |
| `deepseek-v4.1:flash` | `deepseek-v4.1-flash.index.json.gz` | 47,123 | 5 |
| `muse-glimmer:30b` | `muse-glimmer-30b.index.json.gz` | 731 | 1 |

## Format and verification

- Each `*.index.json.gz` is the model-index JSON (schema `v: 1`),
  gzip-compressed deterministically (no name/timestamp).
- `manifest.json` (`format: lightllama-index-bundle`, version 1) pins,
  per model identity (repo, file, revision) and per shard (file, URL,
  **ETag**, content length), the SHA-256 and size of both the gzipped
  file and the raw index JSON.
- The manifest's `checksum` field is a checksum seal: SHA-256 of the
  canonical manifest JSON with the field emptied. It detects manifest
  edits/corruption; it is not a cryptographic signature (no signing
  key). The trust anchor is the copy of the manifest embedded in the
  binary (`cmd/lightllama/index_bundle_data.go`, generated — do not
  edit by hand), regenerated in the same commit whenever this
  directory changes.
- `SHA256SUMS` covers the bundle files and `manifest.json` in
  `sha256sum -c` format.

```sh
lightllama index-bundle list              # what is pre-generated
lightllama index-bundle fetch qwen4:35b-a3b   # download+verify+install if missing
lightllama index-bundle verify --dir indices  # check this directory
```

`fetch` downloads over HTTPS only (loopback HTTP allowed for local
mirrors/tests), caps the download at the exact manifest size, and
installs nothing unless size, SHA-256 (gz and raw), model identity and
shard ETags/content lengths all match the embedded manifest. If the
upstream file changes (new ETag under a mutable revision), the bundle
no longer describes those bytes: rebuild with
`lightllama index <model> --refresh` and re-export.

## Contributing a new index

Nothing is uploaded automatically. To contribute:

```sh
lightllama index <model>                  # build locally from headers (or fetch)
lightllama index-bundle contribute <model> --out indices \
    --embedded-out cmd/lightllama/index_bundle_data.go
lightllama index-bundle verify --dir indices
```

inside a clone of your fork, then commit `indices/` plus
`cmd/lightllama/index_bundle_data.go` and open a pull request. Export
refuses shards without a probed ETag/content length, so a bundle
always pins the exact bytes it describes. A maintainer reviews the
manifest hashes and shard ETags before merging; only then do other
installs trust the new index via their embedded manifest.
