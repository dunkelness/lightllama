# Live progress UX (`run` / agent / `pull` / `update`)

> **Development update (2026-12-30):** Latest terminal output includes post-turn `[perf]` and resource status. Label GPU command duty as a proxy, preserve TTFT and recent/average tok/s, and distinguish agent tool state from ordinary chat. See [current status and roadmap](current-status.md) and [source map](source-map.md).

One terminal line, redrawn in place (`\r` + clear-to-EOL) a few
times a second — never repeated "waiting" lines, never silence
until the first token. Implemented in
`cmd/lightllama/progress_ux.go`; frames are built from the same
measured telemetry `lightllama top` publishes, so nothing on the
line is invented (unknown values are omitted, indeterminate phases
get a sweeping bar instead of a made-up percentage).

## `run` and agent

```
[agent] step 2/20 ⠹ qwen4:35b-a3b prefill/CDN [█████░░░░░] 42% layer 12/40 prompt 30/72 experts[3,7,9] chunk blk.12.ffn_gate_exps.weight:expert7:… expert=7 8.0 MiB fetch/demand inflight=9 elapsed=4s cache 94% (94✓/6) cdn 340.0 MiB @2.1MiB/s elapsed 1m05s ETA 1m20s
⠸ qwen4:35b-a3b decode/cache [░░░░░░░░░░] 1% layer 5/40 token 6/512 elapsed 40s 0.15 tok/s ETA 56m13s
[agent] step 3/20 ⠹ ejecutando shell pid=4242 elapsed=3s cwd=/home/x/proyecto $ go test ./...
[agent] step 3/20 ⠸ buscando search_files "TODO" en /home/x/proyecto/main.go elapsed=2s cwd=/home/x/proyecto
```

- Phase: `loading` / `prefill` / `decode` (`generating` for
  external backends with no layer stream), suffixed `/CDN` while
  weight subranges are in flight/waiting on the CDN gate, or
  `/cache` while the turn has been served with zero cache misses.
- Bar: prefill = prompt positions (running chunk counts
  layer-by-layer), decode = generated/maxNew, else indeterminate.
- Also: layer `x/total`, last routed expert ids, the chunk being
  fetched/read (tensor/expert/bytes, source fetch→cdn/local/ssd,
  demand vs prefetch, in-flight count, its own elapsed), cache hit
  rate for this turn, CDN bytes + rate, elapsed, tok/s (decode,
  once measured), ETA (prefill/decode, once estimable).
- Agent tools get the same live line while they run, from the same
  shared activity telemetry `top` publishes (`activity.go`):
  `leyendo`/`escribiendo`/`buscando`/`listando` + tool + file path
  (search/list name the file being scanned), or `ejecutando shell`
  + child PID + elapsed + cwd + the exact command, control-escaped
  and safely truncated (240 runes, marker + original length). The
  permanent per-tool line repeats the final summary with exit code,
  and `top` keeps the finished record (state done/failed/denied,
  elapsed frozen) until the next tool.
- Plain `run`: the line clears when the reply starts streaming —
  the reply itself is the progress, and the two must not fight
  over the terminal. Agent mode buffers replies, so the line
  stays through decode; the permanent TTFT/tool/step lines print
  above it exactly once.

## `pull`

Live line while CDN headers map (elapsed, CDN requests/header
bytes), then a permanent summary: `✓ pulled <model> [bar] 100%`,
shards/tensors/experts/architecture/kind/size, capabilities,
index state, `weights downloaded: no …`, `next: lightllama run …`,
`success`.

## `update`

```
LightLlama update
  current:   1.9.0 (darwin/arm64)
  available: v2.0.0
  asset:     lightllama_v2.0.0_darwin_arm64.tar.gz (8.1 MiB)
downloading lightllama_v2.0.0_darwin_arm64.tar.gz ...
⠹ downloading … [██████████░░░░░░░░░░] 50% 4.0 MiB/8.1 MiB @2.0MiB/s ETA 2s elapsed 2s
✓ downloaded … (8.1 MiB) [████████████████████] 100%
✓ checksum OK: … (SHA-256 verified)
✓ updated: 1.9.0 -> v2.0.0 (…)
new version: v2.0.0 (takes effect on next run)
```

`--check` ends in `↑ update available: …` or `✓ no update: …`;
an already-current install ends in `✓ already up to date: …` and
downloads nothing. The main channel shows the same download bar
for the source tarball plus a `building main` spinner line. The
download bar is fed by real byte counts from the HTTP reader
(total = `ContentLength`; no percentage/ETA when undeclared).

## Controls

- Terminal only: pipes, redirects and tests get permanent lines
  only — no `\r` spam, no waiting lines.
- `LIGHTLLAMA_STATUS=0|off` disables, `=1|on` forces (demo in a
  pipe), `TERM=dumb` disables.
- `--verbose`/`--debug` (or an explicit `LIGHTLLAMA_PROGRESS`)
  keeps the per-token technical logs instead of the live line.
