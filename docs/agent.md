# LightLlama terminal agent (no DSH)

LightLlama can act as a coding/file agent directly in the terminal.
Grant it one directory; the model gets tools over that tree and the
loop runs locally: model -> tool call -> execution -> result -> model,
until the model answers normally.

## Use

```bash
# Agent command (defaults: --files = current directory, permission ask)
lightllama agent qwen4:35b-a3b --files ~/proyecto --permission ask
lightllama agent qwen2.5:0.5b --files ~/proyecto --permission auto "crea hola.html con un hello world"

# Or inside run, grant on the fly:
lightllama run qwen4:35b-a3b
>>> /files:/Users/ti/proyecto crea hola.html y ábrelo con un servidor local
>>> /permission auto
>>> /agent
>>> /files off
```

One-shot also works: `lightllama run <model> "/files:/ruta haz X"`.

## Tools

`list_files`, `read_file`, `search_files` (literal), `write_file`,
`edit_file` (exact unique replace) and `shell` (any command, cwd =
granted root, captured output, timeout default 120s, max 1800s,
Ctrl-C cancels the command). File tools can never leave the granted
root — `..`, absolute paths outside and symlink escapes are rejected
in every permission mode. Writes/edits keep a backup and a diff under
`<root>/.lightllama-agent/backups/`, and every write/edit/shell/denial
is appended to `<root>/.lightllama-agent/log.jsonl`.

## Permissions

- `ask` (default): reads auto; every write/edit/shell asks `[y/N]`.
- `auto`: file writes/edits inside root auto; shell still asks.
- `full`: everything auto. Note shell is not sandboxed: cwd is the
  root, but a command can still touch the rest of the system. Use
  `full` only where you would run the commands yourself.

Non-interactive runs deny anything that would need confirmation.

## Progress (no silent deep-diving)

Agent turns always report on stderr: one permanent step `n/max`
line, then ONE live status line redrawn in place (never repeated
"waiting" lines) with phase (`loading`/`prefill`/`decode`, plus
`/CDN` or `/cache` for weight IO), a progress bar, layer `x/total`,
the experts the router just picked, the chunk being fetched
(tensor/expert/source/inflight), token count, cache hit rate,
CDN bytes/rate, elapsed, ETA and tok/s; while a tool runs the same
line shows the current activity — `leyendo`/`escribiendo`/
`buscando` + tool + file path, or `ejecutando shell` + child PID +
elapsed + cwd + the exact command (control-escaped, safely
truncated) — TTFT when the first token streams, and one permanent
line per tool with duration and final summary (path/command, cwd,
elapsed, PID/exit). The same live
line shows in plain `run` until the reply starts streaming (then
the reply itself is the progress). It only exists on a terminal:
pipes/logs get the permanent lines only, no `\r` spam.
`LIGHTLLAMA_STATUS=0` disables it, `=1` forces it; `--debug`
keeps the per-token technical logs instead.
`LIGHTLLAMA_AGENT_MAX_STEPS` (default 20, max 100) caps the loop.
With a giant MoE the first token can still take minutes cold — the
live line plus `lightllama top` in another terminal show exactly
what it is doing (CDN/cache/CPU) instead of a silent spinner.

## Thinking visibility

Model thinking streams live, dimmed, on stderr (`[think] ... [/think]`);
stdout stays the clean final answer. `/think on|off|auto` in the REPL
(env `LIGHTLLAMA_THINK`): auto shows thinking in interactive/agent
sessions and, in agent mode, drops reasoning effort to low and caps
thinking at 192 tokens/step (`LIGHTLLAMA_AGENT_THINK_TOKENS`, or
`/think budget <n|0>`; 0 = unlimited). Hitting the cap forces a tool
call/final answer next step with thinking off. `/think off` also sets
effort=off in the chat template. Each agent step prints think
mode/effort/budget and an ETA from the last measured tok/s.
