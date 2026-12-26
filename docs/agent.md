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

Agent turns always report on stderr: step `n/max`, heartbeat every
5s while waiting (`waiting first token` / `generating`, elapsed),
TTFT when the first token streams, and one line per tool with its
duration. `LIGHTLLAMA_AGENT_HEARTBEAT=2s` changes the interval;
`LIGHTLLAMA_AGENT_MAX_STEPS` (default 20, max 100) caps the loop.
With a giant MoE the first token can still take minutes cold — the
heartbeat plus `lightllama top` in another terminal show exactly
what it is doing (CDN/cache/CPU) instead of a silent spinner.
