# LightLlama terminal agent (no DSH)

> **Development update (2026-12-30):** The REPL now accepts `files:<dir> [task]` as well as `/files:<dir> [task]`, including a pasted Markdown-escaped colon. `files:off` is equivalent to `/files off`; `files` alone remains ordinary text. The grant remains restricted to an existing directory and permission checks still apply. Regression cases cover inline tasks, scope-only commands, quoted paths, confirmation, revocation, invalid paths and one-shot input. Use `go test ./cmd/lightllama -run 'Test(TerminalAgent|RunChat|ParseAgentCommandArgs)' -count=1`. For the coding-latency case, see current status. See [current status and roadmap](current-status.md) and [source map](source-map.md).

LightLlama can act as a coding/file agent directly in the terminal.
Grant it one directory; the model gets tools over that tree and the
loop runs locally: model -> tool call -> execution -> result -> model,
until the model finishes verifiably (`finish` tool or `FINAL:`).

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
`edit_file` (exact unique replace), `shell` (any command, cwd =
granted root, captured output, **no timeout unless the model sets
`timeout_seconds`**, Ctrl-C cancels the command) and `finish`
(summary + verification evidence, called alone when done/blocked).
File tools can never leave the granted root — `..`, absolute paths
outside and symlink escapes are rejected in every permission mode.
Writes/edits keep a backup and a diff under
`<root>/.lightllama-agent/backups/`, and every write/edit/shell/denial
is appended to `<root>/.lightllama-agent/log.jsonl`.

## Persistent, resumable tasks (no arbitrary limits)

Every task is persisted atomically to
`<root>/.lightllama-agent/task.json` (0600) before the first model
call and after every step, tool batch, repair and pause: original
task, full history, step, tool/mutation/verification counters,
written paths, final summary/verification or pause reason. There is
**no default step cap** — a task that keeps making progress runs as
long as it needs. `LIGHTLLAMA_AGENT_MAX_STEPS=<n>` sets an explicit
per-turn cap (honoured uncapped); hitting it pauses the task
resumably instead of abandoning it. Resume an unfinished task by
saying `continúa` (also `sigue`/`reanuda`/`resume`) with the same
`--files` root, or by re-sending the same task: history, step and
counters are restored and the model is told not to repeat completed
calls. Starting a different task archives the old state as
`task-<id>.json`; a corrupt state file is moved aside as
`task.corrupt-*.json`, never silently destroyed. `/agent` shows the
task status/step/counters and the state path; granting a directory
with an unfinished task announces it.

A reply with no tool call is not automatically the final answer —
that was the classic failure after reading an HTML file, where the
model echoed the file or described it and the task ended undone.
Echoed file content, empty replies, invalid tool calls, prose
instead of acting on a file-change task, and repeated identical
calls (suppressed, cached result returned) are sent back with a
repair instruction restating the task and progress. Five
consecutive non-progress replies pause the task resumably (stall
detection, not a length limit: any successful tool batch resets the
streak). Plain answers to read-only questions, and explanations
after the user denies a change, finish normally.

Final verification: the system prompt requires verifying changes
(read/search back or run the relevant test/command) before
finishing; `finish` requires summary **and** verification evidence
(a bare `FINAL:` answer is the fallback); every written file is
checked deterministically to still exist inside the root before a
final is accepted; and claiming success after a failed shell
command is sent back once to fix or explain. Whether an independent
post-change check ran is recorded as `verified_after_mutation` in
the state — a mutation is never forced into an extra model turn
just to re-verify what the write/edit diff already proved.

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
Steps are unlimited by default (shown as `step n/∞`);
`LIGHTLLAMA_AGENT_MAX_STEPS=<n>` is an explicit, uncapped per-turn
cap that pauses the task resumably when hit (see above).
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


### Slow remote MoE model: avoid repeating expensive prefill

The M1 report showed 3,147 prompt tokens (TTFT 1,254.7 s), then a
second read of the same file, a change in thinking effort forcing 5,790
tokens of prefill, and three truncated 512/1024/2048-token tool calls.
The agent now pre-inspects metadata rather than injecting whole files,
uses compact tool signatures (the exact same runtime JSON schema still
validates each call), starts modification tasks with a 2,048-token
allowance, keeps that allowance across successful steps and asks for
small complete edits on truncation. One expansion to 4,096 is permitted;
another truncation at that cap pauses resumably instead of re-running
the same giant response. Explicit LIGHTLLAMA_MAX_NEW is respected.
Automatic thinking budget is 192 instead of 96 to avoid premature
template switches; invalid protocol/verification alone does not change
reasoning effort. Mutation receipts do not echo the generated diff into
the next model prompt; backups and exact file writes remain unchanged.
Set LIGHTLLAMA_AGENT_COMPACT_PROMPT=0 for full schema prompts.

A user can resume explicitly after a stall; the consecutive repair
streak starts fresh. This does not bypass permission checks or execute
truncated text. Large programs should use a valid skeleton followed by
small edit_file insertions and real validation, not a single enormous
write call. Existing task history may be expensive following a process
restart; new tasks start with metadata instead of eager file content.
