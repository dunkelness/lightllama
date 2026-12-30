package main

// Terminal agent: `lightllama agent <model> --files <root>` and, inside
// `lightllama run`, `/files:<root>` grant the model tools over one
// directory tree. The model proposes tool calls (parsed/validated by
// the toolcall package, same as serve); LightLlama executes them
// locally under an explicit permission mode and feeds results back
// until the model answers normally. No DSH / external harness needed.
//
// Permission modes (explicit, shown in the banner and /agent):
//   ask  - reads/search/list auto; every write/edit/shell confirmed
//   auto - writes/edits inside root auto; shell confirmed
//   full - everything auto (shell can still leave root: a command is
//          a command; cwd is root but nothing sandboxes it)
// File tools themselves can never leave root, symlink escapes
// included, in every mode.
//
// Tasks are persistent and resumable (terminal_agent_task.go):
// state in <root>/.lightllama-agent/task.json, no default step
// cap and no default shell timeout, repair retries for replies
// that are neither a tool call nor an acceptable final answer
// (the classic post-read HTML echo), duplicate-call stall
// detection, and a verified finish (finish tool or FINAL:).

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/dunkelness/lightllama/cmd/lightllama/toolcall"
)

type agentPermission string

const (
	permAsk  agentPermission = "ask"
	permAuto agentPermission = "auto"
	permFull agentPermission = "full"
)

func parseAgentPermission(s string) (agentPermission, error) {
	switch agentPermission(strings.ToLower(strings.TrimSpace(s))) {
	case permAsk, permAuto, permFull:
		return agentPermission(strings.ToLower(strings.TrimSpace(s))), nil
	default:
		return "", fmt.Errorf("permission %q, want ask, auto or full", s)
	}
}

const agentUsage = "lightllama agent <model> [--files <dir>] [--permission ask|auto|full] [--verbose] [prompt...]"

const agentSystemMarker = "[LightLlama terminal agent]"

const (
	agentMaxReadBytes   = 22 << 10 // bound explicit pages below the result cap
	agentDefaultReadBytes = 4096
	agentMaxWriteBytes  = 4 << 20
	agentMaxResultChars = 24000
	agentMaxShellOutput = 64 << 10
)

// agentWorkspace is one granted root. root is absolute and
// symlink-resolved; every tool path is checked against it after
// resolving symlinks of the deepest existing ancestor, so neither
// ".." nor a symlinked dir/file can escape.
type agentWorkspace struct {
	root string
}

func newAgentWorkspace(dir string) (*agentWorkspace, error) {
	if strings.TrimSpace(dir) == "" {
		return nil, fmt.Errorf("agent: empty --files path")
	}
	if dir == "~" || strings.HasPrefix(dir, "~/") {
		if h, err := os.UserHomeDir(); err == nil {
			if dir == "~" {
				dir = h
			} else {
				dir = filepath.Join(h, strings.TrimPrefix(dir, "~/"))
			}
		}
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		return nil, err
	}
	st, err := os.Stat(abs)
	if err != nil {
		return nil, fmt.Errorf("agent: --files %s: %w", dir, err)
	}
	if !st.IsDir() {
		return nil, fmt.Errorf("agent: --files %s is not a directory", dir)
	}
	return &agentWorkspace{root: canonicalRoot(abs)}, nil
}

func (w *agentWorkspace) inside(path string) bool {
	if path == w.root {
		return true
	}
	root := w.root
	if !strings.HasSuffix(root, string(filepath.Separator)) {
		root += string(filepath.Separator)
	}
	return strings.HasPrefix(path, root)
}

// resolve maps a model-supplied path (relative to root, or absolute
// inside root) to a real path guaranteed inside root. For paths that
// do not exist yet, the deepest existing ancestor is resolved and
// the remainder appended, so a symlinked parent cannot redirect a
// write outside.
func (w *agentWorkspace) resolve(p string) (string, error) {
	if strings.TrimSpace(p) == "" {
		p = "."
	}
	var joined string
	if filepath.IsAbs(p) {
		joined = filepath.Clean(p)
	} else {
		joined = filepath.Join(w.root, filepath.Clean(p))
	}
	if !w.inside(joined) {
		return "", fmt.Errorf("path %q escapes the granted root %s", p, w.root)
	}
	// Resolve symlinks from the deepest existing ancestor down.
	rest := []string{}
	cur := joined
	for {
		if resolved, err := filepath.EvalSymlinks(cur); err == nil {
			full := resolved
			for i := len(rest) - 1; i >= 0; i-- {
				full = filepath.Join(full, rest[i])
			}
			if !w.inside(full) {
				return "", fmt.Errorf("path %q escapes the granted root %s through a symlink", p, w.root)
			}
			return full, nil
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return "", fmt.Errorf("path %q cannot be resolved inside %s", p, w.root)
		}
		rest = append(rest, filepath.Base(cur))
		cur = parent
	}
}

func (w *agentWorkspace) rel(path string) string {
	if r, err := filepath.Rel(w.root, path); err == nil {
		return r
	}
	return path
}

// --- audit log + backups, under <root>/.lightllama-agent/ ---

func (w *agentWorkspace) stateDir() string {
	return filepath.Join(w.root, ".lightllama-agent")
}

func (w *agentWorkspace) safeStateDir() (string, error) {
	dir := w.stateDir()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	real, err := w.resolve(".lightllama-agent")
	if err != nil {
		return "", err
	}
	if st, err := os.Stat(real); err != nil || !st.IsDir() {
		return "", fmt.Errorf("agent state %s is not a directory", real)
	}
	return real, nil
}

func (w *agentWorkspace) logEvent(event string, fields map[string]any) {
	dir, err := w.safeStateDir()
	if err != nil {
		return
	}
	rec := map[string]any{"ts": time.Now().Format(time.RFC3339), "event": event}
	for k, v := range fields {
		rec[k] = v
	}
	b, err := json.Marshal(rec)
	if err != nil {
		return
	}
	f, err := os.OpenFile(filepath.Join(dir, "log.jsonl"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return
	}
	defer f.Close()
	f.Write(append(b, '\n'))
}

// backup copies the current file (if any) into
// .lightllama-agent/backups/<timestamp>/<relpath> and returns the
// backup path ("" when the file did not exist).
func (w *agentWorkspace) backup(path string) string {
	src, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer src.Close()
	st, err := src.Stat()
	if err != nil || !st.Mode().IsRegular() || st.Size() > 16<<20 {
		return ""
	}
	state, err := w.safeStateDir()
	if err != nil {
		return ""
	}
	stamp := time.Now().Format("20060102-150405.000000000")
	dst := filepath.Join(state, "backups", stamp, w.rel(path))
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return ""
	}
	if _, err := w.resolve(w.rel(filepath.Dir(dst))); err != nil {
		return ""
	}
	out, err := os.OpenFile(dst, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return ""
	}
	_, copyErr := io.Copy(out, io.LimitReader(src, (16<<20)+1))
	closeErr := out.Close()
	if copyErr != nil || closeErr != nil {
		os.Remove(dst)
		return ""
	}
	return dst
}

// simpleDiff renders a compact line diff (common prefix/suffix
// trimmed, context capped) for write/edit results and confirmations.
func simpleDiff(oldText, newText string) string {
	if oldText == newText {
		return "(no changes)"
	}
	oldLines := strings.Split(oldText, "\n")
	newLines := strings.Split(newText, "\n")
	prefix := 0
	for prefix < len(oldLines) && prefix < len(newLines) && oldLines[prefix] == newLines[prefix] {
		prefix++
	}
	suffix := 0
	for suffix < len(oldLines)-prefix && suffix < len(newLines)-prefix &&
		oldLines[len(oldLines)-1-suffix] == newLines[len(newLines)-1-suffix] {
		suffix++
	}
	var b strings.Builder
	fmt.Fprintf(&b, "@@ -%d,%d +%d,%d @@\n", prefix+1, len(oldLines)-prefix-suffix, prefix+1, len(newLines)-prefix-suffix)
	emit := func(sign string, lines []string) {
		const capLines = 60
		for i, l := range lines {
			if i == capLines {
				fmt.Fprintf(&b, "%s... (%d more lines)\n", sign, len(lines)-capLines)
				break
			}
			fmt.Fprintf(&b, "%s%s\n", sign, l)
		}
	}
	emit("-", oldLines[prefix:len(oldLines)-suffix])
	emit("+", newLines[prefix:len(newLines)-suffix])
	return strings.TrimRight(b.String(), "\n")
}

// --- tool definitions ---

func agentTools() []toolcall.Tool {
	schema := func(props string, required string) json.RawMessage {
		return json.RawMessage(`{"type":"object","properties":{` + props + `},"required":[` + required + `]}`)
	}
	str := func(desc string) string { return `{"type":"string","description":"` + desc + `"}` }
	num := func(desc string) string { return `{"type":"integer","description":"` + desc + `"}` }
	return []toolcall.Tool{
		{Name: "list_files", Description: "List files under a directory inside the granted root (recursive, relative paths).",
			Parameters: schema(`"path":`+str("directory relative to root, default .")+`,"max":`+num("max entries, default 200"), "")},
		{Name: "read_file", Description: "Read a text file inside the granted root.",
			Parameters: schema(`"path":`+str("file relative to root")+`,"offset":`+num("byte offset, default 0")+`,"limit":`+num("max bytes, default 4096; follow next offset for larger files"), `"path"`)},
		{Name: "search_files", Description: "Literal substring search across text files inside the granted root; returns path:line matches.",
			Parameters: schema(`"query":`+str("literal text to find")+`,"path":`+str("subdirectory relative to root, default .")+`,"max":`+num("max matches, default 50"), `"query"`)},
		{Name: "write_file", Description: "Create or overwrite a file inside the granted root (backup + diff are recorded).",
			Parameters: schema(`"path":`+str("file relative to root")+`,"content":`+str("full new content"), `"path","content"`)},
		{Name: "write_chunk", Description: "Transactional large source rewrite: start/append chunks, then commit a complete file. Original untouched until commit. Use byte offset from last receipt.",
   Parameters: schema(`"path":`+str("target file")+`,"mode":`+str("start, append, commit or discard")+`,"offset":`+num("exact byte offset from receipt; start uses 0")+`,"content":`+str("small source fragment; empty for commit/discard"), `"path","mode","offset"`)},
  {Name: "edit_file", Description: "Replace one exact, unique occurrence of old with new in a file inside the granted root.",
			Parameters: schema(`"path":`+str("file relative to root")+`,"old":`+str("exact text to replace, must occur once")+`,"new":`+str("replacement text"), `"path","old","new"`)},
		{Name: "shell", Description: "Run a shell command with cwd = granted root. Any command is allowed subject to the permission mode; output is captured. No timeout unless timeout_seconds is set; Ctrl-C cancels.",
			Parameters: schema(`"command":`+str("shell command line")+`,"timeout_seconds":`+num("optional; omit or 0 for no timeout"), `"command"`)},
		{Name: "finish", Description: "Finish the task. Call alone, only when the task is complete or genuinely blocked, after verifying changes (read/search back or run tests).",
			Parameters: schema(`"summary":`+str("what was done, or why blocked")+`,"verification":`+str("evidence: what you read/ran after the last change and its result"), `"summary","verification"`)},
	}
}

func agentSystemPrompt(ws *agentWorkspace, perm agentPermission, model Model) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%s Granted directory: %s. Use tools to read/search/write/edit files there and run shell (cwd=that dir). "+
		"File tools cannot leave it. Permission=%s. Inspect before editing; after any change, verify it (read/search back or run the relevant test/command) before finishing. "+
		"Never output file contents as your answer and never repeat a tool call whose result you already have. A write_chunk or finish must be emitted alone, then wait for the receipt. For a large rewrite use write_chunk(mode=start, offset=0), then append small complete fragments (about 200-350 tokens) at the exact byte offset in each receipt, and commit only when all source is complete. For read-only answers prefer plain FINAL: rather than a finish call. Original unchanged until commit. For small changes use edit_file. Never send a large whole-file call. "+
		"When the task is complete or genuinely blocked, call the finish tool alone with summary+verification evidence (or reply starting with FINAL:). "+
		"If denied/failed, adapt; never repeat a denied call.",
		agentSystemMarker, ws.root, perm)
	family:=toolcall.DetectFamily("", model.Architecture, model.Name)
 if !speedEnvEnabled("LIGHTLLAMA_AGENT_COMPACT_PROMPT") {
  b.WriteString(toolcall.Instruction(family,agentTools(),"auto",true))
 } else {
  // Retain the native protocol syntax and the full runtime schema validator,
  // but do not spend hundreds of remote-prefill tokens on JSON schemas.
  b.WriteString("\n\nYou can call tools. Arguments (optional marked ?):\n"+
   "list_files(path?, max?); read_file(path, offset?, limit?); search_files(query, path?, max?); "+
   "write_file(path, content); write_chunk(path, mode, offset, content?); edit_file(path, old, new); shell(command, timeout_seconds?); finish(summary, verification). "+
   "Paths relative to root; read_file defaults to 4096 bytes; follow its next offset ONLY when there is more; EOF means stop reading and act. offset/limit bytes, max and timeout_seconds integers, other arguments strings. "+
   "edit_file old must occur exactly once; write_file overwrites with backup; shell permission applies. ")
  instruction:=toolcall.Instruction(family,nil,"auto",true)
  if _,tail,ok:=strings.Cut(instruction,"When you need a tool");ok {b.WriteString("When you need a tool"+tail)}
 }
	return b.String()
}

// --- tool execution ---

type agentToolArgs struct {
	Path           string `json:"path"`
	Query          string `json:"query"`
	Content        string `json:"content"`
 Mode string `json:"mode"`
	Old            string `json:"old"`
	New            string `json:"new"`
	Command        string `json:"command"`
	Summary        string `json:"summary"`
	Verification   string `json:"verification"`
	Max            int    `json:"max"`
	Offset         int64  `json:"offset"`
	Limit          int64  `json:"limit"`
	TimeoutSeconds int    `json:"timeout_seconds"`
}

// needsConfirm reports whether a tool call requires user approval
// under perm. Reads never do.
func needsConfirm(perm agentPermission, tool string) bool {
	switch tool {
	case "list_files", "read_file", "search_files", "finish":
		return false
	case "write_file", "edit_file":
		return perm == permAsk
	case "shell":
		return perm != permFull
	default:
		return true
	}
}

func truncateAgentResult(s string) string {
	if len(s) <= agentMaxResultChars {
		return s
	}
	return s[:agentMaxResultChars] + fmt.Sprintf("\n... [truncated, %d chars total]", len(s))
}

// activityForCall builds the shared current-activity record for a
// tool call (activity.go): Spanish verb + tool + file path (or the
// exact shell command) + cwd, so the status line and `top` name
// precisely what is being read/written/searched/executed.
func (w *agentWorkspace) activityForCall(call toolcall.Call, state string) activityRecord {
	var args agentToolArgs
	_ = json.Unmarshal(call.Arguments, &args)
	rec := activityRecord{tool: call.Name, cwd: w.root, state: state}
	displayPath := func(p string) string {
		if resolved, err := w.resolve(p); err == nil {
			return resolved
		}
		if filepath.IsAbs(p) {
			return filepath.Clean(p)
		}
		return filepath.Join(w.root, filepath.Clean(p))
	}
	switch call.Name {
	case "list_files":
		rec.kind, rec.path = "listando", displayPath(orDot(args.Path))
	case "read_file":
		rec.kind, rec.path = "leyendo", displayPath(args.Path)
	case "search_files":
		rec.kind, rec.path, rec.detail = "buscando", displayPath(orDot(args.Path)), args.Query
	case "write_file", "write_chunk":
		rec.kind, rec.path = "escribiendo", displayPath(args.Path)
		rec.detail = fmt.Sprintf("%d bytes", len(args.Content))
	case "edit_file":
		rec.kind, rec.path = "escribiendo", displayPath(args.Path)
	case "shell":
		rec.kind, rec.command = "ejecutando", args.Command
	case "finish":
		rec.kind, rec.detail = "verificando", "finish"
	default:
		rec.kind = "ejecutando"
	}
	return rec
}

func (w *agentWorkspace) execute(call toolcall.Call) (string, error) {
	return w.executeActivity(call, 0)
}

// executeActivity runs one tool under the shared activity record
// id (0 = begin a fresh one; agentTurn passes the waiting record
// it opened for confirmation, so elapsed covers wait + run). The
// finished record stays visible with state/exit for `top`.
func (w *agentWorkspace) executeActivity(call toolcall.Call, id uint64) (string, error) {
	if id == 0 {
		id = beginCurrentActivity(w.activityForCall(call, "running"))
	} else {
		updateCurrentActivity(id, func(r *activityRecord) { r.state = "running" })
	}
	var args agentToolArgs
	if err := json.Unmarshal(call.Arguments, &args); err != nil {
		finishCurrentActivity(id, "failed")
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	var out string
	var err error
	switch call.Name {
	case "list_files":
		out, err = w.toolList(args, id)
	case "read_file":
		out, err = w.toolRead(args)
	case "search_files":
		out, err = w.toolSearch(args, id)
	case "write_file":
		out, err = w.toolWrite(args)
	case "edit_file":
		out, err = w.toolEdit(args)
	case "shell":
		out, err = w.toolShell(args, id)
	case "finish":
		if strings.TrimSpace(args.Summary) == "" || strings.TrimSpace(args.Verification) == "" {
			err = fmt.Errorf("finish: summary and verification are both required")
		} else {
			out = "finish accepted: " + args.Summary
		}
	default:
		err = fmt.Errorf("unknown tool %q", call.Name)
	}
	if err != nil {
		finishCurrentActivity(id, "failed")
	} else {
		finishCurrentActivity(id, "done")
	}
	return out, err
}

func (w *agentWorkspace) toolList(args agentToolArgs, activityID uint64) (string, error) {
	dir, err := w.resolve(args.Path)
	if err != nil {
		return "", err
	}
	max := args.Max
	if max <= 0 {
		max = 200
	}
	if max > 2000 {
		max = 2000
	}
	var entries []string
	lastAct := time.Time{}
	err = filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if time.Since(lastAct) > 20*time.Millisecond {
			lastAct = time.Now()
			updateCurrentActivity(activityID, func(r *activityRecord) { r.path = path })
		}
		if path == dir {
			return nil
		}
		name := d.Name()
		if d.IsDir() {
			if skipDirs[name] || name == ".lightllama-agent" {
				return filepath.SkipDir
			}
			return nil
		}
		// Never list through a symlink that leaves root.
		if d.Type()&os.ModeSymlink != 0 {
			if _, err := w.resolve(w.rel(path)); err != nil {
				return nil
			}
		}
		if info, err := d.Info(); err == nil {
			entries = append(entries, fmt.Sprintf("%s (%d bytes)", w.rel(path), info.Size()))
		} else {
			entries = append(entries, w.rel(path))
		}
		if len(entries) >= max {
			return io.EOF
		}
		return nil
	})
	if err != nil && err != io.EOF {
		return "", err
	}
	sort.Strings(entries)
	if len(entries) == 0 {
		return "(no files)", nil
	}
	return truncateAgentResult(strings.Join(entries, "\n")), nil
}

func (w *agentWorkspace) toolRead(args agentToolArgs) (string, error) {
	path, err := w.resolve(args.Path)
	if err != nil {
		return "", err
	}
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	if st, err := f.Stat(); err == nil && st.IsDir() {
		return "", fmt.Errorf("%s is a directory; use list_files", args.Path)
	}
	limit := args.Limit
	if limit <= 0 {
		limit = agentDefaultReadBytes
	}
	if limit > agentMaxReadBytes {
		limit = agentMaxReadBytes
	}
	if args.Offset < 0 {
		return "", fmt.Errorf("read_file: negative offset")
	}
	if args.Offset > 0 {
		if _, err := f.Seek(args.Offset, io.SeekStart); err != nil {
			return "", err
		}
	}
	data, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil {
		return "", err
	}
	truncated := int64(len(data)) > limit
	if truncated {
		data = data[:limit]
		// UTF-8 may span the page boundary. Back up at most one rune
		// (and only if its prefix is valid) so the next offset is exact.
		for n := 0; n < utf8.UTFMax-1 && len(data) > 0 && !utf8.Valid(data); n++ {
			if utf8.RuneStart(data[len(data)-1]) {
				data = data[:len(data)-1]
				break
			}
			data = data[:len(data)-1]
		}
	}
	if !utf8.Valid(data) {
		return "", fmt.Errorf("%s is not valid UTF-8 text (%d bytes read)", args.Path, len(data))
	}
	if truncated && len(data) == 0 {
		return "", fmt.Errorf("read_file: limit too small for one UTF-8 character")
	}
	out := fmt.Sprintf("[read_file %q offset=%d bytes=%d]\n%s", w.rel(path), args.Offset, len(data), string(data))
	if truncated {
		out += fmt.Sprintf("\n... [more data; read again with offset=%d]", args.Offset+int64(len(data)))
	} else {
		out += "\n[EOF: complete page; no further read needed]"
	}
	return out, nil
}

func (w *agentWorkspace) toolSearch(args agentToolArgs, activityID uint64) (string, error) {
	if args.Query == "" {
		return "", fmt.Errorf("search_files: empty query")
	}
	dir, err := w.resolve(args.Path)
	if err != nil {
		return "", err
	}
	max := args.Max
	if max <= 0 {
		max = 50
	}
	if max > 500 {
		max = 500
	}
	var matches []string
	lastAct := time.Time{}
	_ = filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil || len(matches) >= max {
			if len(matches) >= max {
				return io.EOF
			}
			return nil
		}
		if d.IsDir() {
			if skipDirs[d.Name()] || d.Name() == ".lightllama-agent" {
				return filepath.SkipDir
			}
			return nil
		}
		if _, err := w.resolve(w.rel(path)); err != nil {
			return nil // symlink escape: never search outside
		}
		info, err := d.Info()
		if err != nil || info.Size() > 2<<20 {
			return nil
		}
		// Name the file being searched right now (throttled).
		if time.Since(lastAct) > 20*time.Millisecond {
			lastAct = time.Now()
			updateCurrentActivity(activityID, func(r *activityRecord) { r.path = path })
		}
		data, err := os.ReadFile(path)
		if err != nil || !utf8.Valid(data) || bytes.IndexByte(data, 0) >= 0 {
			return nil
		}
		for i, line := range strings.Split(string(data), "\n") {
			if strings.Contains(line, args.Query) {
				matches = append(matches, fmt.Sprintf("%s:%d: %s", w.rel(path), i+1, strings.TrimSpace(line)))
				if len(matches) >= max {
					return io.EOF
				}
			}
		}
		return nil
	})
	if len(matches) == 0 {
		return fmt.Sprintf("(no matches for %q)", args.Query), nil
	}
	return truncateAgentResult(strings.Join(matches, "\n")), nil
}

func (w *agentWorkspace) writeWithBackup(path, content string) (diff, backup string, err error) {
	if len(content) > agentMaxWriteBytes {
		return "", "", fmt.Errorf("content %d bytes exceeds %d limit", len(content), agentMaxWriteBytes)
	}
	if st, err := os.Stat(path); err == nil && st.Size() > 16<<20 {
		return "", "", fmt.Errorf("existing file %d bytes exceeds 16MiB agent edit limit", st.Size())
	}
	old, _ := os.ReadFile(path)
	backup = w.backup(path)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return "", backup, err
	}
	// Re-resolve after MkdirAll: a parent created through a symlink
	// race must still land inside root.
	real, err := w.resolve(w.rel(path))
	if err != nil {
		return "", backup, err
	}
	mode := os.FileMode(0o644)
	if st, err := os.Stat(real); err == nil {
		mode = st.Mode().Perm()
	}
	tmpFile, err := os.CreateTemp(filepath.Dir(real), ".lightllama-tmp-*")
	if err != nil {
		return "", backup, err
	}
	tmp := tmpFile.Name()
	defer os.Remove(tmp)
	if err := tmpFile.Chmod(mode); err != nil {
		tmpFile.Close()
		return "", backup, err
	}
	if _, err := tmpFile.WriteString(content); err != nil {
		tmpFile.Close()
		return "", backup, err
	}
	if err := tmpFile.Close(); err != nil {
		return "", backup, err
	}
	// Parent must still resolve inside root immediately before rename.
	if _, err := w.resolve(w.rel(filepath.Dir(real))); err != nil {
		return "", backup, err
	}
	if err := os.Rename(tmp, real); err != nil {
		return "", backup, err
	}
	return simpleDiff(string(old), content), backup, nil
}

func (w *agentWorkspace) toolWrite(args agentToolArgs) (string, error) {
	path, err := w.resolve(args.Path)
	if err != nil {
		return "", err
	}
	diff, backup, err := w.writeWithBackup(path, args.Content)
	if err != nil {
		return "", err
	}
	w.logEvent("write_file", map[string]any{"path": w.rel(path), "bytes": len(args.Content), "backup": backup})
	return truncateAgentResult(fmt.Sprintf("wrote %s (%d bytes, backup=%s)\n%s", w.rel(path), len(args.Content), orNone(backup), diff)), nil
}

func (w *agentWorkspace) toolEdit(args agentToolArgs) (string, error) {
	path, err := w.resolve(args.Path)
	if err != nil {
		return "", err
	}
	if st, err := os.Stat(path); err != nil {
		return "", err
	} else if st.Size() > 16<<20 {
		return "", fmt.Errorf("edit_file: %s exceeds 16MiB agent edit limit", args.Path)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	text := string(data)
	n := strings.Count(text, args.Old)
	if args.Old == "" || n == 0 {
		return "", fmt.Errorf("edit_file: old text not found in %s", args.Path)
	}
	if n > 1 {
		return "", fmt.Errorf("edit_file: old text occurs %d times in %s; include more context to make it unique", n, args.Path)
	}
	updated := strings.Replace(text, args.Old, args.New, 1)
	diff, backup, err := w.writeWithBackup(path, updated)
	if err != nil {
		return "", err
	}
	w.logEvent("edit_file", map[string]any{"path": w.rel(path), "backup": backup})
	return truncateAgentResult(fmt.Sprintf("edited %s (backup=%s)\n%s", w.rel(path), orNone(backup), diff)), nil
}

func orNone(s string) string {
	if s == "" {
		return "none (new file)"
	}
	return s
}

type cappedBuffer struct {
	buf bytes.Buffer
	max int
}

func (c *cappedBuffer) Write(p []byte) (int, error) {
	if c.buf.Len() < c.max {
		room := c.max - c.buf.Len()
		if len(p) > room {
			c.buf.Write(p[:room])
		} else {
			c.buf.Write(p)
		}
	}
	return len(p), nil
}

func (w *agentWorkspace) toolShell(args agentToolArgs, activityID uint64) (string, error) {
	if strings.TrimSpace(args.Command) == "" {
		return "", fmt.Errorf("shell: empty command")
	}
	// No arbitrary timeout: only an explicit timeout_seconds from
	// the model bounds the command. Ctrl-C always cancels it (not
	// the whole agent).
	timeout := args.TimeoutSeconds
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	cancel := context.CancelFunc(func() {})
	if timeout > 0 {
		ctx, cancel = context.WithTimeout(ctx, time.Duration(timeout)*time.Second)
	}
	defer cancel()
	var cmd *exec.Cmd
	if runtime.GOOS == "windows" {
		cmd = exec.CommandContext(ctx, "cmd", "/C", args.Command)
	} else {
		cmd = exec.CommandContext(ctx, "sh", "-c", args.Command)
	}
	cmd.Dir = w.root
	cmd.Env = os.Environ()
	configureAgentShell(cmd)
	out := &cappedBuffer{max: agentMaxShellOutput}
	cmd.Stdout = out
	cmd.Stderr = out
	cmd.WaitDelay = 2 * time.Second
	start := time.Now()
	err := cmd.Start()
	pid := 0
	if err == nil {
		pid = cmd.Process.Pid
		updateCurrentActivity(activityID, func(r *activityRecord) { r.childPID = pid })
		err = cmd.Wait()
	}
	elapsed := time.Since(start)
	exit := 0
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			exit = ee.ExitCode()
		} else {
			exit = -1
		}
	}
	updateCurrentActivity(activityID, func(r *activityRecord) {
		r.childPID = pid
		r.exitCode = &exit
	})
	w.logEvent("shell", map[string]any{"command": args.Command, "exit": exit, "pid": pid, "ms": elapsed.Milliseconds()})
	result := fmt.Sprintf("$ %s\n(exit=%d, pid=%d, %s, cwd=%s)\n%s", args.Command, exit, pid, elapsed.Round(time.Millisecond), w.root, out.buf.String())
	if ctx.Err() == context.DeadlineExceeded {
		result += fmt.Sprintf("\n[killed: timeout %ds]", timeout)
	} else if ctx.Err() != nil {
		result += "\n[cancelled by user]"
	}
	return truncateAgentResult(result), nil
}

// describeCall is the one-line summary shown for confirmation/progress.
func describeCall(call toolcall.Call) string {
	var args agentToolArgs
	_ = json.Unmarshal(call.Arguments, &args)
	switch call.Name {
	case "shell":
		return "shell: " + args.Command
	case "finish":
		return "finish: " + truncateAgentLine(args.Summary, 120)
	case "search_files":
		return fmt.Sprintf("search_files %q in %s", args.Query, orDot(args.Path))
	case "write_file":
		return fmt.Sprintf("write_file %s (%d bytes)", args.Path, len(args.Content))
 case "write_chunk": return fmt.Sprintf("write_chunk %s %s offset=%d (%d new bytes)",args.Mode,args.Path,args.Offset,len(args.Content))
	case "edit_file":
		return fmt.Sprintf("edit_file %s", args.Path)
	default:
		return fmt.Sprintf("%s %s", call.Name, orDot(args.Path))
	}
}

func orDot(s string) string {
	if s == "" {
		return "."
	}
	return s
}

// previewCall adds a bounded diff to write/edit confirmations so
// approval is informed, without executing anything.
func (w *agentWorkspace) previewCall(call toolcall.Call) string {
	what := describeCall(call)
	if call.Name != "write_file" && call.Name != "edit_file" {
		return what
	}
	var args agentToolArgs
	if json.Unmarshal(call.Arguments, &args) != nil {
		return what
	}
	path, err := w.resolve(args.Path)
	if err != nil {
		return what + " [rejected: " + err.Error() + "]"
	}
	oldBytes, _ := os.ReadFile(path)
	old := string(oldBytes)
	next := args.Content
	if call.Name == "edit_file" {
		if strings.Count(old, args.Old) != 1 {
			return what + " [edit target not unique/found]"
		}
		next = strings.Replace(old, args.Old, args.New, 1)
	}
	diff := simpleDiff(old, next)
	if len(diff) > 4000 {
		diff = diff[:4000] + "\n... [diff truncated]"
	}
	return what + "\n" + diff
}

// --- agent loop on a chatSession ---

// agentMaxSteps is the explicit per-turn step cap, 0 = unlimited
// (the default). A long task is bounded by progress/stall
// detection and Ctrl-C, not by an arbitrary step count; a user
// who sets LIGHTLLAMA_AGENT_MAX_STEPS gets exactly that cap,
// uncapped, and the task pauses resumably when it is hit.
func agentMaxSteps() int {
	if v := strings.TrimSpace(os.Getenv("LIGHTLLAMA_AGENT_MAX_STEPS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	return 0
}

// enableAgent grants root to the session and installs/refreshes the
// agent system prompt. An unfinished persisted task for this root
// is announced (not auto-run): "continúa" resumes it, a new task
// archives it.
func (s *chatSession) enableAgent(root string, perm agentPermission) error {
	ws, err := newAgentWorkspace(root)
	if err != nil {
		return err
	}
	s.agentWS = ws
	s.agentPerm = perm
	s.refreshAgentSystem()
	fmt.Fprintf(s.out, "Agent on: files=%s permission=%s (tools: list/read/search/write/chunk/edit/shell/finish; /permission ask|auto|full, /files off to revoke)\n", ws.root, perm)
	if saved, err := ws.loadTask(); err != nil {
		fmt.Fprintf(s.errOut, "[agent] %v\n", err)
	} else if saved.unfinished() {
		fmt.Fprintf(s.out, "[agent] unfinished task (%s, step %d, %d tool calls): %s\n[agent] say 'continúa' to resume it, or give a new task (the old one is archived)\n",
			saved.Status, saved.Step, saved.ToolCalls, truncateAgentLine(saved.Task, 160))
	}
	return nil
}

func (s *chatSession) disableAgent() {
	if cur := s.currentAgentTask(); cur.unfinished() && s.agentWS != nil {
		cur.Status = agentTaskPaused
		cur.PauseReason = "agent revoked with /files off"
		s.persistAgentTask(cur)
		fmt.Fprintf(s.out, "[agent] unfinished task saved to %s; re-grant the directory and say 'continúa' to resume\n", s.agentWS.taskStatePath())
	}
	s.setAgentTask(nil)
	s.agentWS = nil
	var kept []ChatMessage
	for _, m := range s.history {
		if m.Role == "system" && strings.HasPrefix(m.Content, agentSystemMarker) {
			continue
		}
		kept = append(kept, m)
	}
	s.history = kept
	fmt.Fprintln(s.out, "Agent off: file/shell tools revoked.")
}

func (s *chatSession) refreshAgentSystem() {
	if s.agentWS == nil {
		return
	}
	prompt := agentSystemPrompt(s.agentWS, s.agentPerm, s.opts.model)
	for i, m := range s.history {
		if m.Role == "system" && strings.HasPrefix(m.Content, agentSystemMarker) {
			s.history[i].Content = prompt
			return
		}
	}
	s.history = append([]ChatMessage{{Role: "system", Content: prompt}}, s.history...)
}

// confirm asks the user on the terminal. Non-interactive sessions
// deny (never silently approve).
func (s *chatSession) confirm(what string) bool {
	if !s.interactive {
		fmt.Fprintf(s.errOut, "[agent] denied (non-interactive, permission=%s): %s\n", s.agentPerm, what)
		return false
	}
	fmt.Fprintf(s.out, "[agent] allow %s? [y/N] ", what)
	sc := s.scanner
	if sc == nil {
		sc = bufio.NewScanner(s.in)
		sc.Buffer(make([]byte, 0, 64*1024), 10*1024*1024)
		s.scanner = sc
	}
	if !sc.Scan() {
		return false
	}
	ans := strings.ToLower(strings.TrimSpace(sc.Text()))
	return ans == "y" || ans == "yes" || ans == "s" || ans == "si" || ans == "sí"
}

// agentTurn runs the model<->tool loop for the newest user message
// already appended to history. The task is persisted before the
// first model call and after every step/batch/repair/pause
// (terminal_agent_task.go) and resumes with "continúa". There is
// no default step cap: the loop ends on a verified finish, an
// explicit LIGHTLLAMA_AGENT_MAX_STEPS cap, an error, or stall
// (agentMaxRepairStreak consecutive non-progress replies), and
// every non-finish exit leaves a resumable paused task instead of
// silently abandoning it. Progress is always visible on stderr:
// one permanent step line, then ONE live status line redrawn in
// place (see activity.go/progress_ux.go — no repeated "waiting"
// lines), TTFT, and one permanent line per tool.
func (s *chatSession) agentTurn() error {
	if s.agentWS == nil {
		return s.turn()
	}
	s.refreshAgentSystem()
	state := s.beginAgentTask()
	s.agentNewLimit = min(16384,max(agentInitialOutputLimit(state.Task),state.ActionMaxNew))
 if state.DraftPath!="" {s.agentNewLimit=max(2048,s.agentNewLimit)}
 state.ActionMaxNew=s.agentNewLimit
 // A direct directory-listing request needs no model inference, no
 // prefill, no tool-call syntax and no shell permission. Only a narrow
 // explicit intent is handled; compound requests still use the model.
 if !state.resumed && speedEnvEnabled("LIGHTLLAMA_AGENT_DIRECT_LIST") && isAgentDirectList(state.Task) {
  if listing,err:=s.agentWS.directRootListing();err==nil {
   state.Step++;state.ToolCalls++;state.LastTool="list_files"
   fmt.Fprintln(s.errOut,"[agent] direct local directory listing (no inference)")
   s.history=append(s.history,ChatMessage{Role:"assistant",Content:listing})
   s.completeAgentTask(state,listing,"Direct real directory listing")
   s.agentNewLimit=0
   return nil
  }
 }
	// Changing Qwen reasoning effort changes the FIRST system token
	// sequence and invalidates the entire KV/SSM prefix. Once an
	// automatic-mode repair switches it off, keep it stable until
	// the task ends instead of alternating low/off on every step.
	stableRepairOff := s.thinkMode == "auto" && s.usesThinkingPrompt() && (state.resumed || (agentTaskHasVerb(state.Task,agentFileActionVerbs) && speedEnvEnabled("LIGHTLLAMA_AGENT_ACTION_FIRST"))) &&
		!s.thinkBudgetSet && strings.TrimSpace(os.Getenv("LIGHTLLAMA_AGENT_THINK_TOKENS")) == "" &&
		!strings.EqualFold(strings.TrimSpace(os.Getenv("LIGHTLLAMA_AGENT_RESUME_ACTION_FIRST")), "0")
	if stableRepairOff {
		s.thinkForceOff = true
		fmt.Fprintln(s.errOut, "[agent] automatic task in action-first mode; /think on overrides")
	}
	defer func() { s.agentNewLimit = 0; s.thinkForceOff = false }()
	maxSteps := agentMaxSteps() // 0 = unlimited

	// repair sends a non-progress reply back for another try, or
	// pauses the task resumably when the stall streak is spent.
	repair := func(reason string) error {
		state.RepairStreak++
		if state.RepairStreak > agentMaxRepairStreak {
			return s.pauseAgentTask(state, fmt.Sprintf(
				"model made no progress %d times in a row (last: %s)", state.RepairStreak, reason))
		}
		fmt.Fprintf(s.errOut, "[agent] repair %d/%d: %s\n", state.RepairStreak, agentMaxRepairStreak, reason)
		// A correction is an action, not another long reasoning step.
		// Only a reasoning-only reply warrants changing the template.
		// Protocol/verification repair keeps the existing KV/SSM prefix.
		if strings.Contains(reason, "thinking budget") || strings.Contains(reason, "empty reply") {
			s.thinkForceOff = true
			stableRepairOff = s.thinkMode == "auto"
		}
		if strings.Contains(reason, "verify") || strings.Contains(reason, "failed (exit=") {
			state.VerificationAsked = true
		}
		s.history = append(s.history, ChatMessage{Role: "user", Content: state.repairInstruction(reason)})
		s.persistAgentTask(state)
		return nil
	}

	for stepInTurn := 1; maxSteps == 0 || stepInTurn <= maxSteps; stepInTurn++ {
		s.compactAgentHistory(state, false)
		state.Step++
		state.Status = agentTaskRunning
		s.persistAgentTask(state)
		fmt.Fprintf(s.errOut, "[agent] step %d/%s model=%s engine=%s (Ctrl-C cancels)\n",
			state.Step, agentStepsLabel(maxSteps), s.opts.model.Name, s.plannedEngine())
		if b := s.agentThinkBudget(); b > 0 {
			eta := "ETA unknown until first tokens"
			if s.lastTokPerS > 0 {
				eta = fmt.Sprintf("think ETA ≤%s at %.2f tok/s", (time.Duration(float64(b)/s.lastTokPerS) * time.Second).Round(time.Second), s.lastTokPerS)
			}
			fmt.Fprintf(s.errOut, "[agent] think=%s effort=%s budget=%d tokens, %s (/think on|off|auto, /think budget <n>)\n",
				s.thinkMode, s.thinkEffort(), b, eta)
		}
		s.agentFirstChunk.Store(false)
		s.statusPrefix = fmt.Sprintf("[agent] step %d/%s", state.Step, agentStepsLabel(maxSteps))
		err := s.turn()
		s.statusPrefix = ""
		if s.agentInterrupted {
			if len(s.history)>0 && s.history[len(s.history)-1].Role=="assistant" {s.history=s.history[:len(s.history)-1]}
			return s.pauseAgentTask(state,"generation interrupted by user; no pending tool executed")
		}
		if err != nil {
			state.Status = agentTaskPaused
			state.PauseReason = err.Error()
			s.persistAgentTask(state)
			fmt.Fprintf(s.errOut, "[agent] task paused at step %d (state: %s); resume with 'continúa'\n",
				state.Step, s.agentWS.taskStatePath())
			return err
		}
		s.persistAgentTask(state)
		if len(s.history) == 0 || s.history[len(s.history)-1].Role != "assistant" {
			// Empty generation: no assistant message was kept.
			// The old loop returned silently here, losing the task.
			if rerr := repair("empty reply (no tool call, no answer)"); rerr != nil {
				return rerr
			}
			continue
		}
		if s.thinkBudgetHit {
			// Thinking cap reached: force action next step with
			// thinking off. Counts toward stall, not a step cap.
			fmt.Fprintf(s.errOut, "[agent] think budget reached (%d tokens); forcing tool call/final answer with think off\n", s.agentThinkBudget())
			s.thinkForceOff = true
			// Do not retain an empty/aborted assistant reply in the next prompt.
			s.history = s.history[:len(s.history)-1]
			if rerr := repair("thinking budget reached without a tool call or final answer"); rerr != nil {
				return rerr
			}
			continue
		}
		s.thinkForceOff = stableRepairOff
		reply := s.history[len(s.history)-1].Content
		res, perr := toolcall.Parse(reply, agentTools(), toolcall.Options{
			Family:   toolcall.DetectFamily("", s.opts.model.Architecture, s.opts.model.Name),
			Parallel: true, MaxCalls: 8, Repair: true,
		})
		if perr != nil && res.Attempted {
			var protocolErr *toolcall.Error
			if errors.As(perr, &protocolErr) && protocolErr.Kind == toolcall.ErrUnterminated &&
				strings.TrimSpace(os.Getenv("LIGHTLLAMA_MAX_NEW")) == "" {
    // Recover unambiguous complete source lines into the private draft,
    // never execute partial calls. If we cannot salvage, grow rather
    // than repeating the same inadequate budget.
    if args,ok:=recoverTruncatedAgentFragment(reply);ok {
     if receipt,err:=state.recoverDraft(s.agentWS,args);err==nil {
      s.history=s.history[:len(s.history)-1]
      state.RepairStreak=0
      s.agentNewLimit=max(2048,s.agentNewLimit)
      state.ActionMaxNew=s.agentNewLimit
      fmt.Fprintf(s.errOut,"[agent] recovered %d bytes into a private draft; original unchanged\n",len(args.Content))
      s.history=append(s.history,ChatMessage{Role:"user",Content:receipt})
      s.persistAgentTask(state)
      continue
     }
    }
    old:=s.agentNewLimit
    s.agentNewLimit=nextAgentOutputLimit(max(old,s.agentLastMaxNew))
    state.ActionMaxNew=s.agentNewLimit
    fmt.Fprintf(s.errOut,"[agent] truncated tool reply; automatic max_new %d -> %d (context permitting); use complete write_chunk fragments or a small edit\n",old,s.agentNewLimit)
			}
			fmt.Fprintf(s.errOut, "[agent] invalid tool call: %v; asking model to repair\n", perr)
			// No call executed: discard the invalid assistant attempt
			// instead of growing the next prompt with malformed XML.
			s.history = s.history[:len(s.history)-1]
			if rerr := repair("invalid tool call: " + perr.Error()); rerr != nil {
				return rerr
			}
			continue
		}
		if len(res.Calls) == 0 {
			// The post-read trap: prose or echoed file content
			// with no tool call is NOT automatically the final
			// answer. assessFinal decides from task progress.
			summary, accept, reason := state.assessFinal(reply)
			if !accept {
				// This answer was rejected and no action was taken. Do
				// not force another expensive prefill of echoed source.
				s.history = s.history[:len(s.history)-1]
				if rerr := repair(reason); rerr != nil {
					return rerr
				}
				continue
			}
			if verr := state.verifyWrittenFiles(s.agentWS); verr != nil {
				s.history = s.history[:len(s.history)-1] // rejected final, not progress
				if rerr := repair("final verification failed: " + verr.Error()); rerr != nil {
					return rerr
				}
				continue
			}
			state.RepairStreak = 0
			s.completeAgentTask(state, summary, summary)
			return nil
		}

		// Tool batch. A finish call is honoured after the rest of
		// the batch, and only if nothing in it failed.
		var results []string
		var finishArgs *agentToolArgs
		batchFailed := false
		progress := false
		for _, call := range res.Calls {
			var args agentToolArgs
			_ = json.Unmarshal(call.Arguments, &args)
			if call.Name == "finish" {
				fa := args
				finishArgs = &fa
				continue
			}
			// Duplicate stall: the exact same non-shell call as
			// the previous one, with no mutation in between,
			// returns the cached result plus a repair warning
			// instead of re-reading/re-writing forever.
			sig := call.Name + "\x00" + string(call.Arguments)
			if sig == state.lastCallSig && call.Name != "shell" && state.lastResultText != "" {
				fmt.Fprintf(s.errOut, "[agent] duplicate %s call suppressed (result already in context)\n", call.Name)
				results = append(results, fmt.Sprintf(
					"Tool result (%s): DUPLICATE call suppressed; you already have this exact result:\n%s\nDo not call %s with the same arguments again; take the next step of the task or finish.",
					call.Name, "(already present in history; not copied again)", call.Name))
				batchFailed = true // not progress; repair streak applies below
				continue
			}
			what := s.agentWS.previewCall(call)
   confirmNeeded:=needsConfirm(s.agentPerm,call.Name)
   resultName:=call.Name
   if call.Name=="write_chunk" {
    confirmNeeded=args.Mode=="commit" && s.agentPerm==permAsk
    if args.Mode=="commit" {resultName="write_file";what+="\n"+state.draftPreview(s.agentWS,args)}
   }
   activityID := beginCurrentActivity(s.agentWS.activityForCall(call, "waiting"))
			if confirmNeeded && !s.confirm(what) {
				finishCurrentActivity(activityID, "denied")
				fmt.Fprintf(s.errOut, "[agent] denied: %s\n", what)
				s.agentWS.logEvent("denied", map[string]any{"tool": call.Name, "what": what})
				state.noteToolResult(resultName, args, "", nil, true)
				results = append(results, fmt.Sprintf("Tool result (%s): DENIED by user (permission=%s). Do not retry this call; adapt or explain.", call.Name, s.agentPerm))
				state.lastCallSig=sig
				state.lastResultText="DENIED"
				progress = true // a first denial is information, repeated denial is a duplicate
				continue
			}
			fmt.Fprintf(s.errOut, "[agent] tool %s\n", what)
			t0 := time.Now()
			var live *liveStatus
			if !s.debug && os.Getenv("LIGHTLLAMA_PROGRESS") == "" {
				prefix := fmt.Sprintf("[agent] step %d/%s", state.Step, agentStepsLabel(maxSteps))
				live = startLiveStatus(s.errOut, 200*time.Millisecond, func(tick int) string {
					cur, chunk, _, _ := sharedActivitySnapshot(time.Now())
					line := prefix + " " + spinner(tick) + " " + formatCurrentActivity(cur)
					if chunk != nil && chunk.State == "running" {
						line += " " + formatChunkActivity(chunk)
					}
					return line
				})
			}
			var out string;var terr error
   if call.Name=="write_chunk" {
    updateCurrentActivity(activityID,func(r *activityRecord){r.state="running"})
    out,terr=state.applyDraft(s.agentWS,args)
    if terr!=nil{finishCurrentActivity(activityID,"failed")}else{finishCurrentActivity(activityID,"done")}
    if state.DraftPath!="" {s.agentNewLimit=max(2048,s.agentNewLimit);state.ActionMaxNew=s.agentNewLimit}
   }else{out,terr=s.agentWS.executeActivity(call,activityID)}
			if live != nil {
				live.Stop()
			}
			cur, _, _, _ := sharedActivitySnapshot(time.Now())
			summary := formatCurrentActivity(cur)
			state.noteToolResult(resultName, args, out, terr, false)
			if terr != nil {
				fmt.Fprintf(s.errOut, "[agent] tool %s failed: %v (%s)\n", call.Name, terr, summary)
				results = append(results, fmt.Sprintf("Tool result (%s): ERROR: %v", call.Name, terr))
				batchFailed = true
				continue
			}
			fmt.Fprintf(s.errOut, "[agent] tool %s done in %s (%d chars) %s\n", call.Name, time.Since(t0).Round(time.Millisecond), len(out), summary)
			results = append(results, fmt.Sprintf("Tool result (%s):\n%s", call.Name, agentContextToolResult(resultName,out)))
			if call.Name != "shell" {
				state.lastCallSig = sig
				state.lastResultText = out
			} else {
				state.lastCallSig = ""
				state.lastResultText = ""
			}
			progress = true
		}

		if finishArgs != nil && !batchFailed {
			if len(results) > 0 {
				s.history = append(s.history, ChatMessage{Role: "user",
					Content: strings.Join(results, "\n\n")})
				results = nil
			}
			if strings.TrimSpace(finishArgs.Summary) == "" || strings.TrimSpace(finishArgs.Verification) == "" {
				if rerr := repair("finish call without summary/verification evidence"); rerr != nil {
					return rerr
				}
				continue
			}
			if r := state.finishGateReason(finishArgs.Summary); r != "" {
				if rerr := repair(r); rerr != nil {
					return rerr
				}
				continue
			}
			if verr := state.verifyWrittenFiles(s.agentWS); verr != nil {
				if rerr := repair("final verification failed: " + verr.Error()); rerr != nil {
					return rerr
				}
				continue
			}
			state.RepairStreak = 0
			s.completeAgentTask(state, finishArgs.Summary, finishArgs.Verification)
			return nil
		}
		if finishArgs != nil && batchFailed {
			results = append(results, "Tool result (finish): NOT accepted; another call in the batch failed or was a duplicate. Fix that first, verify, then finish.")
		}
		if progress && !batchFailed {
			state.RepairStreak = 0
			// Keep the successful task's allowance across steps rather than
			// forcing another 512/1024/2048-token failed rewrite.
			s.thinkForceOff = stableRepairOff
		} else if !progress {
			// Whole batch was duplicates/failures: stall accounting.
			state.RepairStreak++
			if state.RepairStreak > agentMaxRepairStreak {
				s.history = append(s.history, ChatMessage{Role: "user",
					Content: strings.Join(results, "\n\n")})
				return s.pauseAgentTask(state, fmt.Sprintf(
					"model made no progress %d times in a row (duplicate/failed tool calls)", state.RepairStreak))
			}
		}
		s.history = append(s.history, ChatMessage{Role: "user",
			Content: strings.Join(results, "\n\n") + "\n\nContinue the task: call more tools if needed; after any change verify it, then finish with the finish tool (summary+verification) or a FINAL: answer."})
		s.persistAgentTask(state)
	}
	// Only reachable with an explicit user-set cap.
	return s.pauseAgentTask(state, fmt.Sprintf(
		"explicit LIGHTLLAMA_AGENT_MAX_STEPS=%d reached for this turn", maxSteps))
}

// parseFilesDirective recognises the explicit /files: and files:
// spellings (including pasted Markdown's escaped colon), plus /files
// followed by whitespace. Bare "files" is not a command, so ordinary
// prose cannot accidentally enable the agent. Quote paths with spaces.
func parseFilesDirective(line string) (path, task string, ok bool) {
	trimmed := strings.TrimSpace(line)
	var rest string
	switch {
	case strings.HasPrefix(trimmed, "/files:"):
		rest = strings.TrimSpace(strings.TrimPrefix(trimmed, "/files:"))
	case strings.HasPrefix(trimmed, "files:"):
		rest = strings.TrimSpace(strings.TrimPrefix(trimmed, "files:"))
	case strings.HasPrefix(trimmed, `/files\:`):
		rest = strings.TrimSpace(strings.TrimPrefix(trimmed, `/files\:`))
	case strings.HasPrefix(trimmed, `files\:`):
		rest = strings.TrimSpace(strings.TrimPrefix(trimmed, `files\:`))
	case trimmed == "/files":
		return "", "", true
	case strings.HasPrefix(trimmed, "/files ") || strings.HasPrefix(trimmed, "/files\t"):
		rest = strings.TrimSpace(trimmed[len("/files"):])
	default:
		return "", "", false
	}
	if rest == "" {
		return "", "", true
	}
	if rest[0] == '"' || rest[0] == '\'' {
		if unquoted, err := strconv.Unquote(rest); err == nil {
			return unquoted, "", true
		}
		// Quoted path followed by a task: scan for closing quote.
		quote := rest[0]
		for i := 1; i < len(rest); i++ {
			if rest[i] == quote && rest[i-1] != '\\' {
				raw := rest[:i+1]
				if quote == '\'' {
					raw = strconv.Quote(rest[1:i])
				}
				if unquoted, err := strconv.Unquote(raw); err == nil {
					return unquoted, strings.TrimSpace(rest[i+1:]), true
				}
				break
			}
		}
	}
	fields := strings.Fields(rest)
	path = fields[0]
	task = strings.TrimSpace(strings.TrimPrefix(rest, path))
	return path, task, true
}

// parseAgentCommandArgs translates `agent <model> [--files dir]
// [--permission mode] [prompt...]` (flags may come before or after
// the model) into run args. Everything after the first prompt word
// that is not a known flag is prompt text.
func parseAgentCommandArgs(args []string) ([]string, error) {
	files := ""
	perm := string(permAsk)
	model := ""
	var prompt []string
	i := 0
	for i < len(args) {
		a := args[i]
		switch {
		case a == "--files" && i+1 < len(args):
			files = args[i+1]
			i += 2
		case strings.HasPrefix(a, "--files="):
			files = strings.TrimPrefix(a, "--files=")
			i++
		case a == "--permission" && i+1 < len(args):
			perm = args[i+1]
			i += 2
		case strings.HasPrefix(a, "--permission="):
			perm = strings.TrimPrefix(a, "--permission=")
			i++
		case a == "--model" && i+1 < len(args):
			model = args[i+1]
			i += 2
		case a == "--verbose" || a == "--debug":
			prompt = append([]string{a}, prompt...) // handled below via runArgs prefix
			i++
		case model == "":
			model = a
			i++
		default:
			prompt = append(prompt, args[i:]...)
			i = len(args)
		}
	}
	if model == "" {
		return nil, fmt.Errorf("usage: %s", agentUsage)
	}
	if _, err := parseAgentPermission(perm); err != nil {
		return nil, err
	}
	if files == "" {
		if _, _, ok := parseFilesDirective(strings.Join(prompt, " ")); !ok {
			cwd, err := os.Getwd()
			if err != nil {
				return nil, err
			}
			files = cwd
		}
	}
	runArgs := []string{"--permission", perm}
	if files != "" {
		runArgs = append(runArgs, "--files", files)
	}
	// --verbose/--debug collected at prompt head belong before model.
	var flags []string
	for len(prompt) > 0 && (prompt[0] == "--verbose" || prompt[0] == "--debug") {
		flags = append(flags, prompt[0])
		prompt = prompt[1:]
	}
	runArgs = append(runArgs, flags...)
	runArgs = append(runArgs, model)
	runArgs = append(runArgs, prompt...)
	return runArgs, nil
}

// runTerminalAgentCommand is `lightllama agent <model> ...`: same
// REPL/one-shot as run, with the agent granted from the start.
func runTerminalAgentCommand(args []string) error {
	runArgs, err := parseAgentCommandArgs(args)
	if err != nil {
		return err
	}
	interactive := false
	if st, err := os.Stdin.Stat(); err == nil && st.Mode()&os.ModeCharDevice != 0 {
		interactive = true
	}
	return runChat(runArgs, os.Stdin, os.Stdout, os.Stderr, interactive, productionChatDeps)
}

// isLegacyAgentArgs preserves `lightllama agent <existing-dir>
// <prompt...>` (plan report) when the first arg is a real directory
// and no agent flags/model are present.
func isLegacyAgentArgs(args []string) bool {
	if len(args) == 0 || strings.HasPrefix(args[0], "-") {
		return false
	}
	for _, a := range args {
		if a == "--files" || strings.HasPrefix(a, "--files=") || a == "--permission" ||
			strings.HasPrefix(a, "--permission=") || a == "--model" {
			return false
		}
	}
	st, err := os.Stat(args[0])
	return err == nil && st.IsDir()
}

// agentCommand handles /files, /files:<dir>, /permission and /agent
// in the REPL (a /files directive with a task is handled earlier in
// runChat so the task runs in the same turn).
func (s *chatSession) agentCommand(line string, fields []string) error {
	switch {
	case fields[0] == "/agent":
		if s.agentWS == nil {
			fmt.Fprintln(s.out, "Agent off. Grant a directory with /files:<dir> [task] or --files <dir>.")
		} else {
			maxSteps := "unlimited"
			if n := agentMaxSteps(); n > 0 {
				maxSteps = fmt.Sprintf("%d/turn (explicit)", n)
			}
			fmt.Fprintf(s.out, "Agent on: files=%s permission=%s tools=list/read/search/write/edit/shell/finish max_steps=%s log=%s task_state=%s\n",
				s.agentWS.root, s.agentPerm, maxSteps, filepath.Join(s.agentWS.stateDir(), "log.jsonl"), s.agentWS.taskStatePath())
			if saved, err := s.agentWS.loadTask(); err == nil && saved != nil {
				fmt.Fprintf(s.out, "[agent] task %s step=%d tool_calls=%d mutations=%d verified=%v: %s\n",
					saved.Status, saved.Step, saved.ToolCalls, saved.Mutations, saved.Verified, truncateAgentLine(saved.Task, 160))
				if saved.unfinished() {
					fmt.Fprintln(s.out, "[agent] say 'continúa' to resume it")
				}
			}
		}
		return nil
	case fields[0] == "/permission":
		if len(fields) != 2 {
			return fmt.Errorf("unknown /permission command (want: /permission ask|auto|full)")
		}
		perm, err := parseAgentPermission(fields[1])
		if err != nil {
			return err
		}
		s.agentPerm = perm
		s.refreshAgentSystem()
		fmt.Fprintf(s.out, "Agent permission=%s (ask: confirm writes+shell; auto: writes auto, shell confirmed; full: everything auto)\n", perm)
		return nil
	default: // /files or /files:<dir>
		path, _, ok := parseFilesDirective(line)
		if !ok || path == "" {
			if s.agentWS == nil {
				fmt.Fprintln(s.out, "Agent off. Usage: /files:<dir> [task]")
			} else {
				fmt.Fprintf(s.out, "Agent files=%s permission=%s (/files off revokes)\n", s.agentWS.root, s.agentPerm)
			}
			return nil
		}
		if path == "off" {
			s.disableAgent()
			return nil
		}
		return s.enableAgent(path, s.agentPerm)
	}
}

// cleanAgentReply strips echoed tool-instruction/system text that
// transcript-prompt backends (llama.cpp fallback) sometimes repeat
// before the actual tool call or answer.
func cleanAgentReply(text string) string {
	// Never trim structured data or pick one call out of a malformed
	// batch. The validator, not a string heuristic, owns tool syntax.
	probe := toolcall.MaskJSONToolPayloads(text)
	if probe != text || strings.Contains(probe, "<tool_call>") ||
		strings.Contains(probe, "<function=") || strings.Contains(probe, "[TOOL_CALLS]") ||
		strings.Contains(probe, "DSML｜") || strings.Contains(probe, "<|tool_call|>") ||
		strings.Contains(probe, "<start_function_call>") || strings.Contains(probe, "<function_calls>") ||
		strings.Contains(probe, "<|python_tag|>") || strings.Contains(probe, "<｜tool▁call") {
		return strings.TrimSpace(text)
	}
	if idx := strings.Index(text, "You can call tools."); idx >= 0 {
		if idx == 0 || strings.TrimSpace(text[:idx]) == "" {
			if nl := strings.LastIndex(text, "\n\n"); nl >= 0 {
				tail := strings.TrimSpace(text[nl:])
				if tail != "" && !strings.Contains(tail, "arguments schema") {
					return tail
				}
			}
			return strings.TrimSpace(text)
		}
		return strings.TrimSpace(text[:idx])
	}
	return strings.TrimSpace(text)
}

 // Mutations get space to emit complete code from the first attempt.
 // Talk/list/read tasks keep the ordinary 512-token default. An explicit
 // LIGHTLLAMA_MAX_NEW always wins in chat.turn.
// Exact, read-only phrases: deliberately no fuzzy matching or command
// generation. Compound requests must still be handled by the agent.
func isAgentDirectList(prompt string)bool {
 p:=strings.Trim(strings.ToLower(strings.TrimSpace(prompt))," .!¡¿?")
 switch p {
 case "que hay en esa carpeta","qué hay en esa carpeta","que hay en esta carpeta","qué hay en esta carpeta","listame el contenido","lístame el contenido","lista el contenido de la carpeta","lista los archivos de esta carpeta","list files","list the files in this directory":
  return true
 }
 return false
}
func (w *agentWorkspace) directRootListing()(string,error){
 entries,err:=os.ReadDir(w.root)
 if err!=nil{return "",err}
 var b strings.Builder
 fmt.Fprintf(&b,"Contenido de %s:\n",w.root)
 count:=0
 for _,e:=range entries{
  if e.Name()==".lightllama-agent"{continue}
  if _,err:=w.resolve(e.Name());err!=nil{continue}
  if count>=200 {b.WriteString("… (primeras 200 entradas)\n");break}
  if e.IsDir(){fmt.Fprintf(&b,"- %s/\n",e.Name())}else if info,err:=e.Info();err==nil {fmt.Fprintf(&b,"- %s (%d bytes)\n",e.Name(),info.Size())}else{fmt.Fprintf(&b,"- %s\n",e.Name())}
  count++
 }
 if count==0 {b.WriteString("(carpeta vacía)")}
 return b.String(),nil
}

func nextAgentOutputLimit(current int) int {
 // Keep the task itself unbounded, but one call must fit in context.
 // A malformed short response can still need more room on retry.
 return min(16384,max(1024,2*min(current,16384)))
}
func agentInitialOutputLimit(task string) int {
 if agentTaskHasVerb(task,agentFileActionVerbs) {return 2048}
 return 512
}

// The generated patch is already in the assistant tool call. Sending the
// diff back doubles that source in expensive prefill. Keep the receipt,
// including backup path; real file reads/tests remain available.
func agentContextToolResult(name,out string) string {
 if name=="write_file" || name=="edit_file" {
  first,_,_:=strings.Cut(out,"\n")
  return first+"\nMutation applied. Verify the changed file or run tests before finishing."
 }
 return out
}


// A transaction fragment or finish is explicitly a standalone action.
// Stop the text stream at a strictly valid closing delimiter; no tool is
// executed here. The normal agent parser, permission and commit gates
// still validate the complete returned reply.
func agentCompleteStreamAction(text string, model Model) bool {
 text=strings.TrimSpace(text)
 if !strings.HasSuffix(text,"</tool_call>")&&!strings.HasSuffix(text,"</function>"){return false}
 res,err:=toolcall.Parse(text,agentTools(),toolcall.Options{Family:toolcall.DetectFamily("",model.Architecture,model.Name),Parallel:false,MaxCalls:1,Repair:false})
 if err!=nil||len(res.Calls)!=1||len(res.Repairs)!=0||strings.TrimSpace(res.Content)!=""{return false}
 return res.Calls[0].Name=="write_chunk"||res.Calls[0].Name=="finish"
}
