package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/dunkelness/lightllama/cmd/lightllama/toolcall"
)

func fakeAgentDeps(replies *[]string) func(Model) (chatDeps, error) {
	return func(m Model) (chatDeps, error) {
		return chatDeps{mode: "native", native: func(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error) {
			if len(*replies) == 0 {
				return "sin más respuestas", nil
			}
			r := (*replies)[0]
			*replies = (*replies)[1:]
			if onText != nil {
				onText(r)
			}
			return r, nil
		}}, nil
	}
}

func TestTerminalAgentLoopWriteAndShell(t *testing.T) {
	root := t.TempDir()
	replies := []string{
		`<tool_call>{"name":"write_file","arguments":{"path":"hola.txt","content":"hola agente\n"}}</tool_call>`,
		`<tool_call>{"name":"shell","arguments":{"command":"cat hola.txt && pwd"}}</tool_call>`,
		"Hecho: creado hola.txt y verificado.",
	}
	var out, errOut bytes.Buffer
	err := runChat([]string{"--files", root, "--permission", "full", "qwen2.5:0.5b", "crea hola.txt"},
		strings.NewReader(""), &out, &errOut, false, fakeAgentDeps(&replies))
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(root, "hola.txt"))
	if err != nil || string(data) != "hola agente\n" {
		t.Fatalf("file=%q err=%v", data, err)
	}
	if strings.Contains(out.String(), "<tool_call>") || strings.Contains(out.String(), "You can call tools") {
		t.Fatalf("agent stdout polluted: %q", out.String())
	}
	if !strings.Contains(out.String(), "Hecho: creado") {
		t.Fatalf("out=%q", out.String())
	}
	for _, want := range []string{"[agent] step 1/", "first token", "tool write_file", "tool shell done"} {
		if !strings.Contains(errOut.String(), want) {
			t.Fatalf("stderr missing %q:\n%s", want, errOut.String())
		}
	}
	// No repeated waiting heartbeat, no CR status spam on a pipe:
	// progress is one live line on a terminal only (progress_ux.go).
	if strings.Contains(errOut.String(), "waiting") || strings.Contains(errOut.String(), "\r") {
		t.Fatalf("stderr has waiting/CR spam:\n%q", errOut.String())
	}
	if _, err := os.Stat(filepath.Join(root, ".lightllama-agent", "log.jsonl")); err != nil {
		t.Fatalf("log missing: %v", err)
	}
}

func TestTerminalAgentFilesDirectiveAndAskDeny(t *testing.T) {
	root := t.TempDir()
	replies := []string{
		`<tool_call>{"name":"write_file","arguments":{"path":"x.txt","content":"x"}}</tool_call>`,
		"Entendido, no escribo.",
	}
	var out, errOut bytes.Buffer
	in := strings.NewReader("/files:" + root + " crea x.txt\nn\n/bye\n")
	err := runChat([]string{"qwen2.5:0.5b"}, in, &out, &errOut, true, fakeAgentDeps(&replies))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(root, "x.txt")); !os.IsNotExist(err) {
		t.Fatalf("denied write happened, stat err=%v", err)
	}
	if !strings.Contains(errOut.String(), "denied") || !strings.Contains(out.String(), "allow write_file") {
		t.Fatalf("out=%q err=%q", out.String(), errOut.String())
	}
}

func TestTerminalAgentSymlinkEscapeAndEditBackup(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	if err := os.WriteFile(filepath.Join(outside, "secret.txt"), []byte("secreto"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(root, "link")); err != nil {
		t.Skipf("symlink unavailable: %v", err)
	}
	ws, err := newAgentWorkspace(root)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ws.resolve("link/secret.txt"); err == nil {
		t.Fatal("symlink escape not rejected")
	}
	if _, err := ws.resolve("../fuera.txt"); err == nil {
		t.Fatal(".. escape not rejected")
	}
	// Edit with backup + diff.
	if err := os.WriteFile(filepath.Join(root, "a.txt"), []byte("uno\ndos\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	replies := []string{
		`<tool_call>{"name":"edit_file","arguments":{"path":"a.txt","old":"dos","new":"DOS"}}</tool_call>`,
		`<tool_call>{"name":"search_files","arguments":{"query":"DOS"}}</tool_call>`,
		"Editado.",
	}
	var out, errOut bytes.Buffer
	if err := runChat([]string{"--files", root, "--permission", "auto", "qwen2.5:0.5b", "edita"},
		strings.NewReader(""), &out, &errOut, false, fakeAgentDeps(&replies)); err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(filepath.Join(root, "a.txt"))
	if string(data) != "uno\nDOS\n" {
		t.Fatalf("edited=%q", data)
	}
	backups, _ := filepath.Glob(filepath.Join(root, ".lightllama-agent", "backups", "*", "a.txt"))
	if len(backups) != 1 {
		t.Fatalf("backups=%v", backups)
	}
}

func TestTerminalAgentShellTimeoutAndParse(t *testing.T) {
	root := t.TempDir()
	ws, err := newAgentWorkspace(root)
	if err != nil {
		t.Fatal(err)
	}
	out, err := ws.execute(mustCall(t, "shell", `{"command":"sleep 5","timeout_seconds":1}`))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "timeout 1s") {
		t.Fatalf("out=%q", out)
	}
	if path, task, ok := parseFilesDirective("/files:/tmp/x haz algo"); !ok || path != "/tmp/x" || task != "haz algo" {
		t.Fatalf("parse=%q %q %v", path, task, ok)
	}
	if !needsConfirm(permAsk, "write_file") || needsConfirm(permAuto, "write_file") ||
		!needsConfirm(permAuto, "shell") || needsConfirm(permFull, "shell") || needsConfirm(permAsk, "read_file") {
		t.Fatal("permission matrix wrong")
	}
}

func mustCall(t *testing.T, name, args string) toolcall.Call {
	t.Helper()
	return toolcall.Call{Name: name, Arguments: []byte(args)}
}

func TestParseAgentCommandArgsFlagsAfterModel(t *testing.T) {
	got, err := parseAgentCommandArgs([]string{"qwen2.5:0.5b", "--files", "/tmp/x", "--permission", "full", "haz", "algo"})
	if err != nil {
		t.Fatal(err)
	}
	want := "--permission full --files /tmp/x qwen2.5:0.5b haz algo"
	if strings.Join(got, " ") != want {
		t.Fatalf("got %q want %q", strings.Join(got, " "), want)
	}
}

func TestTerminalAgentStateSymlinkAndQuotedFiles(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	if err := os.Symlink(outside, filepath.Join(root, ".lightllama-agent")); err != nil {
		t.Skipf("symlink unavailable: %v", err)
	}
	ws, err := newAgentWorkspace(root)
	if err != nil {
		t.Fatal(err)
	}
	ws.logEvent("write_file", map[string]any{"path": "x"})
	if _, err := os.Stat(filepath.Join(outside, "log.jsonl")); !os.IsNotExist(err) {
		t.Fatalf("state symlink escape wrote outside: %v", err)
	}
	if path, task, ok := parseFilesDirective(`/files:"/tmp/con espacios" haz algo`); !ok || path != "/tmp/con espacios" || task != "haz algo" {
		t.Fatalf("quoted parse=%q %q %v", path, task, ok)
	}
	if path, _, ok := parseFilesDirective("/files:~"); !ok || path != "~" {
		t.Fatalf("tilde parse=%q %v", path, ok)
	}
	homeWS, err := newAgentWorkspace("~")
	if err != nil {
		t.Fatal(err)
	}
	home, _ := os.UserHomeDir()
	if homeWS.root != canonicalRoot(home) {
		t.Fatalf("tilde root=%q home=%q", homeWS.root, home)
	}
}

func TestTerminalAgentPreviewDiff(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "a.txt"), []byte("antes\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	ws, err := newAgentWorkspace(root)
	if err != nil {
		t.Fatal(err)
	}
	preview := ws.previewCall(mustCall(t, "edit_file", `{"path":"a.txt","old":"antes","new":"después"}`))
	if !strings.Contains(preview, "-antes") || !strings.Contains(preview, "+después") {
		t.Fatalf("preview=%q", preview)
	}
}

func TestTerminalAgentFilesAliases(t *testing.T) {
    for _, prefix := range []string{"/files:", "files:", `/files\:`, `files\:`, "/files ", "/files\t"} {
        t.Run(prefix, func(t *testing.T) {
            for _, inline := range []bool{false,true} {
                path := filepath.Join(t.TempDir(), "con espacios")
                if err := os.MkdirAll(path, 0o755); err != nil { t.Fatal(err) }
                replies := []string{
                    `<tool_call>{"name":"write_file","arguments":{"path":"x.txt","content":"ok"}}</tool_call>`,
                    "FINAL: creado",
                }
                var out, errOut bytes.Buffer
                directive := prefix + "\"" + path + "\""
                sep := "\n"
                if inline { sep = " " }
                input := directive + sep + "crea x.txt\ny\nfiles:off\n/bye\n"
                if err := runChat([]string{"qwen2.5:0.5b"}, strings.NewReader(input), &out, &errOut, true, fakeAgentDeps(&replies)); err != nil { t.Fatal(err) }
                if data, err := os.ReadFile(filepath.Join(path,"x.txt")); err != nil || string(data)!="ok" { t.Fatalf("file=%q err=%v; out=%s stderr=%s",data,err,out.String(),errOut.String()) }
                if !strings.Contains(out.String(),"allow write_file") || !strings.Contains(out.String(),"Agent off:") { t.Fatalf("out=%s stderr=%s",out.String(),errOut.String()) }
                if err := os.Remove(filepath.Join(path,"x.txt")); err != nil { t.Fatal(err) }
            }
        })
    }
    for _, line := range []string{"files are useful", "please files:/tmp/x", "files_extra:/tmp/x"} {
        if _, _, ok := parseFilesDirective(line); ok { t.Fatalf("ordinary prose parsed as grant: %q",line) }
    }
}

func TestTerminalAgentFilesAliasOneShotAndInvalidPath(t *testing.T) {
    root := t.TempDir()
    replies := []string{
        `<tool_call>{"name":"write_file","arguments":{"path":"x.txt","content":"ok"}}</tool_call>`,
        "FINAL: creado",
    }
    var out, errOut bytes.Buffer
    if err := runChat([]string{"--permission","auto","qwen2.5:0.5b","files:"+root+" crea x.txt"},strings.NewReader(""), &out,&errOut,false,fakeAgentDeps(&replies)); err != nil { t.Fatal(err) }
    if data, err := os.ReadFile(filepath.Join(root,"x.txt")); err != nil || string(data)!="ok" { t.Fatalf("file=%q err=%v",data,err) }
    native := &fakeChatEngine{chunks:[]string{"normal"}}
    out.Reset(); errOut.Reset()
    if err := runChat([]string{"qwen2.5:0.5b"}, strings.NewReader("files:"+filepath.Join(root,"missing")+" haz esto\n/bye\n"),&out,&errOut,true,chatDepsFor(native,nil,"native")); err != nil { t.Fatal(err) }
    if native.calls != 0 || !strings.Contains(errOut.String(),"Error:") { t.Fatalf("calls=%d out=%s stderr=%s",native.calls,out.String(),errOut.String()) }
}
