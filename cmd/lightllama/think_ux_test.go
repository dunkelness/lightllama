package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Santos' exact case: agent reads a folder, corrects an HTML file.
// Thinking must stream dimmed on stderr (never stdout), tools run,
// final answer is the only stdout.
func TestAgentThinkVisibleStreamingHTML(t *testing.T) {
	cliTestEnv(t)
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "index.html"), []byte("<h1>Hola</h2>\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	replies := []string{
		"Reviso la carpeta y leo el html.</think>" + `<tool_call>{"name":"read_file","arguments":{"path":"index.html"}}</tool_call>`,
		"La etiqueta de cierre está mal: h2 en vez de h1.</think>" + `<tool_call>{"name":"edit_file","arguments":{"path":"index.html","old":"</h2>","new":"</h1>"}}</tool_call>`,
		"Corregido.</think>HTML corregido: </h1>.",
	}
	var out, errOut bytes.Buffer
	err := runChat([]string{"--files", root, "--permission", "auto", "qwen4:35b-a3b", "corrige el html"},
		strings.NewReader(""), &out, &errOut, false, fakeAgentDeps(&replies))
	if err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(filepath.Join(root, "index.html"))
	if string(data) != "<h1>Hola</h1>\n" {
		t.Fatalf("html=%q", data)
	}
	for _, want := range []string{"[think]", "Reviso la carpeta", "etiqueta de cierre", "[agent] step 1/", "tool read_file", "tool edit_file", "budget=192"} {
		if !strings.Contains(errOut.String(), want) {
			t.Fatalf("stderr missing %q:\n%s", want, errOut.String())
		}
	}
	if strings.Contains(out.String(), "Reviso") || strings.Contains(out.String(), "<tool_call>") ||
		!strings.Contains(out.String(), "HTML corregido") {
		t.Fatalf("stdout=%q", out.String())
	}
}

func TestThinkOffHidesAndSetsEffort(t *testing.T) {
	cliTestEnv(t)
	var efforts []string
	depsFor := func(m Model) (chatDeps, error) {
		return chatDeps{mode: "native",
			setEffort: func(e string) { efforts = append(efforts, e) },
			native: func(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error) {
				r := "secreto</think>respuesta"
				onText(r)
				return r, nil
			}}, nil
	}
	var out, errOut bytes.Buffer
	in := strings.NewReader("/think off\nhola\n/think on\notra\n/bye\n")
	if err := runChat([]string{"qwen4:35b-a3b"}, in, &out, &errOut, true, depsFor); err != nil {
		t.Fatal(err)
	}
	if len(efforts) != 2 || efforts[0] != "off" || efforts[1] != "" {
		t.Fatalf("efforts=%v", efforts)
	}
	if strings.Count(errOut.String(), "secreto") != 1 {
		t.Fatalf("thinking should show only with /think on: %q", errOut.String())
	}
	if strings.Count(out.String(), "respuesta") != 2 {
		t.Fatalf("out=%q", out.String())
	}
}

func TestAgentThinkBudgetForcesAction(t *testing.T) {
	cliTestEnv(t)
	t.Setenv("LIGHTLLAMA_AGENT_THINK_TOKENS", "2")
	root := t.TempDir()
	replies := []string{
		strings.Repeat("pensando mucho ", 20), // never closes think
		"Hecho sin pensar.",
	}
	var efforts []string
	depsFor := func(m Model) (chatDeps, error) {
		return chatDeps{mode: "native",
			setEffort: func(e string) { efforts = append(efforts, e) },
			native: func(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error) {
				r := replies[0]
				replies = replies[1:]
				var sent strings.Builder
				for _, chunk := range strings.SplitAfter(r, " ") {
					sent.WriteString(chunk)
					if !onText(chunk) {
						return sent.String(), nil
					}
				}
				return r, nil
			}}, nil
	}
	var out, errOut bytes.Buffer
	err := runChat([]string{"--files", root, "--permission", "auto", "qwen4:35b-a3b", "haz algo"},
		strings.NewReader(""), &out, &errOut, false, depsFor)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(errOut.String(), "think budget reached") ||
		!strings.Contains(out.String(), "Hecho sin pensar") {
		t.Fatalf("out=%q err=%q", out.String(), errOut.String())
	}
	if len(efforts) != 2 || efforts[0] != "low" || efforts[1] != "off" {
		t.Fatalf("efforts=%v, want [low off]", efforts)
	}
}
