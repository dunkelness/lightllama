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

// Split shapes at EOS/max_new: content after </think> is never
// lost, a second unclosed block does not eat a usable answer, and
// endedInThink is only the forcing signal.
func TestSplitThinkReplyTruncatedShapes(t *testing.T) {
	cases := []struct {
		raw          string
		starts       bool
		reason, cont string
		ended        bool
	}{
		{"pensando</think>respuesta", true, "pensando", "respuesta", false},
		{"pensando</think>respuesta", false, "pensando", "respuesta", false},
		{"<think>p</think>antes <think>q</think>después", false, "p\nq", "antes después", false},
		{"<think>p</think>respuesta <think>otra vez sin cerrar", false, "p\notra vez sin cerrar", "respuesta", true},
		{"pensando sin cerrar", true, "pensando sin cerrar", "", true},
		{"pensando</thi", true, "pensando", "", true},
		{"<thinking>p</thinking>ok", false, "p", "ok", false},
		{"</think>directo", true, "", "directo", false},
		{"sin think", false, "", "sin think", false},
		{"<think>p</think>ok</think>más", false, "p", "okmás", false},
		{"", true, "", "", true},
	}
	for _, c := range cases {
		r, co, e := splitThinkReply(c.raw, c.starts)
		if r != c.reason || co != c.cont || e != c.ended {
			t.Errorf("splitThinkReply(%q,%v)=(%q,%q,%v) want (%q,%q,%v)", c.raw, c.starts, r, co, e, c.reason, c.cont, c.ended)
		}
	}
}

// Streaming parser: tags split across chunks, stray close
// swallowed, bare thinking in one chunk reclassified.
func TestChatThinkParserChunked(t *testing.T) {
	collect := func(p *chatThinkParser, chunks ...string) (think, content string) {
		for _, c := range chunks {
			for _, d := range p.push(c) {
				think += d.Thinking
				content += d.Content
			}
		}
		for _, d := range p.flush() {
			think += d.Thinking
			content += d.Content
		}
		return think, content
	}
	if th, co := collect(newChatThinkParser(true), "pen", "sando</thi", "nk>res", "puesta"); th != "pensando" || co != "respuesta" {
		t.Fatalf("chunked close: think=%q content=%q", th, co)
	}
	if th, co := collect(newChatThinkParser(false), "pensando</think>respuesta"); th != "pensando" || co != "respuesta" {
		t.Fatalf("bare one-chunk: think=%q content=%q", th, co)
	}
	if th, co := collect(newChatThinkParser(false), "<think>p</think>ok</think>más"); th != "p" || co != "okmás" {
		t.Fatalf("stray close: think=%q content=%q", th, co)
	}
	if th, co := collect(newChatThinkParser(true), "pensando</thi"); th != "pensando" || co != "" {
		t.Fatalf("partial close at EOS: think=%q content=%q", th, co)
	}
}

// Budget exceeded in the same chunk that closes think and carries
// the tool call: the call executes, no forced re-ask discards it.
func TestAgentThinkBudgetDoesNotDiscardContentAfterThink(t *testing.T) {
	cliTestEnv(t)
	t.Setenv("LIGHTLLAMA_AGENT_THINK_TOKENS", "2")
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "a.txt"), []byte("hola"), 0o644); err != nil {
		t.Fatal(err)
	}
	replies := []string{
		strings.Repeat("pensando mucho ", 20) + `</think><tool_call>{"name":"read_file","arguments":{"path":"a.txt"}}</tool_call>`,
		"listo</think>Leído: hola.",
	}
	var out, errOut bytes.Buffer
	err := runChat([]string{"--files", root, "--permission", "auto", "qwen4:35b-a3b", "lee a.txt"},
		strings.NewReader(""), &out, &errOut, false, fakeAgentDeps(&replies))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(errOut.String(), "think budget reached") || !strings.Contains(errOut.String(), "tool read_file") ||
		!strings.Contains(out.String(), "Leído: hola") {
		t.Fatalf("out=%q err=%q", out.String(), errOut.String())
	}
}

// EOS/max_new inside think with no answer (streaming and
// non-streaming backends) and immediate EOS: agent forces the
// next step with think off instead of ending in silence.
func TestAgentEndedInThinkForcesAction(t *testing.T) {
	for _, streaming := range []bool{true, false} {
		cliTestEnv(t)
		root := t.TempDir()
		replies := []string{"pensando y se corta", "Hecho."}
		var efforts []string
		depsFor := func(m Model) (chatDeps, error) {
			return chatDeps{mode: "native",
				setEffort: func(e string) { efforts = append(efforts, e) },
				native: func(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error) {
					r := replies[0]
					replies = replies[1:]
					if streaming {
						onText(r)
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
		if !strings.Contains(out.String(), "Hecho.") || !strings.Contains(errOut.String(), "ended with no answer/tool call") {
			t.Fatalf("streaming=%v out=%q err=%q", streaming, out.String(), errOut.String())
		}
		if len(efforts) != 2 || efforts[0] != "low" || efforts[1] != "off" {
			t.Fatalf("streaming=%v efforts=%v, want [low off]", streaming, efforts)
		}
	}
}

func TestAgentImmediateEOSForcesAction(t *testing.T) {
	cliTestEnv(t)
	root := t.TempDir()
	replies := []string{"", "Hecho tras EOS."}
	var out, errOut bytes.Buffer
	err := runChat([]string{"--files", root, "--permission", "auto", "qwen4:35b-a3b", "haz algo"},
		strings.NewReader(""), &out, &errOut, false, fakeAgentDeps(&replies))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "Hecho tras EOS") {
		t.Fatalf("out=%q err=%q", out.String(), errOut.String())
	}
}

// Native plain chat retries once even when EOS occurs well before
// max_new, including a closed reasoning block followed by no content.
func TestPlainChatEndedInThinkRetriesThinkOff(t *testing.T) {
	for _, tc := range []struct {
		name, maxNew, first string
	}{
		{"max-new", "4", "pensando y se corta"},
		{"early-eos", "512", "pensando"},
		{"closed-without-answer", "512", "pensando</think>"},
		{"immediate-eos", "512", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cliTestEnv(t)
			t.Setenv("LIGHTLLAMA_THINK", "auto")
			t.Setenv("LIGHTLLAMA_MAX_NEW", tc.maxNew)
			replies := []string{tc.first, "Respuesta directa."}
			var efforts []string
			var histories [][]ChatMessage
			depsFor := func(m Model) (chatDeps, error) {
				return chatDeps{mode: "native",
					setEffort: func(e string) { efforts = append(efforts, e) },
					native: func(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error) {
						histories = append(histories, append([]ChatMessage(nil), messages...))
						if len(replies) == 0 {
							t.Fatal("more than one retry")
						}
						r := replies[0]
						replies = replies[1:]
						onText(r)
						return r, nil
					}}, nil
			}
			var out, errOut bytes.Buffer
			if err := runChat([]string{"qwen4:35b-a3b", "hola"}, strings.NewReader(""), &out, &errOut, false, depsFor); err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(out.String(), "Respuesta directa.") || !strings.Contains(errOut.String(), "retrying once with think off") {
				t.Fatalf("out=%q err=%q", out.String(), errOut.String())
			}
			if len(efforts) != 2 || efforts[0] != "low" || efforts[1] != "off" {
				t.Fatalf("efforts=%v, want [low off]", efforts)
			}
			if len(histories) != 2 || len(histories[0]) != 1 || len(histories[1]) != 1 || histories[1][0].Content != "hola" {
				t.Fatalf("retry duplicated or polluted history: %+v", histories)
			}
		})
	}
}

func TestPlainChatFailedRetryDoesNotPolluteHistory(t *testing.T) {
	cliTestEnv(t)
	t.Setenv("LIGHTLLAMA_THINK", "auto")
	var efforts []string
	var histories [][]ChatMessage
	replies := []string{"pensando", "<think>todavía pensando", "Hecho."}
	depsFor := func(m Model) (chatDeps, error) {
		return chatDeps{mode: "native",
			setEffort: func(e string) { efforts = append(efforts, e) },
			native: func(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error) {
				histories = append(histories, append([]ChatMessage(nil), messages...))
				if len(replies) == 0 {
					t.Fatal("more than one retry")
				}
				r := replies[0]
				replies = replies[1:]
				if len(replies) == 0 {
					r = "</think>" + r
				}
				onText(r)
				return r, nil
			}}, nil
	}
	var out, errOut bytes.Buffer
	in := strings.NewReader("hola\notra pregunta\n/bye\n")
	if err := runChat([]string{"qwen4:35b-a3b"}, in, &out, &errOut, true, depsFor); err != nil {
		t.Fatal(err)
	}
	if len(efforts) != 3 || efforts[0] != "low" || efforts[1] != "off" || efforts[2] != "low" {
		t.Fatalf("efforts=%v, want [low off low]", efforts)
	}
	if len(histories) != 3 || len(histories[2]) != 1 || histories[2][0].Content != "otra pregunta" {
		t.Fatalf("failed turn polluted history: %+v", histories)
	}
	if !strings.Contains(errOut.String(), "incomplete turn discarded") || !strings.Contains(out.String(), "Hecho.") {
		t.Fatalf("out=%q err=%q", out.String(), errOut.String())
	}
}

func TestPlainChatContentAfterThinkKeptNoRetry(t *testing.T) {
	cliTestEnv(t)
	calls := 0
	depsFor := func(m Model) (chatDeps, error) {
		return chatDeps{mode: "native",
			native: func(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error) {
				calls++
				r := "pienso</think>Respuesta útil. <think>segundo bloque sin cerrar"
				onText(r)
				return r, nil
			}}, nil
	}
	var out, errOut bytes.Buffer
	if err := runChat([]string{"qwen4:35b-a3b", "hola"}, strings.NewReader(""), &out, &errOut, false, depsFor); err != nil {
		t.Fatal(err)
	}
	if calls != 1 || !strings.Contains(out.String(), "Respuesta útil.") ||
		strings.Contains(out.String(), "segundo bloque") {
		t.Fatalf("calls=%d out=%q err=%q", calls, out.String(), errOut.String())
	}
}
