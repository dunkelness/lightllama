package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func capturingAgentDeps(replies *[]string, seen *[][]ChatMessage) func(Model) (chatDeps, error) {
	return func(m Model) (chatDeps, error) {
		return chatDeps{mode: "native", native: func(messages []ChatMessage, maxNew int, plan ContextPlan, onText func(string) bool) (string, error) {
			*seen = append(*seen, append([]ChatMessage(nil), messages...))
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

func loadAgentTask(t *testing.T, root string) *agentTaskState {
	t.Helper()
	ws, err := newAgentWorkspace(root)
	if err != nil {
		t.Fatal(err)
	}
	st, err := ws.loadTask()
	if err != nil || st == nil {
		t.Fatalf("loadTask st=%v err=%v", st, err)
	}
	return st
}

func seenContains(seen [][]ChatMessage, want string) bool {
	for _, msgs := range seen {
		for _, m := range msgs {
			if strings.Contains(m.Content, want) {
				return true
			}
		}
	}
	return false
}

// The reported bug: read an HTML file, reply with the HTML/prose
// and no tool call. That must trigger repair, not end the task.
func TestAgentTaskReadHTMLEchoRepairThenFinish(t *testing.T) {
	root := t.TempDir()
	html := "<!doctype html>\n<html><head><title>Viejo</title></head><body><h1>Hola</h1></body></html>\n"
	if err := os.WriteFile(filepath.Join(root, "index.html"), []byte(html), 0o644); err != nil {
		t.Fatal(err)
	}
	replies := []string{
		`<tool_call>{"name":"read_file","arguments":{"path":"index.html"}}</tool_call>`,
		html,                                // echo, no tool call: used to be printed as "final"
		"He leído el HTML y está correcto.", // prose, still no action
		`<tool_call>{"name":"edit_file","arguments":{"path":"index.html","old":"Viejo","new":"Nuevo"}}</tool_call>`,
		`<tool_call>{"name":"shell","arguments":{"command":"grep -q Nuevo index.html && echo OK"}}</tool_call>`,
		`<tool_call>{"name":"finish","arguments":{"summary":"Título cambiado a Nuevo.","verification":"grep -q Nuevo index.html -> OK"}}</tool_call>`,
	}
	var seen [][]ChatMessage
	var out, errOut bytes.Buffer
	err := runChat([]string{"--files", root, "--permission", "full", "qwen2.5:0.5b",
		"modifica index.html: cambia el título a Nuevo"},
		strings.NewReader(""), &out, &errOut, false, capturingAgentDeps(&replies, &seen))
	if err != nil {
		t.Fatalf("err=%v stderr=%s", err, errOut.String())
	}
	data, _ := os.ReadFile(filepath.Join(root, "index.html"))
	if !strings.Contains(string(data), "<title>Nuevo</title>") {
		t.Fatalf("file not edited: %s", data)
	}
	if strings.Contains(out.String(), "<!doctype") || !strings.Contains(out.String(), "Título cambiado") {
		t.Fatalf("out=%q", out.String())
	}
	if !seenContains(seen, "file content, not a tool call") {
		t.Fatal("echo repair instruction never sent to the model")
	}
	st := loadAgentTask(t, root)
	if st.Status != agentTaskCompleted || st.Mutations != 1 || !st.Verified ||
		!strings.Contains(st.Verification, "grep") {
		t.Fatalf("state=%+v", st)
	}
}

// Persistence + resume across processes/sessions: an explicit cap
// pauses resumably; "continúa" restores task, history and step.
func TestAgentTaskPersistResumeAcrossSessions(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "index.html"),
		[]byte("<html><title>Viejo</title></html>\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("LIGHTLLAMA_AGENT_MAX_STEPS", "1")
	replies := []string{`<tool_call>{"name":"read_file","arguments":{"path":"index.html"}}</tool_call>`}
	var out, errOut bytes.Buffer
	err := runChat([]string{"--files", root, "--permission", "full", "qwen2.5:0.5b",
		"modifica index.html: cambia el título a Nuevo"},
		strings.NewReader(""), &out, &errOut, false, fakeAgentDeps(&replies))
	if err == nil || !strings.Contains(err.Error(), "paused") {
		t.Fatalf("want resumable pause, err=%v stderr=%s", err, errOut.String())
	}
	st := loadAgentTask(t, root)
	if st.Status != agentTaskPaused || st.Step != 1 || st.ToolCalls != 1 || len(st.History) == 0 {
		t.Fatalf("paused state=%+v", st)
	}

	t.Setenv("LIGHTLLAMA_AGENT_MAX_STEPS", "") // unlimited again
	replies = []string{
		`<tool_call>{"name":"edit_file","arguments":{"path":"index.html","old":"Viejo","new":"Nuevo"}}</tool_call>`,
		`<tool_call>{"name":"shell","arguments":{"command":"grep -q Nuevo index.html && echo OK"}}</tool_call>`,
		"FINAL: título cambiado; verificado con grep (OK).",
	}
	var seen [][]ChatMessage
	out.Reset()
	errOut.Reset()
	err = runChat([]string{"--files", root, "--permission", "full", "qwen2.5:0.5b", "continúa"},
		strings.NewReader(""), &out, &errOut, false, capturingAgentDeps(&replies, &seen))
	if err != nil {
		t.Fatalf("resume err=%v stderr=%s", err, errOut.String())
	}
	if !seenContains(seen, "modifica index.html") ||
		!seenContains(seen, "Tool result (read_file)") ||
		!seenContains(seen, "Resume the unfinished task") {
		t.Fatal("resumed model did not receive original task + prior tool result")
	}
	data, _ := os.ReadFile(filepath.Join(root, "index.html"))
	if !strings.Contains(string(data), "Nuevo") {
		t.Fatalf("file=%s", data)
	}
	st = loadAgentTask(t, root)
	if st.Status != agentTaskCompleted || st.Step < 4 {
		t.Fatalf("resumed state=%+v", st)
	}
}

// No arbitrary limits: default steps unlimited (a >20-step task
// completes), an explicit cap is honoured uncapped, and shell has
// no default timeout.
func TestAgentTaskNoArbitraryLimits(t *testing.T) {
	t.Setenv("LIGHTLLAMA_AGENT_MAX_STEPS", "")
	if agentMaxSteps() != 0 {
		t.Fatalf("default max steps=%d, want 0 (unlimited)", agentMaxSteps())
	}
	t.Setenv("LIGHTLLAMA_AGENT_MAX_STEPS", "250")
	if agentMaxSteps() != 250 {
		t.Fatalf("explicit max steps=%d, want 250 uncapped", agentMaxSteps())
	}
	t.Setenv("LIGHTLLAMA_AGENT_MAX_STEPS", "")

	for _, tool := range agentTools() {
		if tool.Name == "shell" && !strings.Contains(tool.Description, "No timeout unless") {
			t.Fatalf("shell description still promises a default timeout: %s", tool.Description)
		}
	}
	root := t.TempDir()
	ws, err := newAgentWorkspace(root)
	if err != nil {
		t.Fatal(err)
	}
	out, err := ws.execute(mustCall(t, "shell", `{"command":"echo sin-timeout"}`))
	if err != nil || !strings.Contains(out, "sin-timeout") {
		t.Fatalf("shell no-timeout out=%q err=%v", out, err)
	}

	var replies []string
	for i := 0; i < 25; i++ {
		replies = append(replies, fmt.Sprintf(
			`<tool_call>{"name":"search_files","arguments":{"query":"termino-%d"}}</tool_call>`, i))
	}
	replies = append(replies, "Buscado: no aparece ninguno.")
	var stdout, stderr bytes.Buffer
	if err := runChat([]string{"--files", root, "--permission", "full", "qwen2.5:0.5b",
		"busca esos términos en el proyecto"},
		strings.NewReader(""), &stdout, &stderr, false, fakeAgentDeps(&replies)); err != nil {
		t.Fatalf("25-step task err=%v stderr=%s", err, stderr.String())
	}
	if st := loadAgentTask(t, root); st.Status != agentTaskCompleted || st.Step != 26 {
		t.Fatalf("state=%+v", st)
	}
}

// Repeating the identical read is suppressed, counted as stall,
// and pauses resumably instead of looping to an arbitrary cap.
func TestAgentTaskDuplicateReadStallPausesAndResumes(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "x.txt"), []byte("hola\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	read := `<tool_call>{"name":"read_file","arguments":{"path":"x.txt"}}</tool_call>`
	replies := []string{read, read, read, read, read, read, read, read}
	var out, errOut bytes.Buffer
	err := runChat([]string{"--files", root, "--permission", "full", "qwen2.5:0.5b",
		"lee x.txt y dime qué pone"},
		strings.NewReader(""), &out, &errOut, false, fakeAgentDeps(&replies))
	if err == nil || !strings.Contains(err.Error(), "paused") {
		t.Fatalf("want stall pause, err=%v stderr=%s", err, errOut.String())
	}
	st := loadAgentTask(t, root)
	if st.Status != agentTaskPaused || st.ToolCalls != 1 {
		t.Fatalf("state=%+v (duplicate reads must not re-execute)", st)
	}
	replies = []string{"Pone: hola."}
	out.Reset()
	errOut.Reset()
	if err := runChat([]string{"--files", root, "--permission", "full", "qwen2.5:0.5b", "continúa"},
		strings.NewReader(""), &out, &errOut, false, fakeAgentDeps(&replies)); err != nil {
		t.Fatalf("resume err=%v stderr=%s", err, errOut.String())
	}
	if !strings.Contains(out.String(), "Pone: hola") {
		t.Fatalf("out=%q", out.String())
	}
}

// Final verification: a FINAL claim while a written file is
// missing (deterministic check) or after a failed command is
// sent back; once fixed and verified, finish is accepted and
// the evidence persisted.
func TestAgentTaskFinalVerificationGate(t *testing.T) {
	root := t.TempDir()
	replies := []string{
		`<tool_call>{"name":"write_file","arguments":{"path":"a.txt","content":"hola\n"}}</tool_call>`,
		`<tool_call>{"name":"shell","arguments":{"command":"rm a.txt"}}</tool_call>`,
		"FINAL: creado a.txt.",
		`<tool_call>{"name":"write_file","arguments":{"path":"a.txt","content":"hola\n"}}</tool_call>`,
		`<tool_call>{"name":"shell","arguments":{"command":"cat a.txt"}}</tool_call>`,
		`<tool_call>{"name":"finish","arguments":{"summary":"Creado a.txt.","verification":"cat a.txt -> hola"}}</tool_call>`,
	}
	var seen [][]ChatMessage
	var out, errOut bytes.Buffer
	err := runChat([]string{"--files", root, "--permission", "full", "qwen2.5:0.5b", "crea a.txt con hola"},
		strings.NewReader(""), &out, &errOut, false, capturingAgentDeps(&replies, &seen))
	if err != nil {
		t.Fatalf("err=%v stderr=%s", err, errOut.String())
	}
	if !seenContains(seen, "final verification failed") {
		t.Fatal("deterministic final-verification repair never sent")
	}
	if data, _ := os.ReadFile(filepath.Join(root, "a.txt")); string(data) != "hola\n" {
		t.Fatalf("a.txt=%q", data)
	}
	st := loadAgentTask(t, root)
	if st.Status != agentTaskCompleted || !st.Verified || !strings.Contains(st.Verification, "cat a.txt") {
		t.Fatalf("state=%+v", st)
	}
}

// Empty reply and invalid tool call are repaired, not terminal.
func TestAgentTaskEmptyAndInvalidRepliesRepaired(t *testing.T) {
	root := t.TempDir()
	replies := []string{
		"",
		`<tool_call>{"name":"borrar_todo","arguments":{}}</tool_call>`,
		`<tool_call>{"name":"write_file","arguments":{"path":"b.txt","content":"ok\n"}}</tool_call>`,
		`<tool_call>{"name":"read_file","arguments":{"path":"b.txt"}}</tool_call>`,
		"FINAL: creado b.txt y releído (ok).",
	}
	var out, errOut bytes.Buffer
	err := runChat([]string{"--files", root, "--permission", "full", "qwen2.5:0.5b", "crea b.txt con ok"},
		strings.NewReader(""), &out, &errOut, false, fakeAgentDeps(&replies))
	if err != nil {
		t.Fatalf("err=%v stderr=%s", err, errOut.String())
	}
	if data, _ := os.ReadFile(filepath.Join(root, "b.txt")); string(data) != "ok\n" {
		t.Fatalf("b.txt=%q", data)
	}
}

func TestAgentAssessFinal(t *testing.T) {
	question := &agentTaskState{Task: "¿qué hace este proyecto?"}
	if _, accept, _ := question.assessFinal("Hace X."); !accept {
		t.Fatal("plain answer to a question must finish")
	}
	action := &agentTaskState{Task: "modifica index.html", ToolCalls: 1, LastTool: "read_file"}
	if _, accept, _ := action.assessFinal("El HTML está bien."); accept {
		t.Fatal("prose after read on an action task must not finish")
	}
	if _, accept, _ := action.assessFinal("<!doctype html><html></html>"); accept {
		t.Fatal("HTML echo must not finish")
	}
	denied := &agentTaskState{Task: "crea x.txt", DeniedMutations: 1}
	if _, accept, _ := denied.assessFinal("Entendido, no escribo."); !accept {
		t.Fatal("explanation after user denial must finish")
	}
	// Mutation without an independent post-check still finishes:
	// no forced extra model turn; Verified records it honestly
	// and the caller runs the deterministic written-files check.
	unverified := &agentTaskState{Task: "crea a.txt", Mutations: 1}
	if _, accept, _ := unverified.assessFinal("FINAL: hecho."); !accept {
		t.Fatal("FINAL after a mutation must finish without a forced extra turn")
	}
	exit := 1
	failed := &agentTaskState{Task: "ejecuta los tests", ShellRan: true, LastShellExit: &exit}
	if _, accept, _ := failed.assessFinal("Todo correcto."); accept {
		t.Fatal("claiming success after a failed command must be sent back")
	}
}

func TestAgentTaskCorruptStateMovedAside(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, ".lightllama-agent")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "task.json"), []byte("{no json"), 0o644); err != nil {
		t.Fatal(err)
	}
	replies := []string{"Respuesta directa."}
	var out, errOut bytes.Buffer
	err := runChat([]string{"--files", root, "--permission", "full", "qwen2.5:0.5b", "¿qué tal?"},
		strings.NewReader(""), &out, &errOut, false, fakeAgentDeps(&replies))
	if err != nil {
		t.Fatalf("err=%v stderr=%s", err, errOut.String())
	}
	aside, _ := filepath.Glob(filepath.Join(dir, "task.corrupt-*.json"))
	if len(aside) != 1 {
		t.Fatalf("corrupt state not preserved aside: %v", aside)
	}
	if st := loadAgentTask(t, root); st.Status != agentTaskCompleted {
		t.Fatalf("state=%+v", st)
	}
}

func TestAgentTaskCompactContextAndBudget(t *testing.T) {
 root:=t.TempDir()
 body:=strings.Repeat("SENTINEL_SOURCE_123\n",300)
 if err:=os.WriteFile(filepath.Join(root,"long.html"),[]byte(body),0600);err!=nil{t.Fatal(err)}
 ws,err:=newAgentWorkspace(root);if err!=nil{t.Fatal(err)}
 pre:=ws.preInspect("mejora long.html")
 if strings.Contains(pre,"SENTINEL_SOURCE") || !strings.Contains(pre,"content not loaded") {t.Fatal(pre)}
 if agentInitialOutputLimit("mejora long.html")!=2048 || agentInitialOutputLimit("lista archivos")!=512 {t.Fatal("incorrect output allowance")}
 out:=agentContextToolResult("edit_file","edited long.html (backup=x)\n"+body)
 if strings.Contains(out,"SENTINEL_SOURCE") || !strings.Contains(out,"backup=x"){t.Fatal(out)}
 st:=&agentTaskState{Task:"mejora long.html"}
 if _,ok,_:=st.assessFinal("Es una calculadora.");ok{t.Fatal("claimed completion without mutation")}
 if !strings.Contains(st.repairInstruction("unterminated tool call"),"ONE section"){t.Fatal("missing chunk repair instruction")}
}

func TestAgentTaskResumeCheckpointDiscardsOldPayload(t *testing.T) {
	root := t.TempDir()
	t.Setenv("LIGHTLLAMA_AGENT_CHECKPOINT", "")
	task := "mejora qwen4.html"
	if err := os.WriteFile(filepath.Join(root, "qwen4.html"), []byte("<html>Antes</html>"), 0600); err != nil {
		t.Fatal(err)
	}
	ws, err := newAgentWorkspace(root)
	if err != nil { t.Fatal(err) }
	history := []ChatMessage{
		{Role: "system", Content: agentSystemMarker},
		{Role: "user", Content: task},
		{Role: "assistant", Content: strings.Repeat("ABANDONED_CODE_PAYLOAD ", 1000)},
		{Role: "user", Content: "Tool result (read_file):\n[read_file qwen4.html offset=0]\n<html>Antes</html>"},
	}
	st := newAgentTask(ws, "qwen2.5:0.5b", task, permFull, history)
	st.Status, st.Step, st.ToolCalls = agentTaskPaused, 6, 1
	st.LastReadPath, st.LastTool = "qwen4.html", "read_file"
	if err := ws.saveTask(st); err != nil { t.Fatal(err) }
	replies := []string{
		`<tool_call>{"name":"edit_file","arguments":{"path":"qwen4.html","old":"Antes","new":"Después"}}</tool_call>`,
		`<tool_call>{"name":"read_file","arguments":{"path":"qwen4.html"}}</tool_call>`,
		"FINAL: cambiado y verificado.",
	}
	var out, errOut bytes.Buffer
	var seen [][]ChatMessage
	if err := runChat([]string{"--files", root, "--permission", "full", "qwen2.5:0.5b", "continúa"},
		strings.NewReader(""), &out, &errOut, false, capturingAgentDeps(&replies, &seen)); err != nil {
		t.Fatalf("resume: %v\n%s", err, errOut.String())
	}
	if seenContains(seen,"ABANDONED_CODE_PAYLOAD") || !seenContains(seen, task) ||
	   !seenContains(seen,"<html>Antes</html>") || !strings.Contains(errOut.String(),"compacted task context") {
		t.Fatalf("checkpoint did not preserve the right context: %s", errOut.String())
	}
	got, _ := os.ReadFile(filepath.Join(root, "qwen4.html"))
	if string(got)!="<html>Después</html>" {t.Fatalf("file=%q",got)}
	if st := loadAgentTask(t,root); st.Status != agentTaskCompleted || st.Mutations!=1 || !st.Verified {
		t.Fatalf("task state=%+v",st)
	}
}

func TestAgentTaskTruncatedCallNotExecutedOrReplayed(t *testing.T) {
	root := t.TempDir()
	t.Setenv("LIGHTLLAMA_MAX_NEW", "")
	bad := `<tool_call>{"name":"write_file","arguments":{"path":"x.html","content":"` + strings.Repeat("UNFINISHED_PAYLOAD", 300)
	replies := []string{
		bad,
		`<tool_call>{"name":"write_file","arguments":{"path":"x.html","content":"<html>ok</html>"}}</tool_call>`,
		"FINAL: creado x.html.",
	}
	var out, errOut bytes.Buffer
	var seen [][]ChatMessage
	if err := runChat([]string{"--files",root,"--permission","full","qwen2.5:0.5b","crea x.html"},
		strings.NewReader(""),&out,&errOut,false,capturingAgentDeps(&replies,&seen));err!=nil{
		t.Fatalf("err=%v\n%s",err,errOut.String())
	}
	if seenContains(seen,"UNFINISHED_PAYLOAD") || !seenContains(seen,"ONE section") {
		t.Fatal("repair did not discard invalid code or ask for small edit")
	}
	got,_:=os.ReadFile(filepath.Join(root,"x.html"))
	if string(got)!="<html>ok</html>" {t.Fatalf("file=%q",got)}
	if st:=loadAgentTask(t,root);st.Mutations!=1 || st.Status!=agentTaskCompleted {t.Fatalf("task=%+v",st)}
}

func TestAgentReadPaginationUTF8(t *testing.T) {
	root:=t.TempDir()
	ws,err:=newAgentWorkspace(root);if err!=nil{t.Fatal(err)}
	body:=strings.Repeat("a",agentDefaultReadBytes-1)+"é"+strings.Repeat("b",4000)
	if err:=os.WriteFile(filepath.Join(root,"x.txt"),[]byte(body),0600);err!=nil{t.Fatal(err)}
	first,err:=ws.toolRead(agentToolArgs{Path:"x.txt"})
	if err!=nil || !strings.Contains(first,"offset=4095]") || strings.Contains(first,"é") {
		t.Fatalf("first page len=%d end=%q err=%v",len(first),first[max(0,len(first)-100):],err)
	}
	second,err:=ws.toolRead(agentToolArgs{Path:"x.txt",Offset:4095})
	if err!=nil || !strings.Contains(second,"é"+strings.Repeat("b",4000)) || strings.Contains(second,"more data") {
		t.Fatalf("second page len=%d err=%v",len(second),err)
	}
}

func TestAgentNamedSourceAhead(t *testing.T){
 root:=t.TempDir()
 t.Setenv("LIGHTLLAMA_AGENT_NAMED_READ_BYTES","2048")
 ws,err:=newAgentWorkspace(root);if err!=nil{t.Fatal(err)}
 if err=os.WriteFile(filepath.Join(root,"small.html"),[]byte("<h1>Hola</h1>"),0600);err!=nil{t.Fatal(err)}
 if err=os.WriteFile(filepath.Join(root,"large.html"),[]byte(strings.Repeat("x",3000)),0600);err!=nil{t.Fatal(err)}
 if name,out:=ws.namedSourceAhead("mejora small.html");name!="small.html"||!strings.Contains(out,"<h1>Hola</h1>"){t.Fatalf("missing source %q %q",name,out)}
 for _,prompt:=range []string{"mejora large.html","mejora small.html large.html","lista small.html","mejora ../outside.html"}{
  if _,out:=ws.namedSourceAhead(prompt);out!=""{t.Fatalf("unexpected eager read: %s",prompt)}
 }
 t.Setenv("LIGHTLLAMA_AGENT_NAMED_READ_BYTES","0")
 if _,out:=ws.namedSourceAhead("mejora small.html");out!=""{t.Fatal("opt-out ignored")}
}


func TestTerminalAgentPreReadMediumSourceAndStreamBoundary(t *testing.T){
 t.Setenv("LIGHTLLAMA_AGENT_NAMED_READ_BYTES","")
 root:=t.TempDir()
 ws,err:=newAgentWorkspace(root);if err!=nil{t.Fatal(err)}
 source:=strings.Repeat("x",6353)
 if err=os.WriteFile(filepath.Join(root,"calc.html"),[]byte(source),0600);err!=nil{t.Fatal(err)}
 if name,out:=ws.namedSourceAhead("mejora calc.html");name!="calc.html"||!strings.Contains(out,source)||!strings.Contains(out,"EOF"){t.Fatal("medium source was not pre-read exactly")}
 m:=Model{Name:"qwen4"}
 for _,reply:=range []string{
  `<tool_call>{"name":"finish","arguments":{"summary":"done","verification":"checked"}}</tool_call>`,
  `<tool_call>{"name":"write_chunk","arguments":{"path":"calc.html","mode":"start","offset":0,"content":"abc"}}</tool_call>`,
 }{if !agentCompleteStreamAction(reply,m){t.Fatalf("complete standalone action not detected: %s",reply)}}
 for _,reply:=range []string{
  `<tool_call>{"name":"write_chunk","arguments":{"path":"calc.html","mode":"start","offset":0,"content":"</tool_call>`,
  `<tool_call>{"name":"finish","arguments":{"summary":"done","verification":"checked"}}`,
  `<tool_call>{"name":"read_file","arguments":{"path":"calc.html"}}</tool_call>`,
  `<tool_call>{"name":"finish","arguments":{"summary":"done","verification":"checked"}}</tool_call> and more`,
 }{if agentCompleteStreamAction(reply,m){t.Fatalf("unsafe early stop: %s",reply)}}
}

func TestAgentTaskWarmPrefixAvoidsPrematureCompaction(t *testing.T) {
 t.Setenv("LIGHTLLAMA_AGENT_CHECKPOINT","1")
 t.Setenv("LIGHTLLAMA_AGENT_PREFIX_REUSE","1")
 var errOut bytes.Buffer
 task:=&agentTaskState{Task:"check source"}
 s:=&chatSession{deps:chatDeps{mode:"native"},nativeOK:true,errOut:&errOut,
  history:[]ChatMessage{{Role:"user",Content:strings.Repeat("x",13000)}}}
 s.compactAgentHistory(task,false)
 if len(s.history)!=1 || len(s.history[0].Content)!=13000 {t.Fatal("warm prefix was discarded")}
 s.compactAgentHistory(task,true)
 if len(s.history)==1 && len(s.history[0].Content)==13000 {t.Fatal("cold resume failed to compact")}
}

func TestAgentTaskAdaptiveMaxNewSurvivesResume(t *testing.T) {
 root:=t.TempDir()
 t.Setenv("LIGHTLLAMA_MAX_NEW","")
 t.Setenv("LIGHTLLAMA_CONTEXT","65536")
 t.Setenv("LIGHTLLAMA_AGENT_MAX_STEPS","1")
 replies:=[]string{`<tool_call>{"name":"write_file","arguments":{"path":"x.html","content":"short partial`}
 var out,errOut bytes.Buffer
 _=runChat([]string{"--files",root,"--permission","full","qwen2.5:0.5b","crea x.html"},strings.NewReader(""),&out,&errOut,false,fakeAgentDeps(&replies))
 st:=loadAgentTask(t,root)
 if st.ActionMaxNew!=4096 || st.Status!=agentTaskPaused {t.Fatalf("bad adaptive state: %+v\n%s",st,errOut.String())}
 if !strings.Contains(errOut.String(),"2048 -> 4096"){t.Fatal(errOut.String())}
 if nextAgentOutputLimit(4096)!=8192 || nextAgentOutputLimit(16384)!=16384 {t.Fatal("bad adaptive bounds")}
 t.Setenv("LIGHTLLAMA_AGENT_MAX_STEPS","")
 out.Reset();errOut.Reset()
 replies=[]string{`<tool_call>{"name":"write_file","arguments":{"path":"x.html","content":"hello"}}</tool_call>`,
 `<tool_call>{"name":"read_file","arguments":{"path":"x.html"}}</tool_call>`, "FINAL: creado y verificado."}
 if err:=runChat([]string{"--files",root,"--permission","full","qwen2.5:0.5b","continúa"},strings.NewReader(""),&out,&errOut,false,fakeAgentDeps(&replies));err!=nil {t.Fatalf("%v\n%s",err,errOut.String())}
 st=loadAgentTask(t,root)
 if st.ActionMaxNew!=4096 || st.Status!=agentTaskCompleted {t.Fatalf("resume lost allowance: %+v",st)}
 if b,_:=os.ReadFile(filepath.Join(root,"x.html"));string(b)!="hello"{t.Fatalf("file=%q",b)}
}
func TestAgentTaskDirectListNoInference(t *testing.T){
 root:=t.TempDir()
 t.Setenv("LIGHTLLAMA_AGENT_DIRECT_LIST","1")
 if err:=os.WriteFile(filepath.Join(root,"hello.txt"),[]byte("hello"),0600);err!=nil{t.Fatal(err)}
 if err:=os.Mkdir(filepath.Join(root,"sub"),0700);err!=nil{t.Fatal(err)}
 var out,errOut bytes.Buffer
 deps:=func(Model)(chatDeps,error){return chatDeps{mode:"native",native:func([]ChatMessage,int,ContextPlan,func(string)bool)(string,error){t.Fatal("unexpected inference");return "",nil}},nil}
 if err:=runChat([]string{"--files",root,"--permission","ask","qwen2.5:0.5b","que hay en esa carpeta?"},strings.NewReader(""),&out,&errOut,false,deps);err!=nil{t.Fatal(err)}
 if !strings.Contains(out.String(),"hello.txt (5 bytes)")||!strings.Contains(out.String(),"sub/")||!strings.Contains(errOut.String(),"no inference"){t.Fatalf("%s\n%s",out.String(),errOut.String())}
 if isAgentDirectList("que hay en esa carpeta? borra todos los archivos"){t.Fatal("compound task bypassed")}
}
