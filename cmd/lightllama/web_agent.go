package main

// Browser-based local project agent. The enclosing web server must bind
// loopback, enforce its same-origin/CSRF policy and serialize model jobs.
// Run the existing CLI in a child process: it has its own resumable task
// state and a fresh model session, and cancellation can kill its whole
// process group without interrupting unrelated work in the web server.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"
)

type webAgentRequest struct {
	Model       string `json:"model"`
	Root        string `json:"root"`
	Prompt      string `json:"prompt"`
	AllowWrites bool   `json:"allow_writes"`
}

const webAgentBodyLimit = 256 << 10

// validateWebAgentRequest resolves the grant before any subprocess is
// launched. The only CLI flags are selected here, not by the model,
// request or tool output. In particular run's one-shot /files directive
// could otherwise replace the grant supplied by --files.
func validateWebAgentRequest(req *webAgentRequest) error {
	req.Model = strings.TrimSpace(req.Model)
	req.Root = strings.TrimSpace(req.Root)
	req.Prompt = strings.TrimSpace(req.Prompt)
	if req.Model == "" || len(req.Model) > 1024 || strings.HasPrefix(req.Model, "-") ||
		strings.ContainsFunc(req.Model, unicode.IsControl) {
		return fmt.Errorf("invalid model name")
	}
	if req.Prompt == "" || strings.IndexByte(req.Prompt, 0) >= 0 {
		return fmt.Errorf("a non-empty prompt is required")
	}
	if _, _, directive := parseFilesDirective(req.Prompt); directive {
		return fmt.Errorf("select the project directory in the project field; /files directives are not allowed")
	}
	// The browser's project field is an explicit grant, not a path
	// interpreted relative to the web server's working directory.
	if !filepath.IsAbs(req.Root) {
		return fmt.Errorf("project root must be an absolute path")
	}
	ws, err := newAgentWorkspace(req.Root)
	if err != nil {
		return err
	}
	req.Root = ws.root // canonical, symlink-resolved grant
	return nil
}

// No approval can be accepted through the child process. Its input is a
// one-shot prompt, not a terminal: ask denies all model mutations and
// shell calls, auto permits file writes within the grant but denies shell.
// Both maintain the CLI's own .lightllama-agent checkpoint/log metadata.
func webAgentProcessArgs(req webAgentRequest) []string {
	permission := string(permAsk)
	if req.AllowWrites {
		permission = string(permAuto)
	}
	return []string{"run", "--files", req.Root, "--permission", permission, req.Model}
}

func runWebAgentProcess(ctx context.Context, req webAgentRequest, stdout, stderr io.Writer) error {
	bin, err := os.Executable()
	if err != nil {
		return fmt.Errorf("locate lightllama executable: %w", err)
	}
	cmd := exec.CommandContext(ctx, bin, webAgentProcessArgs(req)...)
	configureAgentShell(cmd) // same process-group/tree cancellation as shell
	cmd.WaitDelay = 5 * time.Second // bound pipe handling after cancellation
	cmd.Stdin = strings.NewReader(req.Prompt)
	cmd.Stdout, cmd.Stderr = stdout, stderr
	return cmd.Run()
}

type webAgentRunner func(context.Context, webAgentRequest, io.Writer, io.Writer) error

type webAgentEvent struct {
	Type string `json:"type"`
	Text string `json:"text,omitempty"`
}

// stdout and stderr are copied by os/exec on separate goroutines. The
// HTTP response writer itself is not concurrency-safe; serialize each
// complete event and flush it immediately instead of sending mixed JSON.
type webAgentStream struct {
	mu sync.Mutex
	w  http.ResponseWriter
}

func (s *webAgentStream) emit(kind, text string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := json.NewEncoder(s.w).Encode(webAgentEvent{Type: kind, Text: text}); err != nil {
		return err
	}
	if f, ok := s.w.(http.Flusher); ok {
		f.Flush()
	}
	return nil
}

// Writes from a pipe can split a UTF-8 rune across chunks. Retain the
// incomplete tail for that pipe so Spanish text and source are preserved.
type webAgentPipe struct {
	stream  *webAgentStream
	kind    string
	pending []byte
}

func (p *webAgentPipe) Write(data []byte) (int, error) {
	n := len(data)
	all := append(p.pending, data...)
	end := 0
	for end < len(all) && utf8.FullRune(all[end:]) {
		_, size := utf8.DecodeRune(all[end:])
		end += size
	}
	if end != 0 {
		if err := p.stream.emit(p.kind, string(all[:end])); err != nil {
			return 0, err
		}
	}
	p.pending = append(p.pending[:0], all[end:]...)
	return n, nil
}

func (p *webAgentPipe) close() {
	if len(p.pending) != 0 {
		_ = p.stream.emit(p.kind, string(p.pending))
		p.pending = nil
	}
}

func webAgentJSONError(w http.ResponseWriter, status int, err error) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
}

// webAgentHandler is mounted only behind the enclosing local web
// server's authorization and model-job lock. before releases the idle
// chat model/caches before the agent subprocess loads its own session.
func webAgentHandler(w http.ResponseWriter, r *http.Request, before func()) {
	webAgentHandlerWithRunner(w, r, before, runWebAgentProcess)
}

func webAgentHandlerWithRunner(w http.ResponseWriter, r *http.Request, before func(), run webAgentRunner) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		webAgentJSONError(w, http.StatusMethodNotAllowed, fmt.Errorf("POST required"))
		return
	}
	kind, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || kind != "application/json" {
		webAgentJSONError(w, http.StatusUnsupportedMediaType, fmt.Errorf("application/json required"))
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, webAgentBodyLimit)
	defer r.Body.Close()
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	var req webAgentRequest
	err = dec.Decode(&req)
	if err == nil {
		var extra any
		if trailing := dec.Decode(&extra); trailing != io.EOF {
			if trailing == nil {
				err = fmt.Errorf("only one JSON object allowed")
			} else {
				err = trailing
			}
		}
	}
	if err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			webAgentJSONError(w, http.StatusRequestEntityTooLarge, fmt.Errorf("agent request exceeds %d bytes", webAgentBodyLimit))
		} else {
			webAgentJSONError(w, http.StatusBadRequest, fmt.Errorf("invalid agent request: %w", err))
		}
		return
	}
	if err := validateWebAgentRequest(&req); err != nil {
		webAgentJSONError(w, http.StatusBadRequest, err)
		return
	}
	if err := r.Context().Err(); err != nil {
		webAgentJSONError(w, http.StatusRequestTimeout, err)
		return
	}
	if before != nil {
		before()
	}
	if err := r.Context().Err(); err != nil {
		webAgentJSONError(w, http.StatusRequestTimeout, err)
		return
	}
	w.Header().Set("Content-Type", "application/x-ndjson; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	stream := &webAgentStream{w: w}
	permission := "read-only (agent metadata only; model writes and shell denied)"
	if req.AllowWrites {
		permission = "project file writes allowed; shell denied"
	}
	if err := stream.emit("stderr", fmt.Sprintf("[web agent] Project: %s (%s)\n", req.Root, permission)); err != nil {
		return
	}
	stdout := &webAgentPipe{stream: stream, kind: "stdout"}
	stderr := &webAgentPipe{stream: stream, kind: "stderr"}
	err = run(r.Context(), req, stdout, stderr)
	stdout.close()
	stderr.close()
	if err != nil {
		_ = stream.emit("error", err.Error())
		return
	}
	_ = stream.emit("done", "")
}
