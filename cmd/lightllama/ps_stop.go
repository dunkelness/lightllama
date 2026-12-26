package main

// Real `ps` / `stop`: both talk to the running `lightllama serve`
// instance (Ollama's CLI/daemon split), they never invent state.
//
// Before this, `ps` always printed a fake "none" row and `stop`
// always printed "stopped '<model>'" — even with no server
// running and nothing loaded — so scripts and users believed a
// model was unloaded (RAM freed) when nothing had happened.
//
//   - ps: GET /api/ps on the serve address (LIGHTLLAMA_HOST /
//     OLLAMA_HOST, default 127.0.0.1:11434) and list what the
//     server says is resident. No server => a clear error and a
//     non-zero exit, not an empty-looking success.
//   - stop <model>: the model must actually be in /api/ps;
//     then POST the Ollama unload idiom (keep_alive=0, no
//     prompt) and verify it left /api/ps before claiming
//     "stopped". A busy model reports unload_pending on the
//     server; stop says so and exits non-zero instead of
//     claiming an unload that has not happened yet.
//
// The address comes from the operator's own environment (same
// variables serve binds), so pointing ps/stop at another host is
// an explicit operator choice, exactly as with Ollama. Responses
// are size-capped and server-supplied strings are stripped of
// control characters before printing, so a hostile or broken
// endpoint cannot inject terminal escapes through a model name.

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"
	"unicode"
)

// serveBaseURL resolves the client address for ps/stop from the
// same env serve uses. A bind-all host (0.0.0.0 / ::) is not a
// dial address, so it maps to loopback.
func serveBaseURL(getenv func(string) string) (string, error) {
	host, port, err := parseServeArgs(nil, getenv)
	if err != nil {
		return "", err
	}
	if port == "0" {
		return "", fmt.Errorf("ps/stop: LIGHTLLAMA_HOST/OLLAMA_HOST port 0 is a serve bind choice, not an address to connect to; set the port `lightllama serve` actually listened on")
	}
	switch host {
	case "", "0.0.0.0":
		host = "127.0.0.1"
	case "::":
		host = "::1"
	}
	return "http://" + net.JoinHostPort(host, port), nil
}

type psModel struct {
	Name      string `json:"name"`
	Model     string `json:"model"`
	Size      int64  `json:"size"`
	SizeVRAM  int64  `json:"size_vram"`
	ExpiresAt string `json:"expires_at"`
}

func (m psModel) displayName() string {
	if m.Name != "" {
		return m.Name
	}
	return m.Model
}

// terminalSafe strips control characters (incl. ESC) from
// server-supplied strings before they reach the terminal.
func terminalSafe(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsControl(r) {
			return -1
		}
		return r
	}, s)
}

func humanBytes(n int64) string {
	if n <= 0 {
		return "-"
	}
	const unit = 1000
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}
	div, exp := int64(unit), 0
	for v := n / unit; v >= unit; v /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %cB", float64(n)/float64(div), "kMGTPE"[exp])
}

// fetchPS reads /api/ps from base. Any failure — unreachable,
// non-200, non-JSON, wrong shape — is an error naming the
// address; callers must not paper over it as "nothing loaded".
func fetchPS(client *http.Client, base string) ([]psModel, error) {
	resp, err := client.Get(base + "/api/ps")
	if err != nil {
		return nil, fmt.Errorf("cannot connect to LightLlama server at %s (is `lightllama serve` running?): %w", base, err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return nil, fmt.Errorf("reading %s/api/ps: %w", base, err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s/api/ps: HTTP %d: %s", base, resp.StatusCode, terminalSafe(strings.TrimSpace(string(body))))
	}
	var decoded struct {
		Models *[]psModel `json:"models"`
	}
	if err := json.Unmarshal(body, &decoded); err != nil || decoded.Models == nil {
		return nil, fmt.Errorf("%s/api/ps: unexpected response (not a LightLlama/Ollama ps payload): %.200s", base, terminalSafe(strings.TrimSpace(string(body))))
	}
	return *decoded.Models, nil
}

func runPS(out io.Writer, client *http.Client, base string) error {
	models, err := fetchPS(client, base)
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "%-28s %10s %-12s %s\n", "NAME", "SIZE", "PROCESSOR", "UNTIL")
	for _, m := range models {
		processor := "100% CPU"
		if m.SizeVRAM > 0 {
			processor = "GPU/CPU"
		}
		until := m.ExpiresAt
		if until == "" {
			until = "Forever"
		}
		fmt.Fprintf(out, "%-28s %10s %-12s %s\n",
			terminalSafe(m.displayName()), humanBytes(m.Size), processor, terminalSafe(until))
	}
	return nil
}

func runStop(out io.Writer, client *http.Client, base, name string) error {
	models, err := fetchPS(client, base)
	if err != nil {
		return err
	}
	loaded := make([]string, 0, len(models))
	found := false
	for _, m := range models {
		loaded = append(loaded, terminalSafe(m.displayName()))
		if m.displayName() == name {
			found = true
		}
	}
	if !found {
		if len(loaded) == 0 {
			return fmt.Errorf("'%s' is not loaded on the server at %s (nothing is loaded; `lightllama ps` shows resident models)", name, base)
		}
		return fmt.Errorf("'%s' is not loaded on the server at %s (loaded: %s)", name, base, strings.Join(loaded, ", "))
	}
	payload, _ := json.Marshal(map[string]any{"model": name, "keep_alive": 0})
	resp, err := client.Post(base+"/api/generate", "application/json", bytes.NewReader(payload))
	if err != nil {
		return fmt.Errorf("asking %s to unload '%s': %w", base, name, err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return fmt.Errorf("reading unload response from %s: %w", base, err)
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("unload '%s' on %s: HTTP %d: %s", name, base, resp.StatusCode, terminalSafe(strings.TrimSpace(string(body))))
	}
	var decoded struct {
		DoneReason string `json:"done_reason"`
	}
	if err := json.Unmarshal(body, &decoded); err != nil {
		return fmt.Errorf("unload '%s' on %s: unexpected response: %.200s", name, base, terminalSafe(strings.TrimSpace(string(body))))
	}
	switch decoded.DoneReason {
	case "unload_pending":
		return fmt.Errorf("'%s' is busy on %s: stop is pending and it will unload when the current request finishes (not stopped yet)", name, base)
	case "unload":
		// Verify against the server's own state before claiming it.
		after, err := fetchPS(client, base)
		if err != nil {
			return err
		}
		for _, m := range after {
			if m.displayName() == name {
				return fmt.Errorf("'%s' still appears in %s/api/ps after unload; not claiming it stopped", name, base)
			}
		}
		fmt.Fprintf(out, "stopped '%s'\n", terminalSafe(name))
		return nil
	default:
		return fmt.Errorf("unload '%s' on %s: unexpected done_reason %q; not claiming it stopped", name, base, terminalSafe(decoded.DoneReason))
	}
}

// psStopClient bounds ps/stop so a hung endpoint cannot hang the
// CLI forever. Stop gets longer: unload waits out an in-flight
// cold load on the server (loadMu) before it can drop the model.
func psClient() *http.Client   { return &http.Client{Timeout: 5 * time.Second} }
func stopClient() *http.Client { return &http.Client{Timeout: 60 * time.Second} }

func runPSCommand(out io.Writer) error { return runPSCommandBase(out, "") }

func runPSCommandBase(out io.Writer, overrideBase string) error {
	client := psClient()
	found, state, probes := discoverLightLlamaBase(client, overrideBase)
	entries, entriesErr := storedModelEntriesErr()
	if entriesErr != nil {
		fmt.Fprintf(out, "MODEL STORE ERROR %s\n", terminalSafe(entriesErr.Error()))
	}
	if found.Kind == "lightllama" {
		if state != nil {
			fmt.Fprintf(out, "SERVER %s pid=%d version=%s since=%s\n", found.Base, state.PID, terminalSafe(state.Version), state.StartedAt.Format("2006-01-02 15:04:05"))
		} else {
			fmt.Fprintf(out, "SERVER %s version=%s\n", found.Base, terminalSafe(found.Version))
		}
		models, err := fetchPS(client, found.Base)
		if err != nil {
			return err
		}
		fmt.Fprintln(out, "LOADED (resident; Ollama ps semantics)")
		fmt.Fprintf(out, "%-28s %10s %-12s %s\n", "NAME", "SIZE", "PROCESSOR", "UNTIL")
		if len(models) == 0 {
			fmt.Fprintln(out, "(no model loaded yet; installed models below are available in DSH and load on first request)")
		}
		for _, m := range models {
			processor := "100% CPU"
			if m.SizeVRAM > 0 {
				processor = "GPU/CPU"
			}
			until := m.ExpiresAt
			if until == "" {
				until = "Forever"
			}
			fmt.Fprintf(out, "%-28s %10s %-12s %s\n", terminalSafe(m.displayName()), humanBytes(m.Size), processor, terminalSafe(until))
		}
	} else {
		fmt.Fprintln(out, "SERVER not running (no verified LightLlama daemon found)")
		for _, p := range probes {
			if p.Kind != "unreachable" {
				fmt.Fprintf(out, "ENDPOINT %s kind=%s version=%s tags=[%s] (not LightLlama; DSH there sees that daemon's models)\n", p.Base, p.Kind, terminalSafe(p.Version), strings.Join(p.Models, ", "))
			}
		}
		fmt.Fprintln(out, "Start: lightllama serve  # falls back to 11435+ if 11434 is taken and prints the DSH URL")
	}
	fmt.Fprintln(out, "INSTALLED (lightllama list; /api/tags and /v1/models when serve runs)")
	fmt.Fprintf(out, "%-28s %10s %-14s %s\n", "NAME", "SIZE", "KIND", "MODIFIED")
	if len(entries) == 0 {
		fmt.Fprintln(out, "(none pulled yet: lightllama pull <model>)")
	}
	for _, e := range entries {
		fmt.Fprintf(out, "%-28s %7.3f GB %-14s %s\n", terminalSafe(e.Name), float64(e.Size)/1e9, terminalSafe(e.Model.Kind), e.ModifiedAt.Format("2006-01-02 15:04"))
	}
	return nil
}

func runStopCommand(out io.Writer, name string) error { return runStopCommandBase(out, name, "") }

func runStopCommandBase(out io.Writer, name, overrideBase string) error {
	found, _, probes := discoverLightLlamaBase(stopClient(), overrideBase)
	if found.Kind != "lightllama" {
		for _, p := range probes {
			if p.Kind != "unreachable" {
				return fmt.Errorf("no LightLlama daemon found; %s is %s, not LightLlama (start `lightllama serve`, it falls back if 11434 is taken)", p.Base, p.Kind)
			}
		}
		return fmt.Errorf("no LightLlama daemon found (start `lightllama serve`)")
	}
	return runStop(out, stopClient(), found.Base, name)
}

// parsePSStopArgs accepts [--host HOST] [--port PORT] anywhere;
// remaining positionals are returned. Flags beat env/default and
// state discovery, so `lightllama ps --port 11435` checks fallback.
func parsePSStopArgs(args []string) (base string, rest []string, err error) {
	var serveArgs []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--host" || a == "--port" || strings.HasPrefix(a, "--host=") || strings.HasPrefix(a, "--port=") {
			serveArgs = append(serveArgs, a)
			if !strings.Contains(a, "=") {
				if i+1 >= len(args) {
					return "", nil, fmt.Errorf("%s needs a value", a)
				}
				i++
				serveArgs = append(serveArgs, args[i])
			}
			continue
		}
		if strings.HasPrefix(a, "--") {
			return "", nil, fmt.Errorf("unknown argument %q (usage: lightllama ps [--host HOST] [--port PORT])", a)
		}
		rest = append(rest, a)
	}
	if len(serveArgs) == 0 {
		return "", rest, nil
	}
	host, port, err := parseServeArgs(serveArgs, func(string) string { return "" })
	if err != nil {
		return "", nil, err
	}
	if port == "0" {
		return "", nil, fmt.Errorf("port 0 is not an address to connect to")
	}
	return clientBaseURL(host, port), rest, nil
}

func runPSArgsCommand(args []string, out io.Writer) error {
	base, rest, err := parsePSStopArgs(args)
	if err != nil {
		return err
	}
	if len(rest) != 0 {
		return fmt.Errorf("usage: lightllama ps [--host HOST] [--port PORT]")
	}
	return runPSCommandBase(out, base)
}

func runStopArgsCommand(args []string, out io.Writer) error {
	base, rest, err := parsePSStopArgs(args)
	if err != nil {
		return err
	}
	if len(rest) != 1 {
		return fmt.Errorf("usage: lightllama stop [--host HOST] [--port PORT] <model>")
	}
	return runStopCommandBase(out, rest[0], base)
}
