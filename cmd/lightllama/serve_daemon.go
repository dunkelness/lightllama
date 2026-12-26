package main

// DSH/Ollama daemon discovery and port-conflict handling.
//
// The common failure is not that pulled models are missing: Ollama (or
// another LightLlama) already owns 127.0.0.1:11434, so `serve` cannot
// bind and DSH keeps talking to that other daemon. This file makes the
// occupant visible (PID/process when the OS exposes it, never killing
// it), records every LightLlama serve instance under
// ~/.lightllama/serve/<pid>-<port>.json, and lets ps/stop/doctor find
// the real LightLlama endpoint even when it fell back to 11435+.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
)

type serveOptions struct {
	Host         string
	Port         string
	ExplicitPort bool
	Fallback     bool
	FallbackPort string // "" = try Port+1 .. Port+10
}

const serveUsageFull = "lightllama serve [--host HOST] [--port PORT] [--fallback|--no-fallback] [--fallback-port PORT]"

func parseServeOptions(args []string, getenv func(string) string) (serveOptions, error) {
	opts := serveOptions{Host: "127.0.0.1", Port: "11434", Fallback: true}
	applyEnvHost := func(v string) error {
		before := opts.Port
		host, port, err := splitHostPortArg(v, opts.Host, opts.Port)
		if err != nil {
			return err
		}
		opts.Host, opts.Port = host, port
		// An env value carrying a port is an explicit operator choice;
		// a bare host keeps the default port and its fallback.
		if port != before || strings.Contains(v, ":") && net.ParseIP(strings.Trim(v, "[]")) == nil {
			opts.ExplicitPort = true
		}
		return nil
	}
	if v := getenv("LIGHTLLAMA_HOST"); v != "" {
		if err := applyEnvHost(v); err != nil {
			return opts, err
		}
	} else if v := getenv("OLLAMA_HOST"); v != "" {
		if err := applyEnvHost(v); err != nil {
			return opts, err
		}
	}
	switch strings.ToLower(strings.TrimSpace(getenv("LIGHTLLAMA_SERVE_FALLBACK"))) {
	case "0", "false", "no", "off":
		opts.Fallback = false
	case "1", "true", "yes", "on":
		opts.Fallback = true
	case "":
	default:
		return opts, fmt.Errorf("serve: LIGHTLLAMA_SERVE_FALLBACK=%q, want 0 or 1", getenv("LIGHTLLAMA_SERVE_FALLBACK"))
	}
	if v := strings.TrimSpace(getenv("LIGHTLLAMA_SERVE_FALLBACK_PORT")); v != "" {
		opts.FallbackPort = v
		opts.Fallback = true
	}
	for i := 0; i < len(args); i++ {
		flag, inlineVal, hasInline := args[i], "", false
		if name, val, ok := strings.Cut(args[i], "="); ok && strings.HasPrefix(args[i], "--") {
			flag, inlineVal, hasInline = name, val, true
		}
		next := func() (string, error) {
			if hasInline {
				return inlineVal, nil
			}
			if i+1 >= len(args) {
				return "", fmt.Errorf("serve: %s needs a value (usage: %s)", flag, serveUsageFull)
			}
			i++
			return args[i], nil
		}
		var v string
		var err error
		switch flag {
		case "--host":
			if v, err = next(); err != nil {
				return opts, err
			}
			before := opts.Port
			if opts.Host, opts.Port, err = splitHostPortArg(v, opts.Host, opts.Port); err != nil {
				return opts, err
			}
			if opts.Port != before {
				opts.ExplicitPort = true
			}
		case "--port":
			if v, err = next(); err != nil {
				return opts, err
			}
			opts.Port, opts.ExplicitPort = v, true
		case "--fallback":
			opts.Fallback = true
		case "--no-fallback":
			opts.Fallback = false
		case "--fallback-port":
			if v, err = next(); err != nil {
				return opts, err
			}
			opts.FallbackPort, opts.Fallback = v, true
		default:
			return opts, fmt.Errorf("serve: unknown argument %q (usage: %s)", args[i], serveUsageFull)
		}
	}
	for _, p := range []string{opts.Port, opts.FallbackPort} {
		if p == "" {
			continue
		}
		if n, err := strconv.Atoi(p); err != nil || n < 0 || n > 65535 {
			return opts, fmt.Errorf("serve: port %q, want an integer 0-65535 (usage: %s)", p, serveUsageFull)
		}
	}
	// An explicitly requested port is respected exactly unless the
	// operator also asked for fallback. The implicit Ollama port falls
	// back by default so DSH can be pointed at a working LightLlama
	// instead of silently seeing Ollama's model list.
	if opts.ExplicitPort && opts.FallbackPort == "" && !hasServeFlag(args, "--fallback") &&
		getenv("LIGHTLLAMA_SERVE_FALLBACK") == "" {
		opts.Fallback = false
	}
	return opts, nil
}

func hasServeFlag(args []string, flag string) bool {
	for _, a := range args {
		if a == flag || strings.HasPrefix(a, flag+"=") {
			return true
		}
	}
	return false
}

func clientBaseURL(host, port string) string {
	switch host {
	case "", "0.0.0.0":
		host = "127.0.0.1"
	case "::":
		host = "::1"
	}
	return "http://" + net.JoinHostPort(host, port)
}

func isAddrInUse(err error) bool {
	return errors.Is(err, syscall.EADDRINUSE) ||
		strings.Contains(strings.ToLower(err.Error()), "address already in use") ||
		strings.Contains(strings.ToLower(err.Error()), "only one usage of each socket address")
}

type portOccupant struct {
	PID     int
	Process string
	Detail  string
}

func (o portOccupant) String() string {
	switch {
	case o.PID > 0 && o.Process != "":
		return fmt.Sprintf("PID %d (%s)", o.PID, terminalSafe(o.Process))
	case o.PID > 0:
		return fmt.Sprintf("PID %d", o.PID)
	case o.Process != "":
		return terminalSafe(o.Process)
	default:
		return "unknown process"
	}
}

var (
	lsofPIDRe  = regexp.MustCompile(`(?m)^p(\d+)$`)
	lsofNameRe = regexp.MustCompile(`(?m)^c(.+)$`)
	ssPIDRe    = regexp.MustCompile(`pid=(\d+)`)
	ssProcRe   = regexp.MustCompile(`users:\(\("([^"]+)"`)
)

// parseLsofOccupant parses `lsof -Fpcn` output.
func parseLsofOccupant(out string) portOccupant {
	var occ portOccupant
	if m := lsofPIDRe.FindStringSubmatch(out); m != nil {
		occ.PID, _ = strconv.Atoi(m[1])
	}
	if m := lsofNameRe.FindStringSubmatch(out); m != nil {
		occ.Process = strings.TrimSpace(m[1])
	}
	return occ
}

// parseSSOccupant parses one `ss -ltnp` line for the wanted port.
func parseSSOccupant(out string, port int) portOccupant {
	needle := ":" + strconv.Itoa(port)
	for _, line := range strings.Split(out, "\n") {
		if !strings.Contains(line, needle) {
			continue
		}
		var occ portOccupant
		if m := ssPIDRe.FindStringSubmatch(line); m != nil {
			occ.PID, _ = strconv.Atoi(m[1])
		}
		if m := ssProcRe.FindStringSubmatch(line); m != nil {
			occ.Process = m[1]
		}
		if occ.PID > 0 || occ.Process != "" {
			return occ
		}
	}
	return portOccupant{}
}

// parseNetstatOccupant parses Windows `netstat -ano -p tcp` output.
func parseNetstatOccupant(out string, port int) portOccupant {
	needle := ":" + strconv.Itoa(port)
	for _, line := range strings.Split(out, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 5 || !strings.EqualFold(fields[0], "TCP") ||
			!strings.HasSuffix(fields[1], needle) || !strings.EqualFold(fields[3], "LISTENING") {
			continue
		}
		if pid, err := strconv.Atoi(fields[4]); err == nil {
			return portOccupant{PID: pid}
		}
	}
	return portOccupant{}
}

// parseTasklistProcess extracts the image name for pid from
// `tasklist /FO CSV /NH` output.
func parseTasklistProcess(out string, pid int) string {
	for _, line := range strings.Split(out, "\n") {
		parts := strings.Split(line, `","`)
		if len(parts) < 2 {
			continue
		}
		got, err := strconv.Atoi(strings.Trim(parts[1], `"`))
		if err == nil && got == pid {
			return strings.Trim(parts[0], `"`)
		}
	}
	return ""
}

func runOccupantCmd(name string, args ...string) string {
	path, err := exec.LookPath(name)
	if err != nil {
		return ""
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	out, _ := exec.CommandContext(ctx, path, args...).Output()
	return string(out)
}

// detectPortOccupant identifies who listens on port. Read-only: it
// never signals or kills the occupant.
func detectPortOccupant(port int) portOccupant {
	if port <= 0 {
		return portOccupant{}
	}
	switch runtime.GOOS {
	case "darwin":
		if occ := parseLsofOccupant(runOccupantCmd("lsof", "-nP",
			fmt.Sprintf("-iTCP:%d", port), "-sTCP:LISTEN", "-Fpcn")); occ.PID > 0 {
			return occ
		}
	case "windows":
		occ := parseNetstatOccupant(runOccupantCmd("netstat", "-ano", "-p", "tcp"), port)
		if occ.PID > 0 {
			occ.Process = parseTasklistProcess(runOccupantCmd("tasklist",
				"/FI", fmt.Sprintf("PID eq %d", occ.PID), "/FO", "CSV", "/NH"), occ.PID)
			return occ
		}
	default: // linux and other unix
		if occ := parseSSOccupant(runOccupantCmd("ss", "-ltnp",
			fmt.Sprintf("sport = :%d", port)), port); occ.PID > 0 {
			return occ
		}
		if occ := parseLsofOccupant(runOccupantCmd("lsof", "-nP",
			fmt.Sprintf("-iTCP:%d", port), "-sTCP:LISTEN", "-Fpcn")); occ.PID > 0 {
			return occ
		}
	}
	return portOccupant{}
}

func occupantHint(port int) string {
	switch runtime.GOOS {
	case "darwin":
		return fmt.Sprintf("lsof -nP -iTCP:%d -sTCP:LISTEN", port)
	case "windows":
		return fmt.Sprintf("netstat -ano | findstr :%d", port)
	default:
		return fmt.Sprintf("ss -ltnp 'sport = :%d'", port)
	}
}

// --- endpoint probing / identity -------------------------------------------

type endpointProbe struct {
	Base    string
	Kind    string // lightllama | ollama | unknown | unreachable
	Version string
	Models  []string // /api/tags names
	OpenAI  []string // /v1/models ids
	Loaded  []string // /api/ps names
	Err     string
}

func probeGET(client *http.Client, url string) (int, http.Header, []byte, error) {
	resp, err := client.Get(url)
	if err != nil {
		return 0, nil, nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	return resp.StatusCode, resp.Header, body, err
}

func namesFromTags(body []byte) []string {
	var decoded struct {
		Models []struct {
			Name  string `json:"name"`
			Model string `json:"model"`
		} `json:"models"`
	}
	if json.Unmarshal(body, &decoded) != nil {
		return nil
	}
	out := []string{}
	for _, m := range decoded.Models {
		name := m.Name
		if name == "" {
			name = m.Model
		}
		if name != "" {
			out = append(out, name)
		}
	}
	sort.Strings(out)
	return out
}

func namesFromOpenAI(body []byte) []string {
	var decoded struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if json.Unmarshal(body, &decoded) != nil {
		return nil
	}
	out := []string{}
	for _, m := range decoded.Data {
		if m.ID != "" {
			out = append(out, m.ID)
		}
	}
	sort.Strings(out)
	return out
}

// probeServeEndpoint classifies whatever answers at base. LightLlama
// identifies itself with X-LightLlama-Version and its root status, so
// an Ollama daemon on the same port is never mistaken for LightLlama.
func probeServeEndpoint(client *http.Client, base string) endpointProbe {
	if client == nil {
		client = &http.Client{Timeout: 1200 * time.Millisecond}
	}
	p := endpointProbe{Base: base, Kind: "unreachable"}
	_, header, body, err := probeGET(client, base+"/")
	if err != nil {
		p.Err = err.Error()
		return p
	}
	p.Kind = "unknown"
	root := strings.TrimSpace(string(body))
	if header.Get("X-LightLlama-Version") != "" || strings.Contains(root, "LightLlama is running") {
		p.Kind = "lightllama"
		p.Version = header.Get("X-LightLlama-Version")
	} else if strings.Contains(root, "Ollama is running") {
		p.Kind = "ollama"
	}
	if code, _, body, err := probeGET(client, base+"/api/version"); err == nil && code == http.StatusOK {
		var v struct {
			Version string `json:"version"`
		}
		if json.Unmarshal(body, &v) == nil && v.Version != "" {
			if p.Version == "" {
				p.Version = v.Version
			}
			if p.Kind == "unknown" {
				// Version+tags without LightLlama identity: Ollama-shaped.
				p.Kind = "ollama"
			}
		}
	}
	if code, _, body, err := probeGET(client, base+"/api/tags"); err == nil && code == http.StatusOK {
		p.Models = namesFromTags(body)
	}
	if code, _, body, err := probeGET(client, base+"/v1/models"); err == nil && code == http.StatusOK {
		p.OpenAI = namesFromOpenAI(body)
	}
	if code, _, body, err := probeGET(client, base+"/api/ps"); err == nil && code == http.StatusOK {
		if models, err := decodePSModels(body); err == nil {
			for _, m := range models {
				p.Loaded = append(p.Loaded, m.displayName())
			}
			sort.Strings(p.Loaded)
		}
	}
	return p
}

func decodePSModels(body []byte) ([]psModel, error) {
	var decoded struct {
		Models *[]psModel `json:"models"`
	}
	if err := json.Unmarshal(body, &decoded); err != nil || decoded.Models == nil {
		return nil, fmt.Errorf("unexpected ps payload")
	}
	return *decoded.Models, nil
}

// --- daemon state files ------------------------------------------------------

type serveState struct {
	PID       int       `json:"pid"`
	Host      string    `json:"host"`
	Port      int       `json:"port"`
	BaseURL   string    `json:"base_url"`
	Version   string    `json:"version"`
	StartedAt time.Time `json:"started_at"`
}

func serveStateDir() string { return filepath.Join(home(), "serve") }

func writeServeState(host string, port int) (string, error) {
	dir := serveStateDir()
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", err
	}
	st := serveState{
		PID: os.Getpid(), Host: host, Port: port,
		BaseURL: clientBaseURL(host, strconv.Itoa(port)),
		Version: buildVersion(), StartedAt: time.Now().UTC(),
	}
	data, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return "", err
	}
	path := filepath.Join(dir, fmt.Sprintf("%d-%d.json", st.PID, port))
	tmp, err := os.CreateTemp(dir, ".serve-*.tmp")
	if err != nil {
		return "", err
	}
	name := tmp.Name()
	defer os.Remove(name)
	if err := tmp.Chmod(0o600); err != nil {
		tmp.Close()
		return "", err
	}
	if _, err := tmp.Write(append(data, '\n')); err != nil {
		tmp.Close()
		return "", err
	}
	if err := tmp.Close(); err != nil {
		return "", err
	}
	if err := os.Rename(name, path); err != nil {
		return "", err
	}
	return path, nil
}

func readServeStates() []serveState {
	entries, err := os.ReadDir(serveStateDir())
	if err != nil {
		return nil
	}
	var out []serveState
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
			continue
		}
		data, err := os.ReadFile(filepath.Join(serveStateDir(), e.Name()))
		if err != nil {
			continue
		}
		var st serveState
		if json.Unmarshal(data, &st) != nil || st.PID <= 0 || st.Port <= 0 || st.BaseURL == "" {
			continue
		}
		out = append(out, st)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].StartedAt.After(out[j].StartedAt) })
	return out
}

func removeServeStateFile(st serveState) {
	_ = os.Remove(filepath.Join(serveStateDir(),
		fmt.Sprintf("%d-%d.json", st.PID, st.Port)))
}

// discoverLightLlama returns the first verified LightLlama endpoint:
// recorded serve instances first (fallback ports included), then the
// configured/default address. Stale state files are pruned.
func discoverLightLlama(client *http.Client) (endpointProbe, *serveState, []endpointProbe) {
	return discoverLightLlamaBase(client, "")
}

func discoverLightLlamaBase(client *http.Client, overrideBase string) (endpointProbe, *serveState, []endpointProbe) {
	var probes []endpointProbe
	seen := map[string]bool{}
	if overrideBase != "" {
		p := probeServeEndpoint(client, overrideBase)
		if p.Kind == "lightllama" {
			return p, nil, []endpointProbe{p}
		}
		return endpointProbe{Kind: "unreachable"}, nil, []endpointProbe{p}
	}
	// Explicit env address wins over state discovery.
	if os.Getenv("LIGHTLLAMA_HOST") != "" || os.Getenv("OLLAMA_HOST") != "" {
		base, err := serveBaseURL(os.Getenv)
		if err != nil {
			return endpointProbe{Kind: "unreachable", Err: err.Error()}, nil, nil
		}
		p := probeServeEndpoint(client, base)
		if p.Kind == "lightllama" {
			return p, nil, []endpointProbe{p}
		}
		return endpointProbe{Kind: "unreachable"}, nil, []endpointProbe{p}
	}
	var found endpointProbe
	var foundState *serveState
	for _, st := range readServeStates() {
		if seen[st.BaseURL] {
			continue
		}
		seen[st.BaseURL] = true
		p := probeServeEndpoint(client, st.BaseURL)
		probes = append(probes, p)
		if p.Kind == "lightllama" && foundState == nil {
			cp := st
			found, foundState = p, &cp
		} else if p.Kind != "lightllama" {
			removeServeStateFile(st) // stale: daemon gone or port reused
		}
	}
	// Always probe the configured/default endpoint too: doctor must
	// show an Ollama occupant on 11434 even when LightLlama fell back.
	if base, err := serveBaseURL(os.Getenv); err == nil && !seen[base] {
		p := probeServeEndpoint(client, base)
		probes = append(probes, p)
		if p.Kind == "lightllama" && foundState == nil && found.Kind != "lightllama" {
			found = p
		}
	}
	if found.Kind == "lightllama" {
		return found, foundState, probes
	}
	return endpointProbe{Kind: "unreachable"}, nil, probes
}

// --- listen with occupant diagnosis + fallback ------------------------------

type serveListenResult struct {
	Listener       net.Listener
	Host           string
	Port           int
	AlreadyRunning bool
	Probe          endpointProbe
	Occupant       portOccupant
	Warning        string
}

func listenServe(opts serveOptions) (serveListenResult, error) {
	port, _ := strconv.Atoi(opts.Port)
	ln, err := net.Listen("tcp", net.JoinHostPort(opts.Host, opts.Port))
	if err == nil {
		actual := ln.Addr().(*net.TCPAddr).Port
		return serveListenResult{Listener: ln, Host: opts.Host, Port: actual}, nil
	}
	if !isAddrInUse(err) || port == 0 {
		return serveListenResult{}, fmt.Errorf("serve: listen %s: %w",
			net.JoinHostPort(opts.Host, opts.Port), err)
	}
	occ := detectPortOccupant(port)
	probe := probeServeEndpoint(nil, clientBaseURL(opts.Host, opts.Port))
	res := serveListenResult{Host: opts.Host, Port: port, Probe: probe, Occupant: occ}
	if probe.Kind == "lightllama" {
		res.AlreadyRunning = true
		return res, nil
	}
	kind := probe.Kind
	if kind == "unreachable" {
		kind = "unknown"
	}
	if !opts.Fallback {
		return res, fmt.Errorf("serve: %s is already in use by %s (%s); LightLlama did not start and DSH pointed at http://127.0.0.1:%d will see that daemon's models, not `lightllama list`. "+
			"Options: stop that process yourself (check: %s), or run `lightllama serve --port %d` and set DSH to http://127.0.0.1:%d (OpenAI base http://127.0.0.1:%d/v1). Nothing was killed",
			net.JoinHostPort(opts.Host, opts.Port), occ.String(), kind, port,
			occupantHint(port), port+1, port+1, port+1)
	}
	var candidates []int
	if opts.FallbackPort != "" {
		if fp, err := strconv.Atoi(opts.FallbackPort); err == nil && fp > 0 && fp != port {
			candidates = []int{fp}
		}
	} else {
		for p := port + 1; p <= port+10 && p <= 65535; p++ {
			candidates = append(candidates, p)
		}
	}
	for _, p := range candidates {
		ln, err := net.Listen("tcp", net.JoinHostPort(opts.Host, strconv.Itoa(p)))
		if err == nil {
			res.Listener, res.Port = ln, p
			res.Warning = fmt.Sprintf("WARNING: %s is already in use by %s (%s); LightLlama is serving on http://127.0.0.1:%d instead. "+
				"DSH must use http://127.0.0.1:%d (Ollama) or http://127.0.0.1:%d/v1 (OpenAI) — port %d still belongs to the other daemon. Nothing was killed",
				net.JoinHostPort(opts.Host, opts.Port), occ.String(), kind, p, p, p, port)
			return res, nil
		}
		if !isAddrInUse(err) {
			return res, fmt.Errorf("serve: listen %s: %w", net.JoinHostPort(opts.Host, strconv.Itoa(p)), err)
		}
	}
	return res, fmt.Errorf("serve: %s is already in use by %s (%s) and no fallback port was free; stop that process yourself (check: %s) or choose one with `lightllama serve --port <free-port>`. Nothing was killed",
		net.JoinHostPort(opts.Host, opts.Port), occ.String(), kind, occupantHint(port))
}

func dshConfigLines(base string) string {
	return fmt.Sprintf("DSH Ollama provider: %s\nDSH OpenAI provider: %s/v1 (any dummy API key)\n", base, base)
}

func installedModelNames() []string {
	entries := storedModelEntries()
	names := make([]string, 0, len(entries))
	for _, e := range entries {
		names = append(names, e.Name)
	}
	sort.Strings(names)
	return names
}

func sameStringSet(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	aa := append([]string(nil), a...)
	bb := append([]string(nil), b...)
	sort.Strings(aa)
	sort.Strings(bb)
	for i := range aa {
		if aa[i] != bb[i] {
			return false
		}
	}
	return true
}

// dshDoctorReport is the doctor section that answers "why doesn't DSH
// see my models?": installed list, who owns the default port, verified
// LightLlama endpoints, tags/models equality and exact DSH URLs.
func dshDoctorReport() string {
	var b strings.Builder
	installed := installedModelNames()
	if _, err := storedModelEntriesErr(); err != nil {
		fmt.Fprintf(&b, "dsh_model_store_error=%s\n", terminalSafe(err.Error()))
	}
	fmt.Fprintf(&b, "dsh_installed_models=%d [%s] (lightllama list) home=%s\n",
		len(installed), strings.Join(installed, ", "), home())
	client := &http.Client{Timeout: 1200 * time.Millisecond}
	found, state, probes := discoverLightLlama(client)
	defaultBase, _ := serveBaseURL(os.Getenv)
	defaultPort := 11434
	if _, p, err := parseServeArgs(nil, os.Getenv); err == nil {
		defaultPort, _ = strconv.Atoi(p)
	}
	for _, p := range probes {
		line := fmt.Sprintf("dsh_endpoint=%s kind=%s", p.Base, p.Kind)
		if p.Version != "" {
			line += " version=" + terminalSafe(p.Version)
		}
		if p.Kind != "unreachable" {
			line += fmt.Sprintf(" tags=%d [%s] openai_models=%d loaded=%d [%s]",
				len(p.Models), strings.Join(p.Models, ", "),
				len(p.OpenAI), len(p.Loaded), strings.Join(p.Loaded, ", "))
		}
		b.WriteString(line + "\n")
		if p.Base == defaultBase && p.Kind != "lightllama" && p.Kind != "unreachable" {
			occ := detectPortOccupant(defaultPort)
			fmt.Fprintf(&b, "dsh_port_conflict=%s occupied by %s (%s); DSH at %s sees that daemon, not LightLlama. Check: %s\n",
				defaultBase, occ.String(), p.Kind, defaultBase, occupantHint(defaultPort))
		}
	}
	if defaultPort > 0 {
		v6 := probeServeEndpoint(client, clientBaseURL("::1", strconv.Itoa(defaultPort)))
		for _, p := range probes {
			if p.Base == defaultBase && v6.Kind != "unreachable" && v6.Kind != p.Kind {
				fmt.Fprintf(&b, "dsh_ipv6_split=127.0.0.1 kind=%s but [::1] kind=%s; use 127.0.0.1 in DSH, not localhost\n", p.Kind, v6.Kind)
			}
		}
	}
	if found.Kind == "lightllama" {
		if state != nil {
			fmt.Fprintf(&b, "dsh_lightllama_daemon=pid %d %s since %s\n",
				state.PID, state.BaseURL, state.StartedAt.Format(time.RFC3339))
		}
		fmt.Fprintf(&b, "dsh_tags_match_list=%v dsh_openai_match_list=%v\n",
			sameStringSet(found.Models, installed), sameStringSet(found.OpenAI, installed))
		b.WriteString(dshConfigLines(found.Base))
	} else {
		b.WriteString("dsh_lightllama_daemon=not running; start: lightllama serve (falls back to 11435+ if 11434 is taken and prints the DSH URL to use)\n")
	}
	origins, _ := serveEnvList("LIGHTLLAMA_SERVE_ORIGINS", "OLLAMA_ORIGINS")
	if len(origins) == 0 {
		b.WriteString("dsh_cors=desktop/no-Origin and loopback/Tauri origins allowed; a web DSH origin needs LIGHTLLAMA_SERVE_ORIGINS=https://your-dsh-origin\n")
	} else {
		fmt.Fprintf(&b, "dsh_cors=LIGHTLLAMA_SERVE_ORIGINS/OLLAMA_ORIGINS=%s\n", strings.Join(origins, ","))
	}
	return b.String()
}
