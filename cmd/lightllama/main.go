// LightLlama executable: Ollama-compatible CLI, CDN-first, HormigaAI bases.
// Objective: a real binary like Ollama, not a Python script. Models are mapped
// from CDN by HTTP Range; only runnable/cacheable chunks are stored on SSD and
// RAM is reserved for context/operations. llama.cpp performs local inference.
// TODO: router-trace expert fetch during MoE generation; full Ollama API parity.
package main

import (
	"archive/tar"
	"archive/zip"
	"bufio"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const version = "1.8.0"

type Model struct {
	Name     string  `json:"name"`
	Repo     string  `json:"repo"`
	File     string  `json:"file"`
	SizeGB   float64 `json:"size_gb"`
	Kind     string  `json:"kind"`
	Runnable bool    `json:"runnable"`
}

var aliases = map[string]Model{
	"qwen2.5:0.5b":        {"qwen2.5:0.5b", "bartowski/Qwen2.5-0.5B-Instruct-GGUF", "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", 0.398, "dense-tiny", true},
	"qwen3.5:4b":          {"qwen3.5:4b", "unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf", 2.741, "dense", true},
	"qwen3.5:0.8b":        {"qwen3.5:0.8b", "unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q4_K_M.gguf", 0.533, "dense", true},
	"qwen3.5:2b":          {"qwen3.5:2b", "unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf", 1.281, "dense", true},
	"qwen3.5:1.5b":        {"qwen3.5:1.5b", "unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf", 1.281, "dense-closest-2b", true},
	"qwen4:35b-a3b":       {"qwen4:35b-a3b", "unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf", 21.27, "moe", false},
	"qwen3:30b-a3b":       {"qwen3:30b-a3b", "unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-UD-IQ1_S.gguf", 9.04, "moe", false},
	"muse-glimmer:30b":    {"muse-glimmer:30b", "unsloth/Muse-Glimmer-1.5-30B-GGUF", "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf", 10.741, "moe", false},
	"deepseek-v4.1:flash": {"deepseek-v4.1:flash", "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf", 232.98, "moe-huge", false},
}

func home() string {
	if v := os.Getenv("LIGHTLLAMA_HOME"); v != "" {
		return v
	}
	h, _ := os.UserHomeDir()
	return filepath.Join(h, ".lightllama")
}

func registryPath() string { return filepath.Join(home(), "registry.json") }

func loadRegistry() map[string]Model {
	out := map[string]Model{}
	data, err := os.ReadFile(registryPath())
	if err == nil {
		var wrap struct {
			Models map[string]Model `json:"models"`
		}
		if json.Unmarshal(data, &wrap) == nil {
			out = wrap.Models
		}
	}
	return out
}

func saveRegistry(models map[string]Model) {
	_ = os.MkdirAll(home(), 0o755)
	data, _ := json.MarshalIndent(map[string]any{"models": models}, "", "  ")
	_ = os.WriteFile(registryPath(), append(data, '\n'), 0o644)
}

func resolve(name string) (Model, error) {
	reg := loadRegistry()
	if m, ok := reg[name]; ok {
		return m, nil
	}
	if m, ok := aliases[name]; ok {
		return m, nil
	}
	// Clear error: name what was asked for, what exists, and the next
	// command. Callers must not ignore this error — a zero Model used
	// to surface later as the cryptic "empty GGUF file name".
	known := make([]string, 0, len(aliases)+len(reg))
	for n := range aliases {
		known = append(known, n)
	}
	for n := range reg {
		if _, ok := aliases[n]; !ok {
			known = append(known, n)
		}
	}
	sort.Strings(known)
	return Model{}, fmt.Errorf("model '%s' not found (known models: %s). Try: lightllama list --remote", name, strings.Join(known, ", "))
}

// requireArgs is the no-panic guard for commands that index args[0..]:
// missing arguments are a usage error, never an index panic.
func requireArgs(usage string, args []string, n int) error {
	if len(args) < n {
		return fmt.Errorf("usage: %s", usage)
	}
	return nil
}

// requireModelArg validates args[0] exists and resolves to a known
// model, returning the clear resolve error for unknown names.
func requireModelArg(usage string, args []string) (Model, error) {
	if err := requireArgs(usage, args, 1); err != nil {
		return Model{}, err
	}
	return resolve(args[0])
}

// requireExactArgs rejects extra positional arguments instead of
// silently ignoring them (a typo'd second model used to be dropped).
func requireExactArgs(usage string, args []string, n int) error {
	if len(args) != n {
		return fmt.Errorf("usage: %s", usage)
	}
	return nil
}

// removeModel deletes a pulled/created model from the registry. A
// name that was never pulled (or is a typo) is an error, not a
// silent "deleted" success.
func removeModel(name string) error {
	reg := loadRegistry()
	if _, ok := reg[name]; !ok {
		return fmt.Errorf("model '%s' not found (not pulled; try: lightllama list)", name)
	}
	delete(reg, name)
	saveRegistry(reg)
	return nil
}

// parseCreateArgs parses `create <name> [-f Modelfile]`: unknown
// flags, a missing -f value and extra positionals are errors rather
// than being silently ignored.
func parseCreateArgs(args []string) (name, modelfile string, err error) {
	if err := requireArgs("lightllama create <name> [-f Modelfile]", args, 1); err != nil {
		return "", "", err
	}
	name = args[0]
	for i := 1; i < len(args); i++ {
		switch args[i] {
		case "-f", "--file":
			if i+1 >= len(args) {
				return "", "", fmt.Errorf("usage: lightllama create <name> [-f Modelfile] (%s needs a value)", args[i])
			}
			i++
			modelfile = args[i]
		default:
			return "", "", fmt.Errorf("usage: lightllama create <name> [-f Modelfile] (unexpected %q)", args[i])
		}
	}
	return name, modelfile, nil
}

// parseNonNegIntArg parses an optional positional integer argument,
// surfacing typos instead of silently falling back to the default.
func parseNonNegIntArg(usage, what, s string) (int, error) {
	n, err := strconv.Atoi(s)
	if err != nil || n < 0 {
		return 0, fmt.Errorf("usage: %s (%s %q, want an integer >= 0)", usage, what, s)
	}
	return n, nil
}

func hfURL(m Model) string {
	return "https://huggingface.co/" + m.Repo + "/resolve/main/" + url.PathEscape(m.File) + "?download=true"
}

// parseContentRange parses a 206 Content-Range header
// ("bytes <start>-<end>/<total>", total may be "*"). ok=false when the
// header is absent or malformed; total=-1 when the server hides it.
func parseContentRange(h string) (start, end, total int64, ok bool) {
	rest, found := strings.CutPrefix(strings.TrimSpace(h), "bytes ")
	if !found {
		return 0, 0, 0, false
	}
	span, totalStr, found := strings.Cut(rest, "/")
	if !found {
		return 0, 0, 0, false
	}
	startStr, endStr, found := strings.Cut(span, "-")
	if !found {
		return 0, 0, 0, false
	}
	var err error
	if start, err = strconv.ParseInt(strings.TrimSpace(startStr), 10, 64); err != nil {
		return 0, 0, 0, false
	}
	if end, err = strconv.ParseInt(strings.TrimSpace(endStr), 10, 64); err != nil {
		return 0, 0, 0, false
	}
	total = -1
	if totalStr = strings.TrimSpace(totalStr); totalStr != "*" {
		if total, err = strconv.ParseInt(totalStr, 10, 64); err != nil {
			return 0, 0, 0, false
		}
	}
	if start < 0 || end < start || (total >= 0 && end >= total) {
		return 0, 0, 0, false
	}
	return start, end, total, true
}

// fetchRange pulls one HTTP Range slice from the CDN. Expert/router fetch
// during decode depends on this, so transient EOF/5xx/429 are retried with
// backoff and short reads are errors, never silently truncated weights.
// The one legitimate short read is EOF: when the requested span runs past
// the end of the file, a correct CDN answers 206 with only the bytes up
// to EOF and a Content-Range ending at total-1. That case must return
// the short slice, not an error — split-GGUF shard 1 of
// DeepSeek-V4.1-Flash is a 5,782,365-byte header-only file, so the second
// 4MiB header Range legitimately returns 1,588,061 bytes; rejecting it
// truncated tokenizer.ggml.merges at the 4MiB boundary. Callers that
// need an exact length (expert slices, tensor loads) already enforce it
// via cacheChunkSized, so an EOF-short slice can never pass as weights.
func fetchRange(rawURL string, start, length int64) ([]byte, error) {
	client := &http.Client{Timeout: 120 * time.Second}
	var lastErr error
	for attempt := 0; attempt < 3; attempt++ {
		if attempt > 0 {
			time.Sleep(time.Duration(attempt) * 500 * time.Millisecond)
		}
		req, err := http.NewRequest("GET", rawURL, nil)
		if err != nil {
			return nil, err
		}
		req.Header.Set("User-Agent", "LightLlama/"+version)
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", start, start+length-1))
		resp, err := client.Do(req)
		if err != nil {
			lastErr = err
			continue
		}
		if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500 {
			lastErr = fmt.Errorf("CDN range fetch status=%s", resp.Status)
			resp.Body.Close()
			continue
		}
		if resp.StatusCode != http.StatusPartialContent {
			resp.Body.Close()
			return nil, fmt.Errorf("CDN did not honor HTTP Range; status=%s", resp.Status)
		}
		contentRange := resp.Header.Get("Content-Range")
		data, err := io.ReadAll(io.LimitReader(resp.Body, length))
		resp.Body.Close()
		if err != nil {
			lastErr = err
			continue
		}
		if int64(len(data)) == length {
			return data, nil
		}
		// Short read: accept only a proven EOF — Content-Range starts
		// where we asked, the body matches the span exactly, and the
		// span ends at the file's last byte. Anything else is a
		// truncated transfer and is retried, never returned.
		if crStart, crEnd, crTotal, ok := parseContentRange(contentRange); ok &&
			crStart == start && crTotal > 0 && crEnd == crTotal-1 &&
			int64(len(data)) == crEnd-crStart+1 && int64(len(data)) < length {
			return data, nil
		}
		lastErr = fmt.Errorf("CDN range fetch short read: %d of %d bytes at %d (Content-Range %q)", len(data), length, start, contentRange)
		continue
	}
	return nil, fmt.Errorf("CDN range fetch bytes=%d-%d failed after retries: %w", start, start+length-1, lastErr)
}

func remoteHeader(m Model) (int, string, error) {
	total := 0
	magic := ""
	for i := 0; i < 16; i++ {
		chunk, err := fetchRange(hfURL(m), int64(i*1024*1024), 1024*1024)
		if err != nil {
			if i == 0 {
				return 0, "", err
			}
			break
		}
		if i == 0 && len(chunk) >= 4 {
			magic = string(chunk[:4])
		}
		total += len(chunk)
	}
	return total, magic, nil
}

func download(rawURL, dest string) error {
	if st, err := os.Stat(dest); err == nil && st.Size() > 0 {
		return nil
	}
	_ = os.MkdirAll(filepath.Dir(dest), 0o755)
	tmp := dest + ".part"
	req, _ := http.NewRequest("GET", rawURL, nil)
	req.Header.Set("User-Agent", "LightLlama/"+version)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 300 {
		return fmt.Errorf("download failed: %s", resp.Status)
	}
	out, err := os.Create(tmp)
	if err != nil {
		return err
	}
	_, err = io.Copy(out, resp.Body)
	_ = out.Close()
	if err != nil {
		return err
	}
	return os.Rename(tmp, dest)
}

func ensureLlamaCLI() (string, error) {
	if p, err := exec.LookPath("llama-cli"); err == nil {
		return p, nil
	}
	vendor := filepath.Join(home(), "vendor")
	found := ""
	_ = filepath.Walk(vendor, func(path string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() && strings.HasPrefix(info.Name(), "llama-cli") {
			found = path
		}
		return nil
	})
	if found != "" {
		return found, nil
	}
	// Reuse Python prototype cache if present during migration.
	legacy := filepath.Join(os.TempDir(), "lightllama-test", "vendor")
	_ = filepath.Walk(legacy, func(path string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() && strings.HasPrefix(info.Name(), "llama-cli") {
			found = path
		}
		return nil
	})
	if found != "" {
		return found, nil
	}
	if err := downloadLlama(vendor); err != nil {
		return "", err
	}
	found = ""
	_ = filepath.Walk(vendor, func(path string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() && strings.HasPrefix(info.Name(), "llama-cli") {
			found = path
			_ = os.Chmod(path, 0o755)
		}
		return nil
	})
	if found != "" {
		return found, nil
	}
	return "", fmt.Errorf("llama-cli download did not produce a binary")
}

func runModel(m Model, prompt string) (string, error) {
	if !m.Runnable {
		if coli := os.Getenv("COLI_BIN"); coli != "" {
			if modelDir := os.Getenv("COLI_MODEL"); modelDir != "" {
				cmd := exec.Command(coli, "chat", "--model", modelDir)
				cmd.Stdin = strings.NewReader(prompt + "\n/bye\n")
				var out bytes.Buffer
				cmd.Stdout = &out
				cmd.Stderr = &out
				if err := cmd.Run(); err == nil && strings.TrimSpace(out.String()) != "" {
					return strings.TrimSpace(out.String()), nil
				}
			}
		}
		n, magic, err := remoteHeader(m)
		if err != nil {
			return "", err
		}
		return fmt.Sprintf("LightLlama mapped %s from CDN without downloading it (%d header bytes, magic %s). Full MoE generation needs the HormigaAI router-trace expert-fetch patch; chunk cache path is prepared.", m.Name, n, magic), nil
	}
	modelPath := filepath.Join(home(), "models", filepath.Base(m.File))
	if err := download(hfURL(m), modelPath); err != nil {
		return "", err
	}
	cli, err := ensureLlamaCLI()
	if err != nil {
		return "", err
	}
	ngl := "0"
	if runtime.GOOS == "darwin" {
		ngl = "99"
	}
	plan := autoContextPlan(m, prompt, 0)
	ctx := fmt.Sprint(plan.ContextTokens)
	args := []string{"-m", modelPath, "-p", qualityPrompt(ragContext(prompt)), "-n", "128", "-c", ctx, "-ngl", ngl, "--no-display-prompt", "--single-turn", "--flash-attn", "on", "--cache-type-k", plan.KVType, "--cache-type-v", plan.KVType}
	args = append(args, llamaSamplerArgs(samplerFromEnv())...)
	cmd := exec.Command(cli, args...)
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("%s", out.String())
	}
	text := out.String()
	if idx := strings.LastIndex(text, "\n> "); idx >= 0 {
		text = text[idx+3:]
		if nl := strings.Index(text, "\n"); nl >= 0 {
			text = text[nl+1:]
		}
	}
	if idx := strings.Index(text, "[ Prompt:"); idx >= 0 {
		text = text[:idx]
	}
	answer := strings.TrimSpace(text)
	remember("user", prompt)
	remember("assistant", answer)
	return answer, nil
}

// nativeDecodeFunc is nativeDecode's signature; handlers take it as a
// parameter so CLI validation/context wiring is testable without a model.
type nativeDecodeFunc func(m Model, prompt string, maxNew int, plan ContextPlan) (string, error)

func maxNewFromEnv(def int) int {
	if v := os.Getenv("LIGHTLLAMA_MAX_NEW"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			return n
		}
	}
	return def
}

// nativeRunModel prints the context plan and passes that exact plan to
// the native decoder, which applies it to the KV cache (decode.go):
// the printed context/kv are the applied ones, not just a report.
func nativeRunModel(label string, m Model, prompt string, maxNew int, out io.Writer, decode nativeDecodeFunc) error {
	plan := autoContextPlan(m, prompt, 0)
	fmt.Fprintf(out, "%s model=%s context=%d kv=%s strategy=%s\n", label, m.Name, plan.ContextTokens, plan.KVType, plan.Strategy)
	text, err := decode(m, prompt, maxNew, plan)
	if err != nil {
		return err
	}
	fmt.Fprintln(out, text)
	remember("user", prompt)
	remember("assistant", text)
	return nil
}

const nativeRunUsage = "lightllama native-run <model> <prompt...>"

// runNativeRun implements `lightllama native-run <model> <prompt...>`.
// No args / unknown model are clear errors, never panics or a zero
// Model reaching the GGUF mapper.
func runNativeRun(args []string, out io.Writer, decode nativeDecodeFunc) error {
	if err := requireArgs(nativeRunUsage, args, 2); err != nil {
		return err
	}
	m, err := resolve(args[0])
	if err != nil {
		return err
	}
	return nativeRunModel("native-run", m, strings.Join(args[1:], " "), maxNewFromEnv(128), out, decode)
}

const helloUsage = "lightllama hello [model] [prompt...]"

// runHello implements `lightllama hello [model] [prompt...]`: the
// hello-world smoke test. Defaults to the smallest model and the
// prompt "hello"; an explicit model must resolve, so
// `hello no-existe` fails clearly instead of generating nothing.
func runHello(args []string, out io.Writer, decode nativeDecodeFunc) error {
	name, prompt := "qwen2.5:0.5b", "hello"
	if len(args) > 0 {
		name = args[0]
	}
	if len(args) > 1 {
		prompt = strings.Join(args[1:], " ")
	}
	m, err := resolve(name)
	if err != nil {
		return fmt.Errorf("%w\nusage: %s", err, helloUsage)
	}
	return nativeRunModel("hello", m, prompt, maxNewFromEnv(32), out, decode)
}

func usage() { usageTo(os.Stdout) }

func usageTo(w io.Writer) {
	fmt.Fprintln(w, "Usage: lightllama [command]")
	fmt.Fprintln(w, "Commands: run list pull show rm cp create serve ps stop search fetch-experts engine inspect cache prewarm plan bench selftest context load-test fetch-decode memory compact search-memory native index-project project-search context-auto agent write-file doctor arch-map native-run hello hello-compare tokenize version")
}

func main() {
	if len(os.Args) < 2 {
		usage()
		return
	}
	cmd := os.Args[1]
	args := os.Args[2:]
	if cmd == "--help" || cmd == "-h" || cmd == "help" {
		usage()
		return
	}
	// `prewarm --help` has its own detailed help; every other
	// command's leading --help/-h shows the general usage.
	if len(args) > 0 && (args[0] == "--help" || args[0] == "-h") &&
		cmd != "prewarm" && cmd != "warm-cache" {
		usage()
		return
	}
	switch cmd {
	case "--version", "-v", "version":
		must(requireExactArgs("lightllama version", args, 0))
		fmt.Println("lightllama version is", version)
	case "list":
		if len(args) > 1 || (len(args) == 1 && args[0] != "--remote") {
			must(fmt.Errorf("usage: lightllama list [--remote]"))
		}
		remote := len(args) > 0 && args[0] == "--remote"
		reg := loadRegistry()
		names := []string{}
		for n := range reg {
			names = append(names, n)
		}
		if remote {
			for n := range aliases {
				if _, ok := reg[n]; !ok {
					names = append(names, n)
				}
			}
		}
		sort.Strings(names)
		fmt.Printf("%-28s %10s %-14s %s\n", "NAME", "SIZE", "KIND", "MODIFIED")
		for _, n := range names {
			m := aliases[n]
			if r, ok := reg[n]; ok {
				m = r
			}
			mod := "remote"
			if _, ok := reg[n]; ok {
				mod = "local-map"
			}
			fmt.Printf("%-28s %7.3f GB %-14s %s\n", n, m.SizeGB, m.Kind, mod)
		}
	case "pull":
		must(requireExactArgs("lightllama pull <model>", args, 1))
		m, err := resolve(args[0])
		must(err)
		fmt.Println("pulling manifest for", args[0])
		fmt.Println("LightLlama does not download the whole model. Mapping CDN header only...")
		n, magic, err := remoteHeader(m)
		must(err)
		reg := loadRegistry()
		reg[args[0]] = m
		saveRegistry(reg)
		fmt.Printf("mapped %d header bytes, magic %s\nsuccess\n", n, magic)
	case "show":
		must(requireExactArgs("lightllama show <model>", args, 1))
		m, err := resolve(args[0])
		must(err)
		data, _ := json.MarshalIndent(m, "", "  ")
		fmt.Println(string(data))
	case "rm":
		must(requireExactArgs("lightllama rm <model>", args, 1))
		must(removeModel(args[0]))
		fmt.Printf("deleted '%s'\n", args[0])
	case "cp":
		must(requireExactArgs("lightllama cp <model> <new-name>", args, 2))
		m, err := resolve(args[0])
		must(err)
		m.Name = args[1]
		reg := loadRegistry()
		reg[args[1]] = m
		saveRegistry(reg)
		fmt.Printf("copied '%s' to '%s'\n", args[0], args[1])
	case "create":
		name, modelfile, err := parseCreateArgs(args)
		must(err)
		source := "qwen2.5:0.5b"
		if modelfile != "" {
			data, err := os.ReadFile(modelfile)
			must(err)
			for _, line := range strings.Split(string(data), "\n") {
				if strings.HasPrefix(line, "FROM ") {
					source = strings.TrimSpace(strings.TrimPrefix(line, "FROM "))
				}
			}
		}
		m, err := resolve(source)
		must(err)
		m.Name = name
		reg := loadRegistry()
		reg[name] = m
		saveRegistry(reg)
		fmt.Println("success")
	case "inspect":
		must(requireExactArgs("lightllama inspect <model>", args, 1))
		m, err := resolve(args[0])
		must(err)
		// Merged view over every shard: shard 1 alone misses the
		// tensors (and, for DeepSeek-V4.1-Flash, is only the
		// 5,782,365-byte header file).
		set, err := inspectShardModel(m)
		must(err)
		info := set.Merged
		out := struct {
			*GGUFInfo
			Shards          int      `json:"shards"`
			ShardFiles      []string `json:"shard_files"`
			TokenizerTokens int      `json:"tokenizer_tokens"`
			TokenizerMerges int      `json:"tokenizer_merges"`
		}{info, set.shardCount(), set.Files, len(info.TokenizerTokens), len(info.TokenizerMerges)}
		data, _ := json.MarshalIndent(out, "", "  ")
		fmt.Println(string(data))
	case "cache":
		must(requireExactArgs("lightllama cache", args, 0))
		fmt.Println(cacheStats())
	case "prewarm", "warm-cache":
		// Offline deterministic + LM-head cache warming, resumable
		// and byte-capped; see prewarm.go / `prewarm --help`.
		must(runPrewarmCommand(args, os.Stdout, os.Stderr))
	case "plan":
		must(requireExactArgs("lightllama plan <model>", args, 1))
		m, err := resolve(args[0])
		must(err)
		fmt.Println(enginePlan(m))
	case "bench":
		must(requireExactArgs("lightllama bench", args, 0))
		for _, name := range []string{"qwen2.5:0.5b", "qwen3.5:4b", "qwen4:35b-a3b", "deepseek-v4.1:flash"} {
			m, _ := resolve(name)
			start := time.Now()
			set, err := inspectShardModel(m)
			if err != nil {
				fmt.Printf("%s error=%v time=%.3fs\n", name, err, time.Since(start).Seconds())
				continue
			}
			info := set.Merged
			fmt.Printf("%s shards=%d tensors=%d metadata=%d expert_tensors=%d header=%d time=%.3fs\n", name, set.shardCount(), info.TensorCount, info.MetadataCount, info.ExpertTensors, info.HeaderBytes, time.Since(start).Seconds())
		}
	case "load-test":
		must(requireExactArgs("lightllama load-test <model>", args, 1))
		m, err := requireModelArg("lightllama load-test <model>", args)
		must(err)
		set, err := inspectShardModel(m)
		must(err)
		for _, st := range set.Tensors {
			if st.Tensor.Name == "token_embd.weight" || st.Tensor.Name == "output_norm.weight" {
				vals, hit, err := set.loadTensor(st.Tensor.Name)
				fmt.Printf("loaded %s shard=%d/%d type=%d dims=%v values=%d cache_hit=%v err=%v\n", st.Tensor.Name, st.Shard+1, set.shardCount(), st.Tensor.Type, st.Tensor.Dims, len(vals), hit, err)
				break
			}
		}
	case "fetch-decode":
		must(requireArgs("lightllama fetch-decode <model> [layer] [topk]", args, 1))
		// Router -> expert fetch -> MoE FFN, against the real remote GGUF.
		// Router weights and expert slices are real (CDN Range / SSD cache);
		// the hidden state is a labelled probe vector, not a token state,
		// so choices prove the path, not model behaviour.
		m, err := resolve(args[0])
		must(err)
		if len(args) > 3 {
			must(fmt.Errorf("usage: lightllama fetch-decode <model> [layer] [topk]"))
		}
		layer, topK := 0, 0
		if len(args) > 1 {
			layer, err = parseNonNegIntArg("lightllama fetch-decode <model> [layer] [topk]", "layer", args[1])
			must(err)
		}
		if len(args) > 2 {
			topK, err = parseNonNegIntArg("lightllama fetch-decode <model> [layer] [topk]", "topk", args[2])
			must(err)
		}
		set, err := inspectShardModel(m)
		must(err)
		info := set.Merged
		if topK <= 0 {
			topK = metadataInt(info, ".expert_used_count", 2)
		}
		routerW, hidden, nExpert, routerHit, err := set.loadRouterWeight(layer)
		must(err)
		x := probeHidden(hidden)
		choices := moeRoute(matvecParallel(routerW, x, nExpert, hidden), routerConfig{Renorm: true}, topK)
		fmt.Printf("fetch-decode model=%s layer=%d hidden=%d experts=%d topk=%d router_cache_hit=%v probe_hidden=deterministic-not-a-token\n", m.Name, layer, hidden, nExpert, topK, routerHit)
		fmt.Printf("router choices=%v\n", choices)
		raw, err := set.decodeFetchExperts(layer, choices)
		fmt.Printf("expert fetch bytes=%d slices=%d cache_hits=%d cache_misses=%d err=%v\n", raw.Bytes, raw.Slices, raw.CacheHits, raw.CacheMisses, err)
		must(err)
		out, _, stats, err := moeForward(x, routerW, nExpert, topK, layer, routerConfig{Renorm: true}, set.expertSource())
		if err != nil {
			fmt.Printf("moe forward blocked after fetch: bytes=%d cache_hits=%d err=%v\n", stats.Bytes, stats.CacheHits, err)
			break
		}
		fmt.Printf("moe forward ok out_norm=%.4f out[:4]=%v bytes=%d cache_hits=%d\n", vecNorm(out), out[:min(4, len(out))], stats.Bytes, stats.CacheHits)
	case "memory":
		must(requireExactArgs("lightllama memory", args, 0))
		fmt.Printf("records=%d path=%s\n", len(loadMemory()), memoryPath())
	case "compact":
		must(requireExactArgs("lightllama compact", args, 0))
		before, after := compactMemory()
		fmt.Printf("compacted memory %d -> %d records\n", before, after)
	case "search-memory":
		for _, r := range searchMemory(strings.Join(args, " "), 5) {
			fmt.Println(r.Role+":", r.Text)
		}
	case "native":
		must(requireExactArgs("lightllama native", args, 0))
		fmt.Println("LightLlama native engine: GGUF parser, weight loader, CDN/SSD expert fetch, kernels, forward block, sampler, RAG memory")
		fmt.Println(forwardSelfTest())
	case "index-project":
		must(requireExactArgs("lightllama index-project <dir>", args, 1))
		files, chunks, tokens, err := indexProject(args[0])
		must(err)
		fmt.Printf("indexed project=%s files=%d chunks=%d estimated_tokens=%d index=%s\n", args[0], files, chunks, tokens, projectIndexPath(args[0]))
	case "project-search":
		must(requireArgs("lightllama project-search <dir> <query...>", args, 1))
		for _, c := range searchProject(args[0], strings.Join(args[1:], " "), 5) {
			fmt.Printf("%s @%d\n%s\n", c.Path, c.Offset, c.Text[:min(500, len(c.Text))])
		}
	case "context-auto":
		m, err := requireModelArg("lightllama context-auto <model> [prompt...]", args)
		must(err)
		plan := autoContextPlan(m, strings.Join(args[1:], " "), 0)
		fmt.Printf("estimated=%d virtual=%d retrieved=%d context=%d output_reserve=%d kv=%s kv_est_mb=%d kv_budget_mb=%d strategy=%s\n", plan.EstimatedTokens, plan.VirtualTokens, plan.RetrievedTokens, plan.ContextTokens, plan.OutputReserve, plan.KVType, plan.KVBytesEst>>20, plan.KVBudgetBytes>>20, plan.Strategy)
	case "agent":
		must(requireArgs("lightllama agent <dir> <prompt...>", args, 1))
		out, err := runAgent(args[0], strings.Join(args[1:], " "))
		must(err)
		fmt.Println(out)
	case "write-file":
		must(requireArgs("lightllama write-file <dir> <path> <content...>", args, 2))
		must(safeWriteProjectFile(args[0], args[1], strings.Join(args[2:], " ")))
		fmt.Println("wrote", args[1])
	case "doctor":
		must(requireExactArgs("lightllama doctor", args, 0))
		fmt.Print(doctor())
	case "arch-map":
		must(requireExactArgs("lightllama arch-map <model>", args, 1))
		m, err := requireModelArg("lightllama arch-map <model>", args)
		must(err)
		set, err := inspectShardModel(m)
		must(err)
		info := set.Merged
		fmt.Printf("model=%s shards=%d tensors=%d experts=%d map=%v\n", m.Name, set.shardCount(), info.TensorCount, info.ExpertTensors, architectureMap(info))
	case "native-run":
		must(runNativeRun(args, os.Stdout, nativeDecode))
	case "hello":
		must(runHello(args, os.Stdout, nativeDecode))
	case "tokenize":
		must(runTokenize(args))
	case "hello-compare":
		must(requireExactArgs("lightllama hello-compare", args, 0))
		for _, name := range []string{"qwen4:35b-a3b", "deepseek-v4.1:flash", "muse-glimmer:30b"} {
			m, _ := resolve(name)
			start := time.Now()
			set, err := inspectShardModel(m)
			plan := autoContextPlan(m, "hello world", 0)
			tensors, experts, shards := uint64(0), 0, 0
			if set != nil {
				tensors, experts, shards = set.Merged.TensorCount, set.Merged.ExpertTensors, set.shardCount()
			}
			fmt.Printf("%s size=%.3fGB kind=%s shards=%d tensors=%d experts=%d context=%d kv=%s time=%.3fs err=%v\n", name, m.SizeGB, m.Kind, shards, tensors, experts, plan.ContextTokens, plan.KVType, time.Since(start).Seconds(), err)
		}
	case "context":
		must(requireExactArgs("lightllama context", args, 0))
		fmt.Println("LightLlama context/memory policy")
		fmt.Println("context: automatic smallest tier fitting prompt + retrieved RAG + output reserve (LIGHTLLAMA_CONTEXT overrides, max 1048576); whole project/memory is virtual context served by RAG, not KV")
		fmt.Println("KV cache: q8_0 K/V by default, q4_0 when the KV RAM budget (25% RAM or LIGHTLLAMA_KV_BUDGET_MB) requires it; native cache is really quantized with sliding-window cap; flash attention on, mmap weights")
		fmt.Println("1M context estimate: depends on layers/KV heads/head dim; q8_0 halves KV vs f16, q4_0 quarters it with quality risk")
		fmt.Println("HormigaAI rule: weights SSD/CDN, hot experts SSD/RAM, context/KV in RAM, cold experts never resident")
	case "selftest":
		must(requireExactArgs("lightllama selftest", args, 0))
		fmt.Println(nativeSelfTest())
		fmt.Println(nativeSelfTest2())
		fmt.Println(forwardSelfTest())
		fmt.Println(moeSelfTest())
		fmt.Println(dequantSelfTest())
		fmt.Println(tokenizerSelfTest())
	case "engine":
		must(requireExactArgs("lightllama engine", args, 0))
		fmt.Println("llama.cpp: local runnable/cacheable models")
		fmt.Println("colibri: optional MoE backend via COLI_BIN and COLI_MODEL")
		fmt.Println("hormigaai: CDN map, chunk planner, SSD cache, memory policy")
	case "fetch-experts":
		must(requireExactArgs("lightllama fetch-experts <model>", args, 1))
		m, err := resolve(args[0])
		must(err)
		n, magic, err := remoteHeader(m)
		must(err)
		fmt.Printf("mapped %s: %d header bytes, magic %s\n", m.Name, n, magic)
		fmt.Println("Expert chunks are fetched on demand by HormigaAI chunk planner/store; set COLI_BIN/COLI_MODEL for Colibri MoE generation.")
	case "search":
		must(requireArgs("lightllama search <query...>", args, 1))
		query := strings.Join(args, " ")
		resp, err := http.Get("https://huggingface.co/api/models?search=" + url.QueryEscape(query+" GGUF") + "&limit=10")
		must(err)
		defer resp.Body.Close()
		var models []struct {
			ID        string `json:"id"`
			Downloads int    `json:"downloads"`
		}
		must(json.NewDecoder(resp.Body).Decode(&models))
		for _, m := range models {
			fmt.Printf("%-60s downloads=%d\n", m.ID, m.Downloads)
		}
	case "ps":
		must(requireExactArgs("lightllama ps", args, 0))
		fmt.Printf("%-28s %10s %s\n%-28s %10s %s\n", "NAME", "SIZE", "PROCESSOR", "none", "-", "-")
	case "stop":
		must(requireExactArgs("lightllama stop <model>", args, 1))
		_, err := resolve(args[0])
		must(err)
		fmt.Printf("stopped '%s'\n", args[0])
	case "run":
		must(requireArgs("lightllama run <model> [prompt...]", args, 1))
		m, err := resolve(args[0])
		must(err)
		if len(args) > 1 {
			answer, err := runModel(m, strings.Join(args[1:], " "))
			must(err)
			fmt.Println(answer)
			return
		}
		fmt.Printf("LightLlama running %s (HormigaAI CDN-first). Type /bye to exit.\n", args[0])
		scanner := bufio.NewScanner(os.Stdin)
		// Default scanner cap is 64KiB/line: a longer pasted prompt
		// used to end the session silently, as if EOF.
		scanner.Buffer(make([]byte, 0, 64*1024), 10*1024*1024)
		history := []string{}
		for {
			fmt.Print(">>> ")
			if !scanner.Scan() {
				must(scanner.Err())
				fmt.Println()
				return
			}
			prompt := strings.TrimSpace(scanner.Text())
			if prompt == "" {
				continue
			}
			if prompt == "/bye" || prompt == "/exit" || prompt == "exit" || prompt == "quit" {
				return
			}
			if prompt == "/clear" {
				history = nil
				fmt.Println("Cleared session context.")
				continue
			}
			history = append(history, "User: "+prompt)
			answer, err := runModel(m, strings.Join(history, "\n")+"\nAssistant:")
			must(err)
			history = append(history, "Assistant: "+answer)
			fmt.Println(answer)
		}
	case "serve":
		must(serve(args))
	default:
		fmt.Fprintf(os.Stderr, "Error: unknown command %q\n", cmd)
		usageTo(os.Stderr)
		os.Exit(1)
	}
}

func must(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "Error:", err)
		os.Exit(1)
	}
}

// --- serve: Ollama + OpenAI compatible APIs --------------------------------

// serveRunner is runModel's signature; the mux takes it as a parameter
// so API validation is testable without downloading a model.
type serveRunner func(m Model, prompt string) (string, error)

const serveUsage = "lightllama serve [--host HOST] [--port PORT]"

// splitHostPortArg parses a HOST[:PORT] value (env or --host). A bare
// host (including a bare IPv6 literal) keeps the current port; a
// scheme or path is a clear error, not a listen failure later.
func splitHostPortArg(value, host, port string) (string, string, error) {
	value = strings.TrimSpace(value)
	if value == "" {
		return "", "", fmt.Errorf("serve: empty host (usage: %s)", serveUsage)
	}
	if strings.Contains(value, "://") || strings.Contains(value, "/") {
		return "", "", fmt.Errorf("serve: host %q, want HOST[:PORT] without scheme/path (usage: %s)", value, serveUsage)
	}
	if h, p, err := net.SplitHostPort(value); err == nil {
		if h != "" {
			host = h
		}
		if p != "" {
			port = p
		}
		return host, port, nil
	}
	// No (valid) port part: bare hostname/IP, or bracketed IPv6.
	host = strings.TrimSuffix(strings.TrimPrefix(value, "["), "]")
	if host == "" || strings.ContainsAny(host, " \t") {
		return "", "", fmt.Errorf("serve: host %q (usage: %s)", value, serveUsage)
	}
	return host, port, nil
}

// parseServeArgs resolves host/port from LIGHTLLAMA_HOST / OLLAMA_HOST
// and --host/--port flags (both `--port N` and `--port=N`). Unknown
// arguments, missing values and out-of-range ports fail here, before
// anything is printed or listened on.
func parseServeArgs(args []string, getenv func(string) string) (host, port string, err error) {
	host, port = "127.0.0.1", "11434"
	if v := getenv("LIGHTLLAMA_HOST"); v != "" {
		if host, port, err = splitHostPortArg(v, host, port); err != nil {
			return "", "", err
		}
	} else if v := getenv("OLLAMA_HOST"); v != "" {
		if host, port, err = splitHostPortArg(v, host, port); err != nil {
			return "", "", err
		}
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
				return "", fmt.Errorf("serve: %s needs a value (usage: %s)", flag, serveUsage)
			}
			i++
			return args[i], nil
		}
		var v string
		switch flag {
		case "--host":
			if v, err = next(); err != nil {
				return "", "", err
			}
			if host, port, err = splitHostPortArg(v, host, port); err != nil {
				return "", "", err
			}
		case "--port":
			if v, err = next(); err != nil {
				return "", "", err
			}
			port = v
		default:
			return "", "", fmt.Errorf("serve: unknown argument %q (usage: %s)", args[i], serveUsage)
		}
	}
	n, err := strconv.Atoi(port)
	if err != nil || n < 0 || n > 65535 {
		return "", "", fmt.Errorf("serve: port %q, want an integer 0-65535 (usage: %s)", port, serveUsage)
	}
	return host, port, nil
}

func serve(args []string) error {
	host, port, err := parseServeArgs(args, os.Getenv)
	if err != nil {
		return err
	}
	// Listen before announcing: a busy/invalid address must not print
	// "serving" first, and --port 0 reports the real ephemeral port.
	ln, err := net.Listen("tcp", net.JoinHostPort(host, port))
	if err != nil {
		return fmt.Errorf("serve: listen %s: %w", net.JoinHostPort(host, port), err)
	}
	addr := ln.Addr().String()
	fmt.Printf("LightLlama serving on http://%s\nOpenAI-compatible base URL: http://%s/v1\nOllama-compatible API: http://%s/api\n", addr, addr, addr)
	srv := &http.Server{
		Handler:           newServeMux(runModel),
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
		// No WriteTimeout: generation can legitimately take minutes.
	}
	return srv.Serve(ln)
}

// writeAPIError emits the error shape each API family expects:
// OpenAI {"error":{message,type,code}}, Ollama {"error":message}.
func writeAPIError(w http.ResponseWriter, r *http.Request, status int, code, msg string) {
	if strings.HasPrefix(r.URL.Path, "/v1/") {
		typ := "invalid_request_error"
		if status >= 500 {
			typ = "server_error"
		}
		writeJSONStatus(w, status, map[string]any{"error": map[string]any{
			"message": msg, "type": typ, "param": nil, "code": code,
		}})
		return
	}
	writeJSONStatus(w, status, map[string]any{"error": msg})
}

// requireMethod enforces the endpoint's method (405 + Allow), instead
// of running generation for a stray GET.
func requireMethod(w http.ResponseWriter, r *http.Request, methods ...string) bool {
	for _, m := range methods {
		if r.Method == m {
			return true
		}
	}
	w.Header().Set("Allow", strings.Join(methods, ", "))
	writeAPIError(w, r, http.StatusMethodNotAllowed, "method_not_allowed",
		fmt.Sprintf("method %s not allowed, want %s", r.Method, strings.Join(methods, " or ")))
	return false
}

const maxServeBodyBytes = 32 << 20 // prompts can be large; unbounded is not ok

// decodeJSONBody decodes exactly one JSON value from the request
// body. Invalid JSON, wrong field types, an empty body and trailing
// data are all client errors (400; 413 over the size cap) — never a
// silently defaulted payload that starts a generation.
func decodeJSONBody(w http.ResponseWriter, r *http.Request, dst any) bool {
	r.Body = http.MaxBytesReader(w, r.Body, maxServeBodyBytes)
	dec := json.NewDecoder(r.Body)
	if err := dec.Decode(dst); err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			writeAPIError(w, r, http.StatusRequestEntityTooLarge, "request_too_large",
				fmt.Sprintf("request body over %d bytes", maxServeBodyBytes))
			return false
		}
		if errors.Is(err, io.EOF) {
			writeAPIError(w, r, http.StatusBadRequest, "invalid_json", "empty request body, want a JSON object")
			return false
		}
		writeAPIError(w, r, http.StatusBadRequest, "invalid_json", "invalid JSON: "+err.Error())
		return false
	}
	// A second value (or garbage) after the first is also invalid.
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		writeAPIError(w, r, http.StatusBadRequest, "invalid_json", "invalid JSON: trailing data after first JSON value")
		return false
	}
	return true
}

// flexibleText accepts a JSON string or an array of strings (OpenAI
// completions prompt / embeddings input forms), joined by newlines
// for prompt use. Anything else is a decode error -> 400.
type flexibleText string

func (f *flexibleText) UnmarshalJSON(data []byte) error {
	if string(data) == "null" {
		*f = ""
		return nil
	}
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		*f = flexibleText(s)
		return nil
	}
	var arr []string
	if err := json.Unmarshal(data, &arr); err == nil {
		*f = flexibleText(strings.Join(arr, "\n"))
		return nil
	}
	return fmt.Errorf("want a string or an array of strings")
}

// flexibleTextList is flexibleText keeping the items separate
// (embeddings: one vector per input).
type flexibleTextList []string

func (f *flexibleTextList) UnmarshalJSON(data []byte) error {
	if string(data) == "null" {
		*f = nil
		return nil
	}
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		*f = []string{s}
		return nil
	}
	var arr []string
	if err := json.Unmarshal(data, &arr); err == nil {
		*f = arr
		return nil
	}
	return fmt.Errorf("want a string or an array of strings")
}

// chatContent accepts a plain string or OpenAI content parts
// ([{"type":"text","text":"..."}, ...]); non-text parts contribute
// nothing instead of failing the whole request.
type chatContent string

func (c *chatContent) UnmarshalJSON(data []byte) error {
	if string(data) == "null" {
		*c = ""
		return nil
	}
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		*c = chatContent(s)
		return nil
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(data, &parts); err == nil {
		texts := []string{}
		for _, p := range parts {
			if p.Text != "" {
				texts = append(texts, p.Text)
			}
		}
		*c = chatContent(strings.Join(texts, "\n"))
		return nil
	}
	return fmt.Errorf("want a string or an array of content parts")
}

// serveModels is the sorted union of built-in aliases and registry
// (pulled/created/copied) models: deterministic order, and models
// resolve() accepts are also listed.
func serveModels() []Model {
	reg := loadRegistry()
	byName := map[string]Model{}
	for n, m := range aliases {
		byName[n] = m
	}
	for n, m := range reg {
		m.Name = n
		byName[n] = m
	}
	names := make([]string, 0, len(byName))
	for n := range byName {
		names = append(names, n)
	}
	sort.Strings(names)
	out := make([]Model, 0, len(names))
	for _, n := range names {
		out = append(out, byName[n])
	}
	return out
}

// splitStreamChunks splits an answer for streaming without losing or
// inventing whitespace: concatenating the chunks reproduces it exact.
func splitStreamChunks(answer string) []string {
	if answer == "" {
		return []string{""}
	}
	var chunks []string
	start := 0
	for i, ch := range answer {
		if ch == ' ' || ch == '\n' || ch == '\t' {
			chunks = append(chunks, answer[start:i+1])
			start = i + 1
		}
	}
	if start < len(answer) {
		chunks = append(chunks, answer[start:])
	}
	return chunks
}

func newServeMux(run serveRunner) *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		// "/" is the catch-all pattern: unknown paths are 404, not a
		// cheerful 200 that hides client typos.
		if r.URL.Path != "/" {
			writeAPIError(w, r, http.StatusNotFound, "not_found", "unknown endpoint "+r.URL.Path)
			return
		}
		if !requireMethod(w, r, http.MethodGet, http.MethodHead) {
			return
		}
		writeJSON(w, map[string]any{"status": "LightLlama is running"})
	})
	mux.HandleFunc("/api/tags", func(w http.ResponseWriter, r *http.Request) {
		if !requireMethod(w, r, http.MethodGet, http.MethodHead) {
			return
		}
		models := []map[string]any{}
		for _, m := range serveModels() {
			models = append(models, map[string]any{"name": m.Name, "model": m.Name, "size": int64(m.SizeGB * 1e9)})
		}
		writeJSON(w, map[string]any{"models": models})
	})
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		if !requireMethod(w, r, http.MethodGet, http.MethodHead) {
			return
		}
		data := []map[string]any{}
		for _, m := range serveModels() {
			data = append(data, map[string]any{"id": m.Name, "object": "model", "owned_by": "lightllama"})
		}
		writeJSON(w, map[string]any{"object": "list", "data": data})
	})
	// Serialize generation: concurrent requests would race the shared
	// model download (.part file), the llama-cli invocation and the
	// memory store. Ollama queues too; a queue beats corruption.
	var runMu sync.Mutex
	handler := func(w http.ResponseWriter, r *http.Request) {
		if !requireMethod(w, r, http.MethodPost) {
			return
		}
		var payload struct {
			Model    string       `json:"model"`
			Prompt   flexibleText `json:"prompt"`
			Stream   bool         `json:"stream"`
			Messages []struct {
				Role    string      `json:"role"`
				Content chatContent `json:"content"`
			} `json:"messages"`
		}
		if !decodeJSONBody(w, r, &payload) {
			return
		}
		if payload.Model == "" {
			payload.Model = "qwen2.5:0.5b"
		}
		m, err := resolve(payload.Model)
		if err != nil {
			writeAPIError(w, r, http.StatusNotFound, "model_not_found", err.Error())
			return
		}
		prompt := string(payload.Prompt)
		if len(payload.Messages) > 0 {
			parts := []string{}
			anyContent := false
			for _, msg := range payload.Messages {
				if msg.Role == "" {
					writeAPIError(w, r, http.StatusBadRequest, "invalid_request", "each message needs a role")
					return
				}
				if string(msg.Content) != "" {
					anyContent = true
				}
				parts = append(parts, msg.Role+": "+string(msg.Content))
			}
			if !anyContent && prompt == "" {
				writeAPIError(w, r, http.StatusBadRequest, "invalid_request", "messages have no content")
				return
			}
			if prompt == "" {
				prompt = strings.Join(parts, "\n")
			}
		}
		if prompt == "" {
			writeAPIError(w, r, http.StatusBadRequest, "invalid_request", "prompt or messages required")
			return
		}
		runMu.Lock()
		answer, err := run(m, prompt)
		runMu.Unlock()
		if err != nil {
			writeAPIError(w, r, http.StatusInternalServerError, "generation_failed", err.Error())
			return
		}
		created := time.Now().Unix()
		flusher, _ := w.(http.Flusher)
		flush := func() {
			if flusher != nil {
				flusher.Flush()
			}
		}
		if payload.Stream {
			if strings.HasPrefix(r.URL.Path, "/v1/") {
				w.Header().Set("Content-Type", "text/event-stream")
				chat := r.URL.Path == "/v1/chat/completions"
				obj := "chat.completion.chunk"
				if !chat {
					obj = "text_completion"
				}
				for _, chunk := range splitStreamChunks(answer) {
					choice := map[string]any{"index": 0, "finish_reason": nil}
					if chat {
						choice["delta"] = map[string]any{"content": chunk}
					} else {
						choice["text"] = chunk
					}
					data, _ := json.Marshal(map[string]any{"id": "chatcmpl-lightllama", "object": obj, "created": created, "model": m.Name, "choices": []map[string]any{choice}})
					fmt.Fprintf(w, "data: %s\n\n", data)
					flush()
				}
				// Final chunk carries finish_reason, per OpenAI SSE.
				choice := map[string]any{"index": 0, "finish_reason": "stop"}
				if chat {
					choice["delta"] = map[string]any{}
				} else {
					choice["text"] = ""
				}
				data, _ := json.Marshal(map[string]any{"id": "chatcmpl-lightllama", "object": obj, "created": created, "model": m.Name, "choices": []map[string]any{choice}})
				fmt.Fprintf(w, "data: %s\n\n", data)
				fmt.Fprint(w, "data: [DONE]\n\n")
				flush()
			} else {
				w.Header().Set("Content-Type", "application/x-ndjson")
				for _, chunk := range splitStreamChunks(answer) {
					data, _ := json.Marshal(map[string]any{"model": m.Name, "message": map[string]any{"role": "assistant", "content": chunk}, "response": chunk, "done": false})
					fmt.Fprintln(w, string(data))
					flush()
				}
				data, _ := json.Marshal(map[string]any{"model": m.Name, "done": true, "done_reason": "stop"})
				fmt.Fprintln(w, string(data))
				flush()
			}
			return
		}
		switch r.URL.Path {
		case "/v1/chat/completions":
			writeJSON(w, map[string]any{"id": "chatcmpl-lightllama", "object": "chat.completion", "created": created, "model": m.Name, "choices": []map[string]any{{"index": 0, "message": map[string]any{"role": "assistant", "content": answer}, "finish_reason": "stop"}}})
		case "/v1/completions":
			writeJSON(w, map[string]any{"id": "cmpl-lightllama", "object": "text_completion", "created": created, "model": m.Name, "choices": []map[string]any{{"index": 0, "text": answer, "finish_reason": "stop"}}})
		case "/api/chat":
			writeJSON(w, map[string]any{"model": m.Name, "message": map[string]any{"role": "assistant", "content": answer}, "done": true, "done_reason": "stop"})
		default: // /api/generate
			writeJSON(w, map[string]any{"model": m.Name, "response": answer, "done": true, "done_reason": "stop"})
		}
	}
	embedHandler := func(w http.ResponseWriter, r *http.Request) {
		if !requireMethod(w, r, http.MethodPost) {
			return
		}
		var payload struct {
			Model  string           `json:"model"`
			Input  flexibleTextList `json:"input"`
			Prompt string           `json:"prompt"`
		}
		if !decodeJSONBody(w, r, &payload) {
			return
		}
		if payload.Model == "" {
			payload.Model = "qwen2.5:0.5b"
		}
		m, err := resolve(payload.Model)
		if err != nil {
			writeAPIError(w, r, http.StatusNotFound, "model_not_found", err.Error())
			return
		}
		inputs := []string(payload.Input)
		if len(inputs) == 0 && payload.Prompt != "" {
			inputs = []string{payload.Prompt}
		}
		if len(inputs) == 0 {
			writeAPIError(w, r, http.StatusBadRequest, "invalid_request", "input or prompt required")
			return
		}
		for _, in := range inputs {
			if in == "" {
				writeAPIError(w, r, http.StatusBadRequest, "invalid_request", "input must not be empty")
				return
			}
		}
		embeddings := make([][]float64, len(inputs))
		data := make([]map[string]any, len(inputs))
		for i, in := range inputs {
			embeddings[i] = embedding(in)
			data[i] = map[string]any{"object": "embedding", "index": i, "embedding": embeddings[i]}
		}
		writeJSON(w, map[string]any{"model": m.Name, "embeddings": embeddings, "embedding": embeddings[0], "data": data})
	}
	mux.HandleFunc("/api/embed", embedHandler)
	mux.HandleFunc("/api/embeddings", embedHandler)
	mux.HandleFunc("/v1/embeddings", embedHandler)
	mux.HandleFunc("/api/generate", handler)
	mux.HandleFunc("/api/chat", handler)
	mux.HandleFunc("/v1/chat/completions", handler)
	mux.HandleFunc("/v1/completions", handler)
	return mux
}

func writeJSON(w http.ResponseWriter, v any) { writeJSONStatus(w, http.StatusOK, v) }

func writeJSONStatus(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func downloadLlama(vendor string) error {
	wanted := ""
	switch runtime.GOOS + "/" + runtime.GOARCH {
	case "darwin/arm64":
		wanted = "bin-macos-arm64.tar.gz"
	case "darwin/amd64":
		wanted = "bin-macos-x64.tar.gz"
	case "linux/amd64":
		wanted = "bin-ubuntu-x64.tar.gz"
	case "linux/arm64":
		wanted = "bin-ubuntu-arm64.tar.gz"
	case "windows/amd64":
		wanted = "bin-win-cpu-x64.zip"
	default:
		return fmt.Errorf("unsupported platform %s/%s", runtime.GOOS, runtime.GOARCH)
	}
	resp, err := http.Get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=1")
	if err != nil {
		archive := filepath.Join(vendor, "llama-b13707-"+wanted)
		if err := download("https://github.com/ggml-org/llama.cpp/releases/download/b13707/llama-b13707-"+wanted, archive); err != nil {
			return err
		}
		if strings.HasSuffix(archive, ".zip") {
			return unzip(archive, vendor)
		}
		return untarGz(archive, vendor)
	}
	defer resp.Body.Close()
	var releases []struct {
		Assets []struct {
			Name string `json:"name"`
			URL  string `json:"browser_download_url"`
		} `json:"assets"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&releases); err != nil || len(releases) == 0 {
		archive := filepath.Join(vendor, "llama-b13707-"+wanted)
		if err := download("https://github.com/ggml-org/llama.cpp/releases/download/b13707/llama-b13707-"+wanted, archive); err != nil {
			return err
		}
		if strings.HasSuffix(archive, ".zip") {
			return unzip(archive, vendor)
		}
		return untarGz(archive, vendor)
	}
	for _, asset := range releases[0].Assets {
		if strings.HasSuffix(asset.Name, wanted) {
			archive := filepath.Join(vendor, asset.Name)
			if err := download(asset.URL, archive); err != nil {
				return err
			}
			if strings.HasSuffix(archive, ".zip") {
				return unzip(archive, vendor)
			}
			return untarGz(archive, vendor)
		}
	}
	archive := filepath.Join(vendor, "llama-b13707-"+wanted)
	if err := download("https://github.com/ggml-org/llama.cpp/releases/download/b13707/llama-b13707-"+wanted, archive); err != nil {
		return err
	}
	if strings.HasSuffix(archive, ".zip") {
		return unzip(archive, vendor)
	}
	return untarGz(archive, vendor)
}

func untarGz(archive, dest string) error {
	f, err := os.Open(archive)
	if err != nil {
		return err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	tr := tar.NewReader(gz)
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		target := filepath.Join(dest, hdr.Name)
		if hdr.FileInfo().IsDir() {
			_ = os.MkdirAll(target, 0o755)
			continue
		}
		if hdr.Typeflag == tar.TypeSymlink || hdr.Typeflag == tar.TypeLink {
			_ = os.MkdirAll(filepath.Dir(target), 0o755)
			_ = os.Remove(target)
			_ = os.Symlink(hdr.Linkname, target)
			continue
		}
		_ = os.MkdirAll(filepath.Dir(target), 0o755)
		out, err := os.Create(target)
		if err != nil {
			return err
		}
		_, _ = io.Copy(out, tr)
		_ = out.Close()
		_ = os.Chmod(target, hdr.FileInfo().Mode())
	}
}

func unzip(archive, dest string) error {
	r, err := zip.OpenReader(archive)
	if err != nil {
		return err
	}
	defer r.Close()
	for _, f := range r.File {
		target := filepath.Join(dest, f.Name)
		if f.FileInfo().IsDir() {
			_ = os.MkdirAll(target, 0o755)
			continue
		}
		_ = os.MkdirAll(filepath.Dir(target), 0o755)
		rc, err := f.Open()
		if err != nil {
			return err
		}
		out, err := os.Create(target)
		if err != nil {
			_ = rc.Close()
			return err
		}
		_, _ = io.Copy(out, rc)
		_ = out.Close()
		_ = rc.Close()
	}
	return nil
}

func embedding(text string) []float64 {
	sum := sha256.Sum256([]byte(text))
	out := make([]float64, 32)
	for i := range out {
		out[i] = float64(sum[i%len(sum)])/255.0 - 0.5
	}
	return out
}
