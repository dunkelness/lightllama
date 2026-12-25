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
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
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

func usage() {
	fmt.Println("Usage: lightllama [command]")
	fmt.Println("Commands: run list pull show rm cp create serve ps stop search fetch-experts engine inspect cache prewarm plan bench selftest context load-test fetch-decode memory compact search-memory native index-project project-search context-auto agent write-file doctor arch-map native-run hello hello-compare tokenize version")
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
	if len(args) > 0 && (args[0] == "--help" || args[0] == "-h") {
		usage()
		return
	}
	switch cmd {
	case "--version", "-v", "version":
		fmt.Println("lightllama version is", version)
	case "list":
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
		must(requireArgs("lightllama pull <model>", args, 1))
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
		must(requireArgs("lightllama show <model>", args, 1))
		m, err := resolve(args[0])
		must(err)
		data, _ := json.MarshalIndent(m, "", "  ")
		fmt.Println(string(data))
	case "rm":
		must(requireArgs("lightllama rm <model>", args, 1))
		reg := loadRegistry()
		delete(reg, args[0])
		saveRegistry(reg)
		fmt.Printf("deleted '%s'\n", args[0])
	case "cp":
		must(requireArgs("lightllama cp <model> <new-name>", args, 2))
		m, err := resolve(args[0])
		must(err)
		m.Name = args[1]
		reg := loadRegistry()
		reg[args[1]] = m
		saveRegistry(reg)
		fmt.Printf("copied '%s' to '%s'\n", args[0], args[1])
	case "create":
		must(requireArgs("lightllama create <name> [-f Modelfile]", args, 1))
		source := "qwen2.5:0.5b"
		for i, a := range args {
			if (a == "-f" || a == "--file") && i+1 < len(args) {
				data, err := os.ReadFile(args[i+1])
				must(err)
				for _, line := range strings.Split(string(data), "\n") {
					if strings.HasPrefix(line, "FROM ") {
						source = strings.TrimSpace(strings.TrimPrefix(line, "FROM "))
					}
				}
			}
		}
		m, err := resolve(source)
		must(err)
		m.Name = args[0]
		reg := loadRegistry()
		reg[args[0]] = m
		saveRegistry(reg)
		fmt.Println("success")
	case "inspect":
		must(requireArgs("lightllama inspect <model>", args, 1))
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
		fmt.Println(cacheStats())
	case "prewarm", "warm-cache":
		// Offline deterministic + LM-head cache warming, resumable
		// and byte-capped; see prewarm.go / `prewarm --help`.
		must(runPrewarmCommand(args, os.Stdout, os.Stderr))
	case "plan":
		must(requireArgs("lightllama plan <model>", args, 1))
		m, err := resolve(args[0])
		must(err)
		fmt.Println(enginePlan(m))
	case "bench":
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
		layer, topK := 0, 0
		if len(args) > 1 {
			fmt.Sscan(args[1], &layer)
		}
		if len(args) > 2 {
			fmt.Sscan(args[2], &topK)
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
		fmt.Printf("records=%d path=%s\n", len(loadMemory()), memoryPath())
	case "compact":
		before, after := compactMemory()
		fmt.Printf("compacted memory %d -> %d records\n", before, after)
	case "search-memory":
		for _, r := range searchMemory(strings.Join(args, " "), 5) {
			fmt.Println(r.Role+":", r.Text)
		}
	case "native":
		fmt.Println("LightLlama native engine: GGUF parser, weight loader, CDN/SSD expert fetch, kernels, forward block, sampler, RAG memory")
		fmt.Println(forwardSelfTest())
	case "index-project":
		must(requireArgs("lightllama index-project <dir>", args, 1))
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
		fmt.Print(doctor())
	case "arch-map":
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
		fmt.Println("LightLlama context/memory policy")
		fmt.Println("context: automatic smallest tier fitting prompt + retrieved RAG + output reserve (LIGHTLLAMA_CONTEXT overrides, max 1048576); whole project/memory is virtual context served by RAG, not KV")
		fmt.Println("KV cache: q8_0 K/V by default, q4_0 when the KV RAM budget (25% RAM or LIGHTLLAMA_KV_BUDGET_MB) requires it; native cache is really quantized with sliding-window cap; flash attention on, mmap weights")
		fmt.Println("1M context estimate: depends on layers/KV heads/head dim; q8_0 halves KV vs f16, q4_0 quarters it with quality risk")
		fmt.Println("HormigaAI rule: weights SSD/CDN, hot experts SSD/RAM, context/KV in RAM, cold experts never resident")
	case "selftest":
		fmt.Println(nativeSelfTest())
		fmt.Println(nativeSelfTest2())
		fmt.Println(forwardSelfTest())
		fmt.Println(moeSelfTest())
		fmt.Println(dequantSelfTest())
		fmt.Println(tokenizerSelfTest())
	case "engine":
		fmt.Println("llama.cpp: local runnable/cacheable models")
		fmt.Println("colibri: optional MoE backend via COLI_BIN and COLI_MODEL")
		fmt.Println("hormigaai: CDN map, chunk planner, SSD cache, memory policy")
	case "fetch-experts":
		must(requireArgs("lightllama fetch-experts <model>", args, 1))
		m, err := resolve(args[0])
		must(err)
		n, magic, err := remoteHeader(m)
		must(err)
		fmt.Printf("mapped %s: %d header bytes, magic %s\n", m.Name, n, magic)
		fmt.Println("Expert chunks are fetched on demand by HormigaAI chunk planner/store; set COLI_BIN/COLI_MODEL for Colibri MoE generation.")
	case "search":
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
		fmt.Printf("%-28s %10s %s\n%-28s %10s %s\n", "NAME", "SIZE", "PROCESSOR", "none", "-", "-")
	case "stop":
		must(requireArgs("lightllama stop <model>", args, 1))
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
		history := []string{}
		for {
			fmt.Print(">>> ")
			if !scanner.Scan() {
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
		serve(args)
	default:
		usage()
		os.Exit(1)
	}
}

func must(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "Error:", err)
		os.Exit(1)
	}
}

func serve(args []string) {
	host, port := "127.0.0.1", "11434"
	if v := os.Getenv("LIGHTLLAMA_HOST"); v != "" {
		if strings.Contains(v, ":") {
			parts := strings.Split(v, ":")
			host, port = parts[0], parts[1]
		} else {
			host = v
		}
	} else if v := os.Getenv("OLLAMA_HOST"); v != "" {
		if strings.Contains(v, ":") {
			parts := strings.Split(v, ":")
			host, port = parts[0], parts[1]
		} else {
			host = v
		}
	}
	for i, a := range args {
		if a == "--host" && i+1 < len(args) {
			host = args[i+1]
		}
		if a == "--port" && i+1 < len(args) {
			port = args[i+1]
		}
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, map[string]any{"status": "LightLlama is running"})
	})
	mux.HandleFunc("/api/tags", func(w http.ResponseWriter, r *http.Request) {
		models := []map[string]any{}
		for n, m := range aliases {
			models = append(models, map[string]any{"name": n, "model": n, "size": int64(m.SizeGB * 1e9)})
		}
		writeJSON(w, map[string]any{"models": models})
	})
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		data := []map[string]any{}
		for n := range aliases {
			data = append(data, map[string]any{"id": n, "object": "model", "owned_by": "lightllama"})
		}
		writeJSON(w, map[string]any{"object": "list", "data": data})
	})
	handler := func(w http.ResponseWriter, r *http.Request) {
		var payload struct {
			Model    string `json:"model"`
			Prompt   string `json:"prompt"`
			Stream   bool   `json:"stream"`
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&payload)
		if payload.Model == "" {
			payload.Model = "qwen2.5:0.5b"
		}
		m, err := resolve(payload.Model)
		if err != nil {
			http.Error(w, err.Error(), 404)
			return
		}
		prompt := payload.Prompt
		if prompt == "" {
			parts := []string{}
			for _, msg := range payload.Messages {
				parts = append(parts, msg.Role+": "+msg.Content)
			}
			prompt = strings.Join(parts, "\n")
		}
		answer, err := runModel(m, prompt)
		if err != nil {
			http.Error(w, err.Error(), 500)
			return
		}
		if payload.Stream {
			if strings.HasPrefix(r.URL.Path, "/v1/") {
				w.Header().Set("Content-Type", "text/event-stream")
				for _, word := range strings.Split(answer, " ") {
					chunk := map[string]any{"id": "chatcmpl-lightllama", "object": "chat.completion.chunk", "created": time.Now().Unix(), "model": m.Name, "choices": []map[string]any{{"index": 0, "delta": map[string]any{"content": word + " "}, "finish_reason": nil}}}
					data, _ := json.Marshal(chunk)
					fmt.Fprintf(w, "data: %s\n\n", data)
				}
				fmt.Fprint(w, "data: [DONE]\n\n")
			} else {
				w.Header().Set("Content-Type", "application/x-ndjson")
				for _, word := range strings.Split(answer, " ") {
					data, _ := json.Marshal(map[string]any{"model": m.Name, "message": map[string]any{"role": "assistant", "content": word + " "}, "response": word + " ", "done": false})
					fmt.Fprintln(w, string(data))
				}
				data, _ := json.Marshal(map[string]any{"model": m.Name, "done": true})
				fmt.Fprintln(w, string(data))
			}
			return
		}
		if strings.HasPrefix(r.URL.Path, "/v1/") {
			writeJSON(w, map[string]any{"id": "chatcmpl-lightllama", "object": "chat.completion", "created": time.Now().Unix(), "model": m.Name, "choices": []map[string]any{{"index": 0, "message": map[string]any{"role": "assistant", "content": answer}, "finish_reason": "stop"}}})
		} else if r.URL.Path == "/api/chat" {
			writeJSON(w, map[string]any{"model": m.Name, "message": map[string]any{"role": "assistant", "content": answer}, "done": true})
		} else {
			writeJSON(w, map[string]any{"model": m.Name, "response": answer, "done": true})
		}
	}
	embedHandler := func(w http.ResponseWriter, r *http.Request) {
		var payload struct {
			Model  string `json:"model"`
			Input  any    `json:"input"`
			Prompt string `json:"prompt"`
		}
		_ = json.NewDecoder(r.Body).Decode(&payload)
		text := payload.Prompt
		if s, ok := payload.Input.(string); ok {
			text = s
		}
		writeJSON(w, map[string]any{"model": payload.Model, "embeddings": [][]float64{embedding(text)}, "embedding": embedding(text), "data": []map[string]any{{"object": "embedding", "index": 0, "embedding": embedding(text)}}})
	}
	mux.HandleFunc("/api/embed", embedHandler)
	mux.HandleFunc("/api/embeddings", embedHandler)
	mux.HandleFunc("/v1/embeddings", embedHandler)
	mux.HandleFunc("/api/generate", handler)
	mux.HandleFunc("/api/chat", handler)
	mux.HandleFunc("/v1/chat/completions", handler)
	mux.HandleFunc("/v1/completions", handler)
	fmt.Printf("LightLlama serving on http://%s:%s\nOpenAI-compatible base URL: http://%s:%s/v1\nOllama-compatible API: http://%s:%s/api\n", host, port, host, port, host, port)
	must(http.ListenAndServe(host+":"+port, mux))
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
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
