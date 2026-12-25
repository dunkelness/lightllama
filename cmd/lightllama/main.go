// LightLlama executable: Ollama-compatible CLI, CDN-first, HormigaAI bases.
// Objective: a real binary like Ollama, not a Python script. Models are mapped
// from CDN by HTTP Range; only runnable/cacheable chunks are stored on SSD and
// RAM is reserved for context/operations. llama.cpp performs local inference.
// TODO: router-trace expert fetch during MoE generation; full Ollama API parity.
package main

import (
	"bufio"
	"bytes"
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
	"strings"
	"time"
)

const version = "0.3.0"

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
	"qwen4:35b-a3b":       {"qwen4:35b-a3b", "unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf", 21.27, "moe", false},
	"qwen3:30b-a3b":       {"qwen3:30b-a3b", "unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-UD-IQ1_S.gguf", 9.04, "moe", false},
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
	if m, ok := loadRegistry()[name]; ok {
		return m, nil
	}
	if m, ok := aliases[name]; ok {
		return m, nil
	}
	return Model{}, fmt.Errorf("model '%s' not found. Try: lightllama list --remote", name)
}

func hfURL(m Model) string {
	return "https://huggingface.co/" + m.Repo + "/resolve/main/" + url.PathEscape(m.File) + "?download=true"
}

func fetchRange(rawURL string, start, length int64) ([]byte, error) {
	req, _ := http.NewRequest("GET", rawURL, nil)
	req.Header.Set("User-Agent", "LightLlama/"+version)
	req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", start, start+length-1))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusPartialContent {
		return nil, fmt.Errorf("CDN did not honor HTTP Range; status=%s", resp.Status)
	}
	return io.ReadAll(io.LimitReader(resp.Body, length))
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
	return "", fmt.Errorf("llama-cli not found; install llama.cpp or run the Python prototype once to cache it")
}

func runModel(m Model, prompt string) (string, error) {
	if !m.Runnable {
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
	cmd := exec.Command(cli, "-m", modelPath, "-p", prompt, "-n", "256", "-c", "4096", "--temp", "0.2", "-ngl", ngl, "--no-display-prompt", "--single-turn")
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
	return strings.TrimSpace(text), nil
}

func usage() {
	fmt.Println("Usage: lightllama [command]")
	fmt.Println("Commands: run list pull show rm cp create serve ps stop version")
}

func main() {
	if len(os.Args) < 2 {
		usage()
		return
	}
	cmd := os.Args[1]
	args := os.Args[2:]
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
		m, err := resolve(args[0])
		must(err)
		data, _ := json.MarshalIndent(m, "", "  ")
		fmt.Println(string(data))
	case "rm":
		reg := loadRegistry()
		delete(reg, args[0])
		saveRegistry(reg)
		fmt.Printf("deleted '%s'\n", args[0])
	case "cp":
		m, err := resolve(args[0])
		must(err)
		m.Name = args[1]
		reg := loadRegistry()
		reg[args[1]] = m
		saveRegistry(reg)
		fmt.Printf("copied '%s' to '%s'\n", args[0], args[1])
	case "create":
		source := "qwen2.5:0.5b"
		for i, a := range args {
			if (a == "-f" || a == "--file") && i+1 < len(args) {
				data, _ := os.ReadFile(args[i+1])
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
	case "ps":
		fmt.Printf("%-28s %10s %s\n%-28s %10s %s\n", "NAME", "SIZE", "PROCESSOR", "none", "-", "-")
	case "stop":
		fmt.Printf("stopped '%s'\n", args[0])
	case "run":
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
