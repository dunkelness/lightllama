package main

// Consensus operative layer: one fallback policy, hardware profile,
// model search/analysis verdicts. Native first where exact; llama.cpp
// fallback for any GGUF within an explicit download budget; clear
// errors instead of fake text when no engine can run the model.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
)

func fallbackMaxGB() float64 {
	if v := os.Getenv("LIGHTLLAMA_FALLBACK_MAX_GB"); v != "" {
		if n, err := strconv.ParseFloat(v, 64); err == nil && n >= 0 {
			return n
		}
	}
	return 8
}

func fallbackEligible(m Model) bool {
	if strings.EqualFold(os.Getenv("LIGHTLLAMA_FALLBACK"), "none") {
		return false
	}
	if m.Runnable {
		return true
	}
	return m.SizeGB > 0 && m.SizeGB <= fallbackMaxGB()
}

func fallbackUnavailableError(m Model) error {
	if m.SizeGB <= 0 {
		return fmt.Errorf("fallback: size of %s is unknown; run: lightllama pull %s (maps headers only), then retry; native engine: LIGHTLLAMA_ENGINE=native lightllama run %s", m.Name, m.Name, m.Name)
	}
	return fmt.Errorf("fallback: %s is %.3f GB, above automatic llama.cpp download budget %.1f GB; native engine needs no download: LIGHTLLAMA_ENGINE=native lightllama run %s ; or authorize: LIGHTLLAMA_FALLBACK_MAX_GB=%.0f lightllama run %s ; or prewarm: lightllama prewarm %s", m.Name, m.SizeGB, fallbackMaxGB(), m.Name, m.SizeGB+1, m.Name, m.Name)
}

func fallbackModelDir(m Model) string {
	sum := sha256.Sum256([]byte(m.cacheID() + "/" + m.File))
	return hex.EncodeToString(sum[:8])
}

type hardwareProfile struct {
	OS       string  `json:"os"`
	Arch     string  `json:"arch"`
	CPUs     int     `json:"cpus"`
	RAMBytes int64   `json:"ram_bytes,omitempty"`
	DiskFree int64   `json:"disk_free_bytes,omitempty"`
	Home     string  `json:"home"`
	Cache    string  `json:"cache"`
	CacheGB  float64 `json:"cache_budget_gb"`
}

func ramBytes() int64 {
	if n := totalRAMBytes(); n > 0 {
		return n
	}
	if runtime.GOOS == "darwin" {
		out, err := exec.Command("sysctl", "-n", "hw.memsize").Output()
		if err == nil {
			n, _ := strconv.ParseInt(strings.TrimSpace(string(out)), 10, 64)
			return n
		}
	}
	return 0
}

func hardware() hardwareProfile {
	budget := 32.0
	if v := os.Getenv("LIGHTLLAMA_CACHE_BUDGET_MB"); v != "" {
		if n, err := strconv.ParseFloat(v, 64); err == nil && n > 0 {
			budget = n / 1024
		}
	}
	return hardwareProfile{OS: runtime.GOOS, Arch: runtime.GOARCH, CPUs: runtime.NumCPU(),
		RAMBytes: ramBytes(), DiskFree: diskFreeBytes(home()), Home: home(),
		Cache: cacheStats(), CacheGB: budget}
}

func fitVerdict(m Model, hw hardwareProfile) string {
	ramGB := float64(hw.RAMBytes) / 1e9
	diskGB := float64(hw.DiskFree) / 1e9
	switch {
	case m.SizeGB <= 0:
		return "[? UNKNOWN] size unknown; run analyze/pull (headers only)"
	case strings.Contains(m.Kind, "moe") && m.SizeGB > hw.CacheGB && diskGB > 0 && m.SizeGB > diskGB:
		return "[SLOW-CDN] MoE streamed from CDN/SSD; larger than cache budget/disk, cold first token slow; prewarm first"
	case strings.Contains(m.Kind, "moe"):
		return "[OK-STREAMED] MoE: RAM for context/KV, experts SSD/CDN; cold start slow, warm cache fast"
	case ramGB > 0 && m.SizeGB <= ramGB*0.7:
		return "[OK] dense fits in RAM"
	case ramGB > 0 && m.SizeGB <= ramGB:
		return "[OK-TIGHT] dense near RAM limit; short context"
	default:
		return "[STREAMED] dense larger than comfortable RAM; native layer streaming / fallback budget applies"
	}
}

func runAnalyzeCommand(args []string, out io.Writer) error {
	jsonOut := false
	var rest []string
	for _, a := range args {
		if a == "--json" {
			jsonOut = true
		} else {
			rest = append(rest, a)
		}
	}
	if err := requireExactArgs("lightllama analyze [--json] <model|owner/repo:file.gguf|URL>", rest, 1); err != nil {
		return err
	}
	m, err := resolve(rest[0])
	if err != nil {
		return err
	}
	set, err := inspectShardModel(m)
	if err != nil {
		return fmt.Errorf("analyze %s: mapping headers: %w", rest[0], err)
	}
	m = enrichFromMap(m, set)
	hw := hardware()
	caps := detectModelCapabilities(set.Merged)
	report := map[string]any{
		"model": m.Name, "spec": canonicalSpec(m), "architecture": m.Architecture,
		"kind": m.Kind, "size_gb": m.SizeGB, "shards": set.shardCount(),
		"tensors": len(set.Tensors), "expert_tensors": set.Merged.ExpertTensors,
		"header_bytes_mapped": set.Merged.HeaderBytes, "weights_downloaded": false,
		"capabilities": modelCapabilities(m), "native_capabilities": caps,
		"hardware": hw, "fit": fitVerdict(m, hw),
		"fallback_eligible": fallbackEligible(m), "fallback_budget_gb": fallbackMaxGB(),
		"next": []string{"lightllama run " + rest[0], "lightllama prewarm " + rest[0] + " --dry-run", "lightllama serve"},
	}
	if jsonOut {
		b, _ := json.MarshalIndent(report, "", "  ")
		fmt.Fprintln(out, string(b))
		return nil
	}
	fmt.Fprintf(out, "model=%s architecture=%s kind=%s size≈%.3fGB shards=%d tensors=%d expert_tensors=%d\n", m.Name, m.Architecture, m.Kind, m.SizeGB, set.shardCount(), len(set.Tensors), set.Merged.ExpertTensors)
	fmt.Fprintf(out, "mapped header_bytes=%d weights_downloaded=false capabilities=%s\n", set.Merged.HeaderBytes, strings.Join(modelCapabilities(m), ","))
	fmt.Fprintf(out, "machine os=%s arch=%s cpus=%d ram≈%.1fGB disk_free≈%.1fGB cache_budget=%.0fGB\n", hw.OS, hw.Arch, hw.CPUs, float64(hw.RAMBytes)/1e9, float64(hw.DiskFree)/1e9, hw.CacheGB)
	fmt.Fprintf(out, "fit=%s\nfallback_eligible=%v budget=%.1fGB\n", fitVerdict(m, hw), fallbackEligible(m), fallbackMaxGB())
	fmt.Fprintf(out, "next: lightllama run %s\nnext: lightllama prewarm %s --dry-run\n", rest[0], rest[0])
	return nil
}

func runSearchCommand(args []string, out io.Writer) error {
	jsonOut, all := false, false
	var query []string
	for _, a := range args {
		switch a {
		case "--json":
			jsonOut = true
		case "--all":
			all = true
		default:
			query = append(query, a)
		}
	}
	if len(query) == 0 {
		return fmt.Errorf("usage: lightllama search [--json] [--all] <query...>")
	}
	models, err := searchHF(strings.Join(query, " "), nil)
	if err != nil {
		return err
	}
	if jsonOut {
		b, _ := json.MarshalIndent(models, "", "  ")
		fmt.Fprintln(out, string(b))
		return nil
	}
	hw := hardware()
	fmt.Fprintf(out, "Your machine: %s/%s cpus=%d ram≈%.1fGB disk_free≈%.1fGB cache_budget=%.0fGB\n", hw.OS, hw.Arch, hw.CPUs, float64(hw.RAMBytes)/1e9, float64(hw.DiskFree)/1e9, hw.CacheGB)
	fmt.Fprint(out, formatHFSearchFit(models, 5, all, hw))
	return nil
}

var _ = filepath.Join
