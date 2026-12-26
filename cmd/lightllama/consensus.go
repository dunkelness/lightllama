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
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
)

// fallbackMaxGB is the automatic whole-model download budget for the
// llama.cpp fallback. Default 8 GB. LIGHTLLAMA_FALLBACK_MAX_GB accepts a
// number of GB, 0 (never auto-download), or unlimited/inf/* (any size).
// There is no size the fallback cannot run: above the budget it only
// needs the user's explicit authorization, because the whole GGUF (all
// shards) lands on disk and llama.cpp mmaps it from there.
func fallbackMaxGB() float64 {
	v := strings.TrimSpace(os.Getenv("LIGHTLLAMA_FALLBACK_MAX_GB"))
	switch strings.ToLower(v) {
	case "":
		return 8
	case "unlimited", "inf", "+inf", "infinity", "*":
		return math.Inf(1)
	}
	if n, err := strconv.ParseFloat(v, 64); err == nil && n >= 0 {
		return n
	}
	return 8
}

func fallbackBudgetLabel() string {
	if math.IsInf(fallbackMaxGB(), 1) {
		return "unlimited"
	}
	return fmt.Sprintf("%.1f GB", fallbackMaxGB())
}

func fallbackEligible(m Model) bool {
	if strings.EqualFold(os.Getenv("LIGHTLLAMA_FALLBACK"), "none") {
		return false
	}
	if m.SizeGB <= 0 {
		// Known runnable aliases have a known small size in practice;
		// an unknown-size generic model must be pulled/analyzed first
		// so the budget decision uses a real number.
		return m.Runnable && fallbackMaxGB() > 0
	}
	return m.SizeGB <= fallbackMaxGB()
}

// fallbackRoute is the honest one-line route for a model of any size:
// automatic within budget, explicit authorization above it (with the
// disk/RAM cost stated), never a silent whole-model download.
func fallbackRoute(m Model, hw hardwareProfile) string {
	if strings.EqualFold(os.Getenv("LIGHTLLAMA_FALLBACK"), "none") {
		return "disabled (LIGHTLLAMA_FALLBACK=none); native engine only"
	}
	if m.SizeGB <= 0 {
		return "unknown size; lightllama pull/analyze maps headers first, then the budget rule applies"
	}
	disk := ""
	if hw.DiskFree > 0 {
		freeGB := float64(hw.DiskFree) / 1e9
		if m.SizeGB > freeGB {
			disk = fmt.Sprintf("; WARNING only %.1f GB disk free: free space or use native/prewarm", freeGB)
		} else {
			disk = fmt.Sprintf("; disk free %.1f GB", freeGB)
		}
	}
	ram := ""
	if hw.RAMBytes > 0 && m.SizeGB > float64(hw.RAMBytes)/1e9 {
		ram = fmt.Sprintf("; larger than RAM %.1f GB: llama.cpp mmaps weights from SSD, expect slow paging (short context helps)", float64(hw.RAMBytes)/1e9)
	}
	if fallbackEligible(m) {
		return fmt.Sprintf("llama.cpp fallback automatic: downloads %.3f GB whole (all shards, resumable .part) to ~/.lightllama/models, mmap at run%s%s", m.SizeGB, disk, ram)
	}
	return fmt.Sprintf("llama.cpp fallback needs authorization: %.3f GB whole download (all shards, resumable .part, rerun same command to resume), mmap from SSD%s%s; authorize: LIGHTLLAMA_FALLBACK_MAX_GB=%d lightllama run %s (or =unlimited for any size)", m.SizeGB, disk, ram, int(math.Ceil(m.SizeGB)), m.Name)
}

func fallbackUnavailableError(m Model) error {
	if strings.EqualFold(os.Getenv("LIGHTLLAMA_FALLBACK"), "none") {
		return fmt.Errorf("fallback: disabled by LIGHTLLAMA_FALLBACK=none; unset it to allow the llama.cpp backend, or use the native engine if this architecture is native-supported: LIGHTLLAMA_ENGINE=native lightllama run %s (lightllama analyze %s shows capabilities)", m.Name, m.Name)
	}
	if m.SizeGB <= 0 {
		return fmt.Errorf("fallback: size of %s is unknown, so no download budget decision is possible; run: lightllama pull %s (maps headers only, no weights), then retry; if its architecture is native-supported the native engine needs no download: LIGHTLLAMA_ENGINE=native lightllama run %s", m.Name, m.Name, m.Name)
	}
	return fmt.Errorf("fallback: %s is %.3f GB, above automatic llama.cpp download budget %s; %s; alternatives: native engine if architecture is native-supported (no whole download): LIGHTLLAMA_ENGINE=native lightllama run %s ; warm SSD cache for native: lightllama prewarm %s ; or pick a smaller quant of the same model", m.Name, m.SizeGB, fallbackBudgetLabel(), fallbackRoute(m, hardware()), m.Name, m.Name)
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
	// CacheGB is the *effective* budget (configured cap folded
	// with free disk + reserve, cache_disk.go), not the flat
	// 32 GiB cap: fit/analyze verdicts must not promise cache
	// room a nearly full disk cannot honour. Unlimited with
	// unmeasurable free space reports the configured cap.
	st := cacheDiskStatusNow()
	budget := float64(defaultFetchCacheBudgetBytes) / (1 << 30)
	if st.EffectiveBudget >= 0 {
		budget = float64(st.EffectiveBudget) / (1 << 30)
	} else if st.ConfiguredBudget > 0 {
		budget = float64(st.ConfiguredBudget) / (1 << 30)
	}
	return hardwareProfile{OS: runtime.GOOS, Arch: runtime.GOARCH, CPUs: runtime.NumCPU(),
		RAMBytes: ramBytes(), DiskFree: st.FreeBytes, Home: home(),
		Cache: cacheStatsFrom(st), CacheGB: budget}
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
		"fallback_eligible": fallbackEligible(m), "fallback_budget_gb": fallbackMaxGB(), "fallback_budget": fallbackBudgetLabel(), "fallback_route": fallbackRoute(m, hw),
		"plan": buildAnalyzePlan(m, set, hw),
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
	fmt.Fprintf(out, "fit=%s\nfallback_eligible=%v budget=%s\nfallback_route=%s\n", fitVerdict(m, hw), fallbackEligible(m), fallbackBudgetLabel(), fallbackRoute(m, hw))
	fmt.Fprint(out, formatAnalyzePlan(buildAnalyzePlan(m, set, hw)))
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
