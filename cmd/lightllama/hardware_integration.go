package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"runtime"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// Persisted measured model throughput. Legacy gpu-selftest matvec
// operations/sec are not generation tokens/sec and cannot drive auto
// routing. Keep the existing file format for later end-to-end results.
func hardwareMeasurementsPath() string {
	return filepath.Join(home(), "hardware-measurements.json")
}

func loadHardwareMeasurements() []hwMeasurement {
	data, err := os.ReadFile(hardwareMeasurementsPath())
	if err != nil {
		return nil
	}
	var wrap struct {
		Measurements []hwMeasurement `json:"measurements"`
	}
	if json.Unmarshal(data, &wrap) != nil {
		return nil
	}
	valid := wrap.Measurements[:0]
	for _, m := range wrap.Measurements {
		if !strings.HasPrefix(m.Source, "gpu-selftest resident Q4_K matvec ops/s") {
			valid = append(valid, m)
		}
	}
	return valid
}

func saveHardwareMeasurements(ms []hwMeasurement) error {
	if err := os.MkdirAll(home(), 0o755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(map[string]any{"measurements": ms}, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(home(), ".hardware-measurements-*.tmp")
	if err != nil {
		return err
	}
	name := tmp.Name()
	defer os.Remove(name)
	if err := tmp.Chmod(0o600); err != nil {
		tmp.Close()
		return err
	}
	if _, err := tmp.Write(append(data, '\n')); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(name, hardwareMeasurementsPath())
}

func recordHardwareMeasurement(backend string, tokensPerSec float64, samples int) error {
	if backend == "" || tokensPerSec <= 0 || samples <= 0 {
		return fmt.Errorf("invalid hardware measurement")
	}
	byBackend := map[string]hwMeasurement{}
	for _, m := range loadHardwareMeasurements() {
		byBackend[m.Backend] = m
	}
	byBackend[backend] = hwMeasurement{
		Backend: backend, Validated: true, TokensPerSec: tokensPerSec,
		Samples: samples,
		Source:  "end-to-end generation tokens/s " + time.Now().UTC().Format(time.RFC3339),
	}
	ms := make([]hwMeasurement, 0, len(byBackend))
	for _, m := range byBackend {
		ms = append(ms, m)
	}
	sort.Slice(ms, func(i, j int) bool { return ms[i].Backend < ms[j].Backend })
	return saveHardwareMeasurements(ms)
}

func measuredHardwareReport() hwReport {
	return detectHardwareMeasured(loadHardwareMeasurements())
}

func autoBackendChoice() hwChoice {
	return measuredHardwareReport().Choice
}

// --- stored models: manifest is the Ollama installed-model source ---

func modelIdentityKey(m Model) string {
	if m.File != "" {
		return m.cacheID() + "|" + m.File + "|" + m.Revision + "|" + m.URL
	}
	return "name|" + m.Name
}

// storedModelEntries returns pulled models only. Legacy registry-only
// pulls are migrated into the manifest (index/cache refs included)
// without touching the network or rebuilding an existing index.
func storedModelEntries() []modelManifestEntry {
	entries, _ := storedModelEntriesErr()
	return entries
}

func storedModelEntriesErr() ([]modelManifestEntry, error) {
	store := defaultModelStore()
	entries, err := store.list()
	if err != nil {
		return nil, err
	}
	if _, err := loadRegistryErr(); err != nil {
		return nil, err
	}
	seen := map[string]bool{}
	out := make([]modelManifestEntry, 0, len(entries))
	for _, e := range entries {
		key := modelIdentityKey(e.Model) + "|" + e.Name
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, e)
	}
	// Registry may contain spec+canonical duplicates; prefer the key
	// that is the model's own name / a built-in alias.
	reg := loadRegistry()
	keys := make([]string, 0, len(reg))
	for k := range reg {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		mi, mj := reg[keys[i]], reg[keys[j]]
		score := func(k string, m Model) int {
			s := 0
			if k == m.Name {
				s += 2
			}
			if _, ok := aliases[k]; ok {
				s++
			}
			return s
		}
		if score(keys[i], mi) != score(keys[j], mj) {
			return score(keys[i], mi) > score(keys[j], mj)
		}
		return keys[i] < keys[j]
	})
	for _, k := range keys {
		m := reg[k]
		if m.Name == "" {
			m.Name = k
		}
		// Registry key is the user-visible installed name for cp/create
		// and alias pulls; canonical spec remains in Spec.
		if _, isAlias := aliases[k]; isAlias {
			m.Name = k
		}
		key := modelIdentityKey(m) + "|" + m.Name
		if seen[key] {
			continue
		}
		seen[key] = true
		e := newModelManifestEntry(m, canonicalSpec(m))
		if saved, err := store.upsert(e); err == nil {
			e = saved
		} else {
			// Still list the legacy pull even if migration cannot write
			// (e.g. corrupt manifest): synthesize stable tag fields.
			e.Digest = deriveModelDigest(e)
			e.CreatedAt, e.ModifiedAt = time.Now(), time.Now()
		}
		out = append(out, e)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, nil
}

func storedModels() []Model {
	entries := storedModelEntries()
	out := make([]Model, 0, len(entries))
	for _, e := range entries {
		m := e.Model
		m.Name = e.Name
		if len(e.Capabilities) > 0 {
			m.Capabilities = e.Capabilities
		}
		out = append(out, m)
	}
	return out
}

// --- adaptive RAM cache wiring ---

var adaptiveRAMControllers sync.Map // cache dir -> *adaptiveRAMController

func startAdaptiveRAMCache(c *expertFetchCache) {
	startResourceCoordinator()
	if c == nil || strings.HasSuffix(os.Args[0], ".test") || !speedEnvEnabled("LIGHTLLAMA_ADAPTIVE_RAM_CACHE") {
		return
	}
	// An explicit fixed RAM budget wins; "auto" opts back in.
	if v := strings.TrimSpace(os.Getenv("LIGHTLLAMA_EXPERT_RAM_CACHE_MB")); v != "" &&
		!strings.EqualFold(v, "auto") {
		return
	}
	if _, loaded := adaptiveRAMControllers.LoadOrStore(c.cfg.Dir, struct{}{}); loaded {
		return
	}
	initial := c.Metrics().MemBudgetBytes
	if initial <= 0 {
		initial = 128 << 20
		c.ResizeMem(initial)
	}
	total, _ := hostProfile()
	maxBytes := int64(0)
	if total > 0 {
		// Shared physical-memory envelope: the expert fetch tier is
		// only one resident cache. Reserve configured trunk/expert
		// budgets and the conservative host+device GPU cap first.
		defaults := defaultRAMCaches()
		trunk := speedEnvMB("LIGHTLLAMA_QWEN4_CACHE_MB", defaults.TrunkMB)
		experts := speedEnvMB("LIGHTLLAMA_QWEN4_EXPERT_CACHE_MB", defaults.ExpertMB)
		var gpuBudget int64
		if explicitGPURequested() {
			gpuBudget = gpuEnvInt64("LIGHTLLAMA_GPU_BUDGET_MB", gpuPreferredBudgetMiB(runtime.GOOS, runtime.GOARCH, total)) << 20
		}
		maxBytes = max64(64<<20, nativeCacheEnvelopeBytes(runtime.GOOS, runtime.GOARCH, total)-trunk-experts-gpuBudget)
		if initial > maxBytes {
			initial = maxBytes
			c.ResizeMem(initial)
		}
	}
	ctrl := newAdaptiveRAMController(adaptiveRAMConfig{
		InitialBytes:     initial,
		MaxBytes:         maxBytes,
		MaxTotalFraction: 0.50,
		ReserveFraction:  0.125,
		Interval:         5 * time.Second,
		UsageBytes: func() (int64, bool) {
			return c.Metrics().MemStoredBytes, true
		},
		OnResize: func(d adaptiveRAMDecision) {
			c.ResizeMem(d.BudgetBytes)
		},
		OnEvict: func(evict int64, d adaptiveRAMDecision) {
			c.ResizeMem(d.BudgetBytes)
		},
	})
	adaptiveRAMControllers.Store(c.cfg.Dir, ctrl)
	ctrl.Start(context.Background())
}

func adaptiveRAMCacheStatus() string {
	var parts []string
	adaptiveRAMControllers.Range(func(_, v any) bool {
		if ctrl, ok := v.(*adaptiveRAMController); ok {
			s := ctrl.Snapshot()
			parts = append(parts, fmt.Sprintf("budget=%s action=%s pressure=%.2f swap_used=%s reserve=%s",
				formatBytes(s.BudgetBytes), s.LastDecision.Action,
				s.LastDecision.Pressure, formatBytes(s.LastDecision.Sample.SwapUsedBytes),
				formatBytes(s.LastDecision.ReserveBytes)))
		}
		return true
	})
	if len(parts) == 0 {
		return "adaptive_ram_cache=off-or-fixed (LIGHTLLAMA_ADAPTIVE_RAM_CACHE=0 disables; explicit LIGHTLLAMA_EXPERT_RAM_CACHE_MB fixes budget)"
	}
	sort.Strings(parts)
	return "adaptive_ram_cache=on never-swap " + strings.Join(parts, "; ")
}
